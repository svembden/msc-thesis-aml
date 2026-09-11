# main/methods/cbs.py
"""
Method: CBS (Class-Balance-based Sample Selection).

Liu et al. 2024 — sample selection that prevents the loss-based-selection bias under class
imbalance. Minority examples are under-learned and so carry high losses indistinguishable
from genuine noise, so GLOBAL small-loss filtering discards the rare class. CBS splits
clean/noisy PER OBSERVED CLASS (the minority cannot be crowded out), then:
  * CSA  — confidence-weighted Mixup augmentation of the clean set;
  * EMA  — corrects the noisy set's labels across rounds (prediction history);
  * ACM  — keeps only corrections whose confidence margin is stable.

Adaptation to XGBoost (proposal subsec:cbs). The four components are ported with the
established stateful-custom-objective machinery; per-round work lives in `_CBSObjective`,
so `xgb.train` hands it the train margin each round (no per-round full-train predict).
  * SELECTION is done ONCE on out-of-fold losses (reuse `cl._compute_oof_probs`,
    memorization-safe), not per-epoch (which would need in-sample losses).
  * CSA is re-mixed every `CSA_REMIX_EVERY` rounds via a SEGMENTED continued-training loop
    (`xgb_model=booster`): fresh random pairings/lambda each segment make CSA a genuine
    stochastic augmentation (vs a memorisable fixed mixing), and the warmup segments use
    ORIGINAL features (mixing starts only after `WARMUP_ROUNDS`). A fixed binning `ref`
    makes each segment's DMatrix rebuild binning-only (no re-sketch).
  * scale_pos_weight = sqrt-spw on the observed labels (`xgb_spw._compute_scale_pos_weight`),
    baked into the obj weights (CBS is imbalance-aware, not imbalance-correcting).

Two variants (faithful/adapted, like smotenc/_hybrid, cl/_spw):
  * `cbs`     (classical): full-history ACM gate.
  * `cbs_aml` (adapted):   late-window ACM gate (an EMA window — a hard [t-W,t] window over
              the noisy set is O(W*|N|) GBs; the EMA window is O(|N|) and matches the
              authors' AUM delta) + a base-rate-budgeted EMA promotion that lets a capped
              number (Budg = floor(kappa*|obs pos|), kappa = eps+/(1-eps+) oracle) of hidden
              positives (observed-negatives the model recovers under NAR1) re-enter the
              positive pool. kappa=0 ⇒ no promotion ⇒ within-class behaviour of `cbs`.

Metrics are vs CLEAN labels. `numba` (via common), `cl`, `xgb_spw` are dependencies.
Diagnostics (incl. a hidden-positive RECOVERY diagnostic) land in `params_effective["_cbs"]`.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import xgboost as xgb

from main.methods import cl, xgb_spw
from main.methods.citl import (  # conformal core reused by variant="citl" (Mondrian per-class q)
    _calibrate_q_per_class,
    _set_size_mondrian,
)
from main.methods.common import (
    DEFAULT_XGB_PARAMS,
    SplitData,
    TrainResult,
    active_num_boost_round,
    classification_report_at_thresholds,
    compute_optimal_iteration,
    evaluate_split,
    grad_hess_bce,
    realized_flip_rate,
)
from utility.logger import get_logger

logger = get_logger(__name__)


NAME = "cbs"

# ---- selection (reuses cl's 5-fold / 1000-round OOF) ----
WARMUP_ROUNDS = 200          # normal training (observed labels) before the robust phase
CSA_REMIX_EVERY = 50         # re-mix CSA + rebuild dtrain every this many rounds (segment size)
# ---- CSA ----
BETA_PHI = 4.0               # Beta(Phi, Phi) mixing coefficient (authors' default)
# ---- EMA correction + ACM gate ----
EMA_APH = 0.35               # EMA momentum for label correction (authors' aph)
TAU_ACM = 0.2                # ACM gate: Gamma = min + tau*(max - min)
LAMBDA_REG = 1.0             # weight of the corrected-label (L_reg) gradient
ACM_EMA_DELTA = 0.997        # late-window ACM = EMA of CM (cbs_aml); authors' AUM delta
# ---- cbs_aml promotion ----
THETA_P = 0.5                # an observed-negative is a promotion candidate once its EMA label >= theta_p
# ---- cbs_citl (the hybrid, variant="citl") ----
GAMMA = 0.1                  # conformal miscoverage (CitL); 1-gamma = target coverage of A
_HESS_MIN = 1e-7
SEED = 42

VARIANTS = ("classical", "aml", "citl")


# =========================================================
# PRE-TRAIN — OOF losses, per-class selection, CSA augmentation
# =========================================================

def _oof_losses(X_train, y_noisy, *, logger=logger):
    """Out-of-fold BCE losses (reuse cl's TimeSeriesSplit OOF). NaN where uncovered."""
    oof_probs, covered = cl._compute_oof_probs(X_train, y_noisy)
    p = np.clip(oof_probs.astype(np.float64), 1e-7, 1.0 - 1e-7)
    yb = np.asarray(y_noisy, dtype=np.float64)
    loss = np.full(len(yb), np.nan, dtype=np.float64)
    loss[covered] = -(yb[covered] * np.log(p[covered])
                      + (1.0 - yb[covered]) * np.log(1.0 - p[covered]))
    return oof_probs, loss, covered


def _class_balanced_select(loss, y_noisy, covered, tau, *, logger=logger):
    """Per-observed-class small-loss selection on min-max-normalised covered losses.

    Quota delta_c = min(floor((1-tau)*N/2), |class c|). Under extreme imbalance the quota
    dwarfs the observed-positive count, so delta_1 = |obs pos| (every observed positive is
    retained as clean). Returns boolean masks (C_cov, clean_uncov, N) + selection sizes.
    """
    n = len(y_noisy)
    yn = np.asarray(y_noisy, dtype=np.int8)
    norm = np.zeros(n, dtype=np.float64)
    cov_loss = loss[covered]
    lo, hi = float(np.min(cov_loss)), float(np.max(cov_loss))
    if hi > lo:
        norm[covered] = (loss[covered] - lo) / (hi - lo)

    quota = int(math.floor((1.0 - tau) * n / 2.0))
    clean_cov = np.zeros(n, dtype=bool)
    sizes = {}
    for c in (0, 1):
        idx = np.flatnonzero(covered & (yn == c))
        d = min(quota, idx.size)
        if d >= idx.size:
            clean_cov[idx] = True
        else:
            chosen = idx[np.argsort(norm[idx], kind="stable")[:d]]
            clean_cov[chosen] = True
        sizes[str(c)] = {"delta": int(d), "observed": int(idx.size)}

    C_cov = clean_cov & covered
    clean_uncov = ~covered
    N = covered & ~clean_cov
    logger.info(
        "[cbs] selection: quota=%d  class0 clean=%d/%d  class1 clean=%d/%d  "
        "N(noisy)=%d  uncovered(clean)=%d.",
        quota, sizes["0"]["delta"], sizes["0"]["observed"],
        sizes["1"]["delta"], sizes["1"]["observed"], int(N.sum()), int(clean_uncov.sum()),
    )
    return C_cov, clean_uncov, N, {"quota": quota, "per_class": sizes}


class _CSAState:
    """Pre-computed feature arrays for fast per-segment CSA re-mixing."""

    def __init__(self, X_train: pd.DataFrame):
        self.columns = list(X_train.columns)
        self.cat_cols = list(X_train.select_dtypes(include="category").columns)
        self.num_cols = [c for c in self.columns if c not in self.cat_cols]
        self.NUM = (X_train[self.num_cols].to_numpy(dtype=np.float32)
                    if self.num_cols else np.empty((len(X_train), 0), np.float32))
        self.CAT_codes = [X_train[c].cat.codes.to_numpy() for c in self.cat_cols]
        self.CAT_dtypes = [X_train[c].dtype for c in self.cat_cols]

    def remix(self, clean_idx, conf, y_noisy, rng) -> tuple[pd.DataFrame, np.ndarray]:
        """Mixup the clean rows with random clean partners (higher-confidence parent gets
        the larger weight). Returns (X_aug DataFrame, y_csa soft labels over ALL rows)."""
        m = clean_idx.size
        partners = clean_idx[rng.integers(0, m, size=m)]
        lam = rng.beta(BETA_PHI, BETA_PHI, size=m).astype(np.float32)
        lam = np.maximum(lam, 1.0 - lam)
        i_wins = conf[clean_idx] >= conf[partners]
        w_self = np.where(i_wins, lam, 1.0 - lam).astype(np.float32)  # weight on the clean row itself

        num = self.NUM.copy()
        if self.num_cols:
            num[clean_idx] = (w_self[:, None] * self.NUM[clean_idx]
                              + (1.0 - w_self)[:, None] * self.NUM[partners])
        data = {self.num_cols[j]: num[:, j] for j in range(len(self.num_cols))}
        for j, c in enumerate(self.cat_cols):
            codes = self.CAT_codes[j].copy()
            codes[clean_idx] = np.where(i_wins, self.CAT_codes[j][clean_idx],
                                        self.CAT_codes[j][partners])
            data[c] = pd.Categorical.from_codes(
                codes, dtype=self.CAT_dtypes[j])
        X_aug = pd.DataFrame(data, columns=self.columns)

        yb = np.asarray(y_noisy, dtype=np.float32)
        y_csa = yb.copy()
        y_csa[clean_idx] = w_self * yb[clean_idx] + (1.0 - w_self) * yb[partners]
        return X_aug, y_csa


# =========================================================
# STATEFUL CUSTOM OBJECTIVE — CSA-clean + EMA-corrected N' + ACM gate (+ aml budget)
# =========================================================

class _CBSObjective:
    def __init__(self, y_noisy, y_clean, *, variant, spw, C_cov, clean_uncov, N,
                 kappa, lambda_reg=LAMBDA_REG, warmup=WARMUP_ROUNDS, aph=EMA_APH,
                 tau_acm=TAU_ACM, delta=ACM_EMA_DELTA, theta_p=THETA_P, gamma=GAMMA):
        self.variant = variant
        self.yn = np.asarray(y_noisy, dtype=np.int8)
        self.yc = np.asarray(y_clean, dtype=np.int8)
        self.y_obs_f = self.yn.astype(np.float32)
        self.n = self.yn.shape[0]
        self.spw = float(spw)
        self.lambda_reg = float(lambda_reg)
        self.warmup = int(warmup)
        self.aph = float(aph)
        self.tau_acm = float(tau_acm)
        self.delta = float(delta)
        self.theta_p = float(theta_p)
        self.kappa = float(kappa)
        self.gamma = float(gamma)
        # Mondrian per-class conformal thresholds (citl); 0.5/0.5 => no conformal effect (warmup)
        self.q0 = 0.5                           # observed-negative LAC threshold
        self.q1 = 0.5                           # observed-positive LAC threshold (drives prune+promotion)
        self.calibrated = False                 # True once (q0,q1) first calibrated on A —
                                                # the label-membership gate stays inert before that
                                                # (at 0.5/0.5 it would otherwise prune obs-negs with p>0.5)

        self.N_idx = np.flatnonzero(N)
        self.n_obs_pos = int((self.yn == 1).sum())
        self.budg = int(math.floor(self.kappa * self.n_obs_pos))
        self.base_w = np.where(self.yn == 1, self.spw, 1.0).astype(np.float32)
        self.y_csa = self.y_obs_f.copy()       # refreshed by the segment loop (clean rows soft)

        self.ema = self.y_obs_f.copy()          # EMA labels (only N rows are corrected)
        self.acm_sum = np.zeros(self.n, dtype=np.float64)   # classical: running sum of CM
        self.acm_ema = np.zeros(self.n, dtype=np.float64)   # aml: EMA of CM
        self.round = 0
        self.robust_k = 0

        # diagnostics (robust phase)
        self.target_sum = np.zeros(self.n, dtype=np.float64)
        self.nprime_count = np.zeros(self.n, dtype=np.int32)
        self.promotion_count = np.zeros(self.n, dtype=np.int32)
        self._gate_retain_hist: list[float] = []
        self._promotions_hist: list[int] = []
        # citl recovery snapshot (final robust round) + q trajectory
        self._final_promoted: np.ndarray | None = None
        self._final_p: np.ndarray | None = None
        self._q0_hist: list[float] = []
        self._q1_hist: list[float] = []
        self._prune_hist: list[float] = []      # per-round fraction with w=0 (label rejected)

    def _prob(self, predt):
        _g, _h, _l, p = grad_hess_bce(np.asarray(predt, dtype=np.float32),
                                      self.y_obs_f, _HESS_MIN)
        return p

    def __call__(self, predt, dtrain):
        predt = np.asarray(predt, dtype=np.float32)
        t = self.round
        if t < self.warmup:
            target = self.y_obs_f
            weight = self.base_w
            self.round += 1
            grad, hess, _l, _p = grad_hess_bce(predt, target, _HESS_MIN)
            return grad * weight, hess * weight

        # ---- robust phase ----
        Ni = self.N_idx
        p = self._prob(predt)
        # EMA label correction on the noisy subset
        self.ema[Ni] = self.aph * self.ema[Ni] + (1.0 - self.aph) * p[Ni]
        cm = np.abs(2.0 * self.ema[Ni] - 1.0)           # confidence margin over N
        if self.variant in ("aml", "citl"):
            # late-window ACM (EMA of CM): hidden positives stabilise late under NAR1, so the
            # full-history average (classical) vetoes them before they can be recovered.
            if self.robust_k == 0:
                self.acm_ema[Ni] = cm
            else:
                self.acm_ema[Ni] = self.delta * self.acm_ema[Ni] + (1.0 - self.delta) * cm
            acm_N = self.acm_ema[Ni]
        else:
            self.acm_sum[Ni] += cm
            acm_N = self.acm_sum[Ni] / (self.robust_k + 1)

        # ACM gate -> N' (window of admissible-to-correct noisy rows)
        lo, hi = float(acm_N.min()), float(acm_N.max())
        gate = lo + self.tau_acm * (hi - lo)
        nprime_mask = acm_N > gate                       # over N_idx
        nprime_idx = Ni[nprime_mask]
        obs_pos_nprime = nprime_idx[self.yn[nprime_idx] == 1]
        obs_neg_nprime = nprime_idx[self.yn[nprime_idx] == 0]

        # corrected = rows whose target is replaced by the soft EMA label this round.
        # obs-positive N' rows are always corrected (within-class refinement).
        corrected = np.zeros(self.n, dtype=bool)
        corrected[obs_pos_nprime] = True
        promoted = np.zeros(self.n, dtype=bool)          # obs-neg rows pushed toward positive
        if self.variant == "classical":
            promoted[obs_neg_nprime] = True              # no budget: every obs-neg in N' promoted
        elif self.variant == "aml":
            # EMA-threshold + base-rate budget
            crossed = obs_neg_nprime[self.ema[obs_neg_nprime] >= self.theta_p]
            if self.budg > 0 and crossed.size > 0:
                k = min(self.budg, crossed.size)
                promoted[crossed[np.argpartition(self.ema[crossed], -k)[-k:]]] = True
        else:  # citl: CONFORMAL-gated promotion (1 in P  <=>  p >= 1 - q1, Mondrian per-class)
            thr = 1.0 - self.q1
            cand = obs_neg_nprime[p[obs_neg_nprime] >= thr]
            if self.budg > 0 and cand.size > 0:
                margin = p[cand] - thr                   # conformal margin
                k = min(self.budg, cand.size)
                promoted[cand[np.argpartition(margin, -k)[-k:]]] = True
        corrected[promoted] = True
        if self.variant in ("aml", "citl"):
            # Non-promoted obs-neg rows in N' keep classical CBS's EMA self-target
            # (EMA tracks p, so their gradient p - target ~ 0: the loss attenuation
            # classical applies to the WHOLE gated noisy window). Without this they
            # revert to full-weight observed-label training, and under extreme
            # imbalance the hard-negative half of the train set progressively
            # crushes the positive region (the hi_small baseline collapse:
            # cbs_aml 0.081 / cbs_citl 0.016 vs cbs 0.523). The budget keeps its
            # meaning via the theta_p clamp below: attenuation for every gated row,
            # crossing toward positive only for the budgeted (promoted) rows.
            corrected[obs_neg_nprime] = True
        promotions = int(promoted.sum())

        # build per-row target (clean rows CSA-soft; N' obs-pos + corrected obs-neg -> EMA)
        target = self.y_csa.copy()
        target[corrected] = self.ema[corrected].astype(np.float32)
        if self.variant in ("aml", "citl"):
            # clamp NON-promoted obs-neg targets at theta_p: they may be attenuated
            # (self-target) but never drift into positive territory — only the
            # budgeted top-Budg rows may cross (kappa=0 -> nobody crosses, and the
            # variant reduces to classical CBS's within-class behaviour).
            nonprom = obs_neg_nprime[~promoted[obs_neg_nprime]]
            if nonprom.size:
                target[nonprom] = np.minimum(
                    target[nonprom], np.float32(self.theta_p))

        # build per-row weight
        if self.variant == "citl":
            # Conformal weight: label-conditional set size, per-class mean-normalised.
            # The empty set (m=0) was the intended conformal prune, but m=0 requires the
            # LAC gap band q0+q1 < 1, which under hi_small's imbalance essentially never
            # holds (baseline q1 ~ 0.99997) -> nothing was ever pruned while the overlap
            # band silently double-weighted. The prune event is therefore the conformal
            # REJECTION of the OBSERVED label (ytilde not in P): reachable in every
            # regime, a strict refinement of m=0 (m=0 => ytilde not in P), and consistent
            # with the promotion gate, which is already the membership test 1 in P.
            # Gate active only once (q0,q1) have been calibrated on A (the neutral
            # 0.5/0.5 init must stay a no-op). Weights are then mean-normalised WITHIN
            # each observed class - never across - which stabilises the regularisation
            # scale as the overlap band grows/shrinks while commuting exactly with the
            # sqrt-spw factorisation carried by base_w.
            m = _set_size_mondrian(p, self.q0, self.q1)
            if self.calibrated:
                # ytilde in P:  obs-neg <=> p <= q0 ;  obs-pos <=> p >= 1 - q1
                label_in_p = np.where(self.yn == 1,
                                      p >= 1.0 - self.q1, p <= self.q0)
                m *= label_in_p.astype(np.float32)
            floor1 = (self.yn == 1) | promoted
            m[floor1] = np.maximum(1.0, m[floor1])   # never prune a positive/promoted row
            self._prune_hist.append(float((m == 0.0).mean()))
            for c in (0, 1):                         # per-class mean-1 normalisation
                cls = self.yn == c
                if cls.any():
                    mu = float(m[cls].mean())
                    if mu > 0.0:
                        m[cls] /= mu
            weight = (m * self.base_w).astype(np.float32)
        else:
            weight = self.base_w.copy()
            weight[corrected] *= self.lambda_reg
            weight[Ni[~nprime_mask]] = 0.0               # hard mask: N \ N' dropped this round

        # diagnostics
        self.target_sum += target
        self.nprime_count[nprime_idx] += 1
        self.promotion_count[promoted] += 1
        self._gate_retain_hist.append(float(nprime_idx.size) / max(1, Ni.size))
        self._promotions_hist.append(promotions)
        self._q0_hist.append(float(self.q0))
        self._q1_hist.append(float(self.q1))
        if self.variant == "citl":
            self._final_promoted = promoted
            self._final_p = p

        self.round += 1
        self.robust_k += 1
        grad, hess, _l, _p = grad_hess_bce(predt, target, _HESS_MIN)
        return grad * weight, hess * weight

    # ---- diagnostics ----
    def summary(self) -> dict:
        rk = max(1, self.robust_k)
        mean_target = self.target_sum / rk
        retain_rate = self.nprime_count.astype(np.float64) / rk
        promote_rate = self.promotion_count.astype(np.float64) / rk
        yc, yn = self.yc, self.yn
        cp, cn = (yc == 1), (yc == 0)

        def _m(a, mask):
            return float(a[mask].mean()) if mask.any() else None

        hidden = cp & (yn == 0)          # NAR1/NNAR hidden positives (clean-pos, observed-neg)
        out = {
            "n_obs_pos": self.n_obs_pos,
            "kappa": self.kappa,
            "budg": self.budg,
            "robust_rounds": int(self.robust_k),
            "gate_retain_mean": float(np.mean(self._gate_retain_hist)) if self._gate_retain_hist else 0.0,
            "promotions_mean": float(np.mean(self._promotions_hist)) if self._promotions_hist else 0.0,
            "promotions_final": int(self._promotions_hist[-1]) if self._promotions_hist else 0,
            # recovery diagnostic: do the hidden positives get promoted / their target raised?
            "n_hidden_pos": int(hidden.sum()),
            "mean_target_hidden_pos": _m(mean_target, hidden),
            "promote_rate_hidden_pos": _m(promote_rate, hidden),
            "promote_rate_clean_neg_obs_neg": _m(promote_rate, cn & (yn == 0)),
            "mean_target_by_cell": {
                "clean_pos_obs_pos": _m(mean_target, cp & (yn == 1)),
                "clean_pos_obs_neg": _m(mean_target, hidden),
                "clean_neg_obs_pos": _m(mean_target, cn & (yn == 1)),
                "clean_neg_obs_neg": _m(mean_target, cn & (yn == 0)),
            },
        }
        if self.variant == "citl":
            out.update(self._citl_summary(hidden))
        return out

    def _citl_summary(self, hidden) -> dict:
        """Conformal-specific diagnostics: Mondrian q0/q1 trajectory + promotion quality.

        q1 (the positive-class threshold) drives both the prune band and the promotion gate, so
        it is reported as the headline `q_*`; q0 (negative threshold) is recorded alongside.
        """
        q1h, q0h = self._q1_hist, self._q0_hist
        d = {
            "gamma": self.gamma,
            "q_init": q1h[0] if q1h else self.q1,            # q1 = the prune/promotion-driving q
            "q_final": q1h[-1] if q1h else self.q1,
            "q_mean_robust": float(np.mean(q1h)) if q1h else None,
            "q0_init": q0h[0] if q0h else self.q0,
            "q0_final": q0h[-1] if q0h else self.q0,
            "q1_init": q1h[0] if q1h else self.q1,
            "q1_final": q1h[-1] if q1h else self.q1,
            # label-conditional conformal prune (w=0 iff observed label rejected by P,
            # after the positive/promoted floor): per-round mean over the robust phase
            "prune_rate_mean": (float(np.mean(self._prune_hist))
                                if self._prune_hist else 0.0),
        }
        fp, p = self._final_promoted, self._final_p
        if fp is None or p is None:
            return d
        # final-round label rejection by cell: hidden positives (obs-neg, truly pos)
        # SHOULD be rejected at a higher rate than genuine negatives — the gate working.
        rej = np.where(self.yn == 1, p < 1.0 - self.q1, p > self.q0)
        rej[(self.yn == 1) | fp] = False        # floors: never pruned
        d["final_prune_rate"] = float(rej.mean())
        d["final_prune_rate_hidden_pos"] = (float(rej[hidden].mean())
                                            if hidden.any() else None)
        d["final_prune_rate_clean_neg_obs_neg"] = (
            float(rej[(self.yc == 0) & (self.yn == 0)].mean())
            if ((self.yc == 0) & (self.yn == 0)).any() else None)
        truth = (self.yc == 1)
        n_prom = int(fp.sum())
        d["n_promoted_final"] = n_prom
        if n_prom > 0:
            # precision: promoted rows that are truly positive; recall: hidden positives reached
            d["promotion_precision"] = float((fp & truth).sum() / n_prom)
            d["promotion_recall"] = (float((fp & hidden).sum() / hidden.sum())
                                     if hidden.any() else None)
            # conformal coverage on the recovered set: does P(x) contain the TRUE label?
            # (Mondrian: 1 in P iff p>=1-q1; 0 in P iff p<=q0)
            set_has_1, set_has_0 = (p >= 1.0 - self.q1), (p <= self.q0)
            covered = np.where(truth, set_has_1, set_has_0)
            d["recovered_set_conformal_coverage"] = float(covered[fp].mean())
        else:
            d["promotion_precision"] = None
            d["promotion_recall"] = None
            d["recovered_set_conformal_coverage"] = None
        return d


# =========================================================
# TRAIN (segmented continued-training loop)
# =========================================================

def train(
    splits: SplitData,
    y_train_noisy: np.ndarray,
    *,
    logger=logger,
    variant: str = "classical",
    kappa: float | None = None,
    calib_y: np.ndarray | None = None,
    gamma: float = GAMMA,
    num_boost_round: int | None = None,
    warmup_rounds: int = WARMUP_ROUNDS,
    remix_every: int = CSA_REMIX_EVERY,
    seed: int = SEED,
) -> TrainResult:
    """CBS: per-class OOF selection -> CSA (re-mixed per segment) + EMA/ACM correction.

    `variant="classical"` (cbs) uses the full-history ACM gate; `variant="aml"` (cbs_aml)
    uses the late-window (EMA) ACM gate + a base-rate-budgeted promotion of hidden positives.
    `variant="citl"` (cbs_citl) is the AML gate with CitL's conformal signal injected in three
    places: the per-row weight is the conformal set size m in {0,1,2} (floored at 1 on
    positives/promoted, x sqrt-spw), the promotion gate is conformal (1 in P <=> p >= 1-q),
    and q is recalibrated once per CSA segment on the (clean by assumption) calibration set
    `calib_y` (defaults to `splits.y_val`); pass a dirty `calib_y` for the dirty-A harness.
    `kappa` defaults to the oracle eps+/(1-eps+) for the aml/citl variants (0 for classical).
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}; got {variant!r}.")
    if num_boost_round is None:
        num_boost_round = active_num_boost_round()
    t0 = time.perf_counter()
    y_noisy = np.asarray(y_train_noisy, dtype=np.int8)
    y_clean = np.asarray(splits.y_train, dtype=np.int8)
    tau = realized_flip_rate(y_noisy, y_clean)
    train_pos_rate_noisy = float(np.mean(y_noisy))

    # kappa = eps+/(1-eps+); eps+ = realized fraction of CLEAN positives flipped to negative.
    if kappa is None:
        clean_pos = y_clean == 1
        eps_pos = float(np.mean(y_noisy[clean_pos] == 0)) if clean_pos.any() else 0.0
        budgeted = variant in ("aml", "citl")
        kappa = (eps_pos / (1.0 - eps_pos)) if (budgeted and eps_pos < 1.0) else 0.0
    else:
        eps_pos = None
    calib_dirty = calib_y is not None
    logger.info(
        "[cbs:%s] start: n=%d  tau=%.6f  pos_rate_noisy=%.6f  kappa=%.4f  warmup=%d  remix_every=%d%s.",
        variant, len(y_noisy), tau, train_pos_rate_noisy, kappa, warmup_rounds, remix_every,
        f"  gamma={gamma:.3f} calib={'dirty' if calib_dirty else 'clean'}" if variant == "citl" else "",
    )

    # 1) OOF losses; 2) per-class selection; 3) sqrt-spw
    oof_probs, loss, covered = _oof_losses(splits.X_train, y_noisy, logger=logger)
    oof_conf = np.maximum(oof_probs, 1.0 - oof_probs)        # prediction confidence for CSA
    oof_conf = np.where(np.isfinite(oof_conf), oof_conf, 0.5).astype(np.float32)
    C_cov, clean_uncov, N, sel_info = _class_balanced_select(loss, y_noisy, covered, tau, logger=logger)
    clean_idx = np.flatnonzero(C_cov)                        # CSA augments the per-class-selected clean set
    spw = xgb_spw._compute_scale_pos_weight(y_noisy)

    # 4) CSA buffers + the stateful objective
    csa = _CSAState(splits.X_train)
    state = _CBSObjective(
        y_noisy, y_clean, variant=variant, spw=spw, C_cov=C_cov, clean_uncov=clean_uncov,
        N=N, kappa=kappa, warmup=warmup_rounds, gamma=gamma)

    # matrices: a fixed binning ref (also the warmup dtrain); plain DMatrix evals.
    ref = xgb.QuantileDMatrix(splits.X_train, label=y_noisy, enable_categorical=True)
    dval = xgb.DMatrix(splits.X_val, label=splits.y_val, enable_categorical=True)
    dtest = xgb.DMatrix(splits.X_test, label=splits.y_test, enable_categorical=True)
    dtrain_eval = xgb.DMatrix(splits.X_train, label=splits.y_train, enable_categorical=True)
    params = {**DEFAULT_XGB_PARAMS, "seed": seed, "scale_pos_weight": 1.0}

    # citl: conformal calibration set A (clean by assumption; dirty for the dirty-A harness).
    dcalib = dval if variant == "citl" else None
    y_calib = (np.asarray(calib_y, dtype=np.int8) if calib_dirty
               else np.asarray(splits.y_val, dtype=np.int8)) if variant == "citl" else None

    rng = np.random.default_rng(seed)
    booster = None
    val_hist: dict[str, list] = {}
    done = 0
    while done < num_boost_round:
        rounds = min(remix_every, num_boost_round - done)
        if done < warmup_rounds:
            dtrain = ref                                     # warmup: original features
        else:
            X_aug, y_csa = csa.remix(clean_idx, oof_conf, y_noisy, rng)
            state.y_csa = y_csa
            dtrain = xgb.QuantileDMatrix(
                X_aug, label=y_noisy, ref=ref, enable_categorical=True)
            del X_aug
            # recalibrate the Mondrian per-class thresholds (q0, q1) on A before this segment
            if variant == "citl" and booster is not None:
                state.q0, state.q1 = _calibrate_q_per_class(
                    booster.predict(dcalib), y_calib, gamma)
                state.calibrated = True          # label-membership gate active from here on
        ev: dict = {}
        booster = xgb.train(
            params, dtrain, num_boost_round=rounds, obj=state, xgb_model=booster,
            evals=[(dval, "val")], evals_result=ev, verbose_eval=False)
        for m, vals in ev["val"].items():
            val_hist.setdefault(m, []).extend(vals)
        done += rounds
        logger.info("[cbs:%s] segment done: %d/%d rounds  val_aucpr=%.4f.",
                    variant, done, num_boost_round, val_hist["aucpr"][-1])

    evals_result = {"val": val_hist}

    # ---- evaluate vs CLEAN labels ----
    train_pred, train_metrics = evaluate_split("train", booster, dtrain_eval, splits.y_train)
    val_pred, val_metrics = evaluate_split("val", booster, dval, splits.y_val)
    test_pred, test_metrics = evaluate_split("test", booster, dtest, splits.y_test)
    logger.info("Test classification report (vs CLEAN labels):")
    test_threshold_report = classification_report_at_thresholds(splits.y_test, test_pred)

    # ---- diagnostics ----
    obj_diag = state.summary()
    _variant_name = {"aml": "cbs_aml", "citl": "cbs_citl"}.get(variant, NAME)
    cbs_info = {
        "variant": _variant_name,
        "tau_oracle": tau,
        "eps_pos": eps_pos,
        "spw": spw,
        "selection": sel_info,
        "n_clean_cov": int(C_cov.sum()),
        "n_clean_uncov": int(clean_uncov.sum()),
        "n_noisy": int(N.sum()),
        "obj": obj_diag,
        "wall_seconds": float(time.perf_counter() - t0),
    }
    if variant == "citl":
        cbs_info["gamma"] = float(gamma)
        cbs_info["calib"] = "dirty" if calib_dirty else "clean"
    cell = obj_diag["mean_target_by_cell"]

    def _f(v):
        return "NA" if v is None else f"{v:.3f}"

    logger.info(
        "[cbs:%s] gate_retain=%.3f  promotions(mean/final)=%.1f/%d  Budg=%d  "
        "hidden_pos: n=%d mean_target=%s promote_rate=%s.",
        variant, obj_diag["gate_retain_mean"], obj_diag["promotions_mean"],
        obj_diag["promotions_final"], obj_diag["budg"], obj_diag["n_hidden_pos"],
        _f(obj_diag["mean_target_hidden_pos"]), _f(obj_diag["promote_rate_hidden_pos"]),
    )
    logger.info(
        "[cbs:%s] mean target by clean×observed: cp|op=%s  cp|on(hidden+)=%s  "
        "cn|op=%s  cn|on=%s.  test AUCPR=%.4f AUC=%.4f; %.1fs.",
        variant, _f(cell["clean_pos_obs_pos"]), _f(cell["clean_pos_obs_neg"]),
        _f(cell["clean_neg_obs_pos"]), _f(cell["clean_neg_obs_neg"]),
        test_metrics["aucpr"], test_metrics["auc"], cbs_info["wall_seconds"],
    )
    if variant == "citl":
        logger.info(
            "[cbs:citl] gamma=%.3f calib=%s  q1(init/mean/final)=%.3f/%s/%s  "
            "promotion(prec/recall)=%s/%s  recovered_set_coverage=%s.",
            gamma, cbs_info["calib"], obj_diag.get("q_init", 0.5),
            _f(obj_diag.get("q_mean_robust")), _f(obj_diag.get("q_final")),
            _f(obj_diag.get("promotion_precision")), _f(obj_diag.get("promotion_recall")),
            _f(obj_diag.get("recovered_set_conformal_coverage")),
        )

    params_effective = {**params, "_cbs": cbs_info}

    return TrainResult(
        booster=booster,
        params_effective=params_effective,
        num_boost_round=num_boost_round,
        scale_pos_weight=spw,
        train_pos_rate_noisy=train_pos_rate_noisy,
        train_pred=train_pred,
        val_pred=val_pred,
        test_pred=test_pred,
        y_train_noisy=y_noisy,
        train_metrics=train_metrics,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        test_threshold_report=test_threshold_report,
        evals_result=evals_result,
    )
