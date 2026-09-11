# main/methods/ulc.py
"""
Method: ULC (Uncertainty-aware Label Correction).

Huang et al. 2022 (AAAI) — label correction for the joint noisy-label + class-imbalance
setting. Class-agnostic noise modelling fails under imbalance because the rare minority's
(large) losses overlap the majority's noisy losses, so a single mixture over the pooled
loss flags clean minority samples as noise. ULC couples:
  * EUCS (Epistemic Uncertainty-aware Class-Specific noise modelling): a per-sample
    integrated prediction yhat_i + epistemic uncertainty u_i (MC-dropout ensemble), a
    PER-OBSERVED-CLASS 2-component GMM on the loss -> p(clean|loss_i), fused as
    pi_i = (1-u_i)^rho * p(clean|loss_i)^(1-rho), then soft relabel
    y_soft = pi*ytilde + (1-pi)*yhat.
  * AUL (Aleatoric Uncertainty-aware Learning): residual aleatoric uncertainty as logit
    corruption -> loss attenuation, resisting overfitting to surviving noise.

Adaptation to XGBoost (proposal subsec:ulc; the differentiable parts — MC-dropout
posterior, learned input-dependent aleatoric variance via a differentiable head — are
impossible in XGBoost, so there is NO faithful counterpart, a SINGLE method `ulc`):
  * EPISTEMIC + LOSS via an E-member seed-perturbed, SUBSAMPLED out-of-fold ensemble
    (generalises `cl`'s TimeSeriesSplit OOF; respects the temporal split). Per member e
    (seed SEED+e) we run the 5-fold OOF but subsample each fold's TRAINING negatives
    (keep all positives) for speed, predicting the FULL val fold. yhat_i = mean over the
    E members, u_i = binary entropy of yhat_i (entropy-of-the-mean -> disagreement only
    for E>1), loss_i = BCE(yhat_i, ytilde_i). The uncovered first temporal block (~17%,
    like cl) falls back to yhat=ytilde, u=0, pi=1 (kept as clean). The seed ensemble is
    the XGBoost analogue of MC-dropout (cf. `main/codis_discrepancy/`).
  * AUL is reduced to its loss-attenuation EFFECT: the final booster trains on the SOFT
    targets y_soft (label-smoothed by a fixed global nu ~= class-dependent aleatoric)
    through a custom logistic objective with grad = pi*(p - y_soft), hess = pi*p(1-p) —
    so uncertain rows (intermediate y_soft) exert smaller, flatter gradients AND are
    down-weighted by pi. We keep ALL rows (continuous pi-weighting, no SSL set to reuse
    the uncertain rows), preserving ULC's "relabel, don't discard" intent. The learned
    input-dependent variance is the least faithful part of the transfer.

Metrics are always vs CLEAN labels. `numba` + `scikit-learn` (GaussianMixture) are deps.
Diagnostics land in `params_effective["_ulc"]`.
"""

from __future__ import annotations

import math
import time

import numpy as np
import xgboost as xgb
from numba import njit, prange
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import TimeSeriesSplit

from main.methods.common import (
    DEFAULT_XGB_PARAMS,
    SplitData,
    TrainResult,
    active_num_boost_round,
    classification_report_at_thresholds,
    evaluate_split,
    grad_hess_bce,
    realized_flip_rate,
    train_xgboost,
)
from utility.logger import get_logger

logger = get_logger(__name__)


NAME = "ulc"

# ---- epistemic + loss: subsampled-OOF seed ensemble ----
N_ENSEMBLE = 5             # E seed-perturbed OOF passes (entropy-of-mean needs E>1)
OOF_N_SPLITS = 5           # TimeSeriesSplit folds (matches cl; ~17% first-block uncovered)
OOF_NUM_BOOST_ROUND = 1000 # reduced per-fold budget (cl uses 1000); this runs E*folds times
OOF_NEG_CAP = 1_000_000    # per-fold TRAINING negatives kept (all positives always kept)

# ---- EUCS fusion + per-class GMM ----
RHO = 0.1                 # weight of (1-u) vs p(clean) in pi (authors' robust default)
GMM_FIT_CAP = 200_000     # per-class GMM-fit subsample cap (posterior still scored on all)
GMM_MIN_SAMPLES = 50      # below this a class skips the GMM (fallback p_clean=1)

# ---- AUL surrogate + final train ----
NU = 0.1                  # fixed global label-smoothing constant (class-dependent aleatoric)
KAPPA = 0.0               # hard discard threshold on pi; 0 => keep all (continuous weighting)

_EPS = 1e-7
_HESS_MIN = 1e-7
SEED = 42
VERBOSE_EVAL = 200


# =========================================================
# FUSED KERNEL — binary entropy + BCE from yhat
# =========================================================

@njit(parallel=True, fastmath=True, cache=True)
def _entropy_bce(p, y, eps):
    """Per-row binary entropy u (bits, in [0,1]) and BCE loss from the held-out prob p.

    One parallel pass; p is clipped to [eps, 1-eps] so every log is finite (fastmath-safe).
    u = -(p log2 p + (1-p) log2(1-p)); loss = -(y log p + (1-y) log(1-p)).
    """
    n = p.shape[0]
    u = np.empty(n, dtype=np.float32)
    loss = np.empty(n, dtype=np.float32)
    inv_ln2 = 1.0 / math.log(2.0)
    for i in prange(n):
        pi = p[i]
        pi = eps if pi < eps else (1.0 - eps if pi > 1.0 - eps else pi)
        lp = math.log(pi)
        lq = math.log(1.0 - pi)
        u[i] = -(pi * lp + (1.0 - pi) * lq) * inv_ln2
        yi = y[i]
        loss[i] = -(yi * lp + (1.0 - yi) * lq)
    return u, loss


# =========================================================
# STAGE 1 — subsampled-OOF seed ensemble
# =========================================================

def _subsample_fold_train(train_idx, y_noisy, neg_cap, rng):
    """Keep all positives in the fold-train + a capped seeded negative sample."""
    yt = y_noisy[train_idx]
    pos = train_idx[yt == 1]
    neg = train_idx[yt == 0]
    if neg_cap and neg.size > neg_cap:
        neg = rng.choice(neg, size=neg_cap, replace=False)
    sub = np.concatenate([pos, neg])
    sub.sort()
    return sub


def _ensemble_oof(
    splits: SplitData,
    y_noisy: np.ndarray,
    *,
    n_ensemble: int = N_ENSEMBLE,
    n_splits: int = OOF_N_SPLITS,
    rounds: int = OOF_NUM_BOOST_ROUND,
    neg_cap: int = OOF_NEG_CAP,
    seed: int = SEED,
    logger=logger,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """E seed-perturbed subsampled-OOF passes -> (yhat, u, loss, covered, info).

    Every covered row (all but the first temporal block) is in exactly one fold's val
    set, predicted once per member -> n_ensemble held-out probabilities; yhat is their
    mean. Uncovered rows fall back to yhat=ytilde, u=0, loss=NaN.
    """
    t0 = time.perf_counter()
    X = splits.X_train
    n = len(X)
    y_f = np.asarray(y_noisy, dtype=np.float32)
    psum = np.zeros(n, dtype=np.float64)
    pcnt = np.zeros(n, dtype=np.int32)

    logger.info(
        "[ulc] ensemble-OOF start: n=%d  E=%d  folds=%d  rounds=%d  neg_cap=%d.",
        n, n_ensemble, n_splits, rounds, neg_cap,
    )
    for e in range(n_ensemble):
        rng = np.random.default_rng(seed + e)
        params_e = {**DEFAULT_XGB_PARAMS, "seed": seed + e, "scale_pos_weight": 1.0}
        tss = TimeSeriesSplit(n_splits=n_splits)
        for fold_i, (train_idx, val_idx) in enumerate(tss.split(np.arange(n))):
            sub = _subsample_fold_train(train_idx, y_noisy, neg_cap, rng)
            dtrain = xgb.QuantileDMatrix(
                X.iloc[sub], label=y_noisy[sub], enable_categorical=True)
            dval = xgb.QuantileDMatrix(
                X.iloc[val_idx], label=y_noisy[val_idx], ref=dtrain, enable_categorical=True)
            bst = xgb.train(params_e, dtrain, num_boost_round=rounds, verbose_eval=False)
            psum[val_idx] += bst.predict(dval).astype(np.float64)
            pcnt[val_idx] += 1
            del dtrain, dval, bst
        logger.info("[ulc] ensemble-OOF member %d/%d done (%.1fs elapsed).",
                    e + 1, n_ensemble, time.perf_counter() - t0)

    covered = pcnt > 0
    yhat = np.where(covered, psum / np.maximum(pcnt, 1), y_f).astype(np.float32)
    u, loss = _entropy_bce(yhat, y_f, np.float32(_EPS))
    u[~covered] = 0.0
    loss[~covered] = np.nan
    info = {
        "n_ensemble": int(n_ensemble),
        "n_splits": int(n_splits),
        "oof_num_boost_round": int(rounds),
        "oof_neg_cap": int(neg_cap),
        "n_covered": int(covered.sum()),
        "n_uncovered_first_block": int((~covered).sum()),
        "preds_per_covered_row": int(n_ensemble),
        "wall_seconds": float(time.perf_counter() - t0),
    }
    logger.info(
        "[ulc] ensemble-OOF done in %.1fs: covered=%d/%d (uncovered first block=%d); "
        "mean u(covered)=%.4f.",
        info["wall_seconds"], info["n_covered"], n, info["n_uncovered_first_block"],
        float(u[covered].mean()) if covered.any() else float("nan"),
    )
    return yhat, u, loss, covered, info


# =========================================================
# STAGE 2 — per-observed-class GMM -> p(clean | loss)
# =========================================================

def _class_specific_clean_prob(
    loss: np.ndarray,
    y_noisy: np.ndarray,
    covered: np.ndarray,
    yhat: np.ndarray,
    *,
    fit_cap: int = GMM_FIT_CAP,
    min_samples: int = GMM_MIN_SAMPLES,
    seed: int = SEED,
    logger=logger,
) -> tuple[np.ndarray, dict]:
    """Label-trust p(clean) per observed class.

    Observed NEGATIVES (class 0): 2-component GMM on the OOF loss; p_clean = posterior
    of the lower-mean (clean) component. The majority class is large and its loss
    mixture well-separated (baseline mean p_clean ~ 0.98), so the GMM semantics hold.

    Observed POSITIVES (class 1): the GMM's "lower loss == clean" reading breaks here
    twice over. (a) The rare class is under-fit, so even CLEAN positives carry high OOF
    loss — at baseline the fitted mixture put ~77% of true positives in the high-loss
    component (mean p_clean ~ 0.23). (b) Under NCAR the observed-positive class is
    ~98-99% flipped negatives with near-unimodal losses, so the 2-component split is
    arbitrary and inverts: fake positives kept (p_clean ~ 0.6) while the model then
    learns the uniform fake-positive distribution as the positive class (test AUCPR
    collapses to base rate at every NCAR level on hi_small). We therefore anchor the
    positive class on the ensemble posterior directly: p_clean(x | y~=1) = yhat(x),
    the OOF ensemble's own probability that the observed label is correct. For
    observed positives loss = -log(yhat) is monotone in yhat, so this preserves the
    GMM's intended ORDERING while fixing its level/assignment.

    Falls back to p_clean=1 for a class-0 fit that is too small or degenerate (the
    extreme-imbalance guard).
    """
    n = loss.shape[0]
    p_clean = np.ones(n, dtype=np.float64)   # default 1 (uncovered + fallback)
    gmm_info: dict = {}
    rng = np.random.default_rng(seed)

    # ---- class 1 (observed positives): ensemble-posterior trust, no GMM ----
    pos_idx = np.flatnonzero(covered & (y_noisy == 1))
    if pos_idx.size:
        post = np.clip(yhat[pos_idx].astype(np.float64), 0.0, 1.0)
        p_clean[pos_idx] = post
        gmm_info["1"] = {
            "trust": "ensemble_posterior",
            "n": int(pos_idx.size),
            "mean_p_clean": float(post.mean()),
        }
        logger.info(
            "[ulc] class 1 trust = ensemble posterior (no GMM): n=%d  mean p_clean=%.3f.",
            pos_idx.size, float(post.mean()),
        )

    for c in (0,):
        mask = covered & (y_noisy == c)
        idx = np.flatnonzero(mask)
        L = loss[idx]
        if L.size < min_samples or not np.all(np.isfinite(L)):
            gmm_info[str(c)] = {"fallback": "too_few_or_nonfinite", "n": int(L.size)}
            continue
        Lfit = L if L.size <= fit_cap else rng.choice(L, size=fit_cap, replace=False)
        gm = GaussianMixture(
            n_components=2, covariance_type="full", reg_covar=1e-6,
            max_iter=100, n_init=1, random_state=seed)
        gm.fit(Lfit.reshape(-1, 1))
        means = gm.means_.ravel()
        if not np.all(np.isfinite(means)) or abs(means[0] - means[1]) < 1e-9:
            gmm_info[str(c)] = {"fallback": "degenerate", "n": int(L.size),
                                "means": means.tolist()}
            continue
        clean_comp = int(np.argmin(means))                 # lower mean == clean
        post = gm.predict_proba(L.reshape(-1, 1))[:, clean_comp]
        p_clean[idx] = post
        gmm_info[str(c)] = {
            "n": int(L.size),
            "means": means.tolist(),
            "weights": gm.weights_.ravel().tolist(),
            "clean_component": clean_comp,
            "mean_p_clean": float(post.mean()),
        }
        logger.info(
            "[ulc] class %d GMM: n=%d  means=(%.3f, %.3f)  clean_comp=%d  mean p_clean=%.3f.",
            c, L.size, means[0], means[1], clean_comp, float(post.mean()),
        )
    return p_clean, gmm_info


# =========================================================
# STAGE 3 — fuse -> pi, soft relabel, label smoothing
# =========================================================

def _fuse(yhat, u, p_clean, y_noisy, covered, *, rho=RHO, nu=NU, kappa=KAPPA):
    """pi = (1-u)^rho * p(clean)^(1-rho); y_soft = pi*ytilde + (1-pi)*yhat;
    y_target = (1-nu)*y_soft + nu*0.5 (global label smoothing). weight = pi (0 if pi<kappa)."""
    n = y_noisy.shape[0]
    y_f = y_noisy.astype(np.float64)
    pi = np.ones(n, dtype=np.float64)
    cov = covered
    pi[cov] = np.power(1.0 - u[cov], rho) * np.power(np.clip(p_clean[cov], 0.0, 1.0), 1.0 - rho)
    pi = np.clip(pi, 0.0, 1.0)
    y_soft = pi * y_f + (1.0 - pi) * yhat.astype(np.float64)
    y_target = (1.0 - nu) * y_soft + nu * 0.5
    weight = pi.copy()
    if kappa > 0.0:
        weight[pi < kappa] = 0.0
    return pi, y_soft, y_target.astype(np.float32), weight.astype(np.float32)


# =========================================================
# STAGE 4 — pi-weighted soft-target final train
# =========================================================

class _ULCObjective:
    """Custom logistic objective on the SOFT targets, per-row weighted by pi.

    grad = w*(p - y_target), hess = w*p(1-p) (reuses `common.grad_hess_bce`, which gives
    grad=p-y for float y). The configured `binary:logistic` is kept so predict->prob and
    the built-in eval metrics stay valid; this obj owns the gradient (and the weighting).
    """

    def __init__(self, y_target, weight, hess_min=_HESS_MIN):
        self.y = np.asarray(y_target, dtype=np.float32)
        self.w = np.asarray(weight, dtype=np.float32)
        self.hess_min = float(hess_min)

    def __call__(self, predt, dtrain):
        margin = np.asarray(predt, dtype=np.float32)
        grad, hess, _loss, _p = grad_hess_bce(margin, self.y, self.hess_min)
        return grad * self.w, hess * self.w


def _final_train(splits, y_noisy, y_target, weight, *, num_boost_round, logger=logger):
    """Full-budget pi-weighted soft-target XGBoost; eval vs CLEAN labels."""
    # dtrain label = noisy binary so the built-in train eval-metric stays valid; the obj
    # overrides the gradient with the soft target. val/test use clean labels.
    dtrain = xgb.QuantileDMatrix(
        splits.X_train, label=y_noisy, enable_categorical=True)
    dval = xgb.QuantileDMatrix(
        splits.X_val, label=splits.y_val, ref=dtrain, enable_categorical=True)
    dtest = xgb.QuantileDMatrix(
        splits.X_test, label=splits.y_test, ref=dtrain, enable_categorical=True)

    params = {**DEFAULT_XGB_PARAMS, "scale_pos_weight": 1.0}
    ulc_obj = _ULCObjective(y_target, weight)
    booster, evals_result = train_xgboost(
        params, dtrain, dval, num_boost_round=num_boost_round, obj=ulc_obj)

    train_pred, train_metrics = evaluate_split("train", booster, dtrain, splits.y_train)
    val_pred, val_metrics = evaluate_split("val", booster, dval, splits.y_val)
    test_pred, test_metrics = evaluate_split("test", booster, dtest, splits.y_test)
    logger.info("Test classification report (vs CLEAN labels):")
    test_threshold_report = classification_report_at_thresholds(splits.y_test, test_pred)
    return (booster, evals_result, train_pred, val_pred, test_pred,
            train_metrics, val_metrics, test_metrics, test_threshold_report)


# =========================================================
# DIAGNOSTICS — by TRUE class (did ULC down-weight the flips?)
# =========================================================

def _diagnostics_by_class(pi, u, y_soft, y_noisy, y_clean):
    """Mean pi / u by TRUE class + the 2x2 clean×observed mean-pi breakdown + relabel
    counts. clean_POS pi << clean_NEG pi would say ULC is distrusting rare clean positives;
    clean_neg|obs_pos (NCAR noise) and clean_pos|obs_neg (hidden positives) should get low pi.
    """
    yc = np.asarray(y_clean, dtype=np.int8)
    yn = np.asarray(y_noisy, dtype=np.int8)
    cp, cn = (yc == 1), (yc == 0)

    def _m(a, mask):
        return float(a[mask].mean()) if mask.any() else None

    # relabel = sign flip of the hard-rounded soft target vs the observed label
    relabeled = np.round(y_soft).astype(np.int8) != yn
    return {
        "n_clean_pos": int(cp.sum()),
        "n_clean_neg": int(cn.sum()),
        "pi_mean_clean_pos": _m(pi, cp),
        "pi_mean_clean_neg": _m(pi, cn),
        "u_mean_clean_pos": _m(u, cp),
        "u_mean_clean_neg": _m(u, cn),
        "pi_by_cell_mean": {
            "clean_pos_obs_pos": _m(pi, cp & (yn == 1)),   # correctly-labelled positives
            "clean_pos_obs_neg": _m(pi, cp & (yn == 0)),   # hidden positives (NAR1/NNAR)
            "clean_neg_obs_pos": _m(pi, cn & (yn == 1)),   # noise positives (NCAR)
            "clean_neg_obs_neg": _m(pi, cn & (yn == 0)),   # correctly-labelled negatives
        },
        "n_relabeled": int(relabeled.sum()),
        "n_relabeled_pos_to_neg": int((relabeled & (yn == 1)).sum()),
        "n_relabeled_neg_to_pos": int((relabeled & (yn == 0)).sum()),
    }


# =========================================================
# TRAIN
# =========================================================

def train(
    splits: SplitData,
    y_train_noisy: np.ndarray,
    *,
    logger=logger,
    n_ensemble: int = N_ENSEMBLE,
    n_splits: int = OOF_N_SPLITS,
    oof_rounds: int = OOF_NUM_BOOST_ROUND,
    oof_neg_cap: int = OOF_NEG_CAP,
    rho: float = RHO,
    nu: float = NU,
    kappa: float = KAPPA,
    num_boost_round: int | None = None,
    seed: int = SEED,
) -> TrainResult:
    """ULC: subsampled-OOF seed ensemble (epistemic u + held-out loss) -> per-observed-class
    GMM -> fuse pi -> soft relabel -> pi-weighted soft-target XGBoost. Metrics vs CLEAN labels.
    """
    if num_boost_round is None:
        num_boost_round = active_num_boost_round()
    t0 = time.perf_counter()
    y_noisy = np.asarray(y_train_noisy, dtype=np.int8)
    y_clean = np.asarray(splits.y_train, dtype=np.int8)
    tau = realized_flip_rate(y_noisy, y_clean)
    train_pos_rate_noisy = float(np.mean(y_noisy))
    logger.info(
        "[ulc] start: n=%d  tau_oracle=%.6f  pos_rate_noisy=%.6f  rho=%.2f  nu=%.2f  "
        "kappa=%.2f  E=%d.",
        len(y_noisy), tau, train_pos_rate_noisy, rho, nu, kappa, n_ensemble,
    )

    # 1) epistemic + held-out loss
    yhat, u, loss, covered, oof_info = _ensemble_oof(
        splits, y_noisy, n_ensemble=n_ensemble, n_splits=n_splits,
        rounds=oof_rounds, neg_cap=oof_neg_cap, seed=seed, logger=logger)

    # 2) label trust: obs-neg GMM on loss, obs-pos ensemble posterior (yhat)
    p_clean, gmm_info = _class_specific_clean_prob(
        loss, y_noisy, covered, yhat, seed=seed, logger=logger)

    # 3) fuse -> pi, soft relabel, label smoothing
    pi, y_soft, y_target, weight = _fuse(
        yhat, u, p_clean, y_noisy, covered, rho=rho, nu=nu, kappa=kappa)

    # 4) pi-weighted soft-target final train
    (booster, evals_result, train_pred, val_pred, test_pred,
     train_metrics, val_metrics, test_metrics, test_threshold_report) = _final_train(
        splits, y_noisy, y_target, weight, num_boost_round=num_boost_round, logger=logger)

    # ---- diagnostics ----
    diag = _diagnostics_by_class(pi, u, y_soft, y_noisy, y_clean)
    n_kept = int((weight > 0).sum())
    ulc_info = {
        "tau_oracle": tau,
        "rho": rho, "nu": nu, "kappa": kappa,
        "oof": oof_info,
        "gmm": gmm_info,
        "pi_min": float(pi.min()), "pi_median": float(np.median(pi)), "pi_max": float(pi.max()),
        "y_soft_min": float(y_soft.min()), "y_soft_median": float(np.median(y_soft)),
        "y_soft_max": float(y_soft.max()),
        "n_kept_after_kappa": n_kept,
        "by_class": diag,
        "wall_seconds": float(time.perf_counter() - t0),
    }
    cell = diag["pi_by_cell_mean"]

    def _f(v):
        return "NA" if v is None else f"{v:.3f}"

    logger.info(
        "[ulc] pi by TRUE class: clean_POS=%s (n=%d)  clean_NEG=%s (n=%d).  "
        "relabeled=%d (pos->neg=%d, neg->pos=%d).",
        _f(diag["pi_mean_clean_pos"]), diag["n_clean_pos"],
        _f(diag["pi_mean_clean_neg"]), diag["n_clean_neg"],
        diag["n_relabeled"], diag["n_relabeled_pos_to_neg"], diag["n_relabeled_neg_to_pos"],
    )
    logger.info(
        "[ulc] mean pi by clean×observed: clean_pos|obs_pos=%s  clean_pos|obs_neg(hidden+)=%s  "
        "clean_neg|obs_pos(noise+)=%s  clean_neg|obs_neg=%s.  test AUCPR=%.4f AUC=%.4f; %.1fs.",
        _f(cell["clean_pos_obs_pos"]), _f(cell["clean_pos_obs_neg"]),
        _f(cell["clean_neg_obs_pos"]), _f(cell["clean_neg_obs_neg"]),
        test_metrics["aucpr"], test_metrics["auc"], ulc_info["wall_seconds"],
    )

    params_effective = {**DEFAULT_XGB_PARAMS, "scale_pos_weight": 1.0, "_ulc": ulc_info}

    return TrainResult(
        booster=booster,
        params_effective=params_effective,
        num_boost_round=num_boost_round,
        scale_pos_weight=1.0,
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
