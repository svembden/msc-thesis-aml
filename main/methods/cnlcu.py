# main/methods/cnlcu.py
"""
Method: CNLCU (Combating Noisy Labels by Concerning Uncertainty).

Loss-uncertainty *sample selection* (Xia et al. 2021), ported to the single
XGBoost pipeline. Standard small-loss selection treats high-loss rows as
noisy; CNLCU replaces the point-estimate loss with a lower confidence bound
derived from distribution-free concentration inequalities, so that

  * the robust mean of a row's loss *trajectory* (not its current loss)
    drives selection — a clean-but-under-learned minority row whose loss
    only drops late is not discarded as noisy on the strength of one round, and
  * rarely-selected rows get a generous downward adjustment via the
    confidence-bound term (which grows as the selection count n_t shrinks),
    forcing the model to revisit underexplored rows before writing them off.

Adaptation to XGBoost (proposal §3.1.4):
  * The two-network co-teaching protocol is dropped; we keep only the
    selection criterion and apply it to a single booster.
  * Boosting rounds index the iteration t. At each round a stateful custom
    objective (`_CNLCUObjective`) computes the per-row BCE loss, updates a
    fixed-length sliding window of recent losses, forms the selection
    criterion ℓ*_s (soft) or ℓ*_h (hard), keeps the bottom
    R(t) = 1 − min((t/T_k)·τ, τ) fraction by criterion, and **zeroes the
    gradient + Hessian of the dropped rows** so only the retained rows
    shape that round's tree. n_t is incremented for the retained rows.
  * Keeping `objective="binary:logistic"` in params *and* passing this obj
    is intentional (see `common.train_xgboost`): predict stays a probability
    and the built-in aucpr/auc/logloss eval metrics stay valid.

Two estimators, registered as two methods (mirroring CNLCU-S / CNLCU-H):
    `cnlcu`       (default, soft truncation): robust mean uses the
                  ψ(z)=log(1+z+z²/2) influence function, ℓ*_s confidence bound
                  (variance parameter σ²).
    `cnlcu_hard`  (hard truncation): robust mean drops adaptively-detected
                  outliers from the loss window via a 1-D KNN-distance outlier
                  detector (the paper's mechanism; removed count t_o is
                  data-driven), then ℓ*_h confidence bound (mixing-time
                  parameter τ_min). Wrapper in `main/methods/cnlcu_hard.py`.

THREE distinct hyperparameters — do not conflate (the authors' notation is
unfortunate): the noise rate **τ** drives the selection ratio R(t); the
**σ²** variance parameter and the **τ_min** mixing-time parameter govern the
soft/hard confidence bounds respectively. σ² is active ONLY in ℓ*_s, τ_min
ONLY in ℓ*_h, so each estimator reads exactly one of them. Main-experiment
config: σ² = τ_min = 1e-4 (kept small so the bound is a mild early
correction, per the authors), overridable by the `cnlcu_sensitivity` sweep.
The loss bound L (hard only) is the empirical max loss over the warm-up
rounds, then frozen. The assumed noise rate τ is the **oracle realized global
flip fraction** mean(y_noisy ≠ y_clean) — "the true injected noise rate" the
proposal specifies, and the only reading that keeps R(t) sensible (NCAR:0.30
⇒ drop ~30%; NAR1:0.50 ⇒ drop ~0.04% of all rows). Baseline τ=0 ⇒ R(t)=1 ⇒
CNLCU degenerates to plain xgb. See `tau_explanation.md` for why oracle-known
τ is justified and why a fixed τ is not.

Speed (per the rsmote convention — keep non-XGBoost per-round work cheap):
the soft path is pure-vectorised O(n) per round; the hard path's windowed
robust mean is a Numba `@njit(parallel=True)` kernel over the W×n window.
Selection is an O(n) `np.argpartition`. `numba` is a dependency.

Like every method here, training sees the NOISY labels; all metrics are
reported against the CLEAN ground truth on the original train / val / test.
Diagnostics land in `params_effective["_cnlcu"]`.
"""

from __future__ import annotations

import math
import time

import numpy as np
import xgboost as xgb
from numba import njit, prange

from main.methods.common import (
    DEFAULT_XGB_PARAMS,
    SplitData,
    TrainResult,
    active_num_boost_round,
    classification_report_at_thresholds,
    evaluate_split,
    realized_flip_rate,
    train_xgboost,
)
from utility.logger import get_logger

logger = get_logger(__name__)


NAME = "cnlcu"
PARAMS = dict(DEFAULT_XGB_PARAMS)

ESTIMATORS = ("soft", "hard")

# Fixed confidence-bound hyperparameters (proposal: σ² = τ_min = 1e-4, kept
# small so the bound mildly nudges rather than dominates the selection score).
SIGMA_SQ = 1e-4
TAU_MIN = 1e-4

# Selection-ratio decay horizon T_k, as a fraction of the boosting budget.
# The reference uses T_k=10 epochs out of 200 (=5%); we mirror that fraction
# over boosting rounds so the selection pressure ramps in over the first ~5%.
T_K_FRACTION = 0.05

# Sliding-window length ("fixed-length time intervals" for the robust mean).
# The paper sweeps 3–8 for soft and 10–15 for hard; we take the midpoints.
WINDOW_SOFT = 5
WINDOW_HARD = 12

# Hard-truncation outlier removal (faithful to the paper: a 1-D KNN outlier
# detector with an adaptively-determined count t_o). Per loss-window we score
# each loss by its distance to its KNN_K-th nearest neighbour in the window
# and flag as outliers those whose score exceeds mean + KNN_C·std of the
# scores — so the removed count varies per row (the "adaptively determined
# t_o"). KNN_K mirrors pyod's default neighbourhood; KNN_C is the cutoff.
KNN_K = 5
KNN_C = 1.0
# The ℓ*_h confidence-bound coefficient still needs a scalar t_o. Its effect
# is negligible (t ≫ t_o for any real round), so we plug a fixed nominal
# value (a small fraction of the window) rather than the variable per-row count.
HARD_NOMINAL_TO_FRACTION = 0.1

# Minimum Hessian floor for retained rows (the stable softplus BCE needs no
# probability clip, so there is no separate ε on p).
_HESS_MIN = 1e-7

# Stall detection (val-INDEPENDENT). At extreme NAR1 levels the small-loss
# selection drops the *entire* rare observed-positive set every round (their
# loss is the highest), so the gradient is starved, the booster collapses to
# the constant base-rate prediction, and every subsequent tree is a no-op
# (train-logloss frozen). We detect that train-side and stop early: the no-op
# tail leaves predictions unchanged, so the early-stopped model equals the
# full-budget one, and the stop uses NO val signal (cnlcu's val-independence,
# on which the post-hoc model_opt slicing relies, is preserved). The full
# budget is still reported in metadata. Mirrors citl's _StallCallback.
_STALL_TOL = 1e-6         # |delta train-logloss| below this counts as "frozen"
_STALL_PATIENCE = 150     # consecutive frozen rounds before declaring a stall


# =========================================================
# NUMBA KERNEL — hard-truncation windowed trimmed mean
# =========================================================

@njit(parallel=True, fastmath=True, cache=True)
def _knn_trimmed_mean_kernel(ring, knn_k, knn_c):
    """Per-column robust mean after adaptive 1-D KNN-outlier removal.

    Faithful to the paper's hard truncation: per loss-window (column of W
    values) each loss is scored by its distance to its `knn_k`-th nearest
    neighbour, and losses whose score exceeds mean + `knn_c`·std of the scores
    are flagged as outliers and dropped (so the removed count t_o is
    data-driven / "adaptively determined"). Returns the mean of the survivors.

    1-D makes the KNN distance cheap: sort the W values, then for each point a
    two-pointer expansion over the sorted neighbours yields the k-th nearest
    distance in O(W·k). Parallel over the n columns; only two W-length stack
    buffers per column. Guard: if every loss is flagged (degenerate), fall
    back to the full-window mean.
    """
    W, n = ring.shape
    k_eff = knn_k if knn_k < W - 1 else W - 1
    if k_eff < 1:
        k_eff = 1
    out = np.empty(n, dtype=np.float32)
    for j in prange(n):
        # Insertion-sort the column into a local buffer; track the total for
        # the degenerate fallback. (One W-length buffer — no score array; the
        # cheap O(k) k-NN distance is recomputed in the second pass instead.)
        buf = np.empty(W, dtype=np.float32)
        total = np.float32(0.0)
        for r in range(W):
            v = ring[r, j]
            total += v
            q = r - 1
            while q >= 0 and buf[q] > v:
                buf[q + 1] = buf[q]
                q -= 1
            buf[q + 1] = v
        # Pass 1: mean/std of the k-th-NN-distance scores (two-pointer over the
        # sorted window gives the k-th nearest distance in O(k)).
        ssum = 0.0
        ssq = 0.0
        for p in range(W):
            lo = p - 1
            hi = p + 1
            kth = np.float32(0.0)
            for _ in range(k_eff):
                if lo < 0:
                    kth = buf[hi] - buf[p]
                    hi += 1
                elif hi >= W:
                    kth = buf[p] - buf[lo]
                    lo -= 1
                elif buf[p] - buf[lo] <= buf[hi] - buf[p]:
                    kth = buf[p] - buf[lo]
                    lo -= 1
                else:
                    kth = buf[hi] - buf[p]
                    hi += 1
            ssum += kth
            ssq += kth * kth
        mean_s = ssum / W
        var_s = ssq / W - mean_s * mean_s
        if var_s < 0.0:
            var_s = 0.0
        thr = mean_s + knn_c * math.sqrt(var_s)
        # Pass 2: recompute each score, sum the survivors (score ≤ thr).
        s = np.float32(0.0)
        cnt = 0
        for p in range(W):
            lo = p - 1
            hi = p + 1
            kth = np.float32(0.0)
            for _ in range(k_eff):
                if lo < 0:
                    kth = buf[hi] - buf[p]
                    hi += 1
                elif hi >= W:
                    kth = buf[p] - buf[lo]
                    lo -= 1
                elif buf[p] - buf[lo] <= buf[hi] - buf[p]:
                    kth = buf[p] - buf[lo]
                    lo -= 1
                else:
                    kth = buf[hi] - buf[p]
                    hi += 1
            if kth <= thr:
                s += buf[p]
                cnt += 1
        out[j] = (s / cnt) if cnt > 0 else (total / W)
    return out


# =========================================================
# NUMBA KERNELS — fused gradient / Hessian / loss per round
# =========================================================
#
# One parallel pass over the n rows replaces the chain of separate numpy
# sweeps (sigmoid, softplus-BCE, p·(1−p), ψ). A single exp(−|z|) feeds both
# the stable sigmoid p and the stable softplus loss = log(1+e^z) − y·z; the
# row's window value (ψ for soft, raw loss for hard) is written straight into
# the ring slot. predt is read once and grad/hess/ring written once.

@njit(parallel=True, fastmath=True, cache=True)
def _grad_hess_psi(predt, y, ring_slot, hess_min):
    """Soft estimator: fill grad, hess and ring_slot ← ψ(loss) in one pass."""
    n = predt.shape[0]
    grad = np.empty(n, dtype=np.float32)
    hess = np.empty(n, dtype=np.float32)
    for i in prange(n):
        z = predt[i]
        if z >= 0.0:
            e = math.exp(-z)
            p = 1.0 / (1.0 + e)
            sp = z + math.log1p(e)
        else:
            e = math.exp(z)
            p = e / (1.0 + e)
            sp = math.log1p(e)
        yi = y[i]
        grad[i] = p - yi
        h = p * (1.0 - p)
        hess[i] = h if h > hess_min else hess_min
        loss = sp - yi * z
        ring_slot[i] = math.log1p(loss + 0.5 * loss * loss)
    return grad, hess


@njit(parallel=True, fastmath=True, cache=True)
def _grad_hess_loss(predt, y, ring_slot, hess_min):
    """Hard estimator: fill grad, hess and ring_slot ← raw loss in one pass."""
    n = predt.shape[0]
    grad = np.empty(n, dtype=np.float32)
    hess = np.empty(n, dtype=np.float32)
    for i in prange(n):
        z = predt[i]
        if z >= 0.0:
            e = math.exp(-z)
            p = 1.0 / (1.0 + e)
            sp = z + math.log1p(e)
        else:
            e = math.exp(z)
            p = e / (1.0 + e)
            sp = math.log1p(e)
        yi = y[i]
        grad[i] = p - yi
        h = p * (1.0 - p)
        hess[i] = h if h > hess_min else hess_min
        ring_slot[i] = sp - yi * z
    return grad, hess


# =========================================================
# STATEFUL CUSTOM OBJECTIVE
# =========================================================

class _CNLCUObjective:
    """xgb.train custom objective implementing CNLCU sample selection.

    State carried across boosting rounds:
        ring  : (window, n) float32 — recent ψ(loss) (soft) or raw loss (hard).
        n_t   : (n,) int32          — times each row has been retained.
        L_max : running max observed loss (hard only).
    """

    def __init__(self, y_noisy, tau, *, estimator, window, t_k,
                 sigma_sq=SIGMA_SQ, tau_min=TAU_MIN, y_clean=None):
        if estimator not in ESTIMATORS:
            raise ValueError(f"estimator must be one of {ESTIMATORS}; got {estimator!r}.")
        self.estimator = estimator
        self.y = np.asarray(y_noisy, dtype=np.float32)
        # DIAGNOSTICS ONLY — never read during training (the model sees only the
        # noisy labels). Used in `summary()` to split the per-row retention count
        # n_t by TRUE class, which tells whether selection is discarding the rare
        # clean positives (the small-loss-vs-imbalance failure) vs the noise.
        self.y_clean = None if y_clean is None else np.asarray(y_clean, dtype=np.int8)
        self.n = self.y.shape[0]
        self.tau = float(tau)
        self.window = int(window)
        self.t_k = float(t_k)
        self.sigma_sq = float(sigma_sq)   # soft confidence-bound variance param
        self.tau_min = float(tau_min)     # hard confidence-bound mixing-time param

        # Hard-truncation: adaptive 1-D KNN outlier removal (variable t_o per
        # row). The ℓ*_h coefficient only needs a scalar t_o; use a fixed
        # nominal value (negligible since t ≫ t_o).
        self.knn_k = KNN_K
        self.knn_c = KNN_C
        self._nominal_to = max(1, int(round(HARD_NOMINAL_TO_FRACTION * self.window)))

        self.ring = np.zeros((self.window, self.n), dtype=np.float32)
        self.n_t = np.zeros(self.n, dtype=np.int32)
        # L = empirical max loss over the warm-up rounds, then FROZEN
        # (proposal: "set from a short warm-up run"). Hard only.
        self.L_max = 1.0
        self.round_idx = 0
        # Stall detection (val-independent; set by _StallCallback when the
        # booster freezes into no-op trees). round_idx already equals the actual
        # number of rounds trained, so an early stop needs no separate counter.
        self.stalled = False
        self.stall_round = None
        self._selected_counts: list[int] = []
        self._t_start = time.perf_counter()
        self._overhead_seconds = 0.0

    # ---- selection criterion ℓ*_s / ℓ*_h over the (full) window ----

    def _criterion(self, t1: int) -> np.ndarray:
        # n_t in float32: n_t ≥ window ≥ 5 ≫ σ², so the subtraction is safe.
        n_t = self.n_t.astype(np.float32)
        if self.estimator == "soft":
            mu = self.ring.mean(axis=0)  # E[ψ(loss)] over the window (float32)
            num = self.sigma_sq * (t1 + self.sigma_sq * math.log(2.0 * t1) / (t1 * t1))
            conf = np.float32(num) / (n_t - np.float32(self.sigma_sq))
        else:
            mu = _knn_trimmed_mean_kernel(self.ring, self.knn_k, self.knn_c)
            t_o = self._nominal_to
            coef = (2.0 * math.sqrt(2.0 * self.tau_min) * self.L_max
                    * (t1 + math.sqrt(2.0) * t_o)) / ((t1 - t_o) * math.sqrt(t1))
            conf = np.float32(coef) * np.sqrt(np.float32(math.log(4.0 * t1)) / n_t)
        # Lower confidence bound: rarely-selected rows (small n_t ⇒ large
        # conf) get pulled DOWN, raising their odds of being retained.
        return mu - conf

    def __call__(self, predt, dtrain):
        t0 = time.perf_counter()
        t = self.round_idx          # 0-indexed iteration
        t1 = t + 1                  # 1-indexed for the log/√ formulas
        predt = np.ascontiguousarray(predt, dtype=np.float32)
        slot = t % self.window

        # Fused grad/hess + this round's window value (ψ for soft, loss for
        # hard) written straight into the ring slot.
        if self.estimator == "soft":
            grad, hess = _grad_hess_psi(predt, self.y, self.ring[slot], _HESS_MIN)
        else:
            grad, hess = _grad_hess_loss(predt, self.y, self.ring[slot], _HESS_MIN)
            # L is the empirical max loss over the warm-up rounds only, then
            # frozen (proposal's "short warm-up run"); selection starts at
            # t == window, by which point L is final.
            if t < self.window:
                lmax = float(self.ring[slot].max())
                if lmax > self.L_max:
                    self.L_max = lmax

        # Warm-up (window not yet full) or noise-free scenario ⇒ retain all,
        # which also seeds n_t = window for every row before any dropping,
        # keeping n_t > σ² in the soft criterion denominator.
        if t < self.window or self.tau <= 0.0:
            n_select = self.n
            self.n_t += 1
        else:
            crit = self._criterion(t1)
            r = 1.0 - min((t1 / self.t_k) * self.tau, self.tau)
            n_select = int(max(1, min(self.n, round(r * self.n))))
            if n_select >= self.n:
                self.n_t += 1
            else:
                # Drop the (n − n_select) rows of LARGEST criterion. We index
                # only that (small, ≈ τ) tail rather than building an n-length
                # mask: argpartition puts the n_select smallest first, so the
                # tail [n_select:] is exactly the dropped set.
                drop_idx = np.argpartition(crit, n_select)[n_select:]
                grad[drop_idx] = 0.0
                hess[drop_idx] = 0.0
                self.n_t += 1
                self.n_t[drop_idx] -= 1

        self._selected_counts.append(n_select)
        self.round_idx += 1
        self._overhead_seconds += time.perf_counter() - t0
        return grad, hess

    # ---- diagnostics for params_effective["_cnlcu"] ----

    def summary(self) -> dict:
        sc = np.asarray(self._selected_counts, dtype=np.float64)
        frac = sc / self.n if sc.size else sc
        out = {
            "estimator": self.estimator,
            "tau_oracle": self.tau,
            "sigma_sq": self.sigma_sq,
            "tau_min": self.tau_min,
            "t_k": self.t_k,
            "window": self.window,
            "knn_k": self.knn_k if self.estimator == "hard" else None,
            "knn_c": self.knn_c if self.estimator == "hard" else None,
            "nominal_t_o": self._nominal_to if self.estimator == "hard" else None,
            "L_max": float(self.L_max) if self.estimator == "hard" else None,
            "n_train": int(self.n),
            "n_rounds": int(self.round_idx),
            "selected_frac_min": float(frac.min()) if frac.size else None,
            "selected_frac_final": float(frac[-1]) if frac.size else None,
            "selected_frac_mean": float(frac.mean()) if frac.size else None,
            "n_t_min": int(self.n_t.min()),
            "n_t_max": int(self.n_t.max()),
            "n_t_mean": float(self.n_t.mean()),
            "n_never_dropped": int((self.n_t == self.round_idx).sum()),
            "overhead_seconds": float(self._overhead_seconds),
            "wall_seconds": float(time.perf_counter() - self._t_start),
        }
        out.update(self._retention_by_class())
        return out

    def _retention_by_class(self) -> dict:
        """Split per-row retention n_t by TRUE (clean) class — confirms whether
        selection discards the rare clean positives. `retain_rate_*` is the mean
        fraction of rounds a class's rows were kept (n_t / rounds): if
        clean_pos << clean_neg, CNLCU is dropping the rare hard positives (the
        small-loss-vs-imbalance failure). The 2x2 clean×observed breakdown of mean
        n_t additionally shows whether selection targets the NOISE cells (hidden
        positives clean_pos&obs_neg under NAR1/NNAR; noise positives
        clean_neg&obs_pos under NCAR) or the clean signal.
        """
        if self.y_clean is None or self.round_idx == 0:
            return {}
        nt = self.n_t.astype(np.float64)
        rounds = float(self.round_idx)
        yc = self.y_clean
        yn = (self.y > 0.5).astype(np.int8)

        def _mean(mask):
            return float(nt[mask].mean()) if mask.any() else None

        cp, cn = (yc == 1), (yc == 0)
        cp_mean, cn_mean = _mean(cp), _mean(cn)
        return {
            "n_clean_pos": int(cp.sum()),
            "n_clean_neg": int(cn.sum()),
            "n_t_clean_pos_mean": cp_mean,
            "n_t_clean_neg_mean": cn_mean,
            "retain_rate_clean_pos": (cp_mean / rounds) if cp_mean is not None else None,
            "retain_rate_clean_neg": (cn_mean / rounds) if cn_mean is not None else None,
            "n_t_by_cell_mean": {
                "clean_pos_obs_pos": _mean(cp & (yn == 1)),   # correctly-labelled positives
                "clean_pos_obs_neg": _mean(cp & (yn == 0)),   # hidden positives (NAR1/NNAR noise)
                "clean_neg_obs_pos": _mean(cn & (yn == 1)),   # noise positives (NCAR neg->pos)
                "clean_neg_obs_neg": _mean(cn & (yn == 0)),   # correctly-labelled negatives
            },
        }


# =========================================================
# STALL DETECTION CALLBACK (val-INDEPENDENT)
# =========================================================

class _StallCallback(xgb.callback.TrainingCallback):
    """Stop training when the booster stops learning (val-INDEPENDENT).

    At extreme NAR1 levels CNLCU's selection zeroes the gradient of the rare
    observed positives (their loss is the highest, so they fall in the dropped
    tail every round); with no positive signal the booster saturates to the
    constant base-rate prediction and every subsequent tree is a no-op. We
    detect that train-side -- the train-logloss delta falls below `tol` for
    `patience` consecutive rounds, past `arm_after` (set beyond the selection
    ramp T_k so the early transient plateau can't trip it) -- and stop. The
    no-op tail leaves predictions unchanged, so the early-stopped booster
    equals the full-budget one. This is a training-internal condition, NOT
    val-based early stopping, so the saved model stays val-independent (the
    post-hoc model_opt slicing relies on that). The full budget is still
    reported in metadata (see `train`). Mirrors citl._StallCallback.
    """

    def __init__(self, obj: "_CNLCUObjective", *, arm_after, label="cnlcu",
                 tol=_STALL_TOL, patience=_STALL_PATIENCE, logger=logger):
        self.obj = obj
        self.arm_after = int(arm_after)
        self.label = label
        self.tol = float(tol)
        self.patience = int(patience)
        self._logger = logger
        self._prev = None
        self._frozen = 0

    def after_iteration(self, model, epoch, evals_log):
        try:
            cur = float(evals_log["train"]["logloss"][-1])
        except (KeyError, IndexError):
            return False
        if self._prev is not None and abs(cur - self._prev) < self.tol:
            self._frozen += 1
        else:
            self._frozen = 0
        self._prev = cur
        if epoch >= self.arm_after and self._frozen >= self.patience:
            self.obj.stalled = True
            self.obj.stall_round = epoch + 1
            self._logger.info(
                "[%s] round %5d  STALL: train-logloss frozen (|delta|<%.0e) for %d rounds "
                "-> no-op trees, stopping early (full budget reported in metadata).",
                self.label, epoch + 1, self.tol, self._frozen)
            return True                            # signal xgb.train to stop
        return False


# =========================================================
# TRAIN
# =========================================================

def _fmt(v) -> str:
    """Format an optional float for a log line (None -> 'NA')."""
    return "NA" if v is None else f"{v:.1f}"


def train(
    splits: SplitData,
    y_train_noisy: np.ndarray,
    *,
    logger=logger,
    estimator: str = "soft",
    sigma_sq: float = SIGMA_SQ,
    tau_min: float = TAU_MIN,
    num_boost_round: int | None = None,
    stall_detection: bool = True,
) -> TrainResult:
    """Train one CNLCU booster with per-round sample selection.

    `estimator` picks the robust-mean / confidence-bound pair:
        "soft" (default `cnlcu`): ψ-influence robust mean + ℓ*_s (uses σ²).
        "hard" (`cnlcu_hard`):    KNN-trimmed robust mean + ℓ*_h (uses τ_min).

    `sigma_sq` / `tau_min` are the two confidence-bound hyperparameters
    (defaults 1e-4 = the main-experiment config); they are exposed so the
    `cnlcu_sensitivity` harness can sweep them — σ² is active only in the soft
    criterion, τ_min only in the hard one, so each estimator reads just its
    own knob. `num_boost_round` is overridable (the ramp horizon T_k scales
    with it). The assumed noise rate τ is always the oracle realized flip
    fraction (`common.realized_flip_rate`); see `tau_explanation.md`.

    `stall_detection` (default True) stops training once the booster adds only
    no-op trees (train-logloss frozen) -- at extreme NAR1 levels the selection
    starves the rare positives and the booster collapses to the constant
    base-rate prediction, so the remaining rounds are wasted compute. The stop
    is val-INDEPENDENT and the no-op tail leaves predictions unchanged, so the
    early-stopped model equals the full-budget one; the actual round count lands
    in `params_effective["_cnlcu"]["early_stop"]` while `num_boost_round` still
    reports the full budget.

    scale_pos_weight is 1.0 (the custom objective owns the gradient; CNLCU
    adds no class re-weighting). Everything is evaluated against the CLEAN
    labels on the original splits; `TrainResult.y_train_noisy` is the label
    set the model actually saw.
    """
    if num_boost_round is None:
        num_boost_round = active_num_boost_round()
    method_label = "cnlcu_hard" if estimator == "hard" else NAME
    window = WINDOW_HARD if estimator == "hard" else WINDOW_SOFT
    t_k = max(1.0, T_K_FRACTION * num_boost_round)

    y_clean = np.asarray(splits.y_train, dtype=np.int8)
    y_noisy = np.asarray(y_train_noisy, dtype=np.int8)
    # Oracle realized global flip fraction = "true injected noise rate".
    tau = realized_flip_rate(y_noisy, y_clean)
    train_pos_rate_noisy = float(np.mean(y_noisy))
    logger.info(
        "[%s] estimator=%s  tau_oracle=%.6f  window=%d  T_k=%.1f  "
        "sigma_sq=%.0e  tau_min=%.0e  num_boost_round=%d  train_pos_rate_noisy=%.6f.",
        method_label, estimator, tau, window, t_k, sigma_sq, tau_min,
        num_boost_round, train_pos_rate_noisy,
    )
    if tau <= 0.0:
        logger.info(
            "[%s] tau=0 (no corruption) ⇒ R(t)=1 every round ⇒ no rows dropped; "
            "CNLCU degenerates to plain XGBoost for this scenario.", method_label,
        )

    # DMatrices use NOISY train labels; eval uses CLEAN labels (passed to
    # evaluate_split). val/test bin against the train QuantileDMatrix.
    dtrain = xgb.QuantileDMatrix(
        splits.X_train, label=y_noisy, enable_categorical=True)
    dval = xgb.QuantileDMatrix(
        splits.X_val, label=splits.y_val, ref=dtrain, enable_categorical=True)
    dtest = xgb.QuantileDMatrix(
        splits.X_test, label=splits.y_test, ref=dtrain, enable_categorical=True)
    logger.info(
        "Built QuantileDMatrices  (train n=%d, val n=%d, test n=%d).",
        dtrain.num_row(), dval.num_row(), dtest.num_row(),
    )

    # Keep objective=binary:logistic (predict→prob, valid built-in eval) and
    # pass the selection obj. spw is recorded as 1.0 but not used by the obj.
    params = {**DEFAULT_XGB_PARAMS, "scale_pos_weight": 1.0}
    cnlcu_obj = _CNLCUObjective(
        y_noisy, tau, estimator=estimator, window=window, t_k=t_k,
        sigma_sq=sigma_sq, tau_min=tau_min, y_clean=y_clean,
    )
    callbacks = None
    if stall_detection:
        # Arm past the selection ramp (2·T_k) so the early transient plateau
        # can't trip it; only a genuine sustained freeze stops training.
        callbacks = [_StallCallback(
            cnlcu_obj, arm_after=int(2 * t_k), label=method_label, logger=logger)]
    booster, evals_result = train_xgboost(
        params, dtrain, dval, num_boost_round=num_boost_round,
        obj=cnlcu_obj, callbacks=callbacks)

    cnlcu_info = cnlcu_obj.summary()
    # val-INDEPENDENT stall stop: report the full budget; actual rounds = R.
    actual_rounds = len(evals_result.get("train", {}).get("logloss", []))
    cnlcu_info["early_stop"] = {
        "stalled": bool(cnlcu_obj.stalled),
        "stall_round": cnlcu_obj.stall_round,
        "actual_rounds": int(actual_rounds),
        "budget": int(num_boost_round),
        "reason": "train-logloss frozen (no-op trees)" if cnlcu_obj.stalled else None,
    }
    if cnlcu_obj.stalled:
        logger.info(
            "[%s] early-stopped at round %d of %d (no-op tail; selection starved the "
            "gradient); metadata reports the full budget.",
            method_label, cnlcu_obj.stall_round, num_boost_round,
        )
    logger.info(
        "[%s] selection summary: retained frac final=%.4f mean=%.4f min=%.4f; "
        "n_t min/mean/max=%d/%.1f/%d; never-dropped=%d/%d; obj overhead=%.1fs.",
        method_label,
        cnlcu_info["selected_frac_final"], cnlcu_info["selected_frac_mean"],
        cnlcu_info["selected_frac_min"], cnlcu_info["n_t_min"],
        cnlcu_info["n_t_mean"], cnlcu_info["n_t_max"],
        cnlcu_info["n_never_dropped"], cnlcu_info["n_train"],
        cnlcu_info["overhead_seconds"],
    )
    if cnlcu_info.get("retain_rate_clean_pos") is not None:
        cell = cnlcu_info["n_t_by_cell_mean"]
        logger.info(
            "[%s] retention by TRUE class (n_t/round): clean_POS=%.3f (n=%d)  "
            "clean_NEG=%.3f (n=%d).  If clean_POS << clean_NEG, selection is discarding "
            "the rare hard positives (small-loss-vs-imbalance failure).",
            method_label, cnlcu_info["retain_rate_clean_pos"], cnlcu_info["n_clean_pos"],
            cnlcu_info["retain_rate_clean_neg"], cnlcu_info["n_clean_neg"],
        )
        logger.info(
            "[%s] mean n_t by clean×observed cell: clean_pos|obs_pos=%s  "
            "clean_pos|obs_neg(hidden+)=%s  clean_neg|obs_pos(noise+)=%s  clean_neg|obs_neg=%s.",
            method_label,
            _fmt(cell["clean_pos_obs_pos"]), _fmt(cell["clean_pos_obs_neg"]),
            _fmt(cell["clean_neg_obs_pos"]), _fmt(cell["clean_neg_obs_neg"]),
        )

    # Evaluate against CLEAN labels on the original splits.
    train_pred, train_metrics = evaluate_split("train", booster, dtrain, splits.y_train)
    val_pred, val_metrics = evaluate_split("val", booster, dval, splits.y_val)
    test_pred, test_metrics = evaluate_split("test", booster, dtest, splits.y_test)

    logger.info("Test classification report (vs CLEAN labels):")
    test_threshold_report = classification_report_at_thresholds(splits.y_test, test_pred)

    params_effective = {**params, "_cnlcu": cnlcu_info}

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
