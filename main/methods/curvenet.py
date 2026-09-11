# main/methods/curvenet.py
"""
Method: CurveNet (probe-and-allocate sample weighting).

Jiang et al. 2022 (AAAI) — under co-occurring label noise + class imbalance a
mislabelled example and a genuinely rare-but-clean example can have similar
*instantaneous* loss yet distinguishable loss *trajectories* (the rare-clean case
is fit late then drops; the mislabelled case stays flat-high). CurveNet probes a
classifier to record each sample's loss curve, then meta-learns a weight network
G_Theta mapping the curve to a sample weight, optimised on a clean balanced
meta-set via a differentiable bilevel loop.

Adaptation to XGBoost (proposal subsec:curvenet, verified against the paper and the
authors' code github.com/jiangwenj02/CurveNet-V1):
  * XGBoost is not differentiable through training, so the differentiable bilevel
    scheme is impossible -> there is NO faithful XGBoost counterpart, hence a single
    method `curvenet` (not a faithful/adapted pair).
  * PROBING: a manual boosting loop records, for every train row, its per-round BCE
    loss centred by the per-(observed-)class mean loss (the authors' normalisation,
    Eq. mu_{c,t}). The full curve is 2500 x 3.05M x 4B ~= 30 GB and cannot be
    materialised on the 16 GB target, so the trajectory is summarised ONLINE into a
    low-dim descriptor phi (final, mean, std, max, min, early/late slope, curvature,
    AUC, sign-changes) via a fused Numba accumulator kernel — the (n, ~10) descriptor
    matrix is ~150 MB. (Same "consider speed/memory outside XGBoost" discipline as
    rsmote/cnlcu/codis.)
  * ALLOCATING: differentiable meta-learning is replaced by a derivative-free
    TPE/Optuna outer search over a compact LOGISTIC weight model
    s_i = sigmoid(b0 + sum_d beta_d z(phi_d) + gamma*ytilde_i) in [0,1]. Each trial
    generates weights, retrains a (reduced) weighted XGBoost, and is scored by val
    AUPRC on the (clean) meta-set. The final weight factorises the two effects:
        w_i = s_i * v_{ytilde_i},   v_1 = sqrt((1-p~)/p~), v_0 = 1   (sqrt-damped),
    i.e. s_i is the learned per-row noise-trust and v_c the imbalance correction
    (the project's tuned `xgb_spw` scheme; raw inverse-frequency available via
    `damping="raw"`). The clean val set is the meta-set (consistent with cl's
    clean-calibration assumption); a dirty-val sensitivity harness lives in
    `main/curvenet_dirty_val/`.

The fitted policy IS CurveNet's model artifact: the learned coefficients, descriptor
standardisation stats, v_c/spw, the Optuna study summary and the weight distribution
are stashed in `params_effective["_curvenet"]` (-> training_metadata.json) and logged.
Metrics are always vs CLEAN labels. `numba`, `optuna` are dependencies. This is the
most expensive comparator (probe + n_trials reduced retrains + one full retrain).
"""

from __future__ import annotations

import time

import numpy as np
import optuna
import xgboost as xgb
from numba import njit, prange
from sklearn.metrics import average_precision_score

from main.methods.common import (
    DEFAULT_XGB_PARAMS,
    NUM_BOOST_ROUND,
    SplitData,
    TrainResult,
    active_num_boost_round,
    base_margin_logit,
    classification_report_at_thresholds,
    evaluate_split,
    grad_hess_bce,
)
from utility.logger import get_logger

logger = get_logger(__name__)


NAME = "curvenet"

# ---- probing ----
# The discriminative loss-curve signal (noisy = flat-high early; clean-minority = fit
# late then drops) plays out in the FIRST few hundred boosting rounds. By ~2500 rounds
# the model has memorised everything (margins -> +/-14) and the centred losses collapse
# to ~0, so the late-window descriptors degenerate. We therefore probe a SHORT horizon:
# far cheaper and keeps the informative early/mid trajectory. The probe runs as a
# stateful custom objective (cnlcu pattern), NOT a manual boost/predict loop — xgb.train
# hands us the margin each round, ~5x faster on this data. Configurable.
PROBE_NUM_BOOST_ROUND = 1000
PROBE_DISCARD_S = 50                      # drop the first S init-noise rounds (paper's S)
EARLY_W = 100                             # early-window width for the early slope
LATE_W = 100                              # late-window width for the late slope
Z_CLIP = 8.0                              # winsorise standardised descriptors (heavy tails)
LIN_CLIP = 30.0                           # clamp the logistic pre-activation (stable sigmoid)
_HESS_MIN = 1e-7
VERBOSE_EVAL = 200

# Descriptor order — MUST match the columns assembled in `_probe`.
DESCRIPTOR_NAMES = [
    "final", "mean", "std", "max", "min",
    "early_slope", "late_slope", "curvature", "auc", "sign_changes",
]
_D = len(DESCRIPTOR_NAMES)

# ---- allocating (Optuna outer search) ----
N_TRIALS = 25
TRIAL_NUM_BOOST_ROUND = 1000
TRIAL_EARLY_STOPPING = 50
TPE_STARTUP_TRIALS = 8
BETA_BOUND = 4.0          # search range for every logistic coefficient
# Per-trial search subsample. Training each trial on the full 3.05M rows is the
# dominant cost; we train trials on all positives + a capped negative sample. The
# logistic policy theta is scale-free, so it transfers to the full-data final retrain
# (mirrors sens_analysis_xgb tune's --subsample-rows). The val meta-set stays full.
SEARCH_SUBSAMPLE_NEG = 1_000_000
SEED = 42


# =========================================================
# STREAMING DESCRIPTOR ACCUMULATOR (fused Numba kernel)
# =========================================================
# Per-row running state, packed into one (n, NS) float32 matrix so the kernel
# takes a single array. Updated in place once per recorded round on the
# class-mean-centred loss; never materialises the (rounds x n) curve.
_C_SUM = 0        # running sum of centred loss        -> mean
_C_SUMSQ = 1      # running sum of squares             -> std
_C_MAX = 2        # running max
_C_MIN = 3        # running min
_C_LAST = 4       # last value                         -> final
_C_ESL = 5        # early-window sum(l)                -> early slope
_C_ESTL = 6       # early-window sum(k*l)
_C_LSL = 7        # late-window sum(l)                 -> late slope
_C_LSTL = 8       # late-window sum(k*l)
_C_PREV1 = 9      # l at the previous recorded round
_C_PREV2 = 10     # l two recorded rounds ago
_C_SDSUM = 11     # sum of 2nd differences            -> curvature
_C_PREVSIGN = 12  # last non-zero sign of l
_C_SCCOUNT = 13   # zero-crossing count               -> sign_changes
_C_AUC = 14       # trapezoidal area                  -> auc
_NS = 15


@njit(parallel=True, fastmath=True, cache=True)
def _accumulate(loss, y, mu0, mu1, k, first, has_prev, has_prev2, in_early, in_late, st):
    """Fold one recorded round into the per-row descriptor state (in place).

    `l = loss[i] - (mu1 if observed-positive else mu0)` is the class-mean-centred
    loss; `k` is the 0-based recorded-round index (after the discarded warm-up).
    """
    n = loss.shape[0]
    kf = float(k)
    for i in prange(n):
        v = loss[i] - (mu1 if y[i] > 0.5 else mu0)
        st[i, _C_SUM] += v
        st[i, _C_SUMSQ] += v * v
        if first:
            st[i, _C_MAX] = v
            st[i, _C_MIN] = v
        else:
            if v > st[i, _C_MAX]:
                st[i, _C_MAX] = v
            if v < st[i, _C_MIN]:
                st[i, _C_MIN] = v
        st[i, _C_LAST] = v
        if in_early:
            st[i, _C_ESL] += v
            st[i, _C_ESTL] += kf * v
        if in_late:
            st[i, _C_LSL] += v
            st[i, _C_LSTL] += kf * v

        s_now = 1.0 if v > 0.0 else (-1.0 if v < 0.0 else 0.0)
        if has_prev:
            p1 = st[i, _C_PREV1]
            st[i, _C_AUC] += 0.5 * (v + p1)
            s_prev = st[i, _C_PREVSIGN]
            if s_now != 0.0 and s_prev != 0.0 and s_now != s_prev:
                st[i, _C_SCCOUNT] += 1.0
            if has_prev2:
                p2 = st[i, _C_PREV2]
                st[i, _C_SDSUM] += v - 2.0 * p1 + p2
            st[i, _C_PREV2] = p1
            st[i, _C_PREV1] = v
        else:
            st[i, _C_PREV1] = v
            st[i, _C_PREV2] = 0.0

        if s_now != 0.0:
            st[i, _C_PREVSIGN] = s_now
        elif first:
            st[i, _C_PREVSIGN] = 0.0


def _window_sums(k_start, k_stop):
    """Closed-form (n, sum k, sum k^2) for integer k in [k_start, k_stop)."""
    ks = np.arange(k_start, k_stop, dtype=np.float64)
    return float(ks.size), float(ks.sum()), float((ks * ks).sum())


# =========================================================
# A.1  PROBE — stream the trajectory descriptor
# =========================================================

class _ProbeObjective:
    """Stateful XGBoost objective for the probing run.

    Returns the standard BCE grad/Hess (so the probe trains exactly like plain xgb on
    the noisy labels) while, as a side effect, folding each round's per-row
    class-mean-centred loss into the streaming descriptor state `self.st`. Using a
    custom objective lets `xgb.train` hand us the accumulated margin every round, so
    there is NO separate full-matrix predict — ~5x faster than a manual boost/predict
    loop on this data (mirrors cnlcu's stateful objective).
    """

    def __init__(self, y_noisy, *, discard_s, n_e, late_start, probe_rounds, logger=logger):
        self.y_f = np.asarray(y_noisy, dtype=np.float32)
        self.n = self.y_f.shape[0]
        self.pos_idx = np.flatnonzero(self.y_f > 0.5)
        self.n_pos = int(self.pos_idx.size)
        self.n_neg = self.n - self.n_pos
        self.st = np.zeros((self.n, _NS), dtype=np.float32)
        self.discard_s = discard_s
        self.n_e = n_e
        self.late_start = late_start
        self.probe_rounds = probe_rounds
        self.t = 0
        self._logger = logger

    def __call__(self, predt, dtrain):
        margin = np.asarray(predt, dtype=np.float32)
        grad, hess, loss, _prob = grad_hess_bce(margin, self.y_f, _HESS_MIN)
        t = self.t
        if t >= self.discard_s:
            k = t - self.discard_s
            total = float(loss.sum())
            pos_sum = float(loss[self.pos_idx].sum()) if self.n_pos else 0.0
            mu1 = pos_sum / self.n_pos if self.n_pos else 0.0
            mu0 = (total - pos_sum) / self.n_neg if self.n_neg else 0.0
            _accumulate(
                loss, self.y_f, mu0, mu1, k,
                k == 0, k >= 1, k >= 2,
                k < self.n_e, k >= self.late_start, self.st,
            )
        if t % VERBOSE_EVAL == 0 or t + 1 == self.probe_rounds:
            self._logger.info("[curvenet] probe round %5d/%d  mean|margin|=%.3f",
                              t + 1, self.probe_rounds, float(np.abs(margin).mean()))
        self.t += 1
        return grad, hess


def _probe(
    splits: SplitData,
    y_noisy: np.ndarray,
    *,
    probe_rounds: int = PROBE_NUM_BOOST_ROUND,
    discard_s: int = PROBE_DISCARD_S,
    logger=logger,
) -> tuple[np.ndarray, list[str], dict]:
    """Custom-objective probe -> (phi [n, D] float32, descriptor_names, probe_info).

    Records each row's per-round BCE loss (centred by its observed-class mean) and
    folds it online into the descriptor state. The probing booster is discarded —
    only the trajectory matters.
    """
    t0 = time.perf_counter()
    y_f = np.asarray(y_noisy, dtype=np.float32)
    n = y_f.shape[0]
    n_pos = int(np.count_nonzero(y_f > 0.5))
    n_neg = n - n_pos
    p0, _logit0 = base_margin_logit(y_noisy)

    total_accum = max(0, probe_rounds - discard_s)
    if total_accum < 3:
        raise ValueError(
            f"curvenet probe needs probe_rounds - discard_s >= 3 "
            f"(got {probe_rounds} - {discard_s} = {total_accum})."
        )
    n_e = min(EARLY_W, total_accum)
    late_start = max(0, total_accum - LATE_W)
    sd_count = max(0, total_accum - 2)
    ne_n, ne_sk, ne_skk = _window_sums(0, n_e)
    nl_n, nl_sk, nl_skk = _window_sums(late_start, total_accum)

    logger.info(
        "[curvenet] probe start: n=%d (pos=%d, neg=%d) base=%.6f rounds=%d discard_s=%d "
        "accum=%d early_w=%d late_start=%d.",
        n, n_pos, n_neg, p0, probe_rounds, discard_s, total_accum, n_e, late_start,
    )

    # Stateful custom objective: xgb.train does the boosting; the objective records the
    # per-round centred-loss trajectory into `obj.st` (no manual per-round predict).
    dtrain = xgb.QuantileDMatrix(
        splits.X_train, label=y_noisy, enable_categorical=True)
    params = {**DEFAULT_XGB_PARAMS, "base_score": p0, "seed": SEED, "scale_pos_weight": 1.0}
    obj = _ProbeObjective(
        y_noisy, discard_s=discard_s, n_e=n_e, late_start=late_start,
        probe_rounds=probe_rounds, logger=logger)
    xgb.train(params, dtrain, num_boost_round=probe_rounds, obj=obj, verbose_eval=False)
    st = obj.st

    # ---- assemble descriptors from the running state (vectorised over rows) ----
    count = float(total_accum)
    mean = st[:, _C_SUM] / count
    var = np.maximum(st[:, _C_SUMSQ] / count - mean * mean, 0.0)
    std = np.sqrt(var)

    def _slope(n_w, sk, skk, sum_l_col, sum_kl_col):
        denom = n_w * skk - sk * sk
        if n_w < 2 or denom <= 0.0:
            return np.zeros(n, dtype=np.float64)
        return (n_w * st[:, sum_kl_col] - sk * st[:, sum_l_col]) / denom

    early_slope = _slope(ne_n, ne_sk, ne_skk, _C_ESL, _C_ESTL)
    late_slope = _slope(nl_n, nl_sk, nl_skk, _C_LSL, _C_LSTL)
    curvature = (st[:, _C_SDSUM] / sd_count) if sd_count > 0 else np.zeros(n)

    phi = np.empty((n, _D), dtype=np.float32)
    phi[:, 0] = st[:, _C_LAST]
    phi[:, 1] = mean
    phi[:, 2] = std
    phi[:, 3] = st[:, _C_MAX]
    phi[:, 4] = st[:, _C_MIN]
    phi[:, 5] = early_slope
    phi[:, 6] = late_slope
    phi[:, 7] = curvature
    phi[:, 8] = st[:, _C_AUC]
    phi[:, 9] = st[:, _C_SCCOUNT]

    probe_info = {
        "probe_rounds": int(probe_rounds),
        "discard_s": int(discard_s),
        "total_accum": int(total_accum),
        "early_w": int(n_e),
        "late_start": int(late_start),
        "n_train": int(n),
        "n_pos_noisy": int(n_pos),
        "base_score": p0,
        "phi_mean_by_descriptor": {
            name: float(phi[:, j].mean()) for j, name in enumerate(DESCRIPTOR_NAMES)},
        "wall_seconds": float(time.perf_counter() - t0),
    }
    logger.info(
        "[curvenet] probe done in %.1fs -> phi shape %s (~%.0f MB).",
        probe_info["wall_seconds"], phi.shape, phi.nbytes / 1e6,
    )
    del st, obj, dtrain
    return phi, list(DESCRIPTOR_NAMES), probe_info


# =========================================================
# A.2  STANDARDISE + A.3  WEIGHTS
# =========================================================

def _standardise(phi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Column z-score, winsorised to +/-Z_CLIP; returns (phi_z float32, mu [D], sd [D]).

    Several descriptors (sign_changes, auc, slopes) are heavy-tailed, so a raw z-score
    can reach the hundreds and let a single outlier saturate the logistic. Clipping to
    +/-Z_CLIP conditions the search and (with the LIN_CLIP in `_weights`) removes the
    exp overflow. Constant columns -> sd=1.
    """
    mu = phi.mean(axis=0)
    sd = phi.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    phi_z = np.clip((phi - mu) / sd, -Z_CLIP, Z_CLIP).astype(np.float32)
    return phi_z, mu.astype(np.float64), sd.astype(np.float64)


def _spw(y_noisy: np.ndarray, damping: str) -> float:
    """Positive-class imbalance weight v_1 (v_0 = 1). 'sqrt' (default) or 'raw'."""
    p = float(np.mean(y_noisy))
    if p <= 0.0 or p >= 1.0:
        return 1.0
    raw = (1.0 - p) / p
    return float(np.sqrt(raw)) if damping == "sqrt" else float(raw)


def _theta_vector(theta: dict) -> tuple[float, float, np.ndarray]:
    """Unpack a theta dict into (intercept, gamma, beta[D]) in descriptor order."""
    beta = np.array([theta[name] for name in DESCRIPTOR_NAMES], dtype=np.float64)
    return float(theta["intercept"]), float(theta["gamma"]), beta


def _weights(theta: dict, phi_z: np.ndarray, y_noisy: np.ndarray, *,
             spw: float) -> np.ndarray:
    """w_i = sigmoid(b0 + phi_z.beta + gamma*ytilde_i) * v_{ytilde_i}  (float32)."""
    b0, gamma, beta = _theta_vector(theta)
    lin = b0 + phi_z.astype(np.float64) @ beta + gamma * (y_noisy > 0.5)
    np.clip(lin, -LIN_CLIP, LIN_CLIP, out=lin)   # stable sigmoid (no exp overflow)
    s = 1.0 / (1.0 + np.exp(-lin))
    v = np.where(y_noisy > 0.5, spw, 1.0)
    return (s * v).astype(np.float32)


# =========================================================
# A.4  OUTER SEARCH (TPE/Optuna over theta)
# =========================================================

class _PruneCallback(xgb.callback.TrainingCallback):
    """Report per-round val AUPRC to Optuna and prune unpromising trials."""

    def __init__(self, trial):
        self.trial = trial

    def after_iteration(self, model, epoch, evals_log):
        score = evals_log["val"]["aucpr"][-1]
        self.trial.report(score, epoch)
        if self.trial.should_prune():
            raise optuna.TrialPruned()
        return False


def _search_theta(
    phi_z: np.ndarray,
    splits: SplitData,
    y_noisy: np.ndarray,
    *,
    val_score_y: np.ndarray,
    damping: str = "sqrt",
    n_trials: int = N_TRIALS,
    trial_rounds: int = TRIAL_NUM_BOOST_ROUND,
    beta_bound: float = BETA_BOUND,
    subsample_neg: int = SEARCH_SUBSAMPLE_NEG,
    seed: int = SEED,
    logger=logger,
) -> tuple[dict, dict]:
    """TPE search over the logistic coefficients; objective = best val AUPRC.

    `val_score_y` is the label set the val AUPRC scores against — defaults (via the
    caller) to the CLEAN val labels; the dirty-val harness passes a corrupted copy.
    Scoring uses XGBoost's built-in `aucpr` against `val_score_y` (set as the dval
    label), so early stopping + pruning both track exactly the search objective.

    Trials train on a STRATIFIED SUBSAMPLE (all positives + `subsample_neg` negatives)
    to keep the per-trial retrain affordable; the policy theta is scale-free, so it
    transfers to the full-data final retrain. Per-trial weighted matrices reuse a fixed
    (unweighted) binning reference — only the sample weights change between trials — and
    `dval` is built once against that same reference. The val meta-set stays full.
    """
    t0 = time.perf_counter()
    n = y_noisy.shape[0]
    spw = _spw(y_noisy, damping)
    rng = np.random.default_rng(seed)

    pos_idx = np.flatnonzero(y_noisy > 0.5)
    neg_idx = np.flatnonzero(y_noisy <= 0.5)
    if subsample_neg and neg_idx.size > subsample_neg:
        neg_keep = rng.choice(neg_idx, size=subsample_neg, replace=False)
        sub = np.concatenate([pos_idx, neg_keep])
        sub.sort()
        X_sub = splits.X_train.iloc[sub]
        y_sub = np.asarray(y_noisy, dtype=np.int8)[sub]
        phi_sub = phi_z[sub]
        logger.info("[curvenet] search subsample: %d rows (all %d pos + %d of %d neg).",
                    int(sub.size), int(pos_idx.size), int(neg_keep.size), int(neg_idx.size))
    else:
        X_sub = splits.X_train
        y_sub = np.asarray(y_noisy, dtype=np.int8)
        phi_sub = phi_z

    val_label = np.asarray(val_score_y, dtype=np.int8)
    # Fixed unweighted binning reference on the subsample; per-trial weighted matrices
    # reuse its cuts (no re-sketch). The val meta-set is a plain DMatrix built ONCE and
    # reused across trials — a QuantileDMatrix used for evaluation must reference the
    # *actual* per-trial training matrix, which would force a rebuild every trial.
    dtrain_ref = xgb.QuantileDMatrix(X_sub, label=y_sub, enable_categorical=True)
    dval = xgb.DMatrix(splits.X_val, label=val_label, enable_categorical=True)
    # eval_metric = aucpr ONLY so early stopping maximises the search objective.
    trial_params = {**DEFAULT_XGB_PARAMS, "eval_metric": "aucpr", "scale_pos_weight": 1.0}

    def objective(trial):
        theta = {"intercept": trial.suggest_float("intercept", -beta_bound, beta_bound),
                 "gamma": trial.suggest_float("gamma", -beta_bound, beta_bound)}
        for name in DESCRIPTOR_NAMES:
            theta[name] = trial.suggest_float(name, -beta_bound, beta_bound)
        w = _weights(theta, phi_sub, y_sub, spw=spw)
        dtrain_w = xgb.QuantileDMatrix(
            X_sub, label=y_sub, weight=w, ref=dtrain_ref, enable_categorical=True)
        evals_result: dict = {}
        booster = xgb.train(
            trial_params, dtrain_w, num_boost_round=trial_rounds,
            evals=[(dval, "val")], early_stopping_rounds=TRIAL_EARLY_STOPPING,
            verbose_eval=False, evals_result=evals_result,
            callbacks=[_PruneCallback(trial)],
        )
        best = float(booster.best_score)
        trial.set_user_attr("best_iteration", int(booster.best_iteration))
        return best

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(
        seed=seed, multivariate=True, n_startup_trials=TPE_STARTUP_TRIALS)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=trial_rounds // 4)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner,
                                study_name="curvenet_theta")
    logger.info("[curvenet] theta search: %d trials x %d rounds (spw=%.3f, damping=%s).",
                n_trials, trial_rounds, spw, damping)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    states = [t.state for t in study.trials]
    n_completed = sum(s == optuna.trial.TrialState.COMPLETE for s in states)
    n_pruned = sum(s == optuna.trial.TrialState.PRUNED for s in states)

    if n_completed == 0:
        logger.warning("[curvenet] all trials pruned/failed -- falling back to theta=0 "
                       "(uniform 0.5 trust -> behaves like spw weighting).")
        best_theta = {"intercept": 0.0, "gamma": 0.0,
                      **{name: 0.0 for name in DESCRIPTOR_NAMES}}
        best_value = float("nan")
        best_number = -1
    else:
        best_theta = dict(study.best_trial.params)
        best_value = float(study.best_value)
        best_number = int(study.best_trial.number)

    study_info = {
        "n_trials": int(n_trials),
        "n_completed": int(n_completed),
        "n_pruned": int(n_pruned),
        "best_trial_number": best_number,
        "best_val_aucpr": best_value,
        "trial_num_boost_round": int(trial_rounds),
        "beta_bound": float(beta_bound),
        "spw": spw,
        "damping": damping,
        "wall_seconds": float(time.perf_counter() - t0),
    }
    logger.info("[curvenet] theta search done in %.1fs: completed=%d pruned=%d "
                "best_val_AUCPR=%.4f (trial %d).",
                study_info["wall_seconds"], n_completed, n_pruned, best_value, best_number)
    return best_theta, study_info


# =========================================================
# A.5  FINAL WEIGHTED TRAIN
# =========================================================

def _final_train(
    splits: SplitData,
    y_noisy: np.ndarray,
    w_best: np.ndarray,
    *,
    num_boost_round: int = NUM_BOOST_ROUND,
    logger=logger,
):
    """Full-budget weighted XGBoost on noisy labels; eval vs CLEAN labels."""
    from main.methods.common import train_xgboost  # local import: avoids cycle noise
    dtrain = xgb.QuantileDMatrix(
        splits.X_train, label=y_noisy, weight=w_best, enable_categorical=True)
    dval = xgb.QuantileDMatrix(
        splits.X_val, label=splits.y_val, ref=dtrain, enable_categorical=True)
    dtest = xgb.QuantileDMatrix(
        splits.X_test, label=splits.y_test, ref=dtrain, enable_categorical=True)

    params = {**DEFAULT_XGB_PARAMS, "scale_pos_weight": 1.0}
    try:
        booster, evals_result = train_xgboost(params, dtrain, dval, num_boost_round)
    except xgb.core.XGBoostError as exc:
        # XGBoost's internal auc/aucpr evaluation of the WEIGHTED dtrain can go
        # to inf under the heavy per-row positive weighting curvenet feeds into
        # dtrain in the most extreme imbalance scenarios (e.g. NNAR-P:0.20/0.30,
        # p~ ~5e-4 with v_1 ~44x), tripping auc.cc's `auc <= 1.0` assertion
        # within the first ~100 rounds. Both `auc` AND `aucpr` live in auc.cc,
        # so stripping `auc` from eval_metric does NOT avoid the check (that
        # earlier fallback failed identically). The trip is train-side only —
        # dval carries no weights — so the robust fallback is to retrain with
        # dtrain dropped from the watchlist (watch_train=False): val aucpr (the
        # only metric compute_optimal_iteration consumes) is unaffected, and
        # headline train metrics come from sklearn in evaluate_split anyway.
        # training_history.csv for such a scenario has val columns only.
        if "auc <= 1.0" not in str(exc):
            raise
        logger.warning(
            "[curvenet] XGBoost internal train-side auc/aucpr evaluation "
            "overflowed to inf under the weighted imbalance (%s); retrying the "
            "final train with dtrain dropped from the watchlist "
            "(val metrics / optimal-iteration selection unaffected).",
            str(exc).strip().splitlines()[0] if str(exc).strip() else "auc check failed")
        booster, evals_result = train_xgboost(
            params, dtrain, dval, num_boost_round, watch_train=False)

    train_pred, train_metrics = evaluate_split("train", booster, dtrain, splits.y_train)
    val_pred, val_metrics = evaluate_split("val", booster, dval, splits.y_val)
    test_pred, test_metrics = evaluate_split("test", booster, dtest, splits.y_test)
    logger.info("Test classification report (vs CLEAN labels):")
    test_threshold_report = classification_report_at_thresholds(splits.y_test, test_pred)
    return (booster, evals_result, train_pred, val_pred, test_pred,
            train_metrics, val_metrics, test_metrics, test_threshold_report)


# =========================================================
# A.6  TRAIN (orchestrates probe -> standardise -> search -> final)
# =========================================================

def train(
    splits: SplitData,
    y_train_noisy: np.ndarray,
    *,
    logger=logger,
    val_score_y: np.ndarray | None = None,
    n_trials: int = N_TRIALS,
    trial_rounds: int = TRIAL_NUM_BOOST_ROUND,
    num_boost_round: int | None = None,
    probe_rounds: int = PROBE_NUM_BOOST_ROUND,
    discard_s: int = PROBE_DISCARD_S,
    damping: str = "sqrt",
    beta_bound: float = BETA_BOUND,
    subsample_neg: int = SEARCH_SUBSAMPLE_NEG,
    seed: int = SEED,
) -> TrainResult:
    """CurveNet: probe loss-curve descriptors -> TPE-search a logistic weight policy
    on the (clean) val meta-set -> retrain weighted XGBoost at full budget.

    `val_score_y` overrides the labels the outer search scores against (defaults to
    the clean `splits.y_val`); the dirty-val harness passes a corrupted copy. All
    reported TrainResult metrics are always vs the CLEAN labels.
    """
    if num_boost_round is None:
        num_boost_round = active_num_boost_round()
    t0 = time.perf_counter()
    y_noisy = np.asarray(y_train_noisy, dtype=np.int8)
    val_dirty = val_score_y is not None
    score_y = (np.asarray(val_score_y, dtype=np.int8) if val_dirty
               else np.asarray(splits.y_val, dtype=np.int8))

    # 1) probe -> descriptors; 2) standardise
    phi, names, probe_info = _probe(
        splits, y_noisy, probe_rounds=probe_rounds, discard_s=discard_s, logger=logger)
    phi_z, mu, sd = _standardise(phi)

    # 3) outer search over the logistic coefficients
    best_theta, study_info = _search_theta(
        phi_z, splits, y_noisy, val_score_y=score_y, damping=damping,
        n_trials=n_trials, trial_rounds=trial_rounds, beta_bound=beta_bound,
        subsample_neg=subsample_neg, seed=seed, logger=logger)

    # 4) recompute the final weights from the best policy + 5) full weighted train
    spw = study_info["spw"]
    w_best = _weights(best_theta, phi_z, y_noisy, spw=spw)
    (booster, evals_result, train_pred, val_pred, test_pred,
     train_metrics, val_metrics, test_metrics,
     test_threshold_report) = _final_train(
        splits, y_noisy, w_best, num_boost_round=num_boost_round, logger=logger)

    # ---- persist + log the fitted policy (the weight model IS the artifact) ----
    b0, gamma, beta = _theta_vector(best_theta)
    named_coeffs = {"intercept": b0, "gamma": gamma,
                    **{name: float(beta[j]) for j, name in enumerate(DESCRIPTOR_NAMES)}}
    pos_mask = y_noisy > 0.5
    weight_summary = {
        "min": float(w_best.min()), "median": float(np.median(w_best)),
        "max": float(w_best.max()),
        "pos_mean": float(w_best[pos_mask].mean()) if pos_mask.any() else None,
        "neg_mean": float(w_best[~pos_mask].mean()) if (~pos_mask).any() else None,
    }
    curvenet_info = {
        "descriptor_names": names,
        "coefficients": named_coeffs,
        "standardisation": {
            name: {"mu": float(mu[j]), "sd": float(sd[j])}
            for j, name in enumerate(DESCRIPTOR_NAMES)},
        "v_c_damping": damping,
        "spw": spw,
        "weight_summary": weight_summary,
        "study": study_info,
        "probe": probe_info,
        "val_score": "dirty" if val_dirty else "clean",
        "wall_seconds": float(time.perf_counter() - t0),
    }
    ranked = sorted(((k, v) for k, v in named_coeffs.items()), key=lambda kv: -abs(kv[1]))
    logger.info(
        "[curvenet] policy fitted (val_score=%s, damping=%s, spw=%.3f). "
        "coeffs by |beta|: %s",
        curvenet_info["val_score"], damping, spw,
        ", ".join(f"{k}={v:+.3f}" for k, v in ranked),
    )
    logger.info(
        "[curvenet] weights: min=%.3f median=%.3f max=%.3f pos_mean=%s neg_mean=%s; "
        "best_val_AUCPR=%.4f; test AUCPR=%.4f AUC=%.4f; total %.1fs.",
        weight_summary["min"], weight_summary["median"], weight_summary["max"],
        f"{weight_summary['pos_mean']:.3f}" if weight_summary["pos_mean"] is not None else "NA",
        f"{weight_summary['neg_mean']:.3f}" if weight_summary["neg_mean"] is not None else "NA",
        study_info["best_val_aucpr"], test_metrics["aucpr"], test_metrics["auc"],
        curvenet_info["wall_seconds"],
    )

    params_effective = {**DEFAULT_XGB_PARAMS, "scale_pos_weight": 1.0, "_curvenet": curvenet_info}

    return TrainResult(
        booster=booster,
        params_effective=params_effective,
        num_boost_round=num_boost_round,
        scale_pos_weight=1.0,
        train_pos_rate_noisy=float(np.mean(y_noisy)),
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
