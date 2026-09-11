# main/methods/citl.py
"""
Method: CitL (Conformal-in-the-Loop).

Graham-Knight et al. 2025 — conformal prediction turns each example's prediction-set
SIZE into a per-sample uncertainty signal that both reweights informative examples and
prunes unreliable ones, in a single training run with one hyperparameter gamma. With the
Least-Ambiguous set-valued Classifier (LAC) score xi(x,y)=1-p_y(x) and a threshold q
calibrated on a clean held-out set A, the binary prediction-set size is
    |P(x)| = 1[p(x) <= q] + 1[p(x) >= 1-q],
so a confident row is a singleton (|P|=1, normal); for q>=1/2 rows in the overlap band
[1-q, q] get both labels (|P|=2, up-weight informative/minority); for q<1/2 rows in the
gap (q, 1-q) get the empty set (|P|=0, prune). The loss is multiplied by |P| (ell'=|P|*ell).
Early training is uncertain -> wide doubling band -> up-weighting; late training sharpens
-> gap -> pruning, matching the authors' dynamics.

Adaptation to XGBoost (proposal subsec:citl; single coherent adaptation, no faithful/
adapted pair):
  * The per-batch loss reweighting becomes a PER-ROUND per-row grad/Hess multiplier. A
    stateful custom objective reads each train row's current probability and scales its
    BCE grad/Hess by |P|; a weight of 0 removes a pruned row from that round. xgb.train
    hands the obj the train margin for free each round, so there is NO per-round full-train
    predict (the curvenet speed lesson).
  * q is recalibrated every `RECALIB_EVERY` rounds by a TrainingCallback that predicts the
    calibration set A (the clean val split) and computes the LAC quantile. A `WARMUP_ROUNDS`
    prefix trains normally (|P|=1) before conformal weighting kicks in.
  * Weights are MEAN-NORMALISED each round (mean retained weight ~= 1) so XGBoost's
    regularisation scale (reg_lambda, min_child_weight act on sum-Hess) is stable as the
    prune/double mix drifts; the relative 0:1:2 structure is preserved (paper's per-batch
    weight normalisation). `normalize_weights=False` recovers the literal ell'=|P|*ell.

gamma is fixed at 0.1 in the main run and justified by `main/citl_gamma/`; the
clean-calibration assumption (A clean) is probed by `main/citl_dirty_val/`. CitL's imbalance
lever is intentionally weak (binary max up-weight = 2 vs ~1e3:1 imbalance) -> it is the
conformal component of the future CBS-CitL hybrid, so `_calibrate_q` / `_set_size` are
factored for reuse. Metrics are vs CLEAN labels. `numba` (via common) is a dependency.
Diagnostics land in `params_effective["_citl"]`.
"""

from __future__ import annotations

import time

import numpy as np
import xgboost as xgb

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


NAME = "citl"

VARIANTS = ("faithful", "aml")  # faithful = pooled q (the paper); aml = Mondrian q + positive floor

GAMMA = 0.1               # conformal miscoverage (the single hyperparameter); 1-gamma = coverage
RECALIB_EVERY = 50        # recompute q every this many rounds (the authors recalibrate per val epoch)
WARMUP_ROUNDS = 100       # normal training (|P|=1) before conformal weighting kicks in
NORMALIZE_WEIGHTS = True  # rescale |P| so the mean retained weight ~= 1 each round
_MIN_CALIB = 50           # min per-class calibration rows for a Mondrian quantile (else pooled q)
# Stall detection (val-INDEPENDENT): when the booster adds no-op trees (train-logloss frozen),
# pruning has starved the gradient -> further rounds are wasted compute. We stop and report the
# full budget (the no-op tail leaves predictions unchanged).
_STALL_TOL = 1e-6         # |delta train-logloss| below this counts as "frozen"
_STALL_PATIENCE = 150     # consecutive frozen rounds before declaring a stall
_HESS_MIN = 1e-7
SEED = 42
VERBOSE_EVAL = 200


# =========================================================
# CONFORMAL CORE (reusable for the future CBS-CitL hybrid)
# =========================================================

def _calibrate_q(p_calib: np.ndarray, y_calib: np.ndarray, gamma: float) -> float:
    """LAC calibration threshold q on the clean set A.

    Scores xi = 1 - p_{true class} = (1-p) for observed-positive, p for observed-negative.
    q is the (n+1)(1-gamma)/n quantile of the scores (the finite-sample conformal level),
    clipped to [0,1]. Matches `ConformalClassifier.lac` + `torch.quantile(..., (n+1)(1-a)/n)`.
    """
    p = np.asarray(p_calib, dtype=np.float64)
    y = np.asarray(y_calib, dtype=np.int8)
    scores = np.where(y == 1, 1.0 - p, p)
    n = scores.shape[0]
    level = min(1.0, (n + 1) * (1.0 - gamma) / n)
    return float(np.clip(np.quantile(scores, level), 0.0, 1.0))


def _set_size(p: np.ndarray, q: float) -> np.ndarray:
    """Binary LAC prediction-set size |P| = 1[p<=q] + 1[p>=1-q], as float32 in {0,1,2}."""
    return ((p <= q).astype(np.float32) + (p >= 1.0 - q).astype(np.float32))


def _calibrate_q_per_class(p_calib: np.ndarray, y_calib: np.ndarray,
                           gamma: float) -> tuple[float, float]:
    """Mondrian (class-conditional) LAC thresholds (q0, q1) on the clean set A.

    Pooled `_calibrate_q` collapses to ~0 under extreme imbalance: the ~99.9% confident
    majority drives the (1-gamma) score quantile to zero, which (a) prunes the uncertain
    middle band -- positive-enriched -- and (b) makes any 1-in-P test unreachable. Splitting
    the calibration by OBSERVED class fixes this: `q1` is the (1-gamma) quantile of the
    positive scores `1-p` over `y==1` (the hard, under-fit class, so it stays > 0), and `q0`
    the same over the negatives' scores `p`. Membership then uses the class-appropriate
    threshold: `0 in P iff p<=q0`, `1 in P iff p>=1-q1` (see `_set_size_mondrian`). This is
    label-conditional / Mondrian conformal prediction (Vovk).

    A class with fewer than `_MIN_CALIB` calibration rows (or no rows) falls back to the
    pooled threshold for that class, protecting the rare positives if a tiny/corrupt A
    starves the positive quantile.
    """
    p = np.asarray(p_calib, dtype=np.float64)
    y = np.asarray(y_calib, dtype=np.int8)
    pooled = _calibrate_q(p, y, gamma)

    def _q(scores: np.ndarray) -> float:
        if scores.shape[0] < _MIN_CALIB:
            return pooled
        n = scores.shape[0]
        level = min(1.0, (n + 1) * (1.0 - gamma) / n)
        return float(np.clip(np.quantile(scores, level), 0.0, 1.0))

    q0 = _q(p[y == 0])              # negative scores xi = p
    q1 = _q(1.0 - p[y == 1])        # positive scores xi = 1 - p
    return q0, q1


def _set_size_mondrian(p: np.ndarray, q0: float, q1: float) -> np.ndarray:
    """Class-conditional LAC set size |P| = 1[p<=q0] + 1[p>=1-q1], float32 in {0,1,2}."""
    return ((p <= q0).astype(np.float32) + (p >= 1.0 - q1).astype(np.float32))


# =========================================================
# SHARED STATE + CUSTOM OBJECTIVE + CALIBRATION CALLBACK
# =========================================================

class _CitLState:
    """Mutable state shared between the objective and the calibration callback."""

    def __init__(self, n, *, gamma, recalib_every, warmup, normalize,
                 variant="faithful", protect_positives=False):
        self.gamma = float(gamma)
        self.recalib_every = int(recalib_every)
        self.warmup = int(warmup)
        self.normalize = bool(normalize)
        self.variant = variant
        self.protect_positives = bool(protect_positives)
        self.q = 0.5                      # init: |P|=1 for all -> warmup is ~ unweighted
        self.q0 = 0.5                     # aml: Mondrian per-class thresholds (negatives / positives)
        self.q1 = 0.5
        self.round = 0
        # stall detection (val-independent; set by _StallCallback)
        self.stalled = False
        self.stall_round = None
        # per-row accumulators over the conformal phase (round >= warmup)
        self.setsize_sum = np.zeros(n, dtype=np.float64)
        self.prune_count = np.zeros(n, dtype=np.float64)
        self.n_accum = 0
        # per-round trajectories (q recorded at each recalibration)
        self.q_hist: list[float] = []
        self.q0_hist: list[float] = []
        self.q1_hist: list[float] = []
        self.meanP_hist: list[float] = []
        self.prune_hist: list[float] = []
        self.double_hist: list[float] = []


class _CitLObjective:
    """Custom logistic objective: BCE grad/Hess scaled by the (normalised) set size |P|."""

    def __init__(self, state: _CitLState, y_noisy):
        self.state = state
        self.y = np.asarray(y_noisy, dtype=np.float32)

    def __call__(self, predt, dtrain):
        st = self.state
        grad, hess, _loss, p = grad_hess_bce(
            np.asarray(predt, dtype=np.float32), self.y, _HESS_MIN)
        if st.round < st.warmup:
            st.round += 1
            return grad, hess                      # normal training during warmup

        sz = (_set_size_mondrian(p, st.q0, st.q1) if st.variant == "aml"
              else _set_size(p, st.q))
        if st.protect_positives:
            # never prune an observed positive: floor |P|>=1 on y==1 (before normalisation)
            pos = self.y == 1.0
            sz[pos] = np.maximum(sz[pos], 1.0)
        if st.normalize:
            m = float(sz.mean())
            w = (sz / m) if m > 0.0 else np.ones_like(sz)
        else:
            w = sz
        # diagnostics (conformal phase only)
        st.setsize_sum += sz
        st.prune_count += (sz == 0.0)
        st.meanP_hist.append(float(sz.mean()))
        st.prune_hist.append(float((sz == 0.0).mean()))
        st.double_hist.append(float((sz == 2.0).mean()))
        st.n_accum += 1
        st.round += 1
        return grad * w, hess * w


class _CalibrationCallback(xgb.callback.TrainingCallback):
    """Recompute q on the clean calibration set A every `recalib_every` rounds."""

    def __init__(self, state: _CitLState, dcalib, y_calib, *, logger=logger):
        self.state = state
        self.dcalib = dcalib
        self.y_calib = np.asarray(y_calib, dtype=np.int8)
        self._logger = logger

    def after_iteration(self, model, epoch, evals_log):
        st = self.state
        if epoch >= st.warmup and (epoch - st.warmup) % st.recalib_every == 0:
            p_calib = model.predict(self.dcalib)   # probabilities (binary:logistic kept)
            prune = st.prune_hist[-1] if st.prune_hist else 0.0
            dbl = st.double_hist[-1] if st.double_hist else 0.0
            if st.variant == "aml":
                st.q0, st.q1 = _calibrate_q_per_class(p_calib, self.y_calib, st.gamma)
                st.q0_hist.append(st.q0)
                st.q1_hist.append(st.q1)
                self._logger.info(
                    "[citl:aml] round %5d  recalibrated q0=%.4f q1=%.4f  "
                    "(last-round prune=%.4f double=%.4f)",
                    epoch + 1, st.q0, st.q1, prune, dbl)
            else:
                st.q = _calibrate_q(p_calib, self.y_calib, st.gamma)
                st.q_hist.append(st.q)
                self._logger.info(
                    "[citl] round %5d  recalibrated q=%.4f  (last-round prune=%.4f double=%.4f)",
                    epoch + 1, st.q, prune, dbl)
        return False


class _StallCallback(xgb.callback.TrainingCallback):
    """Stop training when the booster stops learning (val-INDEPENDENT).

    Under extreme imbalance CitL's pruning zeroes the only gradient-carrying (uncertain) rows
    while the rest saturate to grad~=0, so the trees become no-ops and the predictions freeze.
    We detect that train-side (the train-logloss delta falls below `tol` for `patience`
    consecutive rounds, past warmup) and stop -- the no-op tail leaves the model unchanged, so
    the early-stopped booster equals the full-budget one in predictions. This is a
    training-internal condition, NOT val-based early stopping, so the saved model stays
    val-independent. The full budget is still reported in metadata (see `train`).
    """

    def __init__(self, state: _CitLState, *, tol=_STALL_TOL, patience=_STALL_PATIENCE,
                 logger=logger):
        self.state = state
        self.tol = float(tol)
        self.patience = int(patience)
        self._logger = logger
        self._prev = None
        self._frozen = 0
        self._arm_after = state.warmup + 2 * state.recalib_every

    def after_iteration(self, model, epoch, evals_log):
        st = self.state
        try:
            cur = float(evals_log["train"]["logloss"][-1])
        except (KeyError, IndexError):
            return False
        if self._prev is not None and abs(cur - self._prev) < self.tol:
            self._frozen += 1
        else:
            self._frozen = 0
        self._prev = cur
        if epoch >= self._arm_after and self._frozen >= self.patience:
            st.stalled = True
            st.stall_round = epoch + 1
            self._logger.info(
                "[citl] round %5d  STALL: train-logloss frozen (|delta|<%.0e) for %d rounds "
                "-> no-op trees, stopping early (full budget reported in metadata).",
                epoch + 1, self.tol, self._frozen)
            return True                            # signal xgb.train to stop
        return False


# =========================================================
# DIAGNOSTICS — by TRUE class (does CitL prune the rare positives?)
# =========================================================

def _diagnostics_by_class(state: _CitLState, y_noisy, y_clean):
    """Per-row mean |P| and prune-rate over the conformal phase, split by TRUE class +
    the 2x2 clean×observed breakdown. clean_pos prune-rate >> clean_neg would confirm the
    section's stated risk that CitL preferentially prunes the rare (hard) positives.
    """
    if state.n_accum == 0:
        return {"note": "no conformal phase (warmup >= num_boost_round)"}
    nacc = float(state.n_accum)
    mean_P = state.setsize_sum / nacc        # per-row mean set size
    prune_rate = state.prune_count / nacc    # per-row fraction of rounds pruned
    yc = np.asarray(y_clean, dtype=np.int8)
    yn = np.asarray(y_noisy, dtype=np.int8)
    cp, cn = (yc == 1), (yc == 0)

    def _m(a, mask):
        return float(a[mask].mean()) if mask.any() else None

    return {
        "n_clean_pos": int(cp.sum()),
        "n_clean_neg": int(cn.sum()),
        "mean_P_clean_pos": _m(mean_P, cp),
        "mean_P_clean_neg": _m(mean_P, cn),
        "prune_rate_clean_pos": _m(prune_rate, cp),
        "prune_rate_clean_neg": _m(prune_rate, cn),
        "mean_P_by_cell": {
            "clean_pos_obs_pos": _m(mean_P, cp & (yn == 1)),
            "clean_pos_obs_neg": _m(mean_P, cp & (yn == 0)),   # hidden positives (NAR1/NNAR)
            "clean_neg_obs_pos": _m(mean_P, cn & (yn == 1)),   # noise positives (NCAR)
            "clean_neg_obs_neg": _m(mean_P, cn & (yn == 0)),
        },
        "prune_rate_by_cell": {
            "clean_pos_obs_pos": _m(prune_rate, cp & (yn == 1)),
            "clean_pos_obs_neg": _m(prune_rate, cp & (yn == 0)),
            "clean_neg_obs_pos": _m(prune_rate, cn & (yn == 1)),
            "clean_neg_obs_neg": _m(prune_rate, cn & (yn == 0)),
        },
    }


# =========================================================
# TRAIN
# =========================================================

def train(
    splits: SplitData,
    y_train_noisy: np.ndarray,
    *,
    logger=logger,
    variant: str = "faithful",
    calib_y: np.ndarray | None = None,
    gamma: float = GAMMA,
    recalib_every: int = RECALIB_EVERY,
    warmup_rounds: int = WARMUP_ROUNDS,
    normalize_weights: bool = NORMALIZE_WEIGHTS,
    stall_detection: bool = True,
    num_boost_round: int | None = None,
    seed: int = SEED,
) -> TrainResult:
    """CitL: conformal per-round |P|-weighting/pruning, q calibrated on the clean val set A.

    `variant="faithful"` (citl) uses the pooled LAC threshold q (the published method).
    `variant="aml"` (citl_aml) uses Mondrian class-conditional thresholds (q0, q1) so the rare
    positives are not pruned by a majority-driven q->0, plus an observed-positive weight floor
    (never prune a positive). It fixes positive-pruning, not the intrinsic dead up-weighting
    (binary LAC caps |P| at 2), and it does NOT relabel (that is the CBS-CitL hybrid's job).

    `calib_y` overrides the calibration labels (default = clean `splits.y_val`); the
    `citl_dirty_val` harness passes a NAR1-corrupted copy. `stall_detection` stops training
    once the booster adds only no-op trees (train-logloss frozen) -- val-independent, and the
    full budget is still reported. All reported metrics are vs the CLEAN labels. spw=1.0.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}; got {variant!r}.")
    if num_boost_round is None:
        num_boost_round = active_num_boost_round()
    t0 = time.perf_counter()
    y_noisy = np.asarray(y_train_noisy, dtype=np.int8)
    y_clean = np.asarray(splits.y_train, dtype=np.int8)
    n = y_noisy.shape[0]
    tau = realized_flip_rate(y_noisy, y_clean)
    train_pos_rate_noisy = float(np.mean(y_noisy))
    calib_dirty = calib_y is not None
    y_calib = (np.asarray(calib_y, dtype=np.int8) if calib_dirty
               else np.asarray(splits.y_val, dtype=np.int8))
    logger.info(
        "[citl:%s] start: n=%d  tau_oracle=%.6f  pos_rate_noisy=%.6f  gamma=%.3f  "
        "recalib_every=%d  warmup=%d  normalize=%s  stall_detect=%s  calib=%s.",
        variant, n, tau, train_pos_rate_noisy, gamma, recalib_every, warmup_rounds,
        normalize_weights, stall_detection, "dirty" if calib_dirty else "clean",
    )

    # DMatrices: train uses NOISY labels; val/test bin against dtrain and carry CLEAN labels.
    dtrain = xgb.QuantileDMatrix(
        splits.X_train, label=y_noisy, enable_categorical=True)
    dval = xgb.QuantileDMatrix(
        splits.X_val, label=splits.y_val, ref=dtrain, enable_categorical=True)
    dtest = xgb.QuantileDMatrix(
        splits.X_test, label=splits.y_test, ref=dtrain, enable_categorical=True)
    # Plain DMatrix for the in-loop calibration predict (cheap, no eval-ref constraint).
    dcalib = xgb.DMatrix(splits.X_val, enable_categorical=True)

    state = _CitLState(n, gamma=gamma, recalib_every=recalib_every,
                       warmup=warmup_rounds, normalize=normalize_weights,
                       variant=variant, protect_positives=(variant == "aml"))
    obj = _CitLObjective(state, y_noisy)
    callbacks = [_CalibrationCallback(state, dcalib, y_calib, logger=logger)]
    if stall_detection:
        callbacks.append(_StallCallback(state, logger=logger))

    params = {**DEFAULT_XGB_PARAMS, "seed": seed, "scale_pos_weight": 1.0}
    booster, evals_result = train_xgboost(
        params, dtrain, dval, num_boost_round=num_boost_round, obj=obj, callbacks=callbacks)

    # ---- evaluate vs CLEAN labels ----
    train_pred, train_metrics = evaluate_split("train", booster, dtrain, splits.y_train)
    val_pred, val_metrics = evaluate_split("val", booster, dval, splits.y_val)
    test_pred, test_metrics = evaluate_split("test", booster, dtest, splits.y_test)
    logger.info("Test classification report (vs CLEAN labels):")
    test_threshold_report = classification_report_at_thresholds(splits.y_test, test_pred)

    # ---- diagnostics ----
    qh = state.q_hist if variant == "faithful" else state.q1_hist  # the prune/promotion-driving q
    diag = _diagnostics_by_class(state, y_noisy, y_clean)
    actual_rounds = len(evals_result.get("train", {}).get("logloss", []))
    citl_info = {
        "variant": variant,
        "gamma": gamma,
        "recalib_every": recalib_every,
        "warmup_rounds": warmup_rounds,
        "normalize_weights": normalize_weights,
        "calib": "dirty" if calib_dirty else "clean",
        "tau_oracle": tau,
        "n_calib": int(y_calib.shape[0]),
        "n_recalibrations": len(qh),
        "q_first": qh[0] if qh else None,
        "q_mid": qh[len(qh) // 2] if qh else None,
        "q_final": qh[-1] if qh else None,
        "q_min": float(np.min(qh)) if qh else None,
        "q_max": float(np.max(qh)) if qh else None,
        "prune_rate_mean": float(np.mean(state.prune_hist)) if state.prune_hist else 0.0,
        "double_rate_mean": float(np.mean(state.double_hist)) if state.double_hist else 0.0,
        "mean_set_size": float(np.mean(state.meanP_hist)) if state.meanP_hist else 1.0,
        "by_class": diag,
        # val-INDEPENDENT stall stop: we report the full budget; actual rounds trained = R.
        "early_stop": {
            "stalled": bool(state.stalled),
            "stall_round": state.stall_round,
            "actual_rounds": int(actual_rounds),
            "budget": int(num_boost_round),
            "reason": "train-logloss frozen (no-op trees)" if state.stalled else None,
        },
        "wall_seconds": float(time.perf_counter() - t0),
    }
    if variant == "aml":      # Mondrian per-class trajectories (q1 is reported as the main q above)
        q0h = state.q0_hist
        citl_info["q0_first"] = q0h[0] if q0h else None
        citl_info["q0_final"] = q0h[-1] if q0h else None
        citl_info["q1_first"] = qh[0] if qh else None
        citl_info["q1_final"] = qh[-1] if qh else None

    def _f(v):
        return "NA" if v is None else f"{v:.3f}"

    if state.stalled:
        logger.info("[citl:%s] early-stopped at round %d of %d (no-op tail); metadata reports "
                    "the full budget.", variant, state.stall_round, num_boost_round)
    logger.info(
        "[citl:%s] q(%s): first=%s final=%s (min=%s max=%s, %d recalibs); prune_rate=%.4f "
        "double_rate=%.4f mean|P|=%.3f.",
        variant, "q1" if variant == "aml" else "q",
        _f(citl_info["q_first"]), _f(citl_info["q_final"]), _f(citl_info["q_min"]),
        _f(citl_info["q_max"]), citl_info["n_recalibrations"],
        citl_info["prune_rate_mean"], citl_info["double_rate_mean"], citl_info["mean_set_size"],
    )
    if "prune_rate_clean_pos" in diag:
        logger.info(
            "[citl:%s] by TRUE class -- prune_rate clean_POS=%s clean_NEG=%s; mean|P| clean_POS=%s "
            "clean_NEG=%s. (high clean_POS prune => distrusting the rare positives) "
            "test AUCPR=%.4f AUC=%.4f; %.1fs.",
            variant, _f(diag["prune_rate_clean_pos"]), _f(diag["prune_rate_clean_neg"]),
            _f(diag["mean_P_clean_pos"]), _f(diag["mean_P_clean_neg"]),
            test_metrics["aucpr"], test_metrics["auc"], citl_info["wall_seconds"],
        )

    params_effective = {**params, "_citl": citl_info}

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
