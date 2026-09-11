# main/methods/common.py
"""
Shared infrastructure for the noise-robustness benchmark.

Holds:
    * NUM_BOOST_ROUND constant (fixed budget; see the methodology plan for why)
    * The XGBoost params dict every baseline starts from
    * Path constants for the methods pipeline output
    * SplitData / TrainResult dataclasses
    * `load_splits`, `build_dmatrices`, `evaluate_split`,
      `classification_report_at_thresholds`, `save_feature_importance`,
      `apply_corruption`, `train_xgboost`
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import xgboost as xgb
from numba import njit, prange
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)

from utility import datasets
from utility.logger import get_logger

logger = get_logger(__name__)


# =========================================================
# CONFIGURATION
# =========================================================

# Fixed boosting budget for every method × scenario. Justification:
# the clean baseline in main/sens_analysis_xgb/train.py converged at
# best_iteration = 1614 under val-based early stopping. 2500 ≈ 1.5 ×
# that — gives noisier scenarios a little extra headroom without
# changing the budget across runs. We do NOT use early stopping during
# benchmark runs: keeps every saved model independent of val labels so
# a future dirty-val sensitivity analysis is a pure rescore.
NUM_BOOST_ROUND = 2500
VERBOSE_EVAL = 100

# Per-dataset fixed budget for the methods pipeline. Elliptic is ~100x smaller
# than hi_small and its boosters converge in a few hundred rounds, so the 2500
# budget is wasteful there → 800. The orchestrator calls
# `set_active_num_boost_round(dataset)` once before training; every method's
# `num_boost_round=None` default resolves to `active_num_boost_round()` (custom
# loops then scale their own schedules, e.g. cnlcu/codis T_k = 5%·budget, off
# the resolved value). Sensitivity harnesses are unaffected — they always pass
# an explicit `num_boost_round`.
ELLIPTIC_NUM_BOOST_ROUND = 800
_active_num_boost_round = NUM_BOOST_ROUND


def set_active_num_boost_round(dataset: str) -> None:
    global _active_num_boost_round
    _active_num_boost_round = (
        ELLIPTIC_NUM_BOOST_ROUND if dataset == datasets.ELLIPTIC else NUM_BOOST_ROUND
    )
    logger.info("Methods fixed budget = %d rounds (dataset=%s).",
                _active_num_boost_round, dataset)


def active_num_boost_round() -> int:
    return _active_num_boost_round

# Default XGBoost params used by both baselines. Methods can override
# `scale_pos_weight` (xgb keeps 1.0; xgb_spw computes from noisy train).
DEFAULT_XGB_PARAMS = {
    "objective":        "binary:logistic",
    "eval_metric":      ["aucpr", "auc", "logloss"],
    "tree_method":      "hist",
    "device":           "cpu",
    "max_depth":        6,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 10,
    "reg_lambda":       1.0,
    "reg_alpha":        0.0,
    "seed":             42,
    "nthread":          -1,
}

# Decision thresholds for the per-threshold classification report.
PREDICTION_THRESHOLDS = [0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1]


# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# hi_small defaults, kept as module constants for the existing single-dataset
# callers (preprocess imports them; harnesses build on PROJECT_ROOT). The
# dataset-aware paths come from `utility.datasets.split_paths(dataset)`.
METHODS_DATA_DIR = datasets.methods_data_dir(datasets.DEFAULT_DATASET)
METHODS_OUTPUT_ROOT = datasets.methods_output_root(datasets.DEFAULT_DATASET)

TRAIN_PATH = METHODS_DATA_DIR / "train.parquet"
VAL_PATH   = METHODS_DATA_DIR / "val.parquet"
TEST_PATH  = METHODS_DATA_DIR / "test.parquet"
METADATA_PATH = METHODS_DATA_DIR / "preprocess_metadata.json"


def scenario_dir(
    method_name: str,
    noise_method: str,
    noise_level: float,
    dataset: str = datasets.DEFAULT_DATASET,
) -> Path:
    """`data/out/<dataset>/methods/<method>/<noise_method>_<level>` (baseline → `baseline/`)."""
    root = datasets.methods_output_root(dataset)
    if noise_method == "NONE":
        return root / method_name / "baseline"
    return root / method_name / f"{noise_method}_{noise_level:.2f}"


# =========================================================
# DATACLASSES
# =========================================================

@dataclass
class SplitData:
    X_train: pd.DataFrame
    y_train: pd.Series   # clean ground truth
    tid_train: np.ndarray

    X_val: pd.DataFrame
    y_val: pd.Series
    tid_val: np.ndarray

    X_test: pd.DataFrame
    y_test: pd.Series
    tid_test: np.ndarray


@dataclass
class TrainResult:
    """Everything a method's `train(...)` returns to the orchestrator."""
    booster: xgb.Booster
    params_effective: dict
    num_boost_round: int
    scale_pos_weight: float
    train_pos_rate_noisy: float

    # Predictions (numpy float arrays aligned with the *input* rows).
    train_pred: np.ndarray
    val_pred: np.ndarray
    test_pred: np.ndarray

    # The noisy labels that were actually shown to the model. Persisted
    # alongside train predictions so we can analyze noise patterns later.
    y_train_noisy: np.ndarray

    # Metrics computed against the clean labels.
    train_metrics: dict = field(default_factory=dict)
    val_metrics:   dict = field(default_factory=dict)
    test_metrics:  dict = field(default_factory=dict)
    test_threshold_report: list = field(default_factory=list)

    # The per-round val/train history (for diagnostics; not used for stopping).
    evals_result: dict = field(default_factory=dict)


# =========================================================
# I/O
# =========================================================

def load_splits(dataset: str = datasets.DEFAULT_DATASET) -> SplitData:
    """Read the three parquet splits produced by `main.methods.preprocess`."""
    start = time.perf_counter()
    paths = datasets.split_paths(dataset)
    train_path, val_path, test_path = paths["train"], paths["val"], paths["test"]
    for p in (train_path, val_path, test_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Expected parquet not found: {p}. "
                f"Run main.methods.preprocess --data {dataset} first."
            )

    def _split(path):
        df = pd.read_parquet(path, engine="pyarrow")
        if "transaction_id" not in df.columns:
            raise RuntimeError(
                f"{path} is missing the `transaction_id` column. "
                "Re-run main.methods.preprocess --force."
            )
        tid = df["transaction_id"].to_numpy(dtype=np.int64)
        y = df["is_laundering"].astype("int8")
        X = df.drop(columns=["transaction_id", "is_laundering"])
        return X, y, tid

    X_train, y_train, tid_train = _split(train_path)
    X_val,   y_val,   tid_val   = _split(val_path)
    X_test,  y_test,  tid_test  = _split(test_path)

    logger.info(
        "Loaded `%s` splits in %.2fs  train=%d  val=%d  test=%d  n_features=%d  "
        "(train pos_rate=%.6f, val pos_rate=%.6f, test pos_rate=%.6f).",
        dataset,
        time.perf_counter() - start,
        len(X_train), len(X_val), len(X_test), X_train.shape[1],
        float(y_train.mean()), float(y_val.mean()), float(y_test.mean()),
    )
    return SplitData(
        X_train=X_train, y_train=y_train, tid_train=tid_train,
        X_val=X_val,     y_val=y_val,     tid_val=tid_val,
        X_test=X_test,   y_test=y_test,   tid_test=tid_test,
    )


# =========================================================
# LABEL CORRUPTION APPLICATION
# =========================================================

def realized_flip_rate(y_noisy, y_clean) -> float:
    """Oracle global noise rate τ = fraction of train labels actually flipped.

    This is the canonical "assumed noise rate" τ for every method that needs
    one (CNLCU's R(t), CoDis's R(t), CBS's per-class quota). Because the
    benchmark *injects* the corruption into the clean IBM ground truth, this
    realized fraction is the exact τ by construction — not an estimate. It is
    the GLOBAL fraction (over all train rows), which is what those selection
    ratios are dimensioned in: NCAR:ε ⇒ τ≈ε, but NAR1/NNAR ε⁺ ⇒ τ ≈ ε⁺·p₊
    (tiny). See `tau_explanation.md` for why oracle-known τ is justified and
    why a fixed τ is not. NONE/baseline ⇒ 0.0.
    """
    yn = np.asarray(y_noisy, dtype=np.int8)
    yc = np.asarray(y_clean, dtype=np.int8)
    return float(np.mean(yn != yc))


def apply_corruption(
    y_train_clean: pd.Series,
    tid_train: np.ndarray,
    conn,
    noise_method: str,
    noise_level: float,
    dataset: str = datasets.DEFAULT_DATASET,
) -> np.ndarray:
    """Return a copy of `y_train_clean` with the bits flipped for every
    transaction_id that appears in `label_corruption` for this scenario.

    NONE / level=0.0 → exact copy (no-op).  Otherwise queries the DB for
    the flip-id set, builds an aligned mask, and XORs the labels.
    """
    y_clean_np = np.asarray(y_train_clean, dtype=np.int8)
    if noise_method == "NONE":
        return y_clean_np.copy()

    start = time.perf_counter()
    with conn.cursor() as cur:
        cur.execute(
            "SELECT transaction_id FROM label_corruption "
            "WHERE noise_method = %s AND noise_level = %s AND dataset = %s",
            (noise_method, float(noise_level), datasets.validate(dataset)),
        )
        flip_ids = np.fromiter(
            (r[0] for r in cur.fetchall()), dtype=np.int64,
        )
    if flip_ids.size == 0:
        logger.warning(
            "[%s @ %.2f] no rows in label_corruption — returning clean labels.",
            noise_method, noise_level,
        )
        return y_clean_np.copy()

    flip_set = set(flip_ids.tolist())
    mask = np.fromiter((int(t) in flip_set for t in tid_train), dtype=bool,
                       count=len(tid_train))
    y_noisy = y_clean_np.copy()
    y_noisy[mask] ^= 1
    n_flipped_actual = int(mask.sum())
    n_pos_to_neg = int((y_clean_np[mask] == 1).sum())
    n_neg_to_pos = int((y_clean_np[mask] == 0).sum())
    logger.info(
        "[%s @ %.2f] applied corruption: %d train labels flipped "
        "(pos→neg: %d, neg→pos: %d, found %d / %d label_corruption ids in tid_train) "
        "in %.2fs.",
        noise_method, noise_level,
        n_flipped_actual, n_pos_to_neg, n_neg_to_pos,
        n_flipped_actual, int(flip_ids.size),
        time.perf_counter() - start,
    )
    return y_noisy


# =========================================================
# SHARED NUMBA KERNELS / MARGIN HELPERS
# =========================================================
# Used by the manual-boosting-loop methods (codis, curvenet, …) that maintain
# their own margins and need per-row gradient / loss every round. Kept here so
# the second consumer (curvenet's probe) reuses one implementation rather than
# importing across method modules. `numba` is already a hard project dependency.

@njit(parallel=True, fastmath=True, cache=True)
def grad_hess_bce(margin, y, hess_min):
    """Fused per-row grad, Hess, BCE loss and probability from the margin.

    One parallel pass: a single exp(-|z|) feeds the stable sigmoid p and the
    stable softplus BCE `loss = log(1+e^z) - y*z`. Returns (grad, hess, loss, p)
    as float32. `margin` is the accumulated log-odds; `y` the (noisy) labels.
    """
    n = margin.shape[0]
    grad = np.empty(n, dtype=np.float32)
    hess = np.empty(n, dtype=np.float32)
    loss = np.empty(n, dtype=np.float32)
    prob = np.empty(n, dtype=np.float32)
    for i in prange(n):
        z = margin[i]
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
        loss[i] = sp - yi * z
        prob[i] = p
    return grad, hess, loss, prob


def zscore(a: np.ndarray) -> np.ndarray:
    """Standardise a 1-D array (mean 0, std 1); constant input -> centred only."""
    mu = a.mean()
    sd = a.std()
    if sd < 1e-12:
        return a - mu
    return (a - mu) / sd


def base_margin_logit(y_noisy, eps: float = 1e-6) -> tuple[float, float]:
    """Clipped base positive rate `p0` and its base margin `logit0 = logit(p0)`.

    The starting margin for a manual boosting loop (every row begins at the
    base score); the per-tree increment subtracts this scalar from an
    `iteration_range=(t, t+1)` margin predict. Returns Python floats; callers
    wrap into float32 arrays (`np.full(n, logit0, dtype=np.float32)`).
    """
    p0 = float(np.mean(y_noisy))
    p0 = min(max(p0, eps), 1.0 - eps)
    logit0 = float(math.log(p0 / (1.0 - p0)))
    return p0, logit0


# =========================================================
# XGBOOST
# =========================================================

def build_dmatrices(X_train, y_train, X_val, y_val, X_test, y_test):
    """QuantileDMatrix with shared binning + native categorical splits."""
    t = time.perf_counter()
    dtrain = xgb.QuantileDMatrix(X_train, label=y_train, enable_categorical=True)
    dval   = xgb.QuantileDMatrix(X_val,   label=y_val,   ref=dtrain, enable_categorical=True)
    dtest  = xgb.QuantileDMatrix(X_test,  label=y_test,  ref=dtrain, enable_categorical=True)
    logger.info(
        "Built QuantileDMatrices in %.2fs  (train n=%d, val n=%d, test n=%d).",
        time.perf_counter() - t, dtrain.num_row(), dval.num_row(), dtest.num_row(),
    )
    return dtrain, dval, dtest


def train_xgboost(
    params: dict,
    dtrain: xgb.QuantileDMatrix,
    dval: xgb.QuantileDMatrix,
    num_boost_round: int | None = None,
    verbose_eval: int = VERBOSE_EVAL,
    obj=None,
    callbacks=None,
    watch_train: bool = True,
):
    """Fixed-budget xgb.train; NO early stopping.

    Val is included in `evals` so its per-round metrics get captured into
    `evals_result["val"]`, but it does not influence the model that gets
    returned (we always keep the booster at iteration `num_boost_round`).

    `watch_train=False` drops dtrain from the watchlist: per-round metrics are
    then computed on val only. Needed when dtrain carries per-row weights that
    make XGBoost's internal auc/aucpr evaluation degenerate (curvenet's
    weighted final train can push the weighted train-side AUC to inf, tripping
    xgboost's `auc <= 1.0` check — dval is unweighted, so the val metrics that
    `compute_optimal_iteration` consumes are unaffected).

    `obj` is an optional custom objective `obj(predt, dtrain) -> (grad, hess)`.
    Methods that reweight or drop rows per boosting round (e.g. cnlcu's
    sample selection) pass one here. Keeping `objective="binary:logistic"`
    in `params` alongside a custom `obj` is deliberate and supported: the
    custom obj overrides gradient/Hessian computation, while the configured
    objective still drives the prediction transform (so `booster.predict`
    returns probabilities) and the built-in `eval_metric` (so aucpr / auc /
    logloss in `evals_result` stay correct). `scale_pos_weight` is NOT
    applied when a custom obj is supplied — the obj owns the gradient.

    `callbacks` is an optional list of `xgb.callback.TrainingCallback` passed
    straight through (e.g. citl's per-round conformal-recalibration callback).

    `num_boost_round=None` resolves to the active per-dataset budget
    (`active_num_boost_round()`; 2500 hi_small / 800 elliptic).
    """
    if num_boost_round is None:
        num_boost_round = active_num_boost_round()
    logger.info(
        "xgb.train: fixed budget %d rounds (no early stopping%s). Params:\n%s",
        num_boost_round, ", custom obj" if obj is not None else "",
        json.dumps(params, indent=2, default=str),
    )
    t = time.perf_counter()
    evals_result: dict = {}
    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        evals=[(dtrain, "train"), (dval, "val")] if watch_train else [(dval, "val")],
        verbose_eval=verbose_eval,
        evals_result=evals_result,
        obj=obj,
        callbacks=callbacks,
    )
    # `train` is absent from evals_result when watch_train=False, so the
    # summary line reports whichever splits were actually watched.
    final = ", ".join(
        f"final {split} AUCPR={evals_result[split]['aucpr'][-1]:.4f}"
        for split in ("train", "val")
        if evals_result.get(split, {}).get("aucpr")
    )
    logger.info(
        "xgb.train done in %.2fs  (%s).",
        time.perf_counter() - t, final or "no watched metrics",
    )
    return booster, evals_result


# =========================================================
# EVALUATION
# =========================================================

def evaluate_split(name: str, booster: xgb.Booster, dmatrix: xgb.QuantileDMatrix, y_true):
    """Score a split: AUC, AUCPR, log_loss. Returns (predictions, metrics)."""
    y_pred = booster.predict(dmatrix)
    auc = roc_auc_score(y_true, y_pred)
    aucpr = average_precision_score(y_true, y_pred)
    ll = log_loss(y_true, y_pred, labels=[0, 1])
    logger.info(
        "[%s]   AUC=%.4f   AUCPR=%.4f   log_loss=%.4f   (n=%d, pos=%d)",
        name, auc, aucpr, ll, len(y_true), int(np.sum(y_true)),
    )
    return y_pred, {"auc": float(auc), "aucpr": float(aucpr), "log_loss": float(ll)}


def classification_report_at_thresholds(y_true, y_pred, thresholds=PREDICTION_THRESHOLDS):
    report = []
    for thr in thresholds:
        y_pred_b = (y_pred >= thr).astype(np.int8)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred_b, labels=[0, 1]).ravel()
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        logger.info(
            "  thr=%.2f  TP=%d FP=%d FN=%d TN=%d  precision=%.4f recall=%.4f F1=%.4f",
            thr, int(tp), int(fp), int(fn), int(tn), prec, rec, f1,
        )
        report.append({
            "threshold": float(thr),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "precision": float(prec), "recall": float(rec), "f1": float(f1),
        })
    return report


# =========================================================
# ARTIFACT SAVERS
# =========================================================

def save_feature_importance(booster: xgb.Booster, output_path: Path):
    gain = booster.get_score(importance_type="gain")
    cover = booster.get_score(importance_type="cover")
    total_cover = booster.get_score(importance_type="total_cover")

    rows = []
    for feat, g in gain.items():
        rows.append({
            "feature": feat,
            "gain": float(g),
            "cover": float(cover.get(feat, 0.0)),
            "total_cover": float(total_cover.get(feat, 0.0)),
        })

    columns = ["feature", "gain", "cover", "total_cover"]
    if rows:
        df = pd.DataFrame(rows, columns=columns).sort_values("gain", ascending=False)
    else:
        # A booster can legitimately contain no splits at all — e.g. the
        # selection-based methods (cnlcu/codis) at extreme noise levels, where
        # R(t) starves the gradient and every tree stays a stump. get_score()
        # then returns {}, so there is nothing to rank. Write the header-only
        # CSV rather than blowing up the scenario after the model was saved.
        logger.warning(
            "Booster has no feature scores (no splits in any tree) — writing "
            "empty feature importance → %s", output_path,
        )
        df = pd.DataFrame(columns=columns)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, float_format="%.6f")
    logger.info("Saved feature importance (%d features) → %s", len(df), output_path)


def save_training_history(evals_result: dict, output_path: Path):
    """Persist the per-round train/val metrics captured by xgb.train.

    `evals_result` is the dict XGBoost fills in during training, shaped like
    `{"train": {"aucpr": [...], "auc": [...], "logloss": [...]}, "val": {...}}`.
    Each metric list has one entry per boosting round. We flatten to a tidy
    CSV with one row per round and columns named `<split>_<metric>`.
    """
    if not evals_result:
        logger.warning("save_training_history: empty evals_result, nothing to write.")
        return

    splits_in_order = [s for s in ("train", "val", "test") if s in evals_result]
    if not splits_in_order:
        logger.warning("save_training_history: no known splits in evals_result; got %s", list(evals_result))
        return

    n_rounds = len(next(iter(evals_result[splits_in_order[0]].values())))
    data: dict[str, list] = {"iteration": list(range(n_rounds))}
    for split in splits_in_order:
        for metric, values in evals_result[split].items():
            # Normalize: XGBoost reports the loss as "logloss"; we keep its name.
            data[f"{split}_{metric}"] = list(values)

    df = pd.DataFrame(data)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, float_format="%.6f")
    logger.info("Saved training history (%d rounds × %d metrics) → %s",
                n_rounds, len(df.columns) - 1, output_path)


def save_training_metadata(payload: dict, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    logger.info("Saved training metadata → %s", output_path)


def save_model(booster: xgb.Booster, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(output_path))
    logger.info("Saved booster → %s", output_path)


# =========================================================
# OPTIMAL-ITERATION HELPER
# =========================================================

def compute_optimal_iteration(
    evals_result: dict,
    metric: str = "aucpr",
    maximize: bool = True,
    split: str = "val",
) -> dict:
    """Find the iteration that maximises `evals_result[split][metric]`.

    Selection is pure argmax — we train to a fixed budget regardless, so
    there is no patience to enforce; we just inspect the trajectory and
    pick the best round post-hoc. `rounds_since_best` is recorded as a
    raw diagnostic so a downstream analysis can decide whether the
    trajectory had plateaued without us baking a threshold into the data.

    Per-split metric values at the best iteration are also returned so
    later analysis doesn't need to re-load `training_history.csv`.
    """
    if split not in evals_result or metric not in evals_result.get(split, {}):
        raise ValueError(
            f"compute_optimal_iteration: missing '{split}/{metric}' in evals_result; "
            f"got splits={list(evals_result)}.",
        )
    arr = np.asarray(evals_result[split][metric], dtype=np.float64)
    n_rounds = len(arr)
    # argmax (argmin) ties resolve to the earliest iteration — the same
    # rule XGBoost uses internally when reporting best_iteration.
    best_iter = int(np.argmax(arr) if maximize else np.argmin(arr))
    best_score = float(arr[best_iter])
    rounds_since_best = n_rounds - 1 - best_iter

    metrics_at_opt: dict[str, dict[str, float]] = {}
    for sp, sp_metrics in evals_result.items():
        metrics_at_opt[sp] = {
            m: float(np.asarray(vals, dtype=np.float64)[best_iter])
            for m, vals in sp_metrics.items()
        }

    return {
        "iteration": best_iter,        # 0-indexed
        "n_trees": best_iter + 1,
        "metric": metric,
        "split": split,
        "maximize": maximize,
        "best_score": best_score,
        "rounds_since_best": rounds_since_best,
        "n_rounds_trained": n_rounds,
        "metrics_at_opt": metrics_at_opt,
    }


# =========================================================
# HIGH-LEVEL HELPER USED BY EACH METHOD
# =========================================================

def run_xgb_method(
    method_name: str,
    params_overrides: dict,
    splits: SplitData,
    y_train_noisy: np.ndarray,
) -> TrainResult:
    """Common train + evaluate body shared between xgb / xgb_spw.

    `params_overrides` must include `scale_pos_weight`. Everything else
    falls back to DEFAULT_XGB_PARAMS. The returned TrainResult has the
    booster, predictions on all three splits, and metrics measured
    against CLEAN labels.
    """
    params = {**DEFAULT_XGB_PARAMS, **params_overrides}
    scale_pos_weight = float(params["scale_pos_weight"])
    train_pos_rate_noisy = float(np.mean(y_train_noisy))
    logger.info(
        "[%s] scale_pos_weight=%.4f  train_pos_rate_noisy=%.6f.",
        method_name, scale_pos_weight, train_pos_rate_noisy,
    )

    # DMatrices use NOISY train labels (the method is supposed to see them).
    dtrain, dval, dtest = build_dmatrices(
        splits.X_train, y_train_noisy,
        splits.X_val,   splits.y_val,
        splits.X_test,  splits.y_test,
    )
    booster, evals_result = train_xgboost(params, dtrain, dval)

    # Evaluate against CLEAN labels everywhere — this is the headline metric.
    train_pred, train_metrics = evaluate_split("train", booster, dtrain, splits.y_train)
    val_pred,   val_metrics   = evaluate_split("val",   booster, dval,   splits.y_val)
    test_pred,  test_metrics  = evaluate_split("test",  booster, dtest,  splits.y_test)

    logger.info("Test classification report (vs CLEAN labels):")
    test_threshold_report = classification_report_at_thresholds(
        splits.y_test, test_pred,
    )

    return TrainResult(
        booster=booster,
        params_effective=params,
        num_boost_round=active_num_boost_round(),
        scale_pos_weight=scale_pos_weight,
        train_pos_rate_noisy=train_pos_rate_noisy,
        train_pred=train_pred,
        val_pred=val_pred,
        test_pred=test_pred,
        y_train_noisy=y_train_noisy,
        train_metrics=train_metrics,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        test_threshold_report=test_threshold_report,
        evals_result=evals_result,
    )
