# main/methods/rsmote.py
"""
Method: RSMOTE-NC (Robust SMOTE for Nominal and Continuous features).

The noise-robust counterpart to the plain `smotenc` baseline. Where
SMOTE-NC interpolates uniformly between every observed minority sample,
RSMOTE-NC (Chen et al. 2021, extended to mixed types) first removes
minority *noise seeds*, partitions the survivors by relative density into
a safe interior cluster and a borderline cluster, and reweights synthetic
generation toward the safe seeds — directly targeting the dominant
SMOTE-NC failure mode of amplifying mislabelled minority observations.
The neighbour searches use the same Gower distance employed for the
NNAR-NN / NNAR-P label-corruption scenarios. Algorithm and the
memory/runtime caps are documented in `utility/custom_rsmotenc.py`.

Like `smotenc`, this resamples the NOISY training set and then fits
XGBoost on the oversampled data; val / test are untouched and every
metric is reported against the original CLEAN labels.

Two variants, exactly paralleling `smotenc` / `smotenc_hybrid`:
    `rsmote`         (default): full balance (sampling_strategy=1.0),
                      scale_pos_weight=1.0 — robust oversampling alone
                      carries the imbalance correction.
    `rsmote_hybrid`  (--hybrid): partial oversample (sampling_strategy=0.1)
                      + scale_pos_weight matched to the residual ~10:1
                      imbalance. Generates ~10x fewer synthetic rows than
                      full balance (which leaves 99.9% of rows artificial)
                      while still telling the loss the minority matters.
                      The wrapper lives in `main/methods/rsmote_hybrid.py`.

RSMOTE-NC parameters:
    categorical_features : auto-detected from pandas Categorical dtype.
    sampling_strategy    : 1.0 (full) or 0.1 (hybrid).
    k_neighbors          : 5.
    random_state         : 42.
"""

from __future__ import annotations

import gc

import numpy as np
import xgboost as xgb

from main.methods.common import (
    DEFAULT_XGB_PARAMS,
    SplitData,
    TrainResult,
    active_num_boost_round,
    classification_report_at_thresholds,
    evaluate_split,
    train_xgboost,
)
from utility.custom_rsmotenc import custom_rsmotenc_fit_resample
from utility.logger import get_logger

logger = get_logger(__name__)


NAME = "rsmote"
PARAMS = dict(DEFAULT_XGB_PARAMS)

# Default config: full balance, no extra spw. Hybrid: partial + residual spw.
RSMOTE_SAMPLING_STRATEGY: str | float = 1.0
HYBRID_SAMPLING_STRATEGY: float = 0.1
RSMOTE_K_NEIGHBORS = 5
RSMOTE_RANDOM_STATE = 42


# =========================================================
# RSMOTE-NC APPLICATION
# =========================================================

def _apply_rsmotenc(X, y, *, sampling_strategy, method_label=NAME):
    """Thin wrapper around `utility.custom_rsmotenc.custom_rsmotenc_fit_resample`.

    Returns (X_resampled, y_resampled, info). The custom impl emits its
    own warning and returns the input unchanged when the minority class is
    below `k_neighbors + 1` or fewer than two seeds survive the noise filter.
    """
    n_pos_before = int(np.sum(y))
    logger.info(
        "[%s] dispatching to custom_rsmotenc_fit_resample on %d rows × %d features "
        "(n_minority=%d, n_majority=%d, sampling_strategy=%s, k_neighbors=%d).",
        method_label, len(X), X.shape[1], n_pos_before, len(X) - n_pos_before,
        sampling_strategy, RSMOTE_K_NEIGHBORS,
    )
    result = custom_rsmotenc_fit_resample(
        X, y,
        sampling_strategy=sampling_strategy,
        k_neighbors=RSMOTE_K_NEIGHBORS,
        random_state=RSMOTE_RANDOM_STATE,
        minority_label=1,
    )
    y_res = np.asarray(result.y_resampled, dtype=np.int8)
    return result.X_resampled, y_res, result.info


# =========================================================
# TRAIN
# =========================================================

def train(
    splits: SplitData,
    y_train_noisy: np.ndarray,
    *,
    logger=logger,
    hybrid: bool = False,
) -> TrainResult:
    """Resample the noisy training set with RSMOTE-NC, fit XGBoost on the
    resampled data, and evaluate on the ORIGINAL train / val / test against
    the clean ground-truth labels.

    Two configurations, selected by `hybrid` (mirrors `smotenc`):
        False (default `rsmote`): sampling_strategy=1.0 (full balance),
            scale_pos_weight=1.0 — robust oversampling addresses the
            imbalance, so stacking spw on top would double-count.
        True (`rsmote_hybrid`): sampling_strategy=0.1 (minority grown to
            ~10% of majority), scale_pos_weight = n_majority /
            n_minority_post_rsmote (~10:1) so the loss is correctly
            re-weighted for the residual imbalance after partial oversample.
    """
    method_label = "rsmote_hybrid" if hybrid else NAME
    sampling_strategy = (
        HYBRID_SAMPLING_STRATEGY if hybrid else RSMOTE_SAMPLING_STRATEGY
    )

    # 1) RSMOTE-NC on (X_train, y_train_noisy) → (X_res, y_res).
    X_train_res, y_train_res, rsmote_info = _apply_rsmotenc(
        splits.X_train, y_train_noisy,
        sampling_strategy=sampling_strategy,
        method_label=method_label,
    )

    # 2) DMatrix for training uses the RESAMPLED data.
    dtrain_rsmote = xgb.QuantileDMatrix(
        X_train_res, label=y_train_res, enable_categorical=True,
    )
    train_pos_rate_rsmote = float(np.mean(y_train_res))
    n_train_rsmote = len(X_train_res)
    n_pos_post = int(np.sum(y_train_res))
    n_neg_post = n_train_rsmote - n_pos_post
    del X_train_res, y_train_res
    gc.collect()

    # Val / test relative to the resampled train's binning for consistency.
    dval = xgb.QuantileDMatrix(
        splits.X_val,  label=splits.y_val,
        ref=dtrain_rsmote, enable_categorical=True,
    )
    dtest = xgb.QuantileDMatrix(
        splits.X_test, label=splits.y_test,
        ref=dtrain_rsmote, enable_categorical=True,
    )
    # Separate eval-DMatrix for the ORIGINAL train rows so train
    # predictions/metrics land against the real transaction_ids in
    # `method_predictions`. Labels here are the (pre-RSMOTE) noisy ones.
    dtrain_orig = xgb.QuantileDMatrix(
        splits.X_train, label=y_train_noisy,
        ref=dtrain_rsmote, enable_categorical=True,
    )
    logger.info(
        "Built DMatrices  (train_rsmote n=%d, train_orig n=%d, val n=%d, test n=%d).",
        n_train_rsmote, dtrain_orig.num_row(), dval.num_row(), dtest.num_row(),
    )

    # 3) Train on the resampled matrix. Hybrid uses spw=n_maj/n_min_post to
    #    correct the residual ~10:1 imbalance after partial oversampling;
    #    default uses spw=1.0 since full balance leaves no residual imbalance.
    if hybrid:
        scale_pos_weight = float(n_neg_post / max(n_pos_post, 1))
    else:
        scale_pos_weight = 1.0
    params = {**DEFAULT_XGB_PARAMS, "scale_pos_weight": scale_pos_weight}
    train_pos_rate_noisy = float(np.mean(y_train_noisy))  # pre-RSMOTE — comparable to others
    logger.info(
        "[%s] scale_pos_weight=%.4f  train_pos_rate_noisy=%.6f (pre-RSMOTE)  "
        "train_pos_rate_rsmote=%.6f (post-RSMOTE).",
        method_label, scale_pos_weight, train_pos_rate_noisy, train_pos_rate_rsmote,
    )

    booster, evals_result = train_xgboost(params, dtrain_rsmote, dval)

    # 4) Evaluate against CLEAN labels on ORIGINAL splits.
    train_pred, train_metrics = evaluate_split(
        "train", booster, dtrain_orig, splits.y_train,
    )
    val_pred, val_metrics = evaluate_split(
        "val", booster, dval, splits.y_val,
    )
    test_pred, test_metrics = evaluate_split(
        "test", booster, dtest, splits.y_test,
    )

    logger.info("Test classification report (vs CLEAN labels):")
    test_threshold_report = classification_report_at_thresholds(
        splits.y_test, test_pred,
    )

    # Stash RSMOTE diagnostics so they land in method_runs.params and the
    # per-scenario training_metadata.json.
    params_effective = {
        **params,
        "_rsmote": rsmote_info,
    }

    return TrainResult(
        booster=booster,
        params_effective=params_effective,
        num_boost_round=active_num_boost_round(),
        scale_pos_weight=scale_pos_weight,
        train_pos_rate_noisy=train_pos_rate_noisy,
        # train_pred is aligned with splits.X_train rows (NOT the synthetic
        # samples) — the orchestrator persists it against splits.tid_train.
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
