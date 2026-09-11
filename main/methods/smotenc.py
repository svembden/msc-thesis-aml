# main/methods/smotenc.py
"""
Method: SMOTENC (SMOTE for Nominal and Continuous features).

Uses the custom minority-only SMOTENC implementation in
`utility.custom_smotenc` to resample the noisy training set into a
(configurably) balanced one before fitting XGBoost on the oversampled
data. Val / test are unchanged — predictions and metrics are reported
against the original (clean) labels just like the other methods.

Two variants:
    `smotenc`         (default): full balance (sampling_strategy=1.0),
                       scale_pos_weight=1.0. SMOTE alone handles imbalance.
    `smotenc_hybrid`  (--hybrid): partial oversample (sampling_strategy=0.1)
                       + scale_pos_weight tuned to the residual
                       majority/minority ratio after SMOTE (~10:1).
                       Sees fewer synthetic rows (~300K vs ~3M) while
                       still telling the loss the minority class matters
                       more. The hybrid wrapper lives in
                       `main/methods/smotenc_hybrid.py`.

Why the custom implementation: `imblearn.over_sampling.SMOTENC` peaks at
~13 GB on the full 3M-row training split (sparse-CSR-encodes the entire
input including the majority class before extracting the minority for
kNN). On a 16 GB laptop this triggers Windows swap thrashing — runs that
should take minutes hang for >9 hours. The custom version extracts the
minority subset FIRST and runs kNN on the ~2.3K minority rows directly,
dropping peak memory to ~2 GB. Algorithm details and the validation
notebook (`main/testing.ipynb`) are in `utility/custom_smotenc.py`.

SMOTENC parameters:
    categorical_features : auto-detected from pandas Categorical dtype.
    sampling_strategy    : float | str.
        Float → minority size becomes `ratio * n_majority`.
        "auto" → balance to majority count.
    k_neighbors          : int, default 5.
    random_state         : int, default 42.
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
from utility.custom_smotenc import custom_smotenc_fit_resample
from utility.logger import get_logger

logger = get_logger(__name__)


NAME = "smotenc"
PARAMS = dict(DEFAULT_XGB_PARAMS)

# Default config: full balance, no extra spw on top.
SMOTE_SAMPLING_STRATEGY: str | float = 1.0
HYBRID_SAMPLING_STRATEGY: float = 0.1

SMOTE_K_NEIGHBORS = 5
SMOTE_RANDOM_STATE = 42

# Safe-guard: SMOTE requires at least k_neighbors + 1 minority samples to run
MIN_MINORITY_FOR_SMOTE = SMOTE_K_NEIGHBORS + 1


# =========================================================
# SMOTENC APPLICATION
# =========================================================

def _apply_smotenc(X, y, *, sampling_strategy, method_label: str = NAME):
    """Thin wrapper around `utility.custom_smotenc.custom_smotenc_fit_resample`.

    Returns (X_resampled, y_resampled, info) — same contract as before.
    Falls back to *no resampling* if the minority class is below
    `MIN_MINORITY_FOR_SMOTE`; the custom impl emits its own warning in
    that case so we don't duplicate logging.
    """
    n_pos_before = int(np.sum(y))
    logger.info(
        "[%s] dispatching to custom_smotenc_fit_resample on %d rows × %d features "
        "(n_minority=%d, n_majority=%d, sampling_strategy=%s, k_neighbors=%d).",
        method_label, len(X), X.shape[1], n_pos_before, len(X) - n_pos_before,
        sampling_strategy, SMOTE_K_NEIGHBORS,
    )
    result = custom_smotenc_fit_resample(
        X, y,
        sampling_strategy=sampling_strategy,
        k_neighbors=SMOTE_K_NEIGHBORS,
        random_state=SMOTE_RANDOM_STATE,
        minority_label=1,
    )
    # Normalise the label dtype to match prior behaviour (the orchestrator
    # and persistence code assume int8 labels).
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
    """Resample the noisy training set with SMOTENC, fit XGBoost on the
    resampled data, and evaluate on the ORIGINAL train / val / test
    against the clean ground-truth labels.

    Two configurations, selected by `hybrid`:
        False (default `smotenc`): sampling_strategy = SMOTE_SAMPLING_STRATEGY
            (full balance), scale_pos_weight = 1.0. SMOTE alone addresses
            the imbalance; stacking spw on top would double-count.
        True (`smotenc_hybrid`): sampling_strategy = HYBRID_SAMPLING_STRATEGY
            (0.1 — minority grown to ~10% of majority), scale_pos_weight =
            (n_majority / n_minority_post_smote) so the loss is correctly
            re-weighted for the residual imbalance. SMOTE then provides
            interpolated minority neighbourhoods while spw keeps the
            minority class meaningfully weighted in the loss.
    """
    method_label = "smotenc_hybrid" if hybrid else NAME
    sampling_strategy = (
        HYBRID_SAMPLING_STRATEGY if hybrid else SMOTE_SAMPLING_STRATEGY
    )

    # 1) SMOTENC on (X_train, y_train_noisy) → (X_res, y_res).
    X_train_res, y_train_res, smote_info = _apply_smotenc(
        splits.X_train, y_train_noisy,
        sampling_strategy=sampling_strategy,
        method_label=method_label,
    )

    # 2) DMatrix for training uses the RESAMPLED data.
    dtrain_smote = xgb.QuantileDMatrix(
        X_train_res, label=y_train_res, enable_categorical=True,
    )
    # Free the resampled DataFrame/labels — QuantileDMatrix has copied the
    # data into XGBoost's internal histograms. Capture summary stats first
    # so we don't lose them for the log line below.
    train_pos_rate_smote = float(np.mean(y_train_res))
    n_train_smote = len(X_train_res)
    n_pos_post = int(np.sum(y_train_res))
    n_neg_post = n_train_smote - n_pos_post
    del X_train_res, y_train_res
    gc.collect()

    # Build val / test relative to the SMOTE'd train's binning so the
    # quantile bins are consistent.
    dval = xgb.QuantileDMatrix(
        splits.X_val,  label=splits.y_val,
        ref=dtrain_smote, enable_categorical=True,
    )
    dtest = xgb.QuantileDMatrix(
        splits.X_test, label=splits.y_test,
        ref=dtrain_smote, enable_categorical=True,
    )
    # Separate eval-DMatrix for the ORIGINAL train rows so train
    # predictions/metrics correspond to the real transaction_ids that
    # land in `method_predictions`. Labels here are the (pre-SMOTE)
    # noisy ones — the model's loss against them is informative for
    # diagnostics, but headline `train_metrics` is evaluated vs CLEAN.
    dtrain_orig = xgb.QuantileDMatrix(
        splits.X_train, label=y_train_noisy,
        ref=dtrain_smote, enable_categorical=True,
    )
    logger.info(
        "Built DMatrices  (train_smote n=%d, train_orig n=%d, val n=%d, test n=%d).",
        n_train_smote, dtrain_orig.num_row(),
        dval.num_row(), dtest.num_row(),
    )

    # 3) Train on the SMOTE'd matrix. Hybrid uses spw=n_maj/n_min_post to
    #    correct for the residual ~10:1 imbalance after partial oversampling;
    #    default uses spw=1.0 since full balance leaves no residual imbalance.
    if hybrid:
        if n_pos_post <= 0:
            # Degenerate scenario (e.g. elliptic NNAR-P 0.20/0.30 flips ALL train
            # positives): empty minority -> SMOTE adds nothing -> the residual-
            # imbalance ratio is undefined. Mirror xgb_spw's guard: spw is a
            # no-op with zero positive labels anyway, so default to 1.0.
            logger.warning(
                "[%s] Degenerate post-SMOTE positive count=0 — defaulting "
                "scale_pos_weight to 1.0.", method_label)
            scale_pos_weight = 1.0
        else:
            scale_pos_weight = float(n_neg_post / n_pos_post)
    else:
        scale_pos_weight = 1.0
    params = {**DEFAULT_XGB_PARAMS, "scale_pos_weight": scale_pos_weight}
    train_pos_rate_noisy = float(np.mean(y_train_noisy))  # pre-SMOTE — comparable to other methods
    logger.info(
        "[%s] scale_pos_weight=%.4f  train_pos_rate_noisy=%.6f (pre-SMOTE)  "
        "train_pos_rate_smote=%.6f (post-SMOTE).",
        method_label, scale_pos_weight, train_pos_rate_noisy, train_pos_rate_smote,
    )

    booster, evals_result = train_xgboost(params, dtrain_smote, dval)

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

    # Stash SMOTE info into params_effective so it shows up in
    # method_runs.params and the per-scenario training_metadata.json.
    params_effective = {
        **params,
        "_smote": smote_info,
    }

    return TrainResult(
        booster=booster,
        params_effective=params_effective,
        num_boost_round=active_num_boost_round(),
        scale_pos_weight=scale_pos_weight,
        train_pos_rate_noisy=train_pos_rate_noisy,
        # train_pred is aligned with splits.X_train rows (NOT the SMOTE
        # synthetic samples) — the orchestrator persists it against
        # splits.tid_train, which is what `method_predictions` expects.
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
