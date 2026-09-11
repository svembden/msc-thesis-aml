# main/methods/cl.py
"""
Method: Confident Learning (cleanlab) + relabel.

Pipeline:
    1. Cross-validated out-of-fold (OOF) probabilities via TimeSeriesSplit.
       Train.parquet is row-sorted by transaction_timestamp on output of
       `main.methods.preprocess`, so TimeSeriesSplit on row indices
       respects temporal order without needing the timestamp column.
    2. `cleanlab.filter.find_label_issues` flags suspect labels using the
       OOF probabilities (default `confident_learning` filter).
    3. RELABEL the flagged rows (flip 0↔1). Our noise is *injected* binary
       flips with known ground-truth opposite, so flipping is the correct
       correction — pruning would actively destroy recovered fraud under
       NAR1 (hidden positives the model finds in the majority class) and
       under NCAR would shrink an already tiny real-minority pool. The
       cost is asymmetric: cleanlab false positives introduce fresh noise.
       For our setup the upside of recovery outweighs that cost.
    4. Final XGBoost trained on the relabeled labels with the full
       NUM_BOOST_ROUND budget, evaluated against the clean ground truth.

The earliest ~1/(n_splits+1) of train rows (the first temporal block)
gets no OOF prediction from TimeSeriesSplit and is left unflagged —
those rows keep their (possibly noisy) labels and stay in training.

`cl_spw.py` wraps this pipeline with
`scale_pos_weight = sqrt((1 - p_clean) / p_clean)` computed on the
relabeled label distribution.

Diagnostics (OOF coverage, relabeled counts, per-direction flip counts,
pos rate before/after) are stashed in `params_effective["_cl"]` so the
per-scenario training_metadata.json captures what cleanlab did.
"""

from __future__ import annotations

import time

import cleanlab
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit

from main.methods.common import (
    DEFAULT_XGB_PARAMS,
    SplitData,
    TrainResult,
    run_xgb_method,
)
from utility.logger import get_logger

logger = get_logger(__name__)


NAME = "cl"
PARAMS = dict(DEFAULT_XGB_PARAMS)

# CV configuration for the OOF-probability step.
#
# 1000 rounds vs the final 2500 — cleanlab needs reasonable probability
# estimates, not the best possible model. 5-fold CV at 2500 rounds would
# blow the runtime budget (~30h across the scenario grid); 1000 keeps it
# at ~6-10h.
CV_N_SPLITS = 5
CV_NUM_BOOST_ROUND = 1000
CV_VERBOSE_EVAL = 200
RANDOM_STATE = 42


# =========================================================
# CROSS-VALIDATED OOF PROBABILITIES
# =========================================================

def _compute_oof_probs(
    X_train: pd.DataFrame, y_train_noisy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold P(y=1) per training row via TimeSeriesSplit.

    Returns (oof_probs, covered_mask):
        oof_probs    : float32 array of length n_train, NaN where uncovered.
        covered_mask : bool array, True where the row received an OOF
                       prediction (i.e. was in a TimeSeriesSplit test fold).

    TimeSeriesSplit's first test fold begins after the first training
    chunk, so the earliest rows are never in a test fold and remain
    NaN/uncovered. With n_splits=5 the uncovered fraction is ~17%.
    """
    n = len(X_train)
    oof_probs = np.full(n, np.nan, dtype=np.float32)
    tss = TimeSeriesSplit(n_splits=CV_N_SPLITS)
    cv_params = dict(DEFAULT_XGB_PARAMS)

    for fold_i, (train_idx, val_idx) in enumerate(tss.split(np.arange(n))):
        t_fold = time.perf_counter()
        logger.info(
            "[cl] CV fold %d/%d — train n=%d, val n=%d (val rows %d..%d).",
            fold_i + 1, CV_N_SPLITS, len(train_idx), len(val_idx),
            int(val_idx[0]), int(val_idx[-1]),
        )
        # iloc preserves categorical dtype on slices; QuantileDMatrix
        # accepts that as long as enable_categorical=True.
        dtrain = xgb.QuantileDMatrix(
            X_train.iloc[train_idx],
            label=y_train_noisy[train_idx],
            enable_categorical=True,
        )
        dval = xgb.QuantileDMatrix(
            X_train.iloc[val_idx],
            label=y_train_noisy[val_idx],
            ref=dtrain,
            enable_categorical=True,
        )
        booster = xgb.train(
            cv_params,
            dtrain,
            num_boost_round=CV_NUM_BOOST_ROUND,
            evals=[(dtrain, "train"), (dval, "val")],
            verbose_eval=CV_VERBOSE_EVAL,
        )
        oof_probs[val_idx] = booster.predict(dval).astype(np.float32)
        # Release fold state before the next iteration — these matrices
        # are 100s of MB each at full train size.
        del dtrain, dval, booster
        logger.info(
            "[cl] CV fold %d/%d done in %.2fs.",
            fold_i + 1, CV_N_SPLITS, time.perf_counter() - t_fold,
        )

    covered_mask = ~np.isnan(oof_probs)
    return oof_probs, covered_mask


# =========================================================
# CLEANLAB ISSUE DETECTION
# =========================================================

def _find_label_issues(
    y_train_noisy: np.ndarray,
    oof_probs: np.ndarray,
    covered_mask: np.ndarray,
) -> np.ndarray:
    """Boolean mask of length n_train: True where cleanlab flagged the label.

    Uncovered rows (the earliest temporal block — no OOF prediction)
    are False (not flagged), so they stay in training unchanged.
    """
    n = len(y_train_noisy)
    suspect_mask = np.zeros(n, dtype=bool)

    # cleanlab expects pred_probs of shape (n_samples, n_classes) summing
    # to 1 per row. XGBoost binary:logistic returns only P(y=1); construct
    # the second column as 1 - P(y=1).
    p1 = oof_probs[covered_mask].astype(np.float64)
    pred_probs = np.column_stack([1.0 - p1, p1])
    labels = y_train_noisy[covered_mask].astype(np.int64)

    covered_suspect = cleanlab.filter.find_label_issues(
        labels=labels,
        pred_probs=pred_probs,
        filter_by="confident_learning",
        return_indices_ranked_by=None,
    )
    suspect_mask[covered_mask] = np.asarray(covered_suspect, dtype=bool)
    return suspect_mask


# =========================================================
# SHARED CV + RELABEL PIPELINE (reused by cl_spw)
# =========================================================

def _cleanlab_relabel(
    splits: SplitData, y_train_noisy: np.ndarray, *, logger=logger,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Run CV + cleanlab + relabel on `(splits.X_train, y_train_noisy)`.

    Returns
    -------
    y_clean : np.ndarray, same shape/dtype as y_train_noisy
        The noisy labels with cleanlab-flagged bits flipped (0↔1).
    suspect_mask : np.ndarray of bool
        True where cleanlab flagged that row.
    cl_info : dict
        Diagnostics for `params_effective["_cl"]` / training_metadata.json.
    """
    t0 = time.perf_counter()

    n = len(y_train_noisy)
    pos_rate_noisy = float(np.mean(y_train_noisy))
    logger.info(
        "[cl] starting CV+cleanlab pipeline: n_train=%d, pos_rate_noisy=%.6f, "
        "cv_n_splits=%d, cv_num_boost_round=%d.",
        n, pos_rate_noisy, CV_N_SPLITS, CV_NUM_BOOST_ROUND,
    )

    # 1) OOF probabilities via TimeSeriesSplit.
    oof_probs, covered_mask = _compute_oof_probs(splits.X_train, y_train_noisy)
    n_covered = int(covered_mask.sum())
    logger.info(
        "[cl] OOF coverage: %d/%d rows (%.2f%%) — first %d rows uncovered (first temporal block).",
        n_covered, n, 100.0 * n_covered / n, n - n_covered,
    )

    # 2) Cleanlab flags suspect labels among covered rows.
    suspect_mask = _find_label_issues(y_train_noisy, oof_probs, covered_mask)
    n_suspects = int(suspect_mask.sum())

    # 3) Relabel — flip the flagged labels in-place on a copy.
    y_clean = y_train_noisy.copy()
    n_pos_to_neg = int(((y_clean == 1) & suspect_mask).sum())
    n_neg_to_pos = int(((y_clean == 0) & suspect_mask).sum())
    y_clean[suspect_mask] = 1 - y_clean[suspect_mask]
    pos_rate_clean = float(np.mean(y_clean))

    logger.info(
        "[cl] cleanlab flagged %d suspect labels — relabeling (pos→neg=%d, neg→pos=%d). "
        "pos_rate: noisy=%.6f → clean=%.6f.",
        n_suspects, n_pos_to_neg, n_neg_to_pos,
        pos_rate_noisy, pos_rate_clean,
    )

    cl_info = {
        "algorithm": "confident_learning_relabel",
        "n_train_input": n,
        "n_oof_covered": n_covered,
        "n_uncovered_first_block": n - n_covered,
        "n_relabeled": n_suspects,
        "n_pos_to_neg": n_pos_to_neg,
        "n_neg_to_pos": n_neg_to_pos,
        "pos_rate_noisy": pos_rate_noisy,
        "pos_rate_clean": pos_rate_clean,
        "cv_n_splits": CV_N_SPLITS,
        "cv_num_boost_round": CV_NUM_BOOST_ROUND,
        "random_state": RANDOM_STATE,
        "elapsed_seconds": float(time.perf_counter() - t0),
    }
    return y_clean, suspect_mask, cl_info


# =========================================================
# TRAIN
# =========================================================

def train(
    splits: SplitData,
    y_train_noisy: np.ndarray,
    *,
    logger=logger,
) -> TrainResult:
    """CV → cleanlab → relabel → xgb.train on the relabeled labels (spw=1.0).

    Train metrics in the returned TrainResult are computed against
    `splits.y_train` (the clean ground truth) by `run_xgb_method`, so the
    headline AUCPR / AUC / log_loss reflect "how well did the model recover
    the truth?" — not "how well did it fit the (relabeled) labels?".
    `TrainResult.y_train_noisy` is set to the relabeled vector — that's
    the label set the model actually saw during training.
    """
    y_clean, _suspect_mask, cl_info = _cleanlab_relabel(
        splits, y_train_noisy, logger=logger,
    )

    result = run_xgb_method(
        method_name=NAME,
        params_overrides={"scale_pos_weight": 1.0},
        splits=splits,
        y_train_noisy=y_clean,
    )

    # Stash the cleanlab diagnostics so they land in training_metadata.json
    # and method_runs.params via the orchestrator.
    result.params_effective["_cl"] = cl_info
    return result
