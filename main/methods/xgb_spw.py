# main/methods/xgb_spw.py
"""
Baseline 2: XGBoost with the sqrt-dampened `scale_pos_weight` heuristic.

For each scenario:
    p̃ = mean(y_train_noisy)
    scale_pos_weight = sqrt((1 - p̃) / p̃)

The sqrt dampening matches the heuristic in the sens_analysis experiment
(main/sens_analysis_xgb/train.py:261). Using the *noisy* positive rate is
the realistic choice — it's what a practitioner sees when computing the
imbalance ratio from the labels available to them. Consequence: spw
varies across scenarios (more flipped positives → fewer remaining
positives → larger spw, all else equal).
"""

from __future__ import annotations

import numpy as np

from main.methods.common import (
    DEFAULT_XGB_PARAMS,
    SplitData,
    TrainResult,
    run_xgb_method,
)
from utility.logger import get_logger

logger = get_logger(__name__)


NAME = "xgb_spw"
PARAMS = dict(DEFAULT_XGB_PARAMS)


def _compute_scale_pos_weight(y_train_noisy: np.ndarray) -> float:
    pos_rate = float(np.mean(y_train_noisy))
    if pos_rate <= 0.0 or pos_rate >= 1.0:
        logger.warning(
            "Degenerate pos_rate=%.6f — defaulting scale_pos_weight to 1.0.",
            pos_rate,
        )
        return 1.0
    spw_raw = (1.0 - pos_rate) / pos_rate
    return float(np.sqrt(spw_raw))


def train(
    splits: SplitData,
    y_train_noisy: np.ndarray,
    *,
    logger=logger,
) -> TrainResult:
    spw = _compute_scale_pos_weight(y_train_noisy)
    logger.info("[xgb_spw] computed scale_pos_weight=%.4f from noisy train.", spw)
    return run_xgb_method(
        method_name=NAME,
        params_overrides={"scale_pos_weight": spw},
        splits=splits,
        y_train_noisy=y_train_noisy,
    )
