# main/methods/xgb.py
"""
Baseline 1: plain XGBoost with `scale_pos_weight = 1.0` for every scenario.

No class re-weighting, no sampling — the model sees the noisy labels
exactly as the corruption process produced them. Serves as the "what
happens if we ignore the imbalance entirely" reference.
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


NAME = "xgb"
PARAMS = dict(DEFAULT_XGB_PARAMS)  # un-tuned defaults, copied locally for clarity


def train(
    splits: SplitData,
    y_train_noisy: np.ndarray,
    *,
    logger=logger,
) -> TrainResult:
    """No spw scaling, no re-sampling — train on the noisy labels as-is."""
    return run_xgb_method(
        method_name=NAME,
        params_overrides={"scale_pos_weight": 1.0},
        splits=splits,
        y_train_noisy=y_train_noisy,
    )
