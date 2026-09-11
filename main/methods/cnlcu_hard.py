# main/methods/cnlcu_hard.py
"""
Method: CNLCU with HARD truncation (CNLCU-H).

Thin wrapper around `cnlcu.train(..., estimator="hard")`. The hard estimator
replaces the soft ψ-influence robust mean with a symmetric trimmed mean over
the loss window (dropping the t_o most extreme losses) and uses the ℓ*_h
confidence bound. See `main/methods/cnlcu.py` for the full algorithm,
hyperparameters, and the XGBoost sample-selection adaptation.

Registered as its own method so CNLCU-S (`cnlcu`) and CNLCU-H (`cnlcu_hard`)
are directly comparable across the scenario grid, mirroring the two-estimator
treatment in Xia et al. (2021).
"""

from __future__ import annotations

import numpy as np

from main.methods import cnlcu as _cnlcu
from main.methods.common import SplitData, TrainResult
from utility.logger import get_logger

logger = get_logger(__name__)


NAME = "cnlcu_hard"
PARAMS = dict(_cnlcu.PARAMS)


def train(
    splits: SplitData,
    y_train_noisy: np.ndarray,
    *,
    logger=logger,
) -> TrainResult:
    """CNLCU with the hard-truncation estimator (delegates to cnlcu.train)."""
    return _cnlcu.train(splits, y_train_noisy, logger=logger, estimator="hard")
