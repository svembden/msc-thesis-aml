# main/methods/rsmote_hybrid.py
"""
Method: RSMOTE-NC-hybrid.

Thin wrapper over `main.methods.rsmote` that selects the hybrid config:
    * sampling_strategy = 0.1 (minority grown to ~10% of majority — far
      fewer synthetic interpolations than full balance, where 99.9% of
      rows would be artificial)
    * scale_pos_weight = n_majority / n_minority_post_rsmote
      (≈10:1 on this dataset — corrects the residual class imbalance that
      partial oversampling no longer addresses at strategy=0.1)

The noise-robust analogue of `smotenc_hybrid`: identical recipe, but the
oversampling is RSMOTE-NC (Gower-distance relative density + noise filter
+ chaotic-level reweighting) rather than plain SMOTE-NC.

The training implementation lives in `rsmote.train(..., hybrid=True)`.
This module exists so the orchestrator can register it as a distinct
method (separate METHOD_REGISTRY entry, separate folder under
`data/out/methods/rsmote_hybrid/`, separate rows in `method_runs` /
`method_predictions`).
"""

from __future__ import annotations

import numpy as np

from main.methods.common import DEFAULT_XGB_PARAMS, SplitData, TrainResult
from main.methods import rsmote as _rsmote

NAME = "rsmote_hybrid"
PARAMS = dict(DEFAULT_XGB_PARAMS)


def train(
    splits: SplitData,
    y_train_noisy: np.ndarray,
    *,
    logger=None,
) -> TrainResult:
    return _rsmote.train(
        splits, y_train_noisy,
        logger=logger if logger is not None else _rsmote.logger,
        hybrid=True,
    )
