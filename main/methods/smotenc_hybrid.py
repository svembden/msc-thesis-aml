# main/methods/smotenc_hybrid.py
"""
Method: SMOTENC-hybrid.

Thin wrapper over `main.methods.smotenc` that selects the hybrid config:
    * sampling_strategy = 0.1 (minority grown to ~10% of majority — fewer
      synthetic interpolations, less "interpolation of interpolations")
    * scale_pos_weight = n_majority / n_minority_post_smote
      (≈10:1 on this dataset — corrects the residual class imbalance that
      SMOTE alone no longer addresses at strategy=0.1)

The training implementation lives in `smotenc.train(..., hybrid=True)`.
This module exists so the orchestrator can register it as a distinct
method (separate METHOD_REGISTRY entry, separate folder under
`data/out/methods/smotenc_hybrid/`, separate rows in `method_runs` /
`method_predictions`).

The orchestrator's `--hybrid` flag is syntactic sugar for `--method
smotenc_hybrid`.
"""

from __future__ import annotations

import numpy as np

from main.methods.common import DEFAULT_XGB_PARAMS, SplitData, TrainResult
from main.methods import smotenc as _smotenc

NAME = "smotenc_hybrid"
PARAMS = dict(DEFAULT_XGB_PARAMS)


def train(
    splits: SplitData,
    y_train_noisy: np.ndarray,
    *,
    logger=None,
) -> TrainResult:
    return _smotenc.train(
        splits, y_train_noisy,
        logger=logger if logger is not None else _smotenc.logger,
        hybrid=True,
    )
