# main/methods/codis_norm.py
"""
Method: CoDis-norm — CoDis with per-round standardised joint loss.

Thin wrapper around `codis.train(..., normalize=True)`. Identical two-booster
cross-update machinery as `codis`, but the cleanliness and discrepancy losses are
z-standardised each round before combining (`L_J = z(L_C) − α·z(L_D)`), so the
strong-but-tiny inter-model discrepancy signal (which ranks the injected flips at
~0.97 AUROC but is ~1e-5 in magnitude — see `main/codis_discrepancy/`) actually
drives selection rather than being overwhelmed by `L_C`'s raw scale.

Registered as its own method so the faithful (`codis`) and adapted (`codis_norm`)
variants are directly comparable across the scenario grid (mirroring
smotenc/smotenc_hybrid, cl/cl_spw, cnlcu/cnlcu_hard). See `main/methods/codis.py`
for the full algorithm.
"""

from __future__ import annotations

import numpy as np

from main.methods import codis as _codis
from main.methods.common import SplitData, TrainResult
from utility.logger import get_logger

logger = get_logger(__name__)


NAME = "codis_norm"


def train(
    splits: SplitData,
    y_train_noisy: np.ndarray,
    *,
    logger=logger,
) -> TrainResult:
    """CoDis with the per-round-standardised joint loss (delegates to codis.train)."""
    return _codis.train(splits, y_train_noisy, logger=logger, normalize=True)
