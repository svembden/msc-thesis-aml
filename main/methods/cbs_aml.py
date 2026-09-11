# main/methods/cbs_aml.py
"""
Method: CBS-AML — CBS adapted to the AML false-negative structure.

Thin wrapper around `cbs.train(..., variant="aml")`. Identical per-class selection + CSA +
EMA machinery as `cbs`, but the label-correction gate is changed in two ways (see
`main/methods/cbs.py`):
  * a LATE-WINDOW ACM gate (an EMA of the confidence margin, delta=ACM_EMA_DELTA) instead of
    the full-history average — hidden positives under NAR1 stabilise late, so the
    full-history gate of classical CBS vetoes them before they can be recovered;
  * a base-rate-BUDGETED EMA promotion: among the observed-negatives the late gate admits,
    only the top Budg = floor(kappa*|obs pos|) by EMA confidence are promoted toward the
    positive class, with kappa = eps+/(1-eps+) (the oracle positive-flip odds), so the
    relaxed gate cannot inject more spurious positives than there are expected hidden ones.

kappa=0 recovers the within-class behaviour of `cbs`. Registered as its own method so the
faithful (`cbs`) and adapted (`cbs_aml`) variants are directly comparable across the
scenario grid (mirroring smotenc/smotenc_hybrid, cl/cl_spw, cnlcu/cnlcu_hard, codis/codis_norm).
"""

from __future__ import annotations

import numpy as np

from main.methods import cbs as _cbs
from main.methods.common import SplitData, TrainResult
from utility.logger import get_logger

logger = get_logger(__name__)


NAME = "cbs_aml"


def train(
    splits: SplitData,
    y_train_noisy: np.ndarray,
    *,
    logger=logger,
) -> TrainResult:
    """CBS with the late-window ACM gate + budgeted hidden-positive promotion."""
    return _cbs.train(splits, y_train_noisy, logger=logger, variant="aml")
