# main/methods/citl_aml.py
"""
Method: CitL-AML — CitL adapted to the AML extreme-imbalance / false-negative structure.

Thin wrapper around `citl.train(..., variant="aml")`. Identical conformal-in-the-loop
machinery as `citl`, but two targeted changes fix the failure mode that pooled-LAC CitL
exhibits under ~1e3:1 imbalance (see `main/methods/citl.py`):
  * MONDRIAN (class-conditional) calibration: the single pooled threshold q collapses to ~0
    because the ~99.9% confident majority drives the (1-gamma) score quantile to zero, which
    prunes the positive-enriched uncertain band and makes any 1-in-P test unreachable.
    Splitting calibration by observed class gives a negative threshold q0 (tiny) and a
    positive threshold q1 computed only from the hard, under-fit positives (so q1 stays > 0),
    so moderately-confident positives become singletons (kept) instead of being pruned.
  * OBSERVED-POSITIVE weight floor: |P| is floored at 1 on observed positives, so a positive
    is never pruned regardless of calibration.

It fixes positive PRUNING, not the dead up-weighting (|P|=2 is intrinsically unreachable in
binary LAC under imbalance, q0+q1>=1 never holds; only APS would resurrect it, which the
section deliberately declined), and it does NOT relabel -- structural label correction is the
CBS-CitL hybrid's job, not a conformal operation. Registered as its own method so the faithful
(`citl`) and adapted (`citl_aml`) variants are directly comparable across the scenario grid
(mirroring smotenc/smotenc_hybrid, cl/cl_spw, cnlcu/cnlcu_hard, codis/codis_norm, cbs/cbs_aml).
"""

from __future__ import annotations

import numpy as np

from main.methods import citl as _citl
from main.methods.common import SplitData, TrainResult
from utility.logger import get_logger

logger = get_logger(__name__)


NAME = "citl_aml"


def train(
    splits: SplitData,
    y_train_noisy: np.ndarray,
    *,
    logger=logger,
) -> TrainResult:
    """CitL with Mondrian class-conditional calibration + an observed-positive weight floor."""
    return _citl.train(splits, y_train_noisy, logger=logger, variant="aml")
