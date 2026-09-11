# main/methods/cbs_citl.py
"""
Method: CBS-CitL — CBS class balance + label correction with CitL's conformal signal.

Thin wrapper around `cbs.train(..., variant="citl")`. CBS-CitL is essentially CBS-AML with the
raw-EMA posterior (the quantity least reliable under extreme imbalance) replaced by CitL's
coverage-calibrated conformal prediction set in CBS's three decision stages (see
`main/methods/cbs.py`):
  * SELECTION/weighting -- the hard ACM mask (m in {0} drop) becomes the conformal set size
    m = |P(x)| in {0,1,2}, floored at 1 for observed-positives and promoted rows so a positive
    is never pruned, then scaled by sqrt-spw (un-normalized; the section's formula);
  * the EMA-threshold promotion gate of CBS-AML becomes a CONFORMAL gate -- an observed
    negative is a recovery candidate iff label 1 is in its prediction set (p >= 1 - q), and the
    top Budg = floor(kappa*|obs pos|) by conformal margin (p - (1-q)) are promoted (soft EMA
    target), kappa = eps+/(1-eps+) (oracle), exactly as CBS-AML;
  * q is recalibrated once per CSA segment on the (clean by assumption) calibration set A =
    `splits.y_val`. `main/cbs_citl_dirty_val/` NAR1-corrupts A and re-checks the policy.

Single XGBoost model, no outer loop -- cost ~= CBS. The conformal core reuses
`citl._calibrate_q` / `citl._set_size`. Registered as its own method so the hybrid is directly
comparable to `cbs` (faithful) and `cbs_aml` across the scenario grid.
"""

from __future__ import annotations

import numpy as np

from main.methods import cbs as _cbs
from main.methods.common import SplitData, TrainResult
from utility.logger import get_logger

logger = get_logger(__name__)


NAME = "cbs_citl"


def train(
    splits: SplitData,
    y_train_noisy: np.ndarray,
    *,
    logger=logger,
) -> TrainResult:
    """CBS with conformal weighting + conformal-gated budgeted promotion (clean-A calibration)."""
    return _cbs.train(splits, y_train_noisy, logger=logger, variant="citl")
