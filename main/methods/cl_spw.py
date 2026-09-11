# main/methods/cl_spw.py
"""
Method: Confident Learning + sqrt-dampened scale_pos_weight.

Same pipeline as `cl` (CV → cleanlab → relabel → xgb.train), but the
final XGBoost is fit with `scale_pos_weight = sqrt((1 - p_clean) / p_clean)`
where `p_clean = mean(y_clean)` is the pos-rate of the *relabeled* labels.

Why compute spw on the relabeled distribution rather than the original
noisy labels (as `xgb_spw` does):
    The premise of `cl_spw` is "we now have better labels". Computing spw
    from the cleaned distribution gives the *residual* imbalance the model
    still has to handle after cleanlab's correction. Under NAR1 this is
    typically smaller than `xgb_spw`'s value (relabeling recovers
    minority rows); under NCAR it's typically larger (relabeling removes
    false positives from the minority).

Formula shape matches `main.methods.xgb_spw._compute_scale_pos_weight`,
including the degenerate-pos-rate guard.
"""

from __future__ import annotations

import numpy as np

from main.methods import cl as _cl
from main.methods.common import (
    DEFAULT_XGB_PARAMS,
    SplitData,
    TrainResult,
    run_xgb_method,
)
from utility.logger import get_logger

logger = get_logger(__name__)


NAME = "cl_spw"
PARAMS = dict(DEFAULT_XGB_PARAMS)


def _compute_scale_pos_weight(y_clean: np.ndarray) -> float:
    pos_rate = float(np.mean(y_clean))
    if pos_rate <= 0.0 or pos_rate >= 1.0:
        logger.warning(
            "[cl_spw] degenerate pos_rate_clean=%.6f after relabel — "
            "defaulting scale_pos_weight to 1.0.",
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
    """CV → cleanlab → relabel → xgb.train with sqrt-dampened spw on the cleaned labels."""
    y_clean, _suspect_mask, cl_info = _cl._cleanlab_relabel(
        splits, y_train_noisy, logger=logger,
    )

    spw = _compute_scale_pos_weight(y_clean)
    logger.info(
        "[cl_spw] computed scale_pos_weight=%.4f from relabeled labels "
        "(pos_rate_clean=%.6f).",
        spw, cl_info["pos_rate_clean"],
    )

    result = run_xgb_method(
        method_name=NAME,
        params_overrides={"scale_pos_weight": spw},
        splits=splits,
        y_train_noisy=y_clean,
    )

    result.params_effective["_cl"] = cl_info
    return result
