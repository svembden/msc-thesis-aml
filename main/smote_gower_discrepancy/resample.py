# main/smote_gower_discrepancy/resample.py
"""
Plain SMOTE-NC resampling under two interchangeable kNN distances.

This is the controlled half of the smote-gower discrepancy diagnostic.
Both the canonical SMOTE-NC Med² metric (Chawla et al. 2002) and the
project-wide Gower metric (the same min-max-L1 + categorical-mismatch used
for the NNAR label-corruption scenarios and for RSMOTE-NC) drive the SAME
uniform SMOTE synthesis here, so any downstream metric difference is
attributable ONLY to the neighbour distance — the empirical test of
whether the distance choice matters for SMOTE-NC on this data.

The synthesis (sentinel NaN handling, continuous interpolation, categorical
neighbour-mode, dtype-aware assembly, NaN snap-back) is a faithful copy of
`utility.custom_smotenc.custom_smotenc_fit_resample` (steps 4-11); only the
kNN distance is swapped:
    * "smotenc" reuses custom_smotenc's dense `_pairwise_smotenc_distance_sq`
      (small minority) or the fused Numba `_smotenc_knn_numba` (large).
    * "gower"   reuses custom_rsmotenc's `_build_gower_arrays` + the fused
      Gower top-k kernel via `_gower_knn`.
Keeping the synthesis identical is the whole point — it isolates the metric.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from utility.custom_rsmotenc import _build_gower_arrays, _gower_knn
from utility.custom_smotenc import (
    _DENSE_KNN_MAX_N,
    _categorical_column_names,
    _compute_neighbour_mode_per_row,
    _pairwise_smotenc_distance_sq,
    _resolve_n_synthetic,
    _smotenc_knn_numba,
)
from utility.logger import get_logger

logger = get_logger(__name__)

DISTANCES = ("smotenc", "gower")


@dataclass
class ResampleResult:
    X_resampled: pd.DataFrame
    y_resampled: np.ndarray
    info: dict


# =========================================================
# DISTANCE-SPECIFIC k-NN
# =========================================================

def _med2_knn_indices(X_min_cont_filled, cat_codes, median_std, k):
    """Canonical SMOTE-NC kNN (Euclidean cont + Med²·mismatch), reused verbatim."""
    if X_min_cont_filled.shape[0] <= _DENSE_KNN_MAX_N:
        dist_sq = _pairwise_smotenc_distance_sq(X_min_cont_filled, cat_codes, median_std)
        np.fill_diagonal(dist_sq, np.inf)
        idx = np.argpartition(dist_sq, kth=k, axis=1)[:, :k]
        del dist_sq
        return idx
    return _smotenc_knn_numba(X_min_cont_filled, cat_codes, median_std, k)


def _gower_knn_indices(X_min, cont_cols, cat_cols, k):
    """Gower kNN over the minority — same metric as label_corruption / RSMOTE-NC.

    Gower partition: categorical = pandas Categorical ∪ boolean; numeric =
    the rest (min-max normalised). Normalisation is over the minority pool,
    which is the set the kNN runs on.
    """
    gower_cat = list(cat_cols) + [
        c for c in cont_cols if pd.api.types.is_bool_dtype(X_min[c].dtype)
    ]
    gower_num = [
        c for c in cont_cols if not pd.api.types.is_bool_dtype(X_min[c].dtype)
    ]
    g_num, g_cat, total_d = _build_gower_arrays(X_min, gower_cat, gower_num)
    _, ki = _gower_knn(
        g_num, g_cat, g_num, g_cat, np.float32(1.0 / total_d), k, exclude_self=True,
    )
    return ki, total_d, len(gower_num), len(gower_cat)


# =========================================================
# RESAMPLE
# =========================================================

def smote_resample(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    distance: str,
    sampling_strategy=1.0,
    k_neighbors: int = 5,
    random_state: int = 42,
    minority_label: int = 1,
) -> ResampleResult:
    """Uniform SMOTE-NC with the chosen kNN `distance` ('smotenc' | 'gower').

    Returns the FULL input `X` concatenated with the synthetic rows (NaN
    preserved on the original block), plus a diagnostics `info` dict.
    """
    if distance not in DISTANCES:
        raise ValueError(f"distance must be one of {DISTANCES}; got {distance!r}.")
    t0 = time.perf_counter()
    y = np.asarray(y)
    minority_mask = (y == minority_label)
    n_minority = int(minority_mask.sum())
    n_majority = int((~minority_mask).sum())
    n_synthetic = _resolve_n_synthetic(sampling_strategy, n_minority, n_majority)

    cat_cols = _categorical_column_names(X)
    cont_cols = [c for c in X.columns if c not in set(cat_cols)]

    info = {
        "distance": distance,
        "n_minority": n_minority,
        "n_majority": n_majority,
        "n_synthetic": int(n_synthetic),
        "k_neighbors": k_neighbors,
        "sampling_strategy": sampling_strategy,
        "random_state": random_state,
    }
    if n_minority < k_neighbors + 1 or n_synthetic == 0:
        info["applied"] = False
        info["reason"] = "too_few_minority" if n_minority < k_neighbors + 1 else "already_balanced"
        return ResampleResult(X, np.asarray(y, dtype=np.int8), info)

    # ---- minority arrays + sentinel-fill (custom_smotenc steps 4-6) ----
    X_min = X.loc[minority_mask].reset_index(drop=True)
    X_min_cont = X_min[cont_cols].to_numpy(dtype=np.float32, copy=True)
    if cat_cols:
        cat_codes = np.column_stack([
            X_min[c].cat.codes.to_numpy() for c in cat_cols
        ]).astype(np.int32, copy=False)
    else:
        cat_codes = np.zeros((n_minority, 0), dtype=np.int32)

    col_mins = np.nanmin(X_min_cont, axis=0)
    col_mins = np.where(np.isnan(col_mins), 0.0, col_mins).astype(np.float32)
    sentinels = (col_mins - 1.0).astype(np.float32)
    X_min_cont_filled = np.where(
        np.isnan(X_min_cont), sentinels[None, :], X_min_cont,
    ).astype(np.float32, copy=False)

    with np.errstate(invalid="ignore"):
        per_col_std = np.nanstd(X_min_cont, axis=0, ddof=0)
    per_col_std = per_col_std[~np.isnan(per_col_std)]
    median_std = float(np.median(per_col_std)) if per_col_std.size else 1.0
    if median_std == 0.0:
        median_std = 1.0

    # ---- kNN: the ONLY thing that differs between the two arms ----
    if distance == "gower":
        knn_indices, total_d, n_gnum, n_gcat = _gower_knn_indices(
            X_min, cont_cols, cat_cols, k_neighbors,
        )
        info.update({"gower_total_d": int(total_d),
                     "gower_n_numeric": n_gnum, "gower_n_categorical": n_gcat})
    else:
        knn_indices = _med2_knn_indices(X_min_cont_filled, cat_codes, median_std, k_neighbors)
        info["median_std"] = median_std

    # ---- synthesis (faithful copy of custom_smotenc steps 8-11) ----
    cat_modes = _compute_neighbour_mode_per_row(cat_codes, knn_indices) if cat_cols else None
    rng = np.random.default_rng(random_state)
    source_idx = rng.integers(0, n_minority, size=n_synthetic, dtype=np.int64)
    neighbour_pick = rng.integers(0, k_neighbors, size=n_synthetic, dtype=np.int64)
    neighbour_idx = knn_indices[source_idx, neighbour_pick]
    lambdas = rng.random(size=n_synthetic, dtype=np.float32)[:, None]

    synth_cont = X_min_cont_filled[source_idx] + lambdas * (
        X_min_cont_filled[neighbour_idx] - X_min_cont_filled[source_idx]
    )
    below = synth_cont < col_mins[None, :]
    n_snapped = int(below.sum())
    if n_snapped:
        synth_cont = np.where(below, np.nan, synth_cont).astype(np.float32, copy=False)
    synth_cat_codes = cat_modes[source_idx] if cat_cols else None

    synth_pieces = {}
    for i, col in enumerate(cont_cols):
        td = X[col].dtype
        cd = synth_cont[:, i]
        if pd.api.types.is_bool_dtype(td):
            synth_pieces[col] = pd.array(cd >= 0.5, dtype=td)
        elif pd.api.types.is_float_dtype(td):
            synth_pieces[col] = pd.Series(cd.astype(td, copy=False))
        elif pd.api.types.is_integer_dtype(td):
            synth_pieces[col] = pd.array(np.rint(cd), dtype=td)
        else:
            synth_pieces[col] = pd.Series(cd)
    if cat_cols:
        for i, col in enumerate(cat_cols):
            synth_pieces[col] = pd.Categorical.from_codes(
                synth_cat_codes[:, i].astype(np.int64, copy=False),
                categories=X[col].cat.categories, ordered=X[col].cat.ordered,
            )
    synth_df = pd.DataFrame(synth_pieces)[X.columns]

    X_res = pd.concat([X, synth_df], axis=0, ignore_index=True, copy=False)
    y_res = np.concatenate([y, np.full(n_synthetic, minority_label, dtype=y.dtype)])

    info["applied"] = True
    info["n_snapped_to_nan"] = n_snapped
    info["elapsed_seconds"] = float(time.perf_counter() - t0)
    logger.info(
        "[smote_resample/%s] %d -> %d rows (minority %d -> %d) in %.2fs.",
        distance, len(X), len(X_res), n_minority, n_minority + n_synthetic,
        info["elapsed_seconds"],
    )
    return ResampleResult(X_res, np.asarray(y_res, dtype=np.int8), info)
