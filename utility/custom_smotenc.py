# utility/custom_smotenc.py
"""
Custom SMOTENC implementation — minority-only, memory-bounded.

THESIS FRAMING
==============
This module reimplements the SMOTE-NC algorithm of Chawla et al. (2002)
in a form that fits the 16 GB memory budget of the laptop used for this
thesis benchmark. The reference implementation in `imblearn`
(`imblearn.over_sampling.SMOTENC`) allocates a sparse-CSR encoded copy
of the FULL input matrix (continuous features densified into CSR +
one-hot-encoded categoricals) before extracting the minority subset for
the k-nearest-neighbour search. On our ~3.0 M-row × 133-column AML
training split this peaks at ~13 GB and triggers Windows swap thrashing
— runs that should take minutes hung for >9 hours.

The key observation is that SMOTE-NC's kNN search runs **only on the
minority class** (here: ~2.3 K rows). By moving the minority extraction
*before* the encoding step, the kNN distance matrix shrinks from
(3 M × 170) sparse to (2.3 K × 2.3 K) dense float32 (~21 MB).

Reference algorithm (verbatim from Chawla et al. 2002, §6.1 "SMOTE-NC")
---------------------------------------------------------------------
The original paper defines SMOTE-NC by three rules:

  (R1) Distance:
       "For every differing nominal feature between the considered
        feature vector and its potential nearest-neighbor, include the
        median of the standard deviations previously computed, in the
        Euclidean distance computation."

       Worked example from the paper:
           Eucl = sqrt[(4-1)² + (6-2)² + (5-3)² + Med² + Med²]
       i.e. each mismatched nominal feature contributes Med² to the
       SQUARED euclidean distance (where Med = median of per-feature
       standard deviations of the continuous block, computed on the
       minority class).

  (R2) Continuous synthesis: "The continuous features of the new
       synthetic minority class sample are created using the same
       approach of SMOTE as described earlier." → for a source x and a
       randomly chosen neighbour x', synthetic = x + λ·(x' - x),
       λ ~ Uniform(0, 1).

  (R3) Nominal synthesis: "The nominal feature is given the value
       occurring in the majority of the k-nearest neighbors."

  (Constraint) "While our SMOTE approach currently does not handle data
       sets with all nominal features" — SMOTE-NC requires at least one
       continuous feature.

Our implementation
------------------

1. Extract the minority subset `X_min` from the input frame.
2. Sentinel-fill NaN values per continuous column using `col_min - 1`,
   on `X_min` only. (Required because the kNN distance cannot consume
   NaN. The paper assumed NaN-free inputs.)
3. Compute SMOTE-NC pairwise squared distance on `X_min`:
       d²(i, j) = ||x_i^cont - x_j^cont||² + Med² · H(i, j)
   where `H(i, j)` is the count of mismatched categorical columns. This
   is **rule R1 verbatim**. Implemented via the `||a||² + ||b||² - 2 a·b`
   identity so peak memory stays O(n²) rather than O(n² · n_features).
4. kNN per minority row via `argpartition` on the (n, n) distance matrix.
5. Pre-compute, per minority row, the per-categorical mode across its k
   neighbours — **rule R3**.
6. Generate `n_synthetic` synthetic samples vectorised, applying rule R2
   for continuous features and the pre-computed mode for nominals.
7. Snap any synthetic continuous value strictly below the column min back
   to NaN — preserves the missing-value signal for XGBoost on synthetic
   rows whose interpolation landed in the sentinel zone. (Extension to
   the paper; necessary because the original algorithm assumed no NaN.)
8. Concatenate the synthetic rows with the original `X` (original NaN
   intact) and return.

Relationship to `imblearn`'s SMOTENC
-------------------------------------
Current `imblearn` master (≥0.12, confirmed as of 2025) scales the
one-hot-encoded categorical columns by `Med / sqrt(2)` before computing
Euclidean distance. Because each mismatched nominal is OHE'd into two
active bits, the per-mismatch squared contribution is
`2 · (Med/√2)² = Med²` — exactly the paper's formula (R1).

Historically, an older version (introduced in PR #412, Oct 2018) used
`Med / 2` instead, giving `2 · (Med/2)² = Med²/2` — half the paper's
value. That bug was flagged in issue #860 and subsequently corrected.

Our custom implementation computes `Med² · mismatch_count` directly
(no OHE intermediary), which is algebraically identical to the current
imblearn approach but avoids the one-hot encoding of the full input
entirely — which is the primary source of imblearn's ~13 GB peak memory.

Consequence for the validation notebook (`main/testing.ipynb`): because
both implementations now follow the paper's formula, we expect
statistically equivalent synthetic distributions. The notebook runs a
Kolmogorov–Smirnov test per continuous feature and a chi-squared test
per categorical to confirm this. Minor differences remain because (a)
imblearn operates on the full dataset's OHE binning while we operate on
the minority subset only, and (b) random tie-breaking in kNN can differ.

k-NN engine (small vs large minority)
-------------------------------------
For a small minority (the false-negative regimes, ≤ `_DENSE_KNN_MAX_N`)
the dense (n, n) squared-distance matrix is built and argpartitioned —
fastest at that scale. For a large minority (NCAR inflates the observed
minority with flipped negatives, up to ~900 K rows at ε=0.30) a Numba
`@njit(parallel=True)` fused top-k kernel (`_smotenc_knn_kernel`) keeps
only the k smallest per seed via a running insertion sort, so the (n, n)
matrix is never materialised — peak memory is O(n · k), independent of n.
This replaces the earlier random minority subsample: the FULL observed
minority is now used at any size (no subsampling). The kernel is ~2x the
old chunked-BLAS path and produces identical neighbour sets; the O(n²)
runtime is the unavoidable cost of exact kNN (~3.5 h at n=900 K).

Memory budget (vs ~13 GB peak for `imblearn` on the full benchmark split)
-------------------------------------------------------------------------
    distance (dense, small) (2 296, 2 296)    float32   ~21 MB
    kNN top-k (numba, large)(n, 5)            int64    O(n·k), tiny
    synthetic continuous    (n_syn, 129)      float32  ~155 MB @ n_syn=300K
    final X_resampled       (n_in + n_syn,
                             n_features)      float32  ~1.8 GB
    ──────────────────────────────────────────────────────────
    peak                                                ~2 GB

Reference
---------
Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002).
SMOTE: Synthetic Minority Over-sampling Technique. *Journal of
Artificial Intelligence Research*, 16, 321–357. SMOTE-NC: §6.1.
https://www.cs.cmu.edu/afs/cs/project/jair/pub/volume16/chawla02a-html/node15.html
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
import pandas as pd
from numba import njit, prange

from .logger import get_logger

logger = get_logger(__name__)


# =========================================================
# RESULT TYPES
# =========================================================

@dataclass
class CustomSMOTENCResult:
    """Container for the output of `custom_smotenc_fit_resample`."""
    X_resampled: pd.DataFrame
    y_resampled: np.ndarray
    info: dict


# =========================================================
# CORE
# =========================================================

def _categorical_column_names(X: pd.DataFrame) -> List[str]:
    """Return the names of every pandas Categorical column in X (in order)."""
    return [
        col for col in X.columns
        if isinstance(X[col].dtype, pd.CategoricalDtype)
    ]


def _resolve_n_synthetic(
    sampling_strategy,
    n_minority: int,
    n_majority: int,
) -> int:
    """Translate `sampling_strategy` into the number of synthetic samples to draw.

    Mirrors `imblearn.over_sampling.SMOTENC`'s `sampling_strategy` semantics
    for the binary case:
        "auto" / "not majority"   → balance minority count to majority count
        float in (0, 1]           → target_minority = round(ratio * n_majority)
        int                       → target_minority = int(value)
    """
    if isinstance(sampling_strategy, str):
        if sampling_strategy in ("auto", "not majority", "minority", "all"):
            target = n_majority
        else:
            raise ValueError(
                f"Unsupported sampling_strategy string: {sampling_strategy!r}",
            )
    elif isinstance(sampling_strategy, float):
        if not 0.0 < sampling_strategy <= 1.0:
            raise ValueError(
                "Float sampling_strategy must be in (0, 1]; "
                f"got {sampling_strategy}.",
            )
        # Truncation (not rounding) to match imblearn's behaviour — see
        # `imblearn.utils._validation._sampling_strategy_float`.
        target = int(sampling_strategy * n_majority)
    elif isinstance(sampling_strategy, int):
        target = int(sampling_strategy)
    else:
        raise TypeError(
            "sampling_strategy must be str, float, or int; "
            f"got {type(sampling_strategy).__name__}.",
        )
    return max(0, target - n_minority)


def _pairwise_smotenc_distance_sq(
    X_cont_filled: np.ndarray,
    cat_codes: np.ndarray,
    median_std: float,
) -> np.ndarray:
    """Squared SMOTE-NC distance matrix among `n` rows.

    Implements Chawla et al. (2002) §6.1 rule R1 verbatim:
        d²(i, j) = ||cont_i - cont_j||² + Med² · mismatch_count(i, j)

    Computed via the `||a||² + ||b||² - 2 a·b` identity so peak memory
    stays O(n²) instead of O(n² · n_features). Returns an (n, n) float32
    matrix with negative cancellation noise clipped to 0.

    NB: `imblearn.SMOTENC` uses `Med² / 2` here (via Med/2-scaled OHE
    columns) — see module docstring for the deliberate deviation.
    """
    # Continuous: squared euclidean via the dot-product identity.
    sq_norms = np.sum(X_cont_filled.astype(np.float32) ** 2, axis=1)
    cont_sq = (
        sq_norms[:, None]
        + sq_norms[None, :]
        - 2.0 * (X_cont_filled.astype(np.float32) @ X_cont_filled.T.astype(np.float32))
    )
    # Numerical noise can yield tiny negatives on the diagonal / near-zeros.
    np.maximum(cont_sq, 0.0, out=cont_sq)

    # Categorical: accumulate mismatch count column-by-column to keep peak
    # memory at O(n²) rather than O(n² · n_cat).
    n = cat_codes.shape[0]
    mismatches = np.zeros((n, n), dtype=np.float32)
    for ci in range(cat_codes.shape[1]):
        col = cat_codes[:, ci]
        mismatches += (col[:, None] != col[None, :]).astype(np.float32)

    return cont_sq + (median_std ** 2) * mismatches


# Above this minority count the dense (n,n) float32 distance matrix would
# exceed ~3.6 GB; we switch to chunked kNN to keep peak memory bounded.
# (30_000² × 4 bytes ≈ 3.6 GB for the cont_sq matrix plus another ≈3.6 GB
# transient for the mismatch accumulator.)
_DENSE_KNN_MAX_N = 30_000

# Above this minority count the dense (n,n) distance matrix is replaced by
# the fused Numba top-k kernel below — which never materialises (n,n), so
# the FULL observed minority is used at any size (no subsampling). Only
# NCAR (which inflates the observed minority with flipped negatives, up to
# ~900 K rows at ε=0.30) crosses this threshold.

# Seeds per Numba kernel call. Only affects progress-log granularity — the
# fused top-k kernel keeps just (batch, k), so it does NOT bound memory.
_KNN_SEED_BATCH = 4096


@njit(parallel=True, fastmath=True, cache=True)
def _smotenc_knn_kernel(num_s, cat_s, num_r, cat_r, med_sq, k, self_offset):
    """Fused SMOTE-NC k-NN: per seed, the k nearest references by the
    Chawla et al. (2002) squared distance — Σ(cont_i-cont_j)² + Med²·mismatch —
    via a running insertion sort. The (B, N) distance matrix is never
    materialised, so peak memory is O(B * k), independent of N. Reference
    row (self_offset + i) is excluded as self for seed i. Returns the k
    nearest indices (B, k).
    """
    B = num_s.shape[0]
    N = num_r.shape[0]
    Dn = num_s.shape[1]
    Dc = cat_s.shape[1]
    kd = np.full((B, k), np.float32(1e30), dtype=np.float32)
    ki = np.full((B, k), np.int64(-1), dtype=np.int64)
    for i in prange(B):
        self_j = self_offset + i
        for j in range(N):
            if j == self_j:
                continue
            s = np.float32(0.0)
            for f in range(Dn):
                d = num_s[i, f] - num_r[j, f]
                s += d * d
            mm = 0
            for f in range(Dc):
                if cat_s[i, f] != cat_r[j, f]:
                    mm += 1
            s += med_sq * mm
            if s < kd[i, k - 1]:
                p = k - 1
                while p > 0 and kd[i, p - 1] > s:
                    kd[i, p] = kd[i, p - 1]
                    ki[i, p] = ki[i, p - 1]
                    p -= 1
                kd[i, p] = s
                ki[i, p] = j
    return ki


def _smotenc_knn_numba(X_cont_filled, cat_codes, median_std, k_neighbors):
    """Full-minority SMOTE-NC k-NN indices via the fused Numba kernel.

    Peak memory is O(n · k), so the ENTIRE observed minority is used with
    no subsampling regardless of size (NCAR can inflate it to ~900 K). The
    seed loop is batched only for progress logging. Produces the same
    neighbour sets as the dense `_pairwise_smotenc_distance_sq` path.
    """
    n = X_cont_filled.shape[0]
    num = np.ascontiguousarray(X_cont_filled, dtype=np.float32)
    cat = np.ascontiguousarray(cat_codes, dtype=np.int32)
    med_sq = np.float32(float(median_std) ** 2)
    knn = np.empty((n, k_neighbors), dtype=np.int64)

    n_batches = (n + _KNN_SEED_BATCH - 1) // _KNN_SEED_BATCH
    log_every = max(1, n_batches // 10)
    start = time.perf_counter()
    for b, bs in enumerate(range(0, n, _KNN_SEED_BATCH)):
        be = min(bs + _KNN_SEED_BATCH, n)
        knn[bs:be] = _smotenc_knn_kernel(
            num[bs:be], cat[bs:be], num, cat, med_sq, k_neighbors, bs,
        )
        if n_batches > 1 and ((b + 1) % log_every == 0 or b == n_batches - 1):
            logger.info(
                "[custom_smotenc] fused k-NN: %d / %d minority (%.0f%%), elapsed=%.1fs.",
                be, n, 100.0 * be / n, time.perf_counter() - start,
            )
    return knn


def _compute_neighbour_mode_per_row(
    cat_codes: np.ndarray,
    knn_indices: np.ndarray,
) -> np.ndarray:
    """For each row, the per-categorical mode across its k nearest neighbours.

    Matches SMOTENC's synthetic-categorical rule: for each source row and
    each categorical column, pick the value that appears most often among
    the source's k nearest neighbours. Ties are broken by smallest code.
    """
    n_rows, n_cat = cat_codes.shape
    k = knn_indices.shape[1]
    modes = np.empty((n_rows, n_cat), dtype=cat_codes.dtype)
    # k is small (default 5) — bincount in a tight loop beats scipy.stats.mode
    # for these dimensions and avoids the float32 → float64 coercion that
    # scipy can perform.
    for i in range(n_rows):
        nbr = knn_indices[i]  # (k,)
        for c in range(n_cat):
            vals = cat_codes[nbr, c]
            modes[i, c] = np.bincount(vals).argmax()
    return modes


def custom_smotenc_fit_resample(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    sampling_strategy="auto",
    k_neighbors: int = 5,
    random_state: int | None = 42,
    minority_label: int | None = None,
    categorical_features: Sequence[str] | None = None,
) -> CustomSMOTENCResult:
    """Memory-bounded SMOTENC.

    Parameters
    ----------
    X
        Feature frame. Categorical columns must be `pandas.Categorical`
        dtype OR named explicitly via `categorical_features`. Continuous
        columns may contain NaN (sentinel-filled internally for the kNN
        step; original NaN preserved on output).
    y
        Binary label vector aligned with `X`'s rows.
    sampling_strategy
        Same semantics as `imblearn.over_sampling.SMOTENC.sampling_strategy`
        for the binary case (see `_resolve_n_synthetic`).
    k_neighbors
        Number of nearest neighbours used in synthetic-sample generation.
    random_state
        Reproducibility seed.
    minority_label
        Label value treated as minority. If `None`, inferred as the rarer
        class in `y`.
    categorical_features
        Override list of categorical column names. If `None`, all columns
        with `pandas.CategoricalDtype` are used.

    Returns
    -------
    CustomSMOTENCResult
        `.X_resampled` is `X` concatenated with the synthetic rows (NaN
        preserved on the original block). `.y_resampled` includes one
        `minority_label` per synthetic row. `.info` carries diagnostic
        counts.
    """
    t0 = time.perf_counter()
    y = np.asarray(y)

    # ---------- 1. Identify minority class ----------
    if minority_label is None:
        unique, counts = np.unique(y, return_counts=True)
        if len(unique) != 2:
            raise ValueError(
                "custom_smotenc_fit_resample assumes a binary target; "
                f"got classes {unique.tolist()}.",
            )
        minority_label = int(unique[np.argmin(counts)])
    majority_label = int(np.unique(y[y != minority_label])[0])

    minority_mask = (y == minority_label)
    n_minority = int(minority_mask.sum())
    n_majority = int((~minority_mask).sum())

    # ---------- 2. Resolve synthetic count ----------
    n_synthetic = _resolve_n_synthetic(sampling_strategy, n_minority, n_majority)
    info = {
        "applied": False,
        "reason": "ok",
        "algorithm": "custom_smotenc",
        "n_minority_before": n_minority,
        "n_minority_after": n_minority,
        "n_majority_before": n_majority,
        "n_majority_after": n_majority,
        "sampling_strategy": sampling_strategy,
        "k_neighbors": k_neighbors,
        "random_state": random_state,
        "categorical_features": [],
    }
    if n_minority < k_neighbors + 1:
        info["reason"] = "too_few_minority_samples"
        logger.warning(
            "[custom_smotenc] only %d positives — below k_neighbors+1=%d. "
            "Returning input unchanged.",
            n_minority, k_neighbors + 1,
        )
        return CustomSMOTENCResult(X_resampled=X, y_resampled=y, info=info)
    if n_synthetic == 0:
        info["reason"] = "already_balanced"
        logger.info(
            "[custom_smotenc] sampling_strategy %s implies 0 synthetic "
            "samples; returning input unchanged.", sampling_strategy,
        )
        return CustomSMOTENCResult(X_resampled=X, y_resampled=y, info=info)

    # ---------- 3. Column partition ----------
    if categorical_features is None:
        cat_cols = _categorical_column_names(X)
    else:
        cat_cols = list(categorical_features)
    cont_cols = [c for c in X.columns if c not in set(cat_cols)]
    info["categorical_features"] = list(cat_cols)
    # Paper constraint (Chawla 2002 §6.1): "our SMOTE approach currently
    # does not handle data sets with all nominal features". SMOTE-NC's
    # `median_std` is undefined without continuous columns, so we refuse
    # rather than silently fall back to a different algorithm.
    if not cont_cols:
        raise ValueError(
            "custom_smotenc_fit_resample requires at least one continuous "
            "feature (Chawla et al. 2002, SMOTE-NC constraint). Input had "
            f"only {len(cat_cols)} categorical columns.",
        )

    # ---------- 4. Extract minority subset ----------
    # The kNN runs over the ENTIRE observed minority — the fused Numba
    # top-k kernel (step 7) keeps only (n, k), so even NCAR-inflated
    # minorities (~900 K rows) fit without subsampling.
    X_min = X.loc[minority_mask].reset_index(drop=True)
    n_minority_for_knn = n_minority
    info["minority_subsampled"] = False

    X_min_cont = X_min[cont_cols].to_numpy(dtype=np.float32, copy=True)
    if cat_cols:
        cat_codes = np.column_stack([
            X_min[c].cat.codes.to_numpy() for c in cat_cols
        ]).astype(np.int32, copy=False)
    else:
        cat_codes = np.zeros((n_minority_for_knn, 0), dtype=np.int32)

    # ---------- 5. Sentinel-fill continuous NaN ----------
    # col_mins computed on the FULL minority block (ignoring NaN) so that
    # snap-back uses the actual data range, not just the sample at hand.
    col_mins = np.nanmin(X_min_cont, axis=0)
    # Any all-NaN column gets a sentinel of -1 (its col_min is NaN); the
    # snap-back will restore NaN for every row in that column anyway.
    col_mins = np.where(np.isnan(col_mins), 0.0, col_mins).astype(np.float32)
    sentinels = (col_mins - 1.0).astype(np.float32)
    nan_mask = np.isnan(X_min_cont)
    X_min_cont_filled = np.where(nan_mask, sentinels[None, :], X_min_cont).astype(
        np.float32, copy=False,
    )

    # ---------- 6. median_std of continuous features (minority only) ----------
    # Uses nanstd on the ORIGINAL (un-filled) minority data so that sentinel
    # outliers don't inflate the categorical-distance scaling. Falls back to
    # 1.0 when every column is all-NaN (pathological case).
    with np.errstate(invalid="ignore"):
        per_col_std = np.nanstd(X_min_cont, axis=0, ddof=0)
    per_col_std = per_col_std[~np.isnan(per_col_std)]
    median_std = float(np.median(per_col_std)) if per_col_std.size else 1.0
    if median_std == 0.0:
        median_std = 1.0  # avoid zeroing-out the categorical distance term

    # ---------- 7. Pairwise SMOTENC distance + kNN ----------
    # For small minority pools the dense (n, n) float32 distance matrix
    # fits comfortably and is fastest; otherwise the fused Numba top-k
    # kernel keeps only (n, k) so the full minority is used at any size
    # (same neighbour sets, no subsampling). `n` is `n_minority_for_knn`,
    # which always equals `n_minority`.
    if n_minority_for_knn <= _DENSE_KNN_MAX_N:
        dist_sq = _pairwise_smotenc_distance_sq(
            X_min_cont_filled, cat_codes, median_std,
        )
        np.fill_diagonal(dist_sq, np.inf)  # exclude self from k-NN
        # argpartition gives unsorted k smallest — fine for SMOTE since we
        # only need the SET of k nearest, then sample uniformly within them.
        knn_indices = np.argpartition(dist_sq, kth=k_neighbors, axis=1)[:, :k_neighbors]
        del dist_sq
    else:
        logger.info(
            "[custom_smotenc] kNN over %d minority rows > %d; using the fused "
            "Numba top-k kernel (full minority, no subsampling).",
            n_minority_for_knn, _DENSE_KNN_MAX_N,
        )
        knn_indices = _smotenc_knn_numba(
            X_min_cont_filled, cat_codes, median_std, k_neighbors,
        )

    # ---------- 8. Pre-compute categorical modes across each row's neighbours ----------
    if cat_cols:
        cat_modes = _compute_neighbour_mode_per_row(cat_codes, knn_indices)
    else:
        cat_modes = np.zeros((n_minority_for_knn, 0), dtype=np.int32)

    # ---------- 9. Generate synthetic samples (vectorised) ----------
    # source_idx is bounded by n_minority_for_knn — sources are drawn
    # from the (possibly subsampled) kNN pool, not from the full minority.
    rng = np.random.default_rng(random_state)
    source_idx = rng.integers(0, n_minority_for_knn, size=n_synthetic, dtype=np.int64)
    neighbour_pick = rng.integers(0, k_neighbors, size=n_synthetic, dtype=np.int64)
    neighbour_idx = knn_indices[source_idx, neighbour_pick]
    lambdas = rng.random(size=n_synthetic, dtype=np.float32)[:, None]

    src_cont = X_min_cont_filled[source_idx]
    nbr_cont = X_min_cont_filled[neighbour_idx]
    synth_cont = src_cont + lambdas * (nbr_cont - src_cont)
    # Snap back: any value strictly below the col_min came from a
    # sentinel-influenced interpolation — restore NaN so XGBoost handles
    # it via its native missing-value branch.
    below_mask = synth_cont < col_mins[None, :]
    n_snapped = int(below_mask.sum())
    if n_snapped:
        synth_cont = np.where(below_mask, np.nan, synth_cont).astype(
            np.float32, copy=False,
        )
    synth_cat_codes = cat_modes[source_idx] if cat_cols else None

    # ---------- 10. Assemble synthetic DataFrame, preserve dtypes ----------
    # Critical for XGBoost: if the synthetic block's column dtypes don't
    # match X's, `pd.concat` will upcast bool→object (and similar), and
    # XGBoost rejects object-dtype columns. So we coerce each synth column
    # back to the input column's dtype here.
    #
    # Bool columns: SMOTE-NC treats them as continuous (since they're in
    # cont_cols), interpolation produces a value in [0, 1]; threshold at
    # 0.5 to recover bool. Snap-back to NaN can't fire on bool columns
    # because col_min=0 and the interpolation never goes negative.
    # Integer columns: round to nearest int.
    synth_pieces = {}
    for i, col in enumerate(cont_cols):
        target_dtype = X[col].dtype
        col_data = synth_cont[:, i]
        if pd.api.types.is_bool_dtype(target_dtype):
            synth_pieces[col] = pd.array(col_data >= 0.5, dtype=target_dtype)
        elif pd.api.types.is_float_dtype(target_dtype):
            synth_pieces[col] = pd.Series(col_data.astype(target_dtype, copy=False))
        elif pd.api.types.is_integer_dtype(target_dtype):
            # If snap-back produced NaN on an integer column with a non-
            # nullable dtype, this cast will fail loudly — which is the
            # right behaviour (the input contract is violated).
            synth_pieces[col] = pd.array(np.rint(col_data), dtype=target_dtype)
        else:
            # Unknown dtype — keep float32; downstream will surface the issue.
            synth_pieces[col] = pd.Series(col_data)
    if cat_cols:
        for i, col in enumerate(cat_cols):
            synth_pieces[col] = pd.Categorical.from_codes(
                synth_cat_codes[:, i].astype(np.int64, copy=False),
                categories=X[col].cat.categories,
                ordered=X[col].cat.ordered,
            )
    synth_df = pd.DataFrame(synth_pieces)
    # Restore X's column order so downstream code that depends on column
    # position (e.g. DMatrix construction) keeps working.
    synth_df = synth_df[X.columns]

    # ---------- 11. Concatenate with original X ----------
    X_resampled = pd.concat([X, synth_df], axis=0, ignore_index=True, copy=False)
    y_resampled = np.concatenate(
        [y, np.full(n_synthetic, minority_label, dtype=y.dtype)],
    )

    # ---------- 12. Finalise info dict ----------
    info["applied"] = True
    info["n_minority_after"] = n_minority + n_synthetic
    info["n_majority_after"] = n_majority
    info["median_std"] = median_std
    info["n_synthetic"] = int(n_synthetic)
    info["n_snapped_to_nan"] = n_snapped
    elapsed = time.perf_counter() - t0
    info["elapsed_seconds"] = float(elapsed)
    knn_pool_note = (
        f" kNN pool subsampled to {n_minority_for_knn} rows."
        if info.get("minority_subsampled") else ""
    )
    logger.info(
        "[custom_smotenc] resampled %d → %d rows "
        "(minority %d → %d, majority %d → %d) in %.2fs "
        "[median_std=%.4f, snapped=%d/%d synth values to NaN].%s",
        len(X), len(X_resampled), n_minority, n_minority + n_synthetic,
        n_majority, n_majority, elapsed, median_std,
        n_snapped, n_synthetic * len(cont_cols), knn_pool_note,
    )

    return CustomSMOTENCResult(
        X_resampled=X_resampled,
        y_resampled=y_resampled,
        info=info,
    )
