# utility/custom_rsmotenc.py
"""
Custom RSMOTE-NC implementation — robust, memory-bounded, dual-distance.

Neighbour distance is selectable via `distance` (default `"med2"`): the
SMOTE-NC Med² metric (raw Euclidean + median-std categorical penalty),
identical to the `custom_smotenc` sibling, so the two oversamplers differ
ONLY in the robustness machinery and the comparison isolates it; `"gower"`
(min-max-normalised, the older default) is kept for the
`rsmote_gower_discrepancy` ablation and reproducibility. Med² also matches
the reference `RSMOTE.py`'s Euclidean more closely than Gower; the
`smote_gower_discrepancy` experiment found Med² ~0.12 AUCPR better for the
sibling SMOTE-NC on this feature set.

THESIS FRAMING
==============
This module implements RSMOTE (Robust SMOTE) of Chen et al. (2021),
extended to mixed nominal/continuous features (RSMOTE-NC) the same way
Chawla et al. (2002) extend SMOTE to SMOTE-NC. RSMOTE is the
*noise-robust* counterpart to the plain SMOTE-NC baseline in
`utility/custom_smotenc.py`: where SMOTE-NC interpolates uniformly
between every minority sample, RSMOTE first

    1. removes minority *noise seeds* (a positive whose k nearest
       neighbours over the whole training set are ALL majority),
    2. partitions the surviving positives by *relative density* (RD)
       into a "safe" interior cluster and a "borderline" cluster via
       2-means on the 1-D RD vector, and
    3. reweights how many synthetic samples each seed produces by its
       *chaotic level* — the count m_i of majority neighbours — so that
       safe interior seeds are oversampled more heavily than
       boundary-proximate ones.

The reference implementation is https://github.com/syxiaa/RSMOTE
(`RSMOTE.py`). This file follows its algorithm but differs in two
deliberate, documented ways: the distance is Gower (mixed types) rather
than raw Euclidean, and the majority class is subsampled to an adaptive
reference set for tractability.

Reference algorithm (Chen et al. 2021, §3 "RSMOTE")
---------------------------------------------------
For a minority sample x_i with neighbourhood size k:

  - HON_k(x_i): the k nearest *homogeneous* (same-class / minority)
    neighbours.
  - HEN_k(x_i): the k nearest *heterogeneous* (opposite-class /
    majority) neighbours.
  - Relative density:
        RD(x_i) = sum_{x' in HEN_k} d(x_i, x')  /  sum_{x' in HON_k} d(x_i, x')
    Large RD → far from the majority class, deep in the minority
    interior (safe). Small RD → close to the majority (borderline /
    noisy).
  - Noise filter: drop x_i from the minority set P when its k nearest
    neighbours over the FULL training set are all majority
    (m_i == k), yielding the filtered set P'.
  - 2-means on RD(P') → P'_A (safe, larger RD centroid) and
    P'_B (borderline, smaller RD centroid).
  - Chaotic-level weight per seed:
        w_i = (k - m_i) / (k + 1),
    normalised within its cluster so that more synthetic samples are
    drawn near safe seeds (small m_i) and fewer near chaotic ones.
  - The total synthetic budget N_syn is split between the two clusters
    in proportion to cluster size, and within a cluster across seeds in
    proportion to the normalised w_i (N_i = w̄_i · N_cluster). Each
    synthetic sample is a SMOTE interpolation between a seed and one of
    its homogeneous neighbours **drawn from the same cluster** (the
    reference refits the kNN search on each cluster's members).

Extension to RSMOTE-NC (mixed types)
------------------------------------
  (D) Distance. HON_k, HEN_k and the noise count m_i use the selected
      `distance`. Default `"med2"` is the SMOTE-NC metric: raw Euclidean on
      the continuous features (bool included as 0/1) plus Med²·(categorical
      mismatch count), Med² being the squared median of the minority's
      per-feature stds — exactly `custom_smotenc`'s distance, so RSMOTE-NC
      and SMOTE-NC share it. `"gower"` (min-max-normalised |Δ| + 0/1
      categorical mismatch, ÷ feature count; the metric from
      `label_corruption.py` NNAR-NN/NNAR-P) is retained behind the flag.
  (G) Generation. Synthetic continuous features are interpolated as in
      standard SMOTE; synthetic categorical features take the value
      occurring most frequently among the seed's homogeneous neighbours
      (the SMOTE-NC convention). The dtype-aware assembly (bool
      threshold, int round, NaN snap-back, categorical reconstruction)
      mirrors `custom_smotenc.py` exactly, so RSMOTE-NC and SMOTE-NC
      differ ONLY in the neighbour distance and the seed-selection
      weighting.

Distance engine (Numba fused top-k)
-----------------------------------
Gower's numeric term is L1 on normalised features, which has no
matrix-product (BLAS) shortcut. The naive per-feature numpy broadcast is
slow (~0.9 M pairs/s) and materialises a (seeds × reference) block per
feature. We instead use a Numba `@njit(parallel=True)` kernel
(`_gower_knn_kernel`) that, for each seed in parallel, accumulates the
full Gower distance to every reference row in one fused pass and keeps
only the *k smallest* via a running insertion sort. This is ~59x the
numpy baseline AND never materialises the (seeds × reference) matrix —
peak memory is O(seeds × k), independent of the reference size. Memory
is therefore no longer a constraint; the only cost is time
(seeds × reference × features), which is bounded by the caps below.

Relationship to the reference implementation (deliberate deviations)
--------------------------------------------------------------------
  * Distance — the default Med² IS the reference's Euclidean extended to
    mixed types (categorical mismatch penalty), so this is close to the
    reference; `"gower"` is the alternative mixed-type metric behind the flag.
  * Majority subsample — the reference fits `NearestNeighbors` on the
    FULL training set for m_i and on the full majority for HEN_k. On the
    ~3 M-row AML split that is unnecessary: a uniform majority REFERENCE
    subsample adds a roughly uniform upward bias to every seed's HEN
    distance, leaving the *relative* RD ordering (all the 2-means split
    and chaotic-level reweighting consume) intact. The reference size is
    adaptive (see `RSMOTE_HEN_PAIR_BUDGET`): the cheap small-minority
    regimes get a near-full reference, NCAR (large observed minority)
    stays bounded.
  * The reference mixes k and k+1 neighbours between HON (k, self
    included as a 0 distance) and HEN (k+1, no self); we use exactly k
    for both, matching the RD definition in the paper / proposal. The
    per-seed synthetic count N_i = w̄_i · N_cluster follows the proposal;
    the integer rounding uses largest-remainder so Σ N_i = N_cluster.

Caps (the FULL observed minority is always preserved in the output;
only the synthetic rows are interpolations drawn from the capped pool):
  - `RSMOTE_MINORITY_CAP` caps the minority POOL (synthesis seeds + HON
    candidates). Only NCAR (ε·N negatives flip to positive, up to ~900 K
    at ε=0.30) exceeds it; the false-negative regimes are uncapped.
  - The majority REFERENCE is adaptive, scaled to the minority pool.

References
----------
Chen, B., Xia, S., Chen, Z., Wang, B., & Wang, G. (2021). RSMOTE: A
self-adaptive robust SMOTE for imbalanced problems with label noise.
*Information Sciences*, 553, 397-428.
Reference implementation: https://github.com/syxiaa/RSMOTE

Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002).
SMOTE: Synthetic Minority Over-sampling Technique. *JAIR*, 16, 321-357.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from numba import njit, prange
from sklearn.cluster import KMeans

from .custom_smotenc import (
    _categorical_column_names,
    _compute_neighbour_mode_per_row,
    _resolve_n_synthetic,
)
from .logger import get_logger

logger = get_logger(__name__)


# =========================================================
# CONFIGURATION
# =========================================================

# Cap on the minority POOL (synthesis seeds + HON candidates). Its
# quadratic self-distance (n_pool², computed twice — global HON + the
# per-cluster refit) is the dominant cost: ~12 min each at the cap with
# the Numba kernel. Only NCAR (which inflates the observed minority with
# flipped negatives, up to ~900 K at ε=0.30) exceeds it — the
# false-negative regimes have << 200 K observed positives and are uncapped.
RSMOTE_MINORITY_CAP = 200_000

# Adaptive majority REFERENCE for HEN_k and the noise count. The reference
# size is `clamp(RSMOTE_HEN_PAIR_BUDGET / n_pool, MIN, MAX)`, capped at the
# available majority count. Scaling it to the (capped) minority pool keeps
# the seed×reference pair count — hence runtime — roughly constant: the
# cheap small-minority regimes (n_pool ~ 2 K) get a near-full reference
# (~MAX), while NCAR (n_pool ~ 50 K) stays bounded (~MIN). The fused top-k
# kernel makes the reference size irrelevant to memory, so MAX is large
# enough to dispel any subsampling concern for the primary regimes.
RSMOTE_HEN_PAIR_BUDGET = 5_000_000_000
RSMOTE_MAJORITY_REF_MIN = 50_000
RSMOTE_MAJORITY_REF_MAX = 500_000

# Seeds per Numba kernel call. Only affects progress-log granularity and
# responsiveness — the fused top-k kernel stores just (batch, k), so this
# does NOT bound memory.
KNN_SEED_BATCH = 4096


# =========================================================
# RESULT TYPE
# =========================================================

@dataclass
class CustomRSMOTENCResult:
    """Container for the output of `custom_rsmotenc_fit_resample`."""
    X_resampled: pd.DataFrame
    y_resampled: np.ndarray
    info: dict


# =========================================================
# GOWER ARRAY PREP
# =========================================================

def _build_gower_arrays(
    X_pool: pd.DataFrame,
    gower_cat_cols: Sequence[str],
    gower_num_cols: Sequence[str],
):
    """Build Gower-ready numeric + categorical arrays for a row pool.

    Numeric columns are NaN-imputed (per-column median) then min-max
    normalised to [0, 1]; constant columns collapse to 0 (no Gower
    contribution). Categorical/boolean columns become integer codes for
    the 0/1 mismatch term. Normalisation/imputation statistics are
    computed on `X_pool` itself, so when the pool is the concatenation of
    the minority pool and the majority reference the two blocks share one
    common scale (a prerequisite for comparable HON/HEN distances).

    Returns
    -------
    num : (N, n_num) float32 C-contiguous, min-max normalised.
    cat : (N, n_cat) int32 C-contiguous codes.
    total_d : n_num + n_cat — the Gower denominator.
    """
    N = len(X_pool)

    # ---- numeric block ----
    n_num = len(gower_num_cols)
    num = np.zeros((N, n_num), dtype=np.float32)
    for j, col in enumerate(gower_num_cols):
        arr = pd.to_numeric(X_pool[col], errors="coerce").to_numpy(dtype=np.float64)
        nan_mask = ~np.isfinite(arr)
        if nan_mask.any():
            med = np.nanmedian(arr) if not np.isnan(arr).all() else 0.0
            arr = np.where(nan_mask, med, arr)
        a_min = arr.min()
        rng = arr.max() - a_min
        if rng > 0:
            arr = (arr - a_min) / rng
        else:
            arr = np.zeros_like(arr)
        num[:, j] = arr.astype(np.float32, copy=False)

    # ---- categorical block (pandas Categorical via .cat.codes, bool via int) ----
    n_cat = len(gower_cat_cols)
    cat = np.zeros((N, n_cat), dtype=np.int32)
    for j, col in enumerate(gower_cat_cols):
        s = X_pool[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            codes = s.cat.codes.to_numpy()
        else:
            # bool / object — factorise (NaN → -1 sentinel, its own code).
            codes, _ = pd.factorize(s.astype(object), sort=False, use_na_sentinel=True)
        cat[:, j] = codes.astype(np.int32, copy=False)

    total_d = n_num + n_cat
    if total_d == 0:
        raise RuntimeError("No features available for Gower distance.")
    return num, cat, total_d


# =========================================================
# GOWER k-NN  (Numba fused top-k — no (B, N) materialisation)
# =========================================================

@njit(parallel=True, fastmath=True, cache=True)
def _gower_knn_kernel(num_s, cat_s, num_r, cat_r, inv_total_d, k, self_offset):
    """Fused Gower k-NN: per seed, the k smallest distances + indices.

    For each seed (in parallel over `prange`) accumulates the full Gower
    distance to every reference row in one pass and keeps only the k
    smallest via a running insertion sort — the (B, N) matrix is never
    materialised, so peak memory is O(B * k). `self_offset >= 0` excludes
    reference row (self_offset + i) for seed i (self-exclusion when the
    seed batch is a contiguous prefix-aligned sub-block of the reference);
    `self_offset < 0` disables exclusion. Returned distances are sorted
    ascending within each row.
    """
    B = num_s.shape[0]
    N = num_r.shape[0]
    Dn = num_s.shape[1]
    Dc = cat_s.shape[1]
    kd = np.full((B, k), np.float32(1e30), dtype=np.float32)
    ki = np.full((B, k), np.int64(-1), dtype=np.int64)
    for i in prange(B):
        self_j = self_offset + i if self_offset >= 0 else -1
        for j in range(N):
            if j == self_j:
                continue
            s = np.float32(0.0)
            for f in range(Dn):
                s += abs(num_s[i, f] - num_r[j, f])
            for f in range(Dc):
                if cat_s[i, f] != cat_r[j, f]:
                    s += np.float32(1.0)
            s *= inv_total_d
            if s < kd[i, k - 1]:
                p = k - 1
                while p > 0 and kd[i, p - 1] > s:
                    kd[i, p] = kd[i, p - 1]
                    ki[i, p] = ki[i, p - 1]
                    p -= 1
                kd[i, p] = s
                ki[i, p] = j
    return kd, ki


def _gower_knn(num_s, cat_s, num_r, cat_r, inv_total_d, k, *, exclude_self, label=""):
    """Python wrapper: batch the seeds (for progress logging) over the kernel.

    `exclude_self=True` is for the case where the seed array IS the
    reference array (HON / within-cluster) — each batch passes its global
    start as the kernel's `self_offset`. Memory is unaffected by the batch
    size (the kernel keeps only the k smallest per seed).
    """
    B = num_s.shape[0]
    kd = np.empty((B, k), dtype=np.float32)
    ki = np.empty((B, k), dtype=np.int64)
    n_batches = (B + KNN_SEED_BATCH - 1) // KNN_SEED_BATCH
    log_every = max(1, n_batches // 10)
    start = time.perf_counter()
    for b, bs in enumerate(range(0, B, KNN_SEED_BATCH)):
        be = min(bs + KNN_SEED_BATCH, B)
        off = bs if exclude_self else -1
        kd[bs:be], ki[bs:be] = _gower_knn_kernel(
            num_s[bs:be], cat_s[bs:be], num_r, cat_r, inv_total_d, k, off,
        )
        if label and n_batches > 1 and ((b + 1) % log_every == 0 or b == n_batches - 1):
            logger.info(
                "[custom_rsmotenc] %s k-NN: %d / %d seeds (%.0f%%), elapsed=%.1fs.",
                label, be, B, 100.0 * be / B, time.perf_counter() - start,
            )
    return kd, ki


# =========================================================
# Med² (SMOTE-NC) k-NN  (Numba fused top-k — no (B, N) materialisation)
# =========================================================

@njit(parallel=True, fastmath=True, cache=True)
def _med2_knn_kernel(num_s, cat_s, num_r, cat_r, med_sq, k, self_offset):
    """Fused SMOTE-NC (Med²) k-NN: per seed, the k smallest SQUARED distances
    + indices via a running insertion sort. The Chawla et al. (2002) rule,
        d²(i, j) = Σ_f (cont_i,f − cont_j,f)² + Med² · #mismatch(i, j),
    is accumulated in one pass over the reference rows; the (B, N) matrix is
    never materialised, so peak memory is O(B · k). `self_offset >= 0`
    excludes reference row (self_offset + i) for seed i (HON / within-cluster
    self-exclusion); `self_offset < 0` disables it (min→maj HEN). Distances
    are returned SQUARED — the wrapper takes the sqrt for the Euclidean RD.
    """
    B = num_s.shape[0]
    N = num_r.shape[0]
    Dn = num_s.shape[1]
    Dc = cat_s.shape[1]
    kd = np.full((B, k), np.float32(1e30), dtype=np.float32)
    ki = np.full((B, k), np.int64(-1), dtype=np.int64)
    for i in prange(B):
        self_j = self_offset + i if self_offset >= 0 else -1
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
    return kd, ki


def _med2_knn(num_s, cat_s, num_r, cat_r, med_sq, k, *, exclude_self, label=""):
    """Python wrapper: batch the seeds (for progress logging) over the kernel.

    Returns Euclidean distances (sqrt of the kernel's squared output) so the
    RD ratio matches the reference's `NearestNeighbors` Euclidean. Memory is
    unaffected by the batch size (the kernel keeps only the k smallest).
    """
    B = num_s.shape[0]
    kd = np.empty((B, k), dtype=np.float32)
    ki = np.empty((B, k), dtype=np.int64)
    n_batches = (B + KNN_SEED_BATCH - 1) // KNN_SEED_BATCH
    log_every = max(1, n_batches // 10)
    start = time.perf_counter()
    for b, bs in enumerate(range(0, B, KNN_SEED_BATCH)):
        be = min(bs + KNN_SEED_BATCH, B)
        off = bs if exclude_self else -1
        kd[bs:be], ki[bs:be] = _med2_knn_kernel(
            num_s[bs:be], cat_s[bs:be], num_r, cat_r, med_sq, k, off,
        )
        if label and n_batches > 1 and ((b + 1) % log_every == 0 or b == n_batches - 1):
            logger.info(
                "[custom_rsmotenc] %s k-NN (med2): %d / %d seeds (%.0f%%), elapsed=%.1fs.",
                label, be, B, 100.0 * be / B, time.perf_counter() - start,
            )
    np.sqrt(kd, out=kd)   # squared → Euclidean for the RD ratio
    return kd, ki


def _build_med2_arrays(X_pool, gen_cat_cols, gen_cont_cols, n_min_pool):
    """Build Med² (SMOTE-NC) arrays for a row pool.

    Continuous columns are kept RAW (no min-max normalisation) and NaN is
    sentinel-filled with `col_min − 1` over the pool (missing ≈ missing,
    missing ≠ present), exactly the `custom_smotenc` convention; boolean
    columns stay in the continuous (0/1) block. Categorical columns become
    integer codes for the Med²·mismatch term. `median_std` is the median of
    the per-column std of the MINORITY block (first `n_min_pool` rows),
    computed on the raw values before the sentinel-fill — the SMOTE-NC
    categorical-penalty scale.

    Returns
    -------
    num : (N, n_cont) float32 C-contiguous, raw + sentinel-filled.
    cat : (N, n_cat) int32 C-contiguous codes.
    median_std : float — the Med² categorical-mismatch scale.
    """
    N = len(X_pool)

    # ---- continuous block (raw) ----
    n_num = len(gen_cont_cols)
    num = np.empty((N, n_num), dtype=np.float32)
    for j, col in enumerate(gen_cont_cols):
        num[:, j] = pd.to_numeric(X_pool[col], errors="coerce").to_numpy(dtype=np.float32)

    # median_std over the MINORITY block, raw values (nanstd), pre-fill.
    with np.errstate(invalid="ignore"):
        per_col_std = np.nanstd(num[:n_min_pool], axis=0, ddof=0)
    per_col_std = per_col_std[~np.isnan(per_col_std)]
    median_std = float(np.median(per_col_std)) if per_col_std.size else 1.0
    if median_std == 0.0:
        median_std = 1.0  # avoid zeroing-out the categorical distance term

    # sentinel-fill NaN with (col_min − 1) over the pool.
    col_min = np.nanmin(num, axis=0)
    col_min = np.where(np.isnan(col_min), 0.0, col_min).astype(np.float32)
    sentinels = (col_min - 1.0).astype(np.float32)
    nan_mask = np.isnan(num)
    if nan_mask.any():
        num = np.where(nan_mask, sentinels[None, :], num).astype(np.float32, copy=False)

    # ---- categorical block (pandas Categorical via .cat.codes, bool via int) ----
    n_cat = len(gen_cat_cols)
    cat = np.zeros((N, n_cat), dtype=np.int32)
    for j, col in enumerate(gen_cat_cols):
        s = X_pool[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            codes = s.cat.codes.to_numpy()
        else:
            codes, _ = pd.factorize(s.astype(object), sort=False, use_na_sentinel=True)
        cat[:, j] = codes.astype(np.int32, copy=False)

    if n_num == 0:
        raise RuntimeError("No continuous features available for Med² distance.")
    return np.ascontiguousarray(num), cat, median_std


# =========================================================
# DISTANCE-AGNOSTIC RD / NOISE / WITHIN-CLUSTER
# =========================================================

def _compute_rd_and_noise(knn_fn, num_min, cat_min, num_maj, cat_maj, k_neighbors):
    """Per minority seed: relative density RD and the majority count m_i.

      - RD = (sum of k nearest HEN distances) / (sum of k nearest HON
        distances), HON over the whole minority pool (self excluded), HEN
        over the majority reference. Guarded to +inf when the HON sum is 0.
      - m_i: among the k nearest neighbours over the COMBINED minority pool
        + majority reference, how many are majority. m_i == k flags a noise
        seed; (k - m_i) drives the chaotic-level weight.

    `knn_fn(seeds_num, seeds_cat, ref_num, ref_cat, k, *, exclude_self, label)
    -> (kd, ki)` carries the chosen distance (Gower or Med²); HON and HEN
    distances are on a common scale (same metric), so the combined m_i
    ranking is well defined.

    Returns (rd (n,) float32, m (n,) int32).
    """
    hon_d, _ = knn_fn(num_min, cat_min, num_min, cat_min, k_neighbors,
                      exclude_self=True, label="RD/HON")
    hen_d, _ = knn_fn(num_min, cat_min, num_maj, cat_maj, k_neighbors,
                      exclude_self=False, label="RD/HEN")

    rd_denom = hon_d.sum(axis=1)
    rd_numer = hen_d.sum(axis=1)
    rd = np.where(rd_denom > 0.0, rd_numer / np.maximum(rd_denom, 1e-12), np.inf).astype(np.float32)

    # m_i: k nearest over the combined HON ∪ HEN candidate distances.
    combined = np.concatenate([hon_d, hen_d], axis=1)        # (n, 2k)
    is_maj = np.concatenate(
        [np.zeros((len(hon_d), k_neighbors), dtype=np.int32),
         np.ones((len(hen_d), k_neighbors), dtype=np.int32)],
        axis=1,
    )
    order = np.argpartition(combined, kth=k_neighbors, axis=1)[:, :k_neighbors]
    m_count = np.take_along_axis(is_maj, order, axis=1).sum(axis=1).astype(np.int32)
    return rd, m_count


def _within_cluster_hon(knn_fn, num_sub, cat_sub, k_neighbors):
    """k-NN within one cluster (self excluded) → (m, k_eff) local indices.

    `k_eff = min(k, m - 1)` shrinks the neighbourhood for clusters smaller
    than k + 1 (matching the reference's `min(len-1, k)`).
    """
    m = num_sub.shape[0]
    k_eff = min(k_neighbors, m - 1)
    _, ki = knn_fn(num_sub, cat_sub, num_sub, cat_sub, k_eff, exclude_self=True, label="")
    return ki, k_eff


def _two_means_partition(rd_values, random_state):
    """2-means on the 1-D RD vector → (labels, safe_cluster_id).

    The safe cluster (P'_A) is the one with the larger RD centroid (deeper
    minority interior). Falls back to a single cluster when there are
    fewer than two distinct RD values. +inf RD entries (HON sum 0) are
    clipped to twice the finite maximum so KMeans stays finite while
    keeping them in the high-RD (safe) tail.
    """
    finite = rd_values[np.isfinite(rd_values)]
    fill = (finite.max() * 2.0) if finite.size else 1.0
    rd_clip = np.where(np.isfinite(rd_values), rd_values, fill).astype(np.float64)

    if len(rd_clip) < 2 or np.unique(rd_clip).size < 2:
        return np.zeros(len(rd_clip), dtype=np.int32), 0

    km = KMeans(n_clusters=2, n_init=10, random_state=random_state)
    labels = km.fit_predict(rd_clip.reshape(-1, 1)).astype(np.int32)
    centres = km.cluster_centers_.ravel()
    safe_cluster = int(np.argmax(centres))
    return labels, safe_cluster


# =========================================================
# PUBLIC ENTRYPOINT
# =========================================================

def custom_rsmotenc_fit_resample(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    sampling_strategy="auto",
    k_neighbors: int = 5,
    random_state: int | None = 42,
    minority_label: int | None = None,
    categorical_features: Sequence[str] | None = None,
    distance: str = "med2",
) -> CustomRSMOTENCResult:
    """Memory-bounded RSMOTE-NC (robust SMOTE for mixed-type data).

    Parameters
    ----------
    X
        Feature frame. Categorical columns must be `pandas.Categorical`
        dtype OR named via `categorical_features`. Boolean columns are
        treated as categorical (0/1 mismatch) for the Gower distance but
        interpolated as continuous during generation, matching the
        SMOTE-NC convention. Continuous columns may contain NaN.
    y
        Binary label vector aligned with `X`'s rows.
    sampling_strategy
        Same semantics as `custom_smotenc` (`_resolve_n_synthetic`): the
        TOTAL synthetic budget N_syn, here distributed across the
        RD-based clusters and chaotic-level weights rather than uniformly.
    k_neighbors
        Neighbourhood size for HON_k / HEN_k / the noise count.
    random_state
        Reproducibility seed (subsampling, 2-means, synthesis draws).
    minority_label
        Label value treated as minority. Inferred as the rarer class when
        `None`.
    categorical_features
        Override list of categorical column names. Defaults to every
        `pandas.CategoricalDtype` column.
    distance
        Neighbour metric for HON/HEN, the noise count and within-cluster
        synthesis: `"med2"` (default) is the SMOTE-NC distance (raw Euclidean
        on continuous + median-std categorical penalty), identical to the
        `custom_smotenc` sibling — so SMOTE-NC and RSMOTE-NC differ ONLY in
        the robustness machinery, and matching the reference `RSMOTE.py`'s
        Euclidean. `"gower"` is the min-max-normalised mixed-type distance
        (kept for the `rsmote_gower_discrepancy` comparison and reproducibility).

    Returns
    -------
    CustomRSMOTENCResult
        `.X_resampled` is the FULL input `X` (uncapped, NaN preserved)
        concatenated with the RSMOTE synthetic rows; `.y_resampled`
        carries one `minority_label` per synthetic row; `.info` holds
        diagnostics (noise-filter count, cluster sizes, caps applied).
    """
    t0 = time.perf_counter()
    y = np.asarray(y)
    rng = np.random.default_rng(random_state)

    # ---------- 1. minority / majority ----------
    if minority_label is None:
        unique, counts = np.unique(y, return_counts=True)
        if len(unique) != 2:
            raise ValueError(
                "custom_rsmotenc_fit_resample assumes a binary target; "
                f"got classes {unique.tolist()}.",
            )
        minority_label = int(unique[np.argmin(counts)])
    minority_mask = (y == minority_label)
    n_minority = int(minority_mask.sum())
    n_majority = int((~minority_mask).sum())

    n_synthetic = _resolve_n_synthetic(sampling_strategy, n_minority, n_majority)
    info = {
        "applied": False,
        "reason": "ok",
        "algorithm": "custom_rsmotenc",
        "n_minority_before": n_minority,
        "n_minority_after": n_minority,
        "n_majority_before": n_majority,
        "n_majority_after": n_majority,
        "sampling_strategy": sampling_strategy,
        "k_neighbors": k_neighbors,
        "random_state": random_state,
    }
    if n_minority < k_neighbors + 1:
        info["reason"] = "too_few_minority_samples"
        logger.warning(
            "[custom_rsmotenc] only %d positives - below k_neighbors+1=%d. "
            "Returning input unchanged.", n_minority, k_neighbors + 1,
        )
        return CustomRSMOTENCResult(X_resampled=X, y_resampled=y, info=info)
    if n_synthetic == 0:
        info["reason"] = "already_balanced"
        logger.info(
            "[custom_rsmotenc] sampling_strategy %s implies 0 synthetic samples; "
            "returning input unchanged.", sampling_strategy,
        )
        return CustomRSMOTENCResult(X_resampled=X, y_resampled=y, info=info)

    # ---------- 2. column partitions ----------
    # Generation partition (SMOTE-NC convention): categorical = pandas
    # Categorical only; everything else (incl. bool) is interpolated.
    if categorical_features is None:
        gen_cat_cols = _categorical_column_names(X)
    else:
        gen_cat_cols = list(categorical_features)
    gen_cont_cols = [c for c in X.columns if c not in set(gen_cat_cols)]
    if not gen_cont_cols:
        raise ValueError(
            "custom_rsmotenc_fit_resample requires at least one continuous "
            "feature for SMOTE interpolation.",
        )
    if distance not in ("med2", "gower"):
        raise ValueError(f"distance must be 'med2' or 'gower'; got {distance!r}.")
    info["distance"] = distance

    # ---------- 3. minority pool (capped) + adaptive majority reference ----------
    min_idx_all = np.where(minority_mask)[0]
    maj_idx_all = np.where(~minority_mask)[0]

    if n_minority > RSMOTE_MINORITY_CAP:
        pool_sel = np.sort(rng.choice(n_minority, size=RSMOTE_MINORITY_CAP, replace=False))
        pool_rows = min_idx_all[pool_sel]
        info["minority_subsampled"] = True
    else:
        pool_rows = min_idx_all
        info["minority_subsampled"] = False
    n_pool = len(pool_rows)
    info["minority_pool_size"] = int(n_pool)

    # Reference size scaled to the pool so seed×reference (runtime) is bounded.
    ref_target = min(
        n_majority, RSMOTE_MAJORITY_REF_MAX,
        max(RSMOTE_MAJORITY_REF_MIN, RSMOTE_HEN_PAIR_BUDGET // n_pool),
    )
    if n_majority > ref_target:
        ref_sel = np.sort(rng.choice(n_majority, size=ref_target, replace=False))
        ref_rows = maj_idx_all[ref_sel]
        info["majority_subsampled"] = True
    else:
        ref_rows = maj_idx_all
        info["majority_subsampled"] = False
    info["majority_ref_size"] = int(len(ref_rows))

    X_min_pool = X.iloc[pool_rows].reset_index(drop=True)
    X_maj_ref = X.iloc[ref_rows].reset_index(drop=True)

    logger.info(
        "[custom_rsmotenc] pool=%d minority seeds (cap=%d, subsampled=%s), "
        "ref=%d majority rows (adaptive, subsampled=%s).",
        n_pool, RSMOTE_MINORITY_CAP, info["minority_subsampled"],
        len(ref_rows), info["majority_subsampled"],
    )

    # ---------- 4. distance arrays on a shared scale + bound knn_fn ----------
    # Both blocks are built on the concat so HON (min→min) and HEN (min→maj)
    # distances share one scale. `knn_fn` hides the metric from the RD /
    # noise / within-cluster code below.
    X_concat = pd.concat([X_min_pool, X_maj_ref], axis=0, ignore_index=True)
    if distance == "med2":
        # SMOTE-NC distance (identical to custom_smotenc): raw continuous incl.
        # bool, the Categoricals as the mismatch term, Med² = median_std².
        num_all, cat_all, median_std = _build_med2_arrays(
            X_concat, gen_cat_cols, gen_cont_cols, n_pool,
        )
        med_sq = np.float32(float(median_std) ** 2)

        def knn_fn(ns, cs, nr, cr, k, *, exclude_self, label=""):
            return _med2_knn(ns, cs, nr, cr, med_sq, k,
                             exclude_self=exclude_self, label=label)

        info["median_std"] = median_std
        info["n_med2_numeric"] = len(gen_cont_cols)
        info["n_med2_categorical"] = len(gen_cat_cols)
    else:
        # Gower: min-max-normalised numeric + 0/1 categorical (bool→categorical),
        # the same metric as the NNAR label corruption.
        gower_cat_cols = list(gen_cat_cols) + [
            c for c in gen_cont_cols if pd.api.types.is_bool_dtype(X[c].dtype)
        ]
        gower_num_cols = [
            c for c in gen_cont_cols if not pd.api.types.is_bool_dtype(X[c].dtype)
        ]
        num_all, cat_all, total_d = _build_gower_arrays(
            X_concat, gower_cat_cols, gower_num_cols,
        )
        inv_total_d = np.float32(1.0 / total_d)

        def knn_fn(ns, cs, nr, cr, k, *, exclude_self, label=""):
            return _gower_knn(ns, cs, nr, cr, inv_total_d, k,
                              exclude_self=exclude_self, label=label)

        info["total_d"] = int(total_d)
        info["n_gower_numeric"] = len(gower_num_cols)
        info["n_gower_categorical"] = len(gower_cat_cols)

    # Contiguous per-class blocks for the Numba kernel.
    num_min = np.ascontiguousarray(num_all[:n_pool])
    cat_min = np.ascontiguousarray(cat_all[:n_pool])
    num_maj = np.ascontiguousarray(num_all[n_pool:])
    cat_maj = np.ascontiguousarray(cat_all[n_pool:])

    # ---------- 5. RD / noise count (global HON, majority-ref HEN) ----------
    rd, m_count = _compute_rd_and_noise(
        knn_fn, num_min, cat_min, num_maj, cat_maj, k_neighbors,
    )

    # ---------- 6. noise filter ----------
    noise_mask = (m_count == k_neighbors)   # all k nearest are majority
    keep = np.where(~noise_mask)[0]
    info["n_noise_filtered"] = int(noise_mask.sum())
    if keep.size < 2:
        info["reason"] = "too_few_minority_after_noise_filter"
        logger.warning(
            "[custom_rsmotenc] only %d minority seed(s) survived the noise filter "
            "(need >= 2 to interpolate) - returning input unchanged.", int(keep.size),
        )
        return CustomRSMOTENCResult(X_resampled=X, y_resampled=y, info=info)

    # ---------- 7. 2-means RD partition (safe vs borderline) ----------
    labels_pp, safe_cluster = _two_means_partition(rd[keep], random_state)
    clusters = {int(c): keep[labels_pp == c] for c in np.unique(labels_pp)}
    # Collapse to a single cluster if either side is degenerate (< 2),
    # matching the reference's flag==1 path (kNN needs >= 2 members).
    if any(len(idx) < 2 for idx in clusters.values()):
        clusters = {0: keep}
        safe_cluster = 0
    info["cluster_sizes"] = {int(c): int(len(idx)) for c, idx in clusters.items()}
    info["safe_cluster_id"] = int(safe_cluster)
    info["n_safe"] = int(len(clusters.get(safe_cluster, [])))
    info["n_borderline"] = int(keep.size - info["n_safe"])

    # ---------- 8. shared synthesis inputs ----------
    # Sentinel-fill the pool's continuous block once (col_mins over the
    # whole pool so snap-back uses the true data range).
    cont = X_min_pool[gen_cont_cols].to_numpy(dtype=np.float32, copy=True)
    col_mins = np.nanmin(cont, axis=0)
    col_mins = np.where(np.isnan(col_mins), 0.0, col_mins).astype(np.float32)
    sentinels = (col_mins - 1.0).astype(np.float32)
    cont_filled = np.where(np.isnan(cont), sentinels[None, :], cont).astype(np.float32, copy=False)
    if gen_cat_cols:
        gen_cat_codes_pool = np.column_stack([
            X_min_pool[c].cat.codes.to_numpy() for c in gen_cat_cols
        ]).astype(np.int32, copy=False)

    # ---------- 9. allocate N_syn across clusters ∝ size ----------
    cids = list(clusters.keys())
    n_kept = sum(len(clusters[c]) for c in cids)
    alloc = {}
    allocated = 0
    for i, c in enumerate(cids):
        if i == len(cids) - 1:
            alloc[c] = n_synthetic - allocated          # remainder to last cluster
        else:
            a = int(round(n_synthetic * len(clusters[c]) / n_kept))
            alloc[c] = a
            allocated += a

    # ---------- 10. per-cluster synthesis (within-cluster neighbours) ----------
    synth_cont_chunks = []
    synth_cat_chunks = []
    for c, cl_idx in clusters.items():          # cl_idx: pool indices
        n_c = alloc[c]
        if n_c <= 0:
            continue
        # Within-cluster HON (matches the reference's per-cluster kNN refit).
        hon_local, k_eff = _within_cluster_hon(
            knn_fn,
            np.ascontiguousarray(num_min[cl_idx]),
            np.ascontiguousarray(cat_min[cl_idx]),
            k_neighbors,
        )
        # Deterministic per-seed budget N_i = w̄_i · N_cluster with the
        # chaotic-level weight w_i = (k - m_i)/(k+1), realised by
        # largest-remainder rounding so Σ N_i == N_cluster exactly. This
        # is the allocation stated in the proposal (N_i = w̄_i · N_j); safe
        # seeds (small m_i) thus produce proportionally more synthetics.
        w = (k_neighbors - m_count[cl_idx]).astype(np.float64) / (k_neighbors + 1)
        if w.sum() <= 0:
            w = np.ones(len(cl_idx), dtype=np.float64)
        exact = (w / w.sum()) * n_c
        counts = np.floor(exact).astype(np.int64)
        remainder = n_c - int(counts.sum())
        if remainder > 0:
            counts[np.argpartition(-(exact - counts), remainder - 1)[:remainder]] += 1
        src_local = np.repeat(np.arange(len(cl_idx)), counts)
        nbr_local = hon_local[src_local, rng.integers(0, k_eff, size=src_local.size)]

        cont_cl = cont_filled[cl_idx]
        lambdas = rng.random(size=src_local.size, dtype=np.float32)[:, None]
        synth_cont_chunks.append(
            cont_cl[src_local] + lambdas * (cont_cl[nbr_local] - cont_cl[src_local]),
        )
        if gen_cat_cols:
            # Mode of each cluster member's within-cluster HON (SMOTE-NC rule).
            modes_cl = _compute_neighbour_mode_per_row(
                gen_cat_codes_pool[cl_idx], hon_local,
            )
            synth_cat_chunks.append(modes_cl[src_local])

    synth_cont = np.vstack(synth_cont_chunks)
    n_made = synth_cont.shape[0]

    # Snap interpolations that landed in the sentinel zone back to NaN so
    # XGBoost routes them through its native missing-value branch.
    below = synth_cont < col_mins[None, :]
    n_snapped = int(below.sum())
    if n_snapped:
        synth_cont = np.where(below, np.nan, synth_cont).astype(np.float32, copy=False)
    synth_cat_codes = np.vstack(synth_cat_chunks) if gen_cat_cols else None

    # ---------- 11. assemble synthetic frame + concat (dtypes preserved) ----------
    synth_pieces = {}
    for i, col in enumerate(gen_cont_cols):
        target_dtype = X[col].dtype
        col_data = synth_cont[:, i]
        if pd.api.types.is_bool_dtype(target_dtype):
            synth_pieces[col] = pd.array(col_data >= 0.5, dtype=target_dtype)
        elif pd.api.types.is_float_dtype(target_dtype):
            synth_pieces[col] = pd.Series(col_data.astype(target_dtype, copy=False))
        elif pd.api.types.is_integer_dtype(target_dtype):
            synth_pieces[col] = pd.array(np.rint(col_data), dtype=target_dtype)
        else:
            synth_pieces[col] = pd.Series(col_data)
    if gen_cat_cols:
        for i, col in enumerate(gen_cat_cols):
            synth_pieces[col] = pd.Categorical.from_codes(
                synth_cat_codes[:, i].astype(np.int64, copy=False),
                categories=X[col].cat.categories,
                ordered=X[col].cat.ordered,
            )
    synth_df = pd.DataFrame(synth_pieces)[X.columns]

    X_resampled = pd.concat([X, synth_df], axis=0, ignore_index=True, copy=False)
    y_resampled = np.concatenate(
        [y, np.full(n_made, minority_label, dtype=y.dtype)],
    )

    # ---------- 12. finalise ----------
    info["applied"] = True
    info["n_minority_after"] = n_minority + n_made
    info["n_synthetic"] = int(n_made)
    info["n_snapped_to_nan"] = int(n_snapped)
    info["elapsed_seconds"] = float(time.perf_counter() - t0)
    logger.info(
        "[custom_rsmotenc] resampled %d -> %d rows (minority %d -> %d) in %.2fs "
        "[noise_filtered=%d, safe=%d, borderline=%d, snapped=%d].",
        len(X), len(X_resampled), n_minority, n_minority + n_made,
        info["elapsed_seconds"], info["n_noise_filtered"],
        info["n_safe"], info["n_borderline"], n_snapped,
    )
    return CustomRSMOTENCResult(
        X_resampled=X_resampled,
        y_resampled=y_resampled,
        info=info,
    )
