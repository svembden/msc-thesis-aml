# main/codis_discrepancy/discrepancy.py
"""
Core helpers for the CoDis inter-model discrepancy diagnostic.

CoDis selects training rows by the discrepancy between two networks' predicted
probability distributions, measured by Jensen-Shannon divergence (its loss
`L_D(x_i)`). Before adopting CoDis on top of XGBoost we need to know whether two
seed-perturbed XGBoost models disagree *enough* — gradient boosting is inherently
low-diversity, so `L_D` may collapse to ~0 and CoDis would degenerate into plain
small-loss selection.

This module provides the building blocks the `run` driver uses to quantify that:
    * `subsample_keep_positives` — speed subsample that retains every true positive
      and every injected flip (so the noise-detection target is intact).
    * `js_divergence_binary`     — per-sample JS divergence (the `L_D` of two models).
    * `pool_pairwise_js`         — mean `L_D` over all C(K,2) model pairs in the pool.
    * `predict_at_rounds`        — per-round predictions via `iteration_range`
      (one booster trained to the full budget, reused at every checkpoint).
    * `subset_means` / `noise_detection` — aggregate `L_D` by row subset and score
      it as a detector of the known injected flips (AUROC / AUPRC).

Nothing here implements the full CoDis cross-update; this is a measurement of `L_D`
only. See main/codis_discrepancy/run.py for the orchestration.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score


# =========================================================
# SUBSAMPLING
# =========================================================

def subsample_keep_positives(
    X: pd.DataFrame,
    y_clean: np.ndarray,
    y_noisy: np.ndarray,
    tid: np.ndarray,
    flip_mask: np.ndarray,
    n_neg: int,
    seed: int,
):
    """Speed subsample that keeps the full minority/flip signal.

    Retains every row that is a true positive (`y_clean == 1`) OR was flipped
    (`flip_mask`), then adds a random `n_neg` sample of the remaining true
    negatives. Mirrors the categorical-safe `.iloc` slicing used by
    `main/sens_analysis_xgb/tune.py::_stratified_subsample`, but biased toward
    retaining positives rather than preserving the base rate — the diagnostic
    needs as many flipped/minority rows as possible for the AUROC.

    Returns aligned `(X_s, y_clean_s, y_noisy_s, tid_s, flip_s)`.
    """
    y_clean = np.asarray(y_clean)
    flip_mask = np.asarray(flip_mask, dtype=bool)

    keep_all = (y_clean == 1) | flip_mask          # all true positives + all flips
    pool_neg = np.flatnonzero(~keep_all)           # candidate true negatives to sample

    rng = np.random.default_rng(seed)
    n_neg = int(min(n_neg, pool_neg.size))
    neg_sample = rng.choice(pool_neg, size=n_neg, replace=False)

    keep = np.sort(np.concatenate([np.flatnonzero(keep_all), neg_sample]))

    X_s = X.iloc[keep].reset_index(drop=True)
    return (
        X_s,
        y_clean[keep],
        np.asarray(y_noisy)[keep],
        np.asarray(tid)[keep],
        flip_mask[keep],
    )


def subsample_random(X: pd.DataFrame, y: np.ndarray, n_rows: int, seed: int):
    """Plain random row subsample (used for the clean val diversity floor)."""
    y = np.asarray(y)
    n_rows = int(min(n_rows, len(y)))
    if n_rows >= len(y):
        return X.reset_index(drop=True), y
    rng = np.random.default_rng(seed)
    keep = np.sort(rng.choice(len(y), size=n_rows, replace=False))
    return X.iloc[keep].reset_index(drop=True), y[keep]


# =========================================================
# DISCREPANCY LOSS  L_D
# =========================================================

def js_divergence_binary(p_a: np.ndarray, p_b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Per-sample Jensen-Shannon divergence between two binary predictors.

    `p_a`, `p_b` are 1-D arrays of P(y=1) from models a and b. Each is expanded
    to the full two-class distribution `(1 - p, p)`; the JS divergence is

        JS = 0.5 * KL(p_a || m) + 0.5 * KL(p_b || m),   m = (p_a + p_b) / 2

    computed in **bits** (log base 2) so it is bounded in [0, 1]. This is the
    per-sample CoDis discrepancy loss `L_D(x_i)` for a single model pair.
    Fully vectorised; no Python loop over samples.
    """
    pa = np.clip(np.asarray(p_a, dtype=np.float64), eps, 1.0 - eps)
    pb = np.clip(np.asarray(p_b, dtype=np.float64), eps, 1.0 - eps)
    # Two-class distributions stacked on a new last axis: [P(y=0), P(y=1)].
    dist_a = np.stack([1.0 - pa, pa], axis=-1)
    dist_b = np.stack([1.0 - pb, pb], axis=-1)
    m = 0.5 * (dist_a + dist_b)
    kl_a = np.sum(dist_a * (np.log2(dist_a) - np.log2(m)), axis=-1)
    kl_b = np.sum(dist_b * (np.log2(dist_b) - np.log2(m)), axis=-1)
    js = 0.5 * kl_a + 0.5 * kl_b
    return np.clip(js, 0.0, 1.0)


def pool_pairwise_js(prob_matrix: np.ndarray) -> np.ndarray:
    """Mean per-sample `L_D` over all C(K,2) model pairs.

    `prob_matrix` is shape `(K, n)` of P(y=1) for the K pooled models. Returns a
    length-`n` array: the per-sample discrepancy a typical CoDis model pair would
    see, averaged over every unordered pair in the seed pool.
    """
    prob_matrix = np.asarray(prob_matrix, dtype=np.float64)
    k = prob_matrix.shape[0]
    if k < 2:
        raise ValueError(f"pool_pairwise_js needs >=2 models, got {k}.")
    n = prob_matrix.shape[1]
    acc = np.zeros(n, dtype=np.float64)
    n_pairs = 0
    for a, b in combinations(range(k), 2):
        acc += js_divergence_binary(prob_matrix[a], prob_matrix[b])
        n_pairs += 1
    return acc / n_pairs


# =========================================================
# PER-ROUND PREDICTION
# =========================================================

def predict_at_rounds(booster: xgb.Booster, dmat: xgb.DMatrix, rounds) -> dict[int, np.ndarray]:
    """P(y=1) at each checkpoint round via `iteration_range` (no retraining).

    A single booster trained to the full budget is sliced post-hoc: predicting
    with `iteration_range=(0, r)` uses only the first `r` trees, giving the model
    state at round `r`. Rounds beyond the trained budget are clamped.
    """
    n_trained = booster.num_boosted_rounds()
    out: dict[int, np.ndarray] = {}
    for r in rounds:
        r_eff = int(min(r, n_trained))
        out[int(r)] = booster.predict(dmat, iteration_range=(0, r_eff)).astype(np.float64)
    return out


# =========================================================
# AGGREGATION
# =========================================================

def subset_means(js: np.ndarray, flip_mask: np.ndarray, observed_label: np.ndarray) -> dict:
    """Mean `L_D` over the row subsets that matter for the diagnostic."""
    js = np.asarray(js, dtype=np.float64)
    flip_mask = np.asarray(flip_mask, dtype=bool)
    obs = np.asarray(observed_label)

    def _mean(mask) -> float:
        mask = np.asarray(mask, dtype=bool)
        return float(js[mask].mean()) if mask.any() else float("nan")

    return {
        "mean_LD_all":     _mean(np.ones_like(flip_mask)),
        "mean_LD_obs_pos": _mean(obs == 1),
        "mean_LD_obs_neg": _mean(obs == 0),
        "mean_LD_flipped": _mean(flip_mask),
        "mean_LD_clean":   _mean(~flip_mask),
    }


def _safe_auc(score_fn, y_true: np.ndarray, scores: np.ndarray) -> float:
    """ROC/PR score guarded against single-class subsets (returns NaN)."""
    y_true = np.asarray(y_true).astype(int)
    if y_true.min() == y_true.max():
        return float("nan")
    return float(score_fn(y_true, np.asarray(scores, dtype=np.float64)))


def noise_detection(js: np.ndarray, flip_mask: np.ndarray, observed_label: np.ndarray) -> dict:
    """Score `L_D` as a detector of the known injected flips.

    Reports global AUROC/AUPRC (can `L_D` rank flipped rows above clean ones at
    all?) and AUROC restricted to the observed-negative subset — the AML-relevant
    "hidden positives" question under NAR1, where the flips are true laundering
    cases now sitting inside the observed legitimate class.
    """
    js = np.asarray(js, dtype=np.float64)
    flip_mask = np.asarray(flip_mask, dtype=bool)
    obs = np.asarray(observed_label)

    result = {
        "auroc_flip_global": _safe_auc(roc_auc_score, flip_mask, js),
        "auprc_flip_global": _safe_auc(average_precision_score, flip_mask, js),
    }

    obs_neg = obs == 0
    if obs_neg.any():
        result["auroc_flip_within_obsneg"] = _safe_auc(
            roc_auc_score, flip_mask[obs_neg], js[obs_neg],
        )
    else:
        result["auroc_flip_within_obsneg"] = float("nan")
    return result
