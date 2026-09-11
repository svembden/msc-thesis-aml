# main/methods/codis.py
"""
Method: CoDis (Combating noisy labels by mining high-Discrepancy examples).

Xia et al. 2023 (ICCV) — two models trained together; each round each model
ranks rows by a joint loss `L_J = L_C − α·L_D` (low BCE **and** high inter-model
Jensen-Shannon discrepancy) and passes its lowest-`L_J` `R(t)` fraction to its
**peer**, which updates on those rows using `L_C` only (the discrepancy enters
*selection* only, never the gradient — so it never distorts the fitted boundary).

Adaptation to XGBoost (proposal §3.1.5, verified against the paper):
  * The two deep networks (same architecture, different initialisation) become
    two XGBoost ensembles sharing `DEFAULT_XGB_PARAMS` and differing only in
    `seed` — the row/col-subsampling stochasticity (subsample=colsample=0.8),
    seeded differently, is the sole divergence source.
  * Boosting rounds index the iteration t; selection is over the FULL train set
    per round (no mini-batches), like CNLCU.
  * The cross-update is realised by **gradient/Hessian masking**: ensemble m's
    round-t tree is fit to the BCE grad/Hess of ITS OWN predictions, zeroed
    outside the set its PEER selected — so only the peer-selected rows shape the
    tree. Implemented with the low-level `booster.boost(dtrain, t, grad=, hess=)`
    in a manual loop (the cross-dependency rules out `xgb.train`); margins are
    maintained by incremental 1-tree predict (`tree_t = predict((t,t+1)) − base`).
  * `R(t)=1−min((t/T_k)·τ, τ)`, `T_k=5%·num_boost_round`, and τ is the oracle
    realized flip fraction (`common.realized_flip_rate`); baseline τ=0 ⇒ R≡1 ⇒
    the two ensembles train independently.

The seed-diversity analysis (`main/codis_discrepancy/`) shows `L_D` is tiny
(~1e-5, decaying to consensus) yet ranks the injected flips at ~0.97 AUROC — so
the discrepancy ORDERING is informative even when its MAGNITUDE is not. Two
variants therefore share this machinery (mirroring smotenc/_hybrid, cl/_spw):
    `codis`      (faithful): raw `L_J = L_C − α·L_D`. With `L_D`≪`L_C` this
                 degenerates to two-ensemble co-teaching small-loss selection —
                 reported honestly.
    `codis_norm` (adapted): per-round z-standardise `L_C` and `L_D` before
                 combining (`L_J = z(L_C) − α·z(L_D)`) so the strong-but-tiny
                 discrepancy ranking actually drives selection. Wrapper in
                 `main/methods/codis_norm.py`.

The two trained ensembles are symmetric; **booster1 is the canonical model**
(val-independent, pipeline-clean); booster2 + the 2-booster-averaged metrics are
recorded in `params_effective["_codis"]` for reference. spw=1.0 (CoDis adds no
reweighting; the masked BCE owns the gradient). Metrics are vs CLEAN labels.
`numba` is a dependency.
"""

from __future__ import annotations

import math
import time

import numpy as np
import xgboost as xgb
from numba import njit, prange
from sklearn.metrics import average_precision_score, roc_auc_score

from main.methods.common import (
    DEFAULT_XGB_PARAMS,
    SplitData,
    TrainResult,
    active_num_boost_round,
    base_margin_logit,
    classification_report_at_thresholds,
    evaluate_split,
    grad_hess_bce,
    realized_flip_rate,
    zscore,
)
from utility.logger import get_logger

logger = get_logger(__name__)


NAME = "codis"

# Discrepancy/cleanliness trade-off (paper: tuned on a noisy val set, stable in a
# range; we fix it, like the other methods' fixed configs).
ALPHA = 1.0
# Two ensembles differ only in seed (the diversity source — see module docstring).
SEED_1 = 42
SEED_2 = 43
# Selection-ratio decay horizon, as a fraction of the budget (paper: T_k=10/200=5%).
T_K_FRACTION = 0.05

_EPS = 1e-7        # probability clip inside the JS divergence
_HESS_MIN = 1e-7   # minimum Hessian for retained rows
VERBOSE_EVAL = 100


# =========================================================
# NUMBA KERNELS
# =========================================================

@njit(parallel=True, fastmath=True, cache=True)
def _js_binary(p1, p2, eps):
    """Per-row binary Jensen-Shannon divergence `L_D` in bits (log2, ∈[0,1]).

    JS = ½[KL(P1‖M) + KL(P2‖M)], P_m=(1−p_m, p_m), M=(P1+P2)/2. Fused single
    pass; args are clipped to [eps, 1−eps] so every log is of a positive value
    (fastmath-safe). Matches `codis_discrepancy.discrepancy.js_divergence_binary`.
    """
    n = p1.shape[0]
    out = np.empty(n, dtype=np.float32)
    inv_ln2 = 1.0 / math.log(2.0)
    for i in prange(n):
        a1 = p1[i]
        a1 = eps if a1 < eps else (1.0 - eps if a1 > 1.0 - eps else a1)
        b1 = p2[i]
        b1 = eps if b1 < eps else (1.0 - eps if b1 > 1.0 - eps else b1)
        a0 = 1.0 - a1
        b0 = 1.0 - b1
        m1 = 0.5 * (a1 + b1)
        m0 = 0.5 * (a0 + b0)
        kl = (a0 * math.log(a0 / m0) + a1 * math.log(a1 / m1)
              + b0 * math.log(b0 / m0) + b1 * math.log(b1 / m1))
        out[i] = 0.5 * kl * inv_ln2
    return out


# =========================================================
# TRAIN
# =========================================================

def train(
    splits: SplitData,
    y_train_noisy: np.ndarray,
    *,
    logger=logger,
    normalize: bool = False,
    alpha: float = ALPHA,
    num_boost_round: int | None = None,
) -> TrainResult:
    """Two-booster CoDis cross-update.

    `normalize=False` (default `codis`): raw `L_J = L_C − α·L_D`.
    `normalize=True`  (`codis_norm`):   `L_J = z(L_C) − α·z(L_D)` per round.

    The two ensembles differ only in seed; each round model m selects the bottom
    `R(t)` fraction by its own `L_J` and the PEER trains on that set (grad/Hess
    masked outside it). Canonical output = booster1; all metrics vs CLEAN labels.
    """
    if num_boost_round is None:
        num_boost_round = active_num_boost_round()
    method_label = "codis_norm" if normalize else NAME
    y_clean = np.asarray(splits.y_train, dtype=np.int8)
    y_noisy = np.asarray(y_train_noisy, dtype=np.int8)
    y_f = y_noisy.astype(np.float32)
    n = y_noisy.shape[0]

    tau = realized_flip_rate(y_noisy, y_clean)
    p0, logit0 = base_margin_logit(y_noisy)
    t_k = max(1.0, T_K_FRACTION * num_boost_round)
    logger.info(
        "[%s] normalize=%s  alpha=%.3f  tau_oracle=%.6f  base_score=%.6f  "
        "T_k=%.1f  num_boost_round=%d  seeds=(%d,%d).",
        method_label, normalize, alpha, tau, p0, t_k, num_boost_round, SEED_1, SEED_2,
    )
    if tau <= 0.0:
        logger.info(
            "[%s] tau=0 ⇒ R(t)=1 every round ⇒ no rows dropped; the two ensembles "
            "train independently (canonical booster1 ≈ plain xgb).", method_label,
        )

    # DMatrices: train uses NOISY labels; val/test bin against dtrain.
    dtrain = xgb.QuantileDMatrix(
        splits.X_train, label=y_noisy, enable_categorical=True)
    dval = xgb.QuantileDMatrix(
        splits.X_val, label=splits.y_val, ref=dtrain, enable_categorical=True)
    dtest = xgb.QuantileDMatrix(
        splits.X_test, label=splits.y_test, ref=dtrain, enable_categorical=True)
    y_val_arr = np.asarray(splits.y_val, dtype=np.int8)

    params1 = {**DEFAULT_XGB_PARAMS, "base_score": p0, "seed": SEED_1, "scale_pos_weight": 1.0}
    params2 = {**DEFAULT_XGB_PARAMS, "base_score": p0, "seed": SEED_2, "scale_pos_weight": 1.0}
    b1 = xgb.Booster(params1, [dtrain])
    b2 = xgb.Booster(params2, [dtrain])

    # Maintained margins (start at the base margin logit(base_score)); the
    # per-tree increment subtracts that scalar base from iteration_range predict.
    margin1 = np.full(n, logit0, dtype=np.float32)
    margin2 = np.full(n, logit0, dtype=np.float32)
    margin1_val = np.full(dval.num_row(), logit0, dtype=np.float32)

    val_aucpr_hist: list[float] = []
    mean_ld_hist: list[float] = []
    selected_frac_hist: list[float] = []
    overlap_hist: list[float] = []      # |keep1 ∩ keep2| / n_keep (sparse)
    t_start = time.perf_counter()

    for t in range(num_boost_round):
        g1, h1, lc1, p1 = grad_hess_bce(margin1, y_f, _HESS_MIN)
        g2, h2, lc2, p2 = grad_hess_bce(margin2, y_f, _HESS_MIN)
        ld = _js_binary(p1, p2, np.float32(_EPS))
        mean_ld_hist.append(float(ld.mean()))

        if normalize:
            ld_z = zscore(ld)
            lj1 = zscore(lc1) - np.float32(alpha) * ld_z
            lj2 = zscore(lc2) - np.float32(alpha) * ld_z
        else:
            a_ld = np.float32(alpha) * ld
            lj1 = lc1 - a_ld
            lj2 = lc2 - a_ld

        t1 = t + 1
        r = 1.0 if tau <= 0.0 else 1.0 - min((t1 / t_k) * tau, tau)
        n_keep = int(max(1, min(n, round(r * n))))
        selected_frac_hist.append(n_keep / n)

        if n_keep >= n:
            # No dropping: each ensemble trains on all rows (its own grad/Hess).
            b1.boost(dtrain, t, grad=g1, hess=h1)
            b2.boost(dtrain, t, grad=g2, hess=h2)
        else:
            # Cross-update: booster1 trains on model-2's keep set (zero its grad
            # on model-2's DROPPED rows), and vice versa.
            drop2 = np.argpartition(lj2, n_keep)[n_keep:]   # rows model 2 dropped
            drop1 = np.argpartition(lj1, n_keep)[n_keep:]   # rows model 1 dropped
            g1[drop2] = 0.0
            h1[drop2] = 0.0
            g2[drop1] = 0.0
            h2[drop1] = 0.0
            b1.boost(dtrain, t, grad=g1, hess=h1)
            b2.boost(dtrain, t, grad=g2, hess=h2)
            if t % VERBOSE_EVAL == 0:
                # Sparse keep-overlap diagnostic (set ops are O(n log n)).
                overlap = n - np.union1d(drop1, drop2).size
                overlap_hist.append(overlap / n_keep)

        # Incremental margin updates (tree_t = predict((t,t+1)) − base margin).
        margin1 += b1.predict(dtrain, iteration_range=(t, t + 1), output_margin=True) - logit0
        margin2 += b2.predict(dtrain, iteration_range=(t, t + 1), output_margin=True) - logit0
        margin1_val += b1.predict(dval, iteration_range=(t, t + 1), output_margin=True) - logit0

        # Per-round val AUCPR for the canonical booster (drives model_opt).
        p1_val = 1.0 / (1.0 + np.exp(-margin1_val))
        val_aucpr_hist.append(float(average_precision_score(y_val_arr, p1_val)))

        if t % VERBOSE_EVAL == 0 or t1 == num_boost_round:
            logger.info(
                "[%s] round %5d/%d  R=%.4f keep=%d/%d  mean_L_D=%.3e  val_AUCPR=%.4f",
                method_label, t1, num_boost_round, r, n_keep, n,
                mean_ld_hist[-1], val_aucpr_hist[-1],
            )

    evals_result = {"val": {"aucpr": val_aucpr_hist}}

    # ---- evaluate canonical booster1 against CLEAN labels ----
    train_pred, train_metrics = evaluate_split("train", b1, dtrain, splits.y_train)
    val_pred, val_metrics = evaluate_split("val", b1, dval, splits.y_val)
    test_pred, test_metrics = evaluate_split("test", b1, dtest, splits.y_test)
    logger.info("Test classification report (vs CLEAN labels):")
    test_threshold_report = classification_report_at_thresholds(splits.y_test, test_pred)

    # ---- booster2 + 2-booster-averaged test metrics (diagnostic) ----
    test_pred2 = b2.predict(dtest)
    _, test_metrics_b2 = evaluate_split("test/booster2", b2, dtest, splits.y_test)
    test_pred_avg = 0.5 * (test_pred + test_pred2)
    avg_metrics = {
        "auc": float(roc_auc_score(splits.y_test, test_pred_avg)),
        "aucpr": float(average_precision_score(splits.y_test, test_pred_avg)),
    }

    n_early = max(1, num_boost_round // 10)
    codis_info = {
        "variant": method_label,
        "normalize": normalize,
        "alpha": alpha,
        "tau_oracle": tau,
        "seeds": [SEED_1, SEED_2],
        "t_k": t_k,
        "base_score": p0,
        "n_train": int(n),
        "n_rounds": int(num_boost_round),
        "mean_L_D_overall": float(np.mean(mean_ld_hist)),
        "mean_L_D_early": float(np.mean(mean_ld_hist[:n_early])),
        "mean_L_D_late": float(np.mean(mean_ld_hist[-n_early:])),
        "selected_frac_final": selected_frac_hist[-1],
        "selected_frac_mean": float(np.mean(selected_frac_hist)),
        "keep_overlap_mean": float(np.mean(overlap_hist)) if overlap_hist else None,
        "test_metrics_booster2": test_metrics_b2,
        "test_metrics_averaged": avg_metrics,
        "wall_seconds": float(time.perf_counter() - t_start),
    }
    logger.info(
        "[%s] L_D overall=%.3e early=%.3e late=%.3e; retained mean=%.4f; "
        "test AUCPR b1=%.4f b2=%.4f avg=%.4f; %.1fs.",
        method_label, codis_info["mean_L_D_overall"], codis_info["mean_L_D_early"],
        codis_info["mean_L_D_late"], codis_info["selected_frac_mean"],
        test_metrics["aucpr"], test_metrics_b2["aucpr"], avg_metrics["aucpr"],
        codis_info["wall_seconds"],
    )

    params_effective = {**params1, "_codis": codis_info}

    return TrainResult(
        booster=b1,
        params_effective=params_effective,
        num_boost_round=num_boost_round,
        scale_pos_weight=1.0,
        train_pos_rate_noisy=p0,
        train_pred=train_pred,
        val_pred=val_pred,
        test_pred=test_pred,
        y_train_noisy=y_noisy,
        train_metrics=train_metrics,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        test_threshold_report=test_threshold_report,
        evals_result=evals_result,
    )
