# main/codis_discrepancy/run.py
"""
CoDis inter-model discrepancy diagnostic for XGBoost.

Trains a pool of K seed-perturbed XGBoost models per noise scenario and measures
their per-sample Jensen-Shannon discrepancy `L_D(x_i)` *across boosting rounds*,
then scores `L_D` as a detector of the known injected label flips. This answers
whether CoDis's discrepancy signal is informative on XGBoost, or whether gradient
boosting is too low-diversity for it (`L_D -> 0`, CoDis ~ small-loss selection).

Design choices (see the plan/chat for rationale):
    * Reuses the methods-pipeline splits (`common.load_splits`) and noise injection
      (`common.apply_corruption`) so the diagnostic sees exactly the data the real
      benchmark sees. The flip mask `y_noisy != y_clean` is the ground-truth target.
    * K models differ only in `seed` -> XGBoost's internal subsample/colsample draws
      are the sole diversity source. `L_D` = mean JS over the C(K,2) pairs.
    * Tracked across rounds because XGBoost memorises by the full budget, collapsing
      in-sample disagreement; the usable signal lives in an earlier round window.
    * Subsample keeps every true positive + every flip (max minority/flip signal),
      plus ~1M random true negatives, for speed.
    * The val subsample is never corrupted, so its `L_D` is a clean diversity floor.

CLI:
    python -m main.codis_discrepancy.run
        [--scenarios baseline,NAR1:0.70,NNAR-NN:0.30]
        [--config default] [--k 5]
        [--n-neg 1000000] [--val-neg 200000]
        [--rounds 10,25,50,100,250,500,1000]
        [--base-seed 42] [--rerun]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
import xgboost as xgb
from sklearn.metrics import average_precision_score

from main.codis_discrepancy import discrepancy as disc
from main.methods import common, scenarios as scn
from utility import DB_CONFIG, datasets
from utility.logger import get_logger

logger = get_logger(__name__)


# =========================================================
# CONFIGURATION
# =========================================================

DATASET = datasets.DEFAULT_DATASET
OUTPUT_ROOT = datasets.out_root(DATASET) / "codis_discrepancy"


def set_dataset(dataset: str) -> None:
    """Repoint the harness at a dataset (output dir + parquet/corruption source)."""
    global DATASET, OUTPUT_ROOT
    DATASET = datasets.validate(dataset)
    OUTPUT_ROOT = datasets.out_root(DATASET) / "codis_discrepancy"

DEFAULT_SCENARIOS = "baseline,NCAR:0.20,NAR1:0.70,NNAR-NN:0.30"
DEFAULT_K = 5
DEFAULT_N_NEG = 1_000_000
DEFAULT_VAL_NEG = 200_000
DEFAULT_BASE_SEED = 42
DEFAULT_ROUNDS = [10, 25, 50, 100, 250, 500, 1000]
# Elliptic converges fast; cap the checkpoint sweep + budget at 400 (see
# utility.datasets.ELLIPTIC_SENSITIVITY_ROUNDS).
ELLIPTIC_ROUNDS = [10, 25, 50, 100, 250, 400]
NUM_BOOST_ROUND = DEFAULT_ROUNDS[-1]

# Rounds at which we persist the full per-sample L_D (for distribution plots).
PERSIST_SAMPLE_ROUNDS = (100, 250, 500, 1000)

# Param presets. Only "default" is run for now; "highdiv"/"dart" are kept ready
# in case the default L_D turns out flat and we need to chase more diversity.
CONFIGS: dict[str, dict] = {
    "default": {},
    "highdiv": {"subsample": 0.5, "colsample_bytree": 0.5},
    "dart":    {"booster": "dart", "rate_drop": 0.1, "skip_drop": 0.5},
}


# =========================================================
# PER-SCENARIO DIAGNOSTIC
# =========================================================

def _train_pool(dtrain, params_base: dict, k: int, base_seed: int, num_boost_round: int):
    """Train K boosters differing only in `seed`; return (boosters, per-model train secs)."""
    boosters = []
    train_secs = []
    for i in range(k):
        params = {**params_base, "seed": base_seed + i}
        t0 = time.perf_counter()
        booster = xgb.train(
            params, dtrain,
            num_boost_round=num_boost_round,
            verbose_eval=False,
        )
        dt = time.perf_counter() - t0
        train_secs.append(dt)
        boosters.append(booster)
        logger.info("  [model %d/%d] seed=%d trained %d rounds in %.1fs.",
                    i + 1, k, base_seed + i, booster.num_boosted_rounds(), dt)
    return boosters, train_secs


def _run_scenario(
    scenario: scn.Scenario,
    splits: common.SplitData,
    conn,
    *,
    config: str,
    k: int,
    n_neg: int,
    val_neg: int,
    rounds: list[int],
    base_seed: int,
    num_boost_round: int,
    rerun: bool,
):
    label = scenario.label
    out_dir = OUTPUT_ROOT / config / label
    if (out_dir / "metadata.json").exists() and not rerun:
        logger.info("[codis-disc | %s | %s] already done -- skipping (use --rerun).",
                    config, label)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("=" * 60)
    logger.info("[codis-disc | %s | %s] scenario start", config, label)
    logger.info("=" * 60)
    t_scn = time.perf_counter()

    # 1) Noisy labels + ground-truth flip mask.
    y_clean = np.asarray(splits.y_train, dtype=np.int8)
    y_noisy = common.apply_corruption(
        splits.y_train, splits.tid_train, conn,
        scenario.noise_method, scenario.noise_level,
        dataset=DATASET,
    )
    flip_mask = y_noisy != y_clean
    logger.info("[%s] flips in full train: %d (pos_rate clean=%.6f, noisy=%.6f).",
                label, int(flip_mask.sum()), float(y_clean.mean()), float(y_noisy.mean()))

    # 2) Subsample train (keep all positives + flips + n_neg negatives).
    X_s, y_clean_s, y_noisy_s, tid_s, flip_s = disc.subsample_keep_positives(
        splits.X_train, y_clean, y_noisy, splits.tid_train, flip_mask,
        n_neg=n_neg, seed=base_seed,
    )
    # Clean val diversity floor.
    X_val_s, y_val_s = disc.subsample_random(
        splits.X_val, np.asarray(splits.y_val, dtype=np.int8), val_neg, seed=base_seed,
    )
    logger.info(
        "[%s] train subsample n=%d (pos=%d, flips=%d, neg=%d); val subsample n=%d.",
        label, len(X_s), int((y_clean_s == 1).sum()), int(flip_s.sum()),
        int((y_clean_s == 0).sum()), len(X_val_s),
    )

    # 3) DMatrices: train uses NOISY labels (the model sees them); val is clean.
    dtrain = xgb.QuantileDMatrix(X_s, label=y_noisy_s, enable_categorical=True)
    dval = xgb.QuantileDMatrix(X_val_s, label=y_val_s, ref=dtrain, enable_categorical=True)

    # 4) Train the K-seed pool.
    params_base = {**common.DEFAULT_XGB_PARAMS, **CONFIGS[config]}
    params_base.pop("seed", None)  # set per-model in _train_pool
    boosters, train_secs = _train_pool(dtrain, params_base, k, base_seed, num_boost_round)

    # 5) Per-round predictions (one booster reused via iteration_range).
    train_preds = [disc.predict_at_rounds(b, dtrain, rounds) for b in boosters]
    val_preds = [disc.predict_at_rounds(b, dval, rounds) for b in boosters]

    per_round_rows = []
    sample_cols = {"transaction_id": tid_s, "flipped": flip_s.astype(np.int8),
                   "observed_label": y_noisy_s.astype(np.int8)}
    for r in rounds:
        train_pm = np.stack([train_preds[m][r] for m in range(k)])   # (K, n_train)
        val_pm = np.stack([val_preds[m][r] for m in range(k)])       # (K, n_val)

        ld_train = disc.pool_pairwise_js(train_pm)
        ld_val = disc.pool_pairwise_js(val_pm)

        row = {"round": int(r)}
        row.update(disc.subset_means(ld_train, flip_s, y_noisy_s))
        row.update(disc.noise_detection(ld_train, flip_s, y_noisy_s))
        row["mean_LD_val_floor"] = float(ld_val.mean())
        # Per-model health: AUCPR vs CLEAN labels, averaged over the pool.
        row["mean_model_aucpr_train"] = float(np.mean([
            average_precision_score(y_clean_s, train_pm[m]) for m in range(k)
        ])) if (y_clean_s.min() != y_clean_s.max()) else float("nan")
        row["mean_model_aucpr_val"] = float(np.mean([
            average_precision_score(y_val_s, val_pm[m]) for m in range(k)
        ])) if (y_val_s.min() != y_val_s.max()) else float("nan")
        per_round_rows.append(row)

        if r in PERSIST_SAMPLE_ROUNDS:
            sample_cols[f"LD_round_{r}"] = ld_train.astype(np.float32)

        logger.info(
            "  round %5d  L_D(all)=%.4e flipped=%.4e clean=%.4e | "
            "AUROC(flip)=%.3f within_obsneg=%.3f | val_floor=%.4e | "
            "model AUCPR train=%.4f val=%.4f",
            r, row["mean_LD_all"], row["mean_LD_flipped"], row["mean_LD_clean"],
            row["auroc_flip_global"], row["auroc_flip_within_obsneg"],
            row["mean_LD_val_floor"], row["mean_model_aucpr_train"],
            row["mean_model_aucpr_val"],
        )

    # 6) Persist artifacts.
    metrics_path = out_dir / "per_round_metrics.csv"
    pd.DataFrame(per_round_rows).to_csv(metrics_path, index=False, float_format="%.6e")
    logger.info("[%s] saved per-round metrics -> %s", label, metrics_path)

    sample_path = out_dir / "per_sample_js.parquet"
    pd.DataFrame(sample_cols).to_parquet(sample_path, index=False)
    logger.info("[%s] saved per-sample L_D -> %s", label, sample_path)

    elapsed = time.perf_counter() - t_scn
    metadata = {
        "config": config,
        "config_overrides": CONFIGS[config],
        "scenario": {"noise_method": scenario.noise_method,
                     "noise_level": scenario.noise_level, "label": label},
        "params_base": params_base,
        "num_boost_round": num_boost_round,
        "k_models": k,
        "base_seed": base_seed,
        "seeds": [base_seed + i for i in range(k)],
        "rounds": list(rounds),
        "persist_sample_rounds": [r for r in PERSIST_SAMPLE_ROUNDS if r in rounds],
        "subsample": {
            "n_train": int(len(X_s)),
            "n_train_pos_clean": int((y_clean_s == 1).sum()),
            "n_train_flipped": int(flip_s.sum()),
            "n_train_neg": int((y_clean_s == 0).sum()),
            "n_neg_requested": int(n_neg),
            "n_val": int(len(X_val_s)),
            "n_val_requested": int(val_neg),
            "full_train_flips": int(flip_mask.sum()),
        },
        "runtime": {
            "scenario_seconds": float(elapsed),
            "per_model_train_seconds": [float(s) for s in train_secs],
        },
        "xgboost_version": xgb.__version__,
    }
    meta_path = out_dir / "metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)
    logger.info("[%s] DONE in %.1fs (%.1f min) -> %s",
                label, elapsed, elapsed / 60, out_dir)

    # Free per-scenario state before the next scenario.
    del dtrain, dval, boosters, train_preds, val_preds


# =========================================================
# DRIVER
# =========================================================

def run(
    scenarios_tokens: str,
    config: str,
    k: int,
    n_neg: int,
    val_neg: int,
    rounds: list[int],
    base_seed: int,
    num_boost_round: int,
    rerun: bool,
):
    if config not in CONFIGS:
        raise SystemExit(f"unknown --config '{config}'. Valid: {sorted(CONFIGS)}")
    if k < 2:
        raise SystemExit(f"--k must be >= 2 to form a model pair (got {k}).")

    pipeline_start = time.perf_counter()
    logger.info("#" * 60)
    logger.info("# CODIS DISCREPANCY DIAGNOSTIC START (config=%s, k=%d)", config, k)
    logger.info("#" * 60)

    scenario_list = scn.parse_scenario_list(scenarios_tokens)
    if not scenario_list:
        raise SystemExit("no scenarios parsed from --scenarios.")
    logger.info("Scenarios: %s", ", ".join(s.label for s in scenario_list))

    splits = common.load_splits(dataset=DATASET)

    with psycopg.connect(**DB_CONFIG) as conn:
        for sc in scenario_list:
            try:
                _run_scenario(
                    sc, splits, conn,
                    config=config, k=k, n_neg=n_neg, val_neg=val_neg,
                    rounds=rounds, base_seed=base_seed, num_boost_round=num_boost_round,
                    rerun=rerun,
                )
            except Exception as e:  # keep going across scenarios
                logger.exception("[%s] FAILED: %s. Continuing.", sc.label, e)

    elapsed = time.perf_counter() - pipeline_start
    logger.info("#" * 60)
    logger.info("# CODIS DISCREPANCY DIAGNOSTIC DONE in %.1fs (%.1f min).",
                elapsed, elapsed / 60)
    logger.info("#" * 60)


def _parse_rounds(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def main():
    parser = argparse.ArgumentParser(
        description="Measure inter-model JS discrepancy (CoDis L_D) for XGBoost across rounds.",
    )
    parser.add_argument("--scenarios", default=DEFAULT_SCENARIOS,
                        help="Comma-separated scenario tokens (default: %(default)s).")
    parser.add_argument("--config", default="default", choices=sorted(CONFIGS),
                        help="Param preset for the seed pool (default: %(default)s).")
    parser.add_argument("--k", type=int, default=DEFAULT_K,
                        help="Number of seed-perturbed models in the pool (default: %(default)d).")
    parser.add_argument("--n-neg", type=int, default=DEFAULT_N_NEG,
                        help="Random true negatives to keep in the train subsample (default: %(default)d).")
    parser.add_argument("--val-neg", type=int, default=DEFAULT_VAL_NEG,
                        help="Rows in the clean val subsample / diversity floor (default: %(default)d).")
    parser.add_argument("--rounds", type=_parse_rounds, default=None,
                        help="Comma-separated boosting-round checkpoints; default %s "
                             "(hi_small) / %s (elliptic)."
                             % (",".join(map(str, DEFAULT_ROUNDS)),
                                ",".join(map(str, ELLIPTIC_ROUNDS))))
    parser.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED,
                        help="Seed of model 0; model i uses base_seed+i (default: %(default)d).")
    parser.add_argument("--num-boost-round", type=int, default=None,
                        help="Boosting budget per model; default 1000 (hi_small) / 400 (elliptic).")
    parser.add_argument("--rerun", action="store_true",
                        help="Recompute scenarios even if metadata.json exists.")
    datasets.add_data_argument(parser)
    args = parser.parse_args()
    set_dataset(args.data)

    if args.rounds is not None:
        rounds = args.rounds
    else:
        rounds = ELLIPTIC_ROUNDS if args.data == datasets.ELLIPTIC else DEFAULT_ROUNDS

    run(
        scenarios_tokens=args.scenarios,
        config=args.config,
        k=args.k,
        n_neg=args.n_neg,
        val_neg=args.val_neg,
        rounds=rounds,
        base_seed=args.base_seed,
        num_boost_round=datasets.sensitivity_num_boost_round(
            args.data, args.num_boost_round, NUM_BOOST_ROUND),
        rerun=args.rerun,
    )


if __name__ == "__main__":
    main()
