# main/rsmote_gower_discrepancy/run.py
"""
RSMOTE-NC distance-sensitivity diagnostic: Med2 vs Gower.

The sibling `smote_gower_discrepancy` experiment found that plain SMOTE-NC's
canonical Med2 distance beats the project-wide Gower distance by ~0.12 test
AUCPR. RSMOTE-NC uses the SAME kind of neighbour search (HON/HEN for the RD
ratio, the noise filter, the 2-means split, within-cluster synthesis), so the
handicap should carry over. This harness measures it directly, and confirms
the decision to default RSMOTE to Med2 (so the SMOTE-NC vs RSMOTE-NC
comparison isolates the robustness machinery, not the distance).

For each scenario it resamples the NOISY train set with each distance
(`utility.custom_rsmotenc.custom_rsmotenc_fit_resample(distance=...)`, identical
RD/partition/synthesis machinery, only the kNN distance differs), fits the SAME
XGBoost (full balance, spw=1.0, DEFAULT_XGB_PARAMS), and evaluates against the
CLEAN labels on train / val / test -- exactly the `rsmote` method's protocol, so
the only moving part vs the real benchmark is the distance. Results land per
(scenario, distance); `compare.py` tabulates the Gower - Med2 deltas.

CLI:
    python -m main.rsmote_gower_discrepancy.run
        [--scenarios baseline,NAR1:0.70,NNAR-NN:0.30]
        [--distances gower,med2]
        [--num-boost-round 1000] [--k-neighbors 5] [--rerun]
"""

from __future__ import annotations

import argparse
import gc
import json
import time

import numpy as np
import psycopg
import xgboost as xgb

from main.methods import common, scenarios as scn
from utility import DB_CONFIG, datasets
from utility.custom_rsmotenc import custom_rsmotenc_fit_resample
from utility.logger import get_logger

logger = get_logger(__name__)


DATASET = datasets.DEFAULT_DATASET
OUTPUT_ROOT = datasets.out_root(DATASET) / "rsmote_gower_discrepancy"


def set_dataset(dataset: str) -> None:
    """Repoint the harness at a dataset (output dir + parquet/corruption source)."""
    global DATASET, OUTPUT_ROOT
    DATASET = datasets.validate(dataset)
    OUTPUT_ROOT = datasets.out_root(DATASET) / "rsmote_gower_discrepancy"

DISTANCES = ("gower", "med2")
DEFAULT_SCENARIOS = "baseline,NCAR:0.20,NAR1:0.70,NNAR-NN:0.30"
# Reduced from the pipeline's 2500: a RELATIVE Med2-vs-Gower test at a shared
# budget (matches smote_gower_discrepancy for cross-comparability), not a
# reproduction of the main run's absolute numbers.
DEFAULT_NUM_BOOST_ROUND = 1000
DEFAULT_K_NEIGHBORS = 5
RANDOM_STATE = 42


# =========================================================
# TRAIN + EVAL FOR ONE (scenario, distance)
# =========================================================

def _train_eval(splits, y_train_noisy, distance, num_boost_round, k_neighbors):
    """Resample noisy train with `distance`, fit XGBoost, eval vs CLEAN labels."""
    res = custom_rsmotenc_fit_resample(
        splits.X_train, y_train_noisy,
        sampling_strategy=1.0, k_neighbors=k_neighbors,
        random_state=RANDOM_STATE, minority_label=1, distance=distance,
    )

    dtrain = xgb.QuantileDMatrix(
        res.X_resampled, label=res.y_resampled, enable_categorical=True,
    )
    resample_info = res.info
    train_pos_rate_rsmote = float(np.mean(res.y_resampled))
    n_train_rsmote = len(res.X_resampled)
    del res
    gc.collect()

    dval = xgb.QuantileDMatrix(
        splits.X_val, label=splits.y_val, ref=dtrain, enable_categorical=True)
    dtest = xgb.QuantileDMatrix(
        splits.X_test, label=splits.y_test, ref=dtrain, enable_categorical=True)
    dtrain_orig = xgb.QuantileDMatrix(
        splits.X_train, label=y_train_noisy, ref=dtrain, enable_categorical=True)

    params = {**common.DEFAULT_XGB_PARAMS, "scale_pos_weight": 1.0}
    booster, evals_result = common.train_xgboost(
        params, dtrain, dval, num_boost_round=num_boost_round)

    _, train_metrics = common.evaluate_split("train", booster, dtrain_orig, splits.y_train)
    _, val_metrics = common.evaluate_split("val", booster, dval, splits.y_val)
    test_pred, test_metrics = common.evaluate_split("test", booster, dtest, splits.y_test)
    report = common.classification_report_at_thresholds(splits.y_test, test_pred)
    best_f1 = max(report, key=lambda r: r["f1"])

    del dtrain, dval, dtest, dtrain_orig, booster
    gc.collect()

    return {
        "resample_info": resample_info,
        "n_train_rsmote": int(n_train_rsmote),
        "train_pos_rate_rsmote": train_pos_rate_rsmote,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_best_f1": best_f1,
        "num_boost_round": int(num_boost_round),
        "val_aucpr_last": evals_result.get("val", {}).get("aucpr", [None])[-1],
    }


# =========================================================
# SCENARIO DRIVER
# =========================================================

def _run_scenario(scenario, splits, conn, *, distances, num_boost_round, k_neighbors, rerun):
    y_noisy = common.apply_corruption(
        splits.y_train, splits.tid_train, conn,
        scenario.noise_method, scenario.noise_level, dataset=DATASET)

    for distance in distances:
        out_dir = OUTPUT_ROOT / scenario.label / distance
        result_path = out_dir / "result.json"
        if result_path.exists() and not rerun:
            logger.info("[%s | %s] already done -- skipping (use --rerun).",
                        scenario.label, distance)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        logger.info("=" * 60)
        logger.info("[rsmote-gower | %s | %s] start", scenario.label, distance)
        logger.info("=" * 60)
        t0 = time.perf_counter()

        result = _train_eval(splits, y_noisy, distance, num_boost_round, k_neighbors)
        result["scenario"] = {
            "noise_method": scenario.noise_method,
            "noise_level": scenario.noise_level, "label": scenario.label}
        result["distance"] = distance
        result["elapsed_seconds"] = time.perf_counter() - t0

        with result_path.open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, default=str)
        logger.info(
            "[%s | %s] DONE  test AUCPR=%.4f  AUC=%.4f  best_F1=%.4f@thr%.2f  in %.1fs -> %s",
            scenario.label, distance,
            result["test_metrics"]["aucpr"], result["test_metrics"]["auc"],
            result["test_best_f1"]["f1"], result["test_best_f1"]["threshold"],
            result["elapsed_seconds"], result_path,
        )


def run(scenarios_tokens, distances, num_boost_round, k_neighbors, rerun):
    bad = [d for d in distances if d not in DISTANCES]
    if bad:
        raise SystemExit(f"unknown --distances {bad}; valid: {list(DISTANCES)}")

    pipeline_start = time.perf_counter()
    logger.info("#" * 60)
    logger.info("# RSMOTE-GOWER DISCREPANCY START (distances=%s, rounds=%d)",
                ",".join(distances), num_boost_round)
    logger.info("#" * 60)

    scenario_list = scn.parse_scenario_list(scenarios_tokens)
    if not scenario_list:
        raise SystemExit("no scenarios parsed from --scenarios.")
    logger.info("Scenarios: %s", ", ".join(s.label for s in scenario_list))

    splits = common.load_splits(dataset=DATASET)
    with psycopg.connect(**DB_CONFIG) as conn:
        for sc in scenario_list:
            try:
                _run_scenario(sc, splits, conn, distances=distances,
                              num_boost_round=num_boost_round,
                              k_neighbors=k_neighbors, rerun=rerun)
            except Exception as e:  # keep going across (scenario, distance)
                logger.exception("[%s] FAILED: %s. Continuing.", sc.label, e)

    elapsed = time.perf_counter() - pipeline_start
    logger.info("#" * 60)
    logger.info("# RSMOTE-GOWER DISCREPANCY DONE in %.1fs (%.1f min). "
                "Run `python -m main.rsmote_gower_discrepancy.compare` to tabulate.",
                elapsed, elapsed / 60)
    logger.info("#" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="RSMOTE-NC distance sensitivity: Med2 vs Gower across scenarios.")
    parser.add_argument("--scenarios", default=DEFAULT_SCENARIOS,
                        help="Comma-separated scenario tokens (default: %(default)s).")
    parser.add_argument("--distances", default=",".join(DISTANCES),
                        help="Comma-separated distances to run (default: %(default)s).")
    parser.add_argument("--num-boost-round", type=int, default=None,
                        help="Shared boosting budget for both arms; "
                             "default 1000 (hi_small) / 400 (elliptic).")
    parser.add_argument("--k-neighbors", type=int, default=DEFAULT_K_NEIGHBORS,
                        help="RSMOTE neighbourhood size (default: %(default)d).")
    parser.add_argument("--rerun", action="store_true",
                        help="Recompute scenarios even if result.json exists.")
    datasets.add_data_argument(parser)
    args = parser.parse_args()
    set_dataset(args.data)

    run(
        scenarios_tokens=args.scenarios,
        distances=[d.strip() for d in args.distances.split(",") if d.strip()],
        num_boost_round=datasets.sensitivity_num_boost_round(
            args.data, args.num_boost_round, DEFAULT_NUM_BOOST_ROUND),
        k_neighbors=args.k_neighbors,
        rerun=args.rerun,
    )


if __name__ == "__main__":
    main()
