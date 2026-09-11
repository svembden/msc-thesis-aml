# main/citl_gamma/run.py
"""
CitL gamma (miscoverage) sensitivity sweep (proposal subsec:citl).

gamma is CitL's single hyperparameter: 1-gamma is the target conformal coverage, and it
sets the calibration threshold q = the (1-gamma) quantile of the LAC scores. Larger gamma
=> smaller q => more pruning; smaller gamma => larger q => more up-weighting. The main
benchmark fixes gamma=0.1 (the low end of the authors' classification grid 0.10-0.19); this
harness justifies that choice post-hoc by sweeping gamma on a few scenarios and reporting
the best gamma + the spread (does gamma matter, and is 0.1 defensible?).

For each (scenario, gamma) it reuses the methods-pipeline splits (`common.load_splits`) and
noise injection (`common.apply_corruption`), calls `citl.train(..., gamma=g)` at a reduced
budget, and records the headline metrics. RELATIVE-sensitivity, not a 2500-round reproduction.

CLI:
    python -m main.citl_gamma.run
        [--scenarios baseline,NCAR:0.20,NAR1:0.70,NNAR-NN:0.30]
        [--gammas 0.05,0.10,0.15,0.20]
        [--num-boost-round 1000] [--rerun]
"""

from __future__ import annotations

import argparse
import json
import time

import psycopg

from main.methods import citl, common, scenarios as scn
from utility import DB_CONFIG, datasets
from utility.logger import get_logger

logger = get_logger(__name__)


DATASET = datasets.DEFAULT_DATASET
OUTPUT_ROOT = datasets.out_root(DATASET) / "citl_gamma"


def set_dataset(dataset: str) -> None:
    """Repoint the harness at a dataset (output dir + parquet/corruption source)."""
    global DATASET, OUTPUT_ROOT
    DATASET = datasets.validate(dataset)
    OUTPUT_ROOT = datasets.out_root(DATASET) / "citl_gamma"

DEFAULT_SCENARIOS = "baseline,NCAR:0.20,NAR1:0.70,NNAR-NN:0.30"
DEFAULT_GAMMAS = "0.05,0.10,0.15,0.20"
DEFAULT_NUM_BOOST_ROUND = 1000


def _run_cell(scenario, gamma, splits, y_noisy, *, num_boost_round, rerun):
    out_dir = OUTPUT_ROOT / scenario.label / f"gamma_{gamma:g}"
    result_path = out_dir / "result.json"
    if result_path.exists() and not rerun:
        logger.info("[%s | gamma=%g] already done -- skipping (use --rerun).",
                    scenario.label, gamma)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("=" * 64)
    logger.info("[citl-gamma | %s | gamma=%g] start (rounds=%d)",
                scenario.label, gamma, num_boost_round)
    logger.info("=" * 64)
    t0 = time.perf_counter()

    res = citl.train(splits, y_noisy, gamma=gamma, num_boost_round=num_boost_round)
    report = common.classification_report_at_thresholds(splits.y_test, res.test_pred)
    best_f1 = max(report, key=lambda r: r["f1"])

    result = {
        "scenario": {"noise_method": scenario.noise_method,
                     "noise_level": scenario.noise_level, "label": scenario.label},
        "gamma": float(gamma),
        "num_boost_round": int(num_boost_round),
        "test_metrics": res.test_metrics,
        "val_metrics": res.val_metrics,
        "test_best_f1": best_f1,
        "citl": res.params_effective["_citl"],
        "elapsed_seconds": time.perf_counter() - t0,
    }
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    logger.info(
        "[%s | gamma=%g] DONE  test AUCPR=%.4f  AUC=%.4f  best_F1=%.4f  "
        "q_final=%s prune=%.4f  in %.1fs -> %s",
        scenario.label, gamma, res.test_metrics["aucpr"], res.test_metrics["auc"],
        best_f1["f1"], res.params_effective["_citl"]["q_final"],
        res.params_effective["_citl"]["prune_rate_mean"], result["elapsed_seconds"], result_path,
    )


def run(scenarios_tokens, gammas, num_boost_round, rerun):
    pipeline_start = time.perf_counter()
    logger.info("#" * 64)
    logger.info("# CITL GAMMA SWEEP START (gammas=%s, rounds=%d)",
                ",".join(f"{g:g}" for g in gammas), num_boost_round)
    logger.info("#" * 64)

    scenario_list = scn.parse_scenario_list(scenarios_tokens)
    if not scenario_list:
        raise SystemExit("no scenarios parsed from --scenarios.")
    logger.info("Scenarios: %s | gammas: %s",
                ", ".join(s.label for s in scenario_list), [f"{g:g}" for g in gammas])

    splits = common.load_splits(dataset=DATASET)
    with psycopg.connect(**DB_CONFIG) as conn:
        for sc in scenario_list:
            y_noisy = common.apply_corruption(
                splits.y_train, splits.tid_train, conn, sc.noise_method, sc.noise_level,
                dataset=DATASET)
            for gamma in gammas:
                try:
                    _run_cell(sc, gamma, splits, y_noisy,
                              num_boost_round=num_boost_round, rerun=rerun)
                except Exception as e:  # keep going across cells
                    logger.exception("[%s | gamma=%g] FAILED: %s. Continuing.",
                                     sc.label, gamma, e)

    elapsed = time.perf_counter() - pipeline_start
    logger.info("#" * 64)
    logger.info("# CITL GAMMA SWEEP DONE in %.1fs (%.1f min). "
                "Run `python -m main.citl_gamma.compare` to tabulate.",
                elapsed, elapsed / 60)
    logger.info("#" * 64)


def main():
    parser = argparse.ArgumentParser(
        description="CitL gamma (miscoverage) sensitivity sweep.")
    parser.add_argument("--scenarios", default=DEFAULT_SCENARIOS,
                        help="Comma-separated scenario tokens (default: %(default)s).")
    parser.add_argument("--gammas", default=DEFAULT_GAMMAS,
                        help="Comma-separated gamma values to sweep (default: %(default)s).")
    parser.add_argument("--num-boost-round", type=int, default=None,
                        help="Boosting budget per cell; default 1000 (hi_small) / 400 (elliptic).")
    parser.add_argument("--rerun", action="store_true",
                        help="Recompute cells even if result.json exists.")
    datasets.add_data_argument(parser)
    args = parser.parse_args()
    set_dataset(args.data)

    run(
        scenarios_tokens=args.scenarios,
        gammas=[float(g) for g in args.gammas.split(",") if g.strip()],
        num_boost_round=datasets.sensitivity_num_boost_round(
            args.data, args.num_boost_round, DEFAULT_NUM_BOOST_ROUND),
        rerun=args.rerun,
    )


if __name__ == "__main__":
    main()
