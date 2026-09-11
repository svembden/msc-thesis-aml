# main/cnlcu_sensitivity/run.py
"""
CNLCU confidence-bound hyperparameter sensitivity sweep (proposal §3.1.4 appendix).

Question: do the fixed confidence-bound hyperparameters σ² (soft) / τ_min (hard)
materially change CNLCU's downstream result? The proposal fixes σ² = τ_min = 1e-4
in the main experiments and commits to a sweep over {1e-1,…,1e-4} in an appendix.

Two facts shape this harness:
  * σ² is active ONLY in the soft criterion ℓ*_s; τ_min ONLY in the hard ℓ*_h. So
    `cnlcu` (soft) sweeps σ² and `cnlcu_hard` (hard) sweeps τ_min — each estimator
    has exactly one active knob (no 4×4 grid).
  * The assumed noise rate τ is the per-scenario oracle realized flip fraction and
    is NOT swept (it is justified in prose, see `tau_explanation.md`). Under tiny-τ
    regimes (NAR1/NNAR) CNLCU barely selects, so the sweep there is ~trivially flat;
    NCAR:0.20 (large τ) is where σ²/τ_min can actually bite — hence it is included.

For each (scenario, estimator, knob value) it reuses the methods-pipeline splits
(`common.load_splits`) and noise injection (`common.apply_corruption`), then calls
`cnlcu.train(...)` directly (the exact same pipeline as the benchmark) with the knob
override and a reduced boosting budget, and records the headline metrics. This is a
RELATIVE-sensitivity measurement, not a reproduction of the 2500-round main numbers.

Results land per (scenario, estimator, knob_value); `compare.py` tabulates the spread.

CLI:
    python -m main.cnlcu_sensitivity.run
        [--scenarios baseline,NCAR:0.20,NAR1:0.70,NNAR-NN:0.30]
        [--estimators soft,hard]
        [--grid 0.1,0.01,0.001,0.0001]
        [--num-boost-round 1000] [--rerun]
"""

from __future__ import annotations

import argparse
import json
import time

import psycopg

from main.methods import common, cnlcu, scenarios as scn
from utility import DB_CONFIG, datasets
from utility.logger import get_logger

logger = get_logger(__name__)


DATASET = datasets.DEFAULT_DATASET
OUTPUT_ROOT = datasets.out_root(DATASET) / "cnlcu_sensitivity"


def set_dataset(dataset: str) -> None:
    """Repoint the harness at a dataset (output dir + parquet/corruption source)."""
    global DATASET, OUTPUT_ROOT
    DATASET = datasets.validate(dataset)
    OUTPUT_ROOT = datasets.out_root(DATASET) / "cnlcu_sensitivity"

DEFAULT_SCENARIOS = "baseline,NCAR:0.20,NAR1:0.70,NNAR-NN:0.30"
DEFAULT_ESTIMATORS = "soft,hard"
DEFAULT_GRID = "0.1,0.01,0.001,0.0001"
# Reduced from the pipeline's 2500: this is a RELATIVE σ²/τ_min sensitivity test
# at a shared budget, not a reproduction of the main run's absolute numbers
# (mirrors cl's 1000-round CV-for-speed choice).
DEFAULT_NUM_BOOST_ROUND = 1000

# The active confidence-bound knob per estimator (σ² soft / τ_min hard) and the
# cnlcu.train kwarg it maps to.
KNOB_KWARG = {"soft": "sigma_sq", "hard": "tau_min"}
KNOB_NAME = {"soft": "sigma_sq", "hard": "tau_min"}


def _run_cell(scenario, estimator, value, splits, y_noisy, *, num_boost_round, rerun):
    knob = KNOB_NAME[estimator]
    out_dir = OUTPUT_ROOT / scenario.label / estimator / f"{knob}_{value:g}"
    result_path = out_dir / "result.json"
    if result_path.exists() and not rerun:
        logger.info("[%s | %s | %s=%g] already done — skipping (use --rerun).",
                    scenario.label, estimator, knob, value)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("=" * 64)
    logger.info("[cnlcu-sens | %s | %s | %s=%g] start (rounds=%d)",
                scenario.label, estimator, knob, value, num_boost_round)
    logger.info("=" * 64)
    t0 = time.perf_counter()

    res = cnlcu.train(
        splits, y_noisy, estimator=estimator,
        num_boost_round=num_boost_round, **{KNOB_KWARG[estimator]: value},
    )
    report = common.classification_report_at_thresholds(splits.y_test, res.test_pred)
    best_f1 = max(report, key=lambda r: r["f1"])

    result = {
        "scenario": {"noise_method": scenario.noise_method,
                     "noise_level": scenario.noise_level, "label": scenario.label},
        "estimator": estimator,
        "knob": knob,
        "knob_value": float(value),
        "num_boost_round": int(num_boost_round),
        "test_metrics": res.test_metrics,
        "val_metrics": res.val_metrics,
        "test_best_f1": best_f1,
        "cnlcu": res.params_effective["_cnlcu"],
        "elapsed_seconds": time.perf_counter() - t0,
    }
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    logger.info(
        "[%s | %s | %s=%g] DONE  test AUCPR=%.4f  AUC=%.4f  best_F1=%.4f  in %.1fs -> %s",
        scenario.label, estimator, knob, value,
        res.test_metrics["aucpr"], res.test_metrics["auc"],
        best_f1["f1"], result["elapsed_seconds"], result_path,
    )


def run(scenarios_tokens, estimators, grid, num_boost_round, rerun):
    bad = [e for e in estimators if e not in cnlcu.ESTIMATORS]
    if bad:
        raise SystemExit(f"unknown --estimators {bad}; valid: {list(cnlcu.ESTIMATORS)}")

    pipeline_start = time.perf_counter()
    logger.info("#" * 64)
    logger.info("# CNLCU SENSITIVITY SWEEP START (estimators=%s, grid=%s, rounds=%d)",
                ",".join(estimators), ",".join(f"{v:g}" for v in grid), num_boost_round)
    logger.info("#" * 64)

    scenario_list = scn.parse_scenario_list(scenarios_tokens)
    if not scenario_list:
        raise SystemExit("no scenarios parsed from --scenarios.")
    logger.info("Scenarios: %s | estimators: %s | grid: %s",
                ", ".join(s.label for s in scenario_list), estimators,
                [f"{v:g}" for v in grid])

    splits = common.load_splits(dataset=DATASET)
    with psycopg.connect(**DB_CONFIG) as conn:
        for sc in scenario_list:
            y_noisy = common.apply_corruption(
                splits.y_train, splits.tid_train, conn,
                sc.noise_method, sc.noise_level, dataset=DATASET)
            tau = common.realized_flip_rate(y_noisy, splits.y_train)
            logger.info("[%s] oracle tau = %.6f", sc.label, tau)
            for estimator in estimators:
                for value in grid:
                    try:
                        _run_cell(sc, estimator, value, splits, y_noisy,
                                  num_boost_round=num_boost_round, rerun=rerun)
                    except Exception as e:  # keep going across cells
                        logger.exception(
                            "[%s | %s | %g] FAILED: %s. Continuing.",
                            sc.label, estimator, value, e)

    elapsed = time.perf_counter() - pipeline_start
    logger.info("#" * 64)
    logger.info("# CNLCU SENSITIVITY SWEEP DONE in %.1fs (%.1f min). "
                "Run `python -m main.cnlcu_sensitivity.compare` to tabulate.",
                elapsed, elapsed / 60)
    logger.info("#" * 64)


def main():
    parser = argparse.ArgumentParser(
        description="CNLCU sigma^2(soft)/tau_min(hard) confidence-bound sensitivity sweep.")
    parser.add_argument("--scenarios", default=DEFAULT_SCENARIOS,
                        help="Comma-separated scenario tokens (default: %(default)s).")
    parser.add_argument("--estimators", default=DEFAULT_ESTIMATORS,
                        help="Comma-separated of {soft,hard} (default: %(default)s).")
    parser.add_argument("--grid", default=DEFAULT_GRID,
                        help="Comma-separated knob values to sweep (default: %(default)s).")
    parser.add_argument("--num-boost-round", type=int, default=None,
                        help="Shared boosting budget; default 1000 (hi_small) / 400 (elliptic).")
    parser.add_argument("--rerun", action="store_true",
                        help="Recompute cells even if result.json exists.")
    datasets.add_data_argument(parser)
    args = parser.parse_args()
    set_dataset(args.data)

    run(
        scenarios_tokens=args.scenarios,
        estimators=[e.strip() for e in args.estimators.split(",") if e.strip()],
        grid=[float(v) for v in args.grid.split(",") if v.strip()],
        num_boost_round=datasets.sensitivity_num_boost_round(
            args.data, args.num_boost_round, DEFAULT_NUM_BOOST_ROUND),
        rerun=args.rerun,
    )


if __name__ == "__main__":
    main()
