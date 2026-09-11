# main/cbs_citl_dirty_val/run.py
"""
CBS-CitL dirty-calibration sensitivity sweep (proposal subsec:cbs_citl).

CBS-CitL inherits CitL's calibration assumption: it recalibrates the conformal threshold q
once per CSA segment on a held-out set A (= the val split), assumed CLEAN. That assumption
drives BOTH conformal stages of the hybrid -- the conformal weight m = |P(x)| and the
conformal promotion gate (1 in P <=> p >= 1-q) -- so a dirty A could degrade BOTH the
soft selection and the hidden-positive recovery. As in `citl_dirty_val`, the main numbers are
therefore an UPPER BOUND. Here we corrupt A under the same NAR1 process (hidden positives) at
increasing levels, recalibrate/train against the DIRTY A, and evaluate against the CLEAN test
set: does CBS-CitL's conformal weighting + conformal-gated promotion survive a noisy q?

For each (scenario, val_noise_level) we:
  * apply the train-noise scenario once (`common.apply_corruption`);
  * NAR1-corrupt the val labels in-memory (val is not in `label_corruption`);
  * run `cbs.train(..., variant="citl", calib_y=dirty_val)`;
  * record test/val metrics vs CLEAN labels + the conformal/recovery diagnostics.

`val_noise_level = 0.0` is the clean-A anchor (== the main `cbs_citl` method). Results land per
(scenario, val_<level>); `compare.py` tabulates the clean->dirty drop.

CLI:
    python -m main.cbs_citl_dirty_val.run
        [--scenarios NCAR:0.20,NAR1:0.70,NNAR-NN:0.30]
        [--val-noise-levels 0.0,0.30,0.70]
        [--num-boost-round 1000] [--gamma 0.1] [--seed 42] [--rerun]
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import psycopg

from main.methods import cbs, common, scenarios as scn
from utility import DB_CONFIG, datasets
from utility.logger import get_logger

logger = get_logger(__name__)


DATASET = datasets.DEFAULT_DATASET
OUTPUT_ROOT = datasets.out_root(DATASET) / "cbs_citl_dirty_val"


def set_dataset(dataset: str) -> None:
    """Repoint the harness at a dataset (output dir + parquet/corruption source)."""
    global DATASET, OUTPUT_ROOT
    DATASET = datasets.validate(dataset)
    OUTPUT_ROOT = datasets.out_root(DATASET) / "cbs_citl_dirty_val"

DEFAULT_SCENARIOS = "NCAR:0.20,NAR1:0.70,NNAR-NN:0.30"
DEFAULT_VAL_NOISE = "0.0,0.30,0.70"
# Reduced from the pipeline's 2500: a RELATIVE dirty-vs-clean comparison at a shared
# (reduced) budget (mirrors citl_dirty_val / cnlcu_sensitivity / curvenet_dirty_val).
DEFAULT_NUM_BOOST_ROUND = 1000
DEFAULT_GAMMA = 0.1
DEFAULT_SEED = 42


def _nar1_corrupt_val(y_val, eps_pos: float, seed: int) -> np.ndarray:
    """NAR1 on the calibration set A: flip ceil(eps_pos * n_pos) random positives -> 0.

    Models the structural false-negative process (hidden positives) the same way NAR1 does
    on train, but in-memory (val is never in `label_corruption`). eps_pos = 0 is a no-op.
    (Same helper as `citl_dirty_val.run`.)
    """
    y = np.asarray(y_val, dtype=np.int8).copy()
    if eps_pos <= 0.0:
        return y
    pos_idx = np.flatnonzero(y == 1)
    n_flip = min(pos_idx.size, int(math.ceil(eps_pos * pos_idx.size)))
    if n_flip == 0:
        return y
    rng = np.random.default_rng(seed)
    y[rng.choice(pos_idx, size=n_flip, replace=False)] = 0
    return y


def _run_cell(scenario, level, *, splits, y_noisy, num_boost_round, gamma, seed, rerun):
    out_dir = OUTPUT_ROOT / scenario.label / f"val_{level:g}"
    result_path = out_dir / "result.json"
    if result_path.exists() and not rerun:
        logger.info("[%s | val=%g] already done -- skipping (use --rerun).",
                    scenario.label, level)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("=" * 64)
    logger.info("[cbs-citl-dirty | %s | val_noise=%g] start (rounds=%d, gamma=%.3f)",
                scenario.label, level, num_boost_round, gamma)
    logger.info("=" * 64)
    t0 = time.perf_counter()

    # level 0.0 -> clean anchor (calib_y=None); else NAR1-corrupt A.
    calib_y = None if level <= 0.0 else _nar1_corrupt_val(splits.y_val, level, seed)
    n_pos_before = int((np.asarray(splits.y_val) == 1).sum())
    n_pos_after = n_pos_before if calib_y is None else int((calib_y == 1).sum())
    logger.info("[%s | val=%g] calibration positives %d -> %d (flipped %d).",
                scenario.label, level, n_pos_before, n_pos_after, n_pos_before - n_pos_after)

    res = cbs.train(splits, y_noisy, variant="citl", calib_y=calib_y, gamma=gamma,
                    num_boost_round=num_boost_round, seed=seed)
    cbs_info = res.params_effective["_cbs"]
    obj = cbs_info["obj"]
    report = common.classification_report_at_thresholds(splits.y_test, res.test_pred)
    best_f1 = max(report, key=lambda r: r["f1"])

    result = {
        "scenario": {"noise_method": scenario.noise_method,
                     "noise_level": scenario.noise_level, "label": scenario.label},
        "val_noise_level": float(level),
        "calib": "clean" if level <= 0.0 else "dirty",
        "num_boost_round": int(num_boost_round),
        "gamma": float(gamma),
        "test_metrics": res.test_metrics,        # vs CLEAN test
        "val_metrics": res.val_metrics,          # vs CLEAN val
        "test_best_f1": best_f1,
        "cbs": cbs_info,                         # full CBS-CitL diagnostics (incl. obj.*)
        "elapsed_seconds": time.perf_counter() - t0,
    }
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    logger.info(
        "[%s | val=%g] DONE  CLEAN-test AUCPR=%.4f AUC=%.4f  bestF1=%.4f  "
        "q_final=%s promote_prec=%s recall=%s  in %.1fs -> %s",
        scenario.label, level, res.test_metrics["aucpr"], res.test_metrics["auc"],
        best_f1["f1"], obj.get("q_final"), obj.get("promotion_precision"),
        obj.get("promotion_recall"), result["elapsed_seconds"], result_path,
    )


def run(scenarios_tokens, val_levels, *, num_boost_round, gamma, seed, rerun):
    pipeline_start = time.perf_counter()
    logger.info("#" * 64)
    logger.info("# CBS-CITL DIRTY-CALIB SWEEP START (val_levels=%s, rounds=%d, gamma=%.3f)",
                ",".join(f"{v:g}" for v in val_levels), num_boost_round, gamma)
    logger.info("#" * 64)

    scenario_list = scn.parse_scenario_list(scenarios_tokens)
    if not scenario_list:
        raise SystemExit("no scenarios parsed from --scenarios.")
    logger.info("Scenarios: %s | val-noise levels: %s",
                ", ".join(s.label for s in scenario_list),
                [f"{v:g}" for v in val_levels])

    splits = common.load_splits(dataset=DATASET)
    with psycopg.connect(**DB_CONFIG) as conn:
        for sc in scenario_list:
            y_noisy = common.apply_corruption(
                splits.y_train, splits.tid_train, conn, sc.noise_method, sc.noise_level,
                dataset=DATASET)
            tau = common.realized_flip_rate(y_noisy, splits.y_train)
            logger.info("[%s] oracle tau = %.6f", sc.label, tau)
            for level in val_levels:
                try:
                    _run_cell(sc, level, splits=splits, y_noisy=y_noisy,
                              num_boost_round=num_boost_round, gamma=gamma,
                              seed=seed, rerun=rerun)
                except Exception as e:  # keep going across cells
                    logger.exception("[%s | val=%g] FAILED: %s. Continuing.",
                                     sc.label, level, e)

    elapsed = time.perf_counter() - pipeline_start
    logger.info("#" * 64)
    logger.info("# CBS-CITL DIRTY-CALIB SWEEP DONE in %.1fs (%.1f min). "
                "Run `python -m main.cbs_citl_dirty_val.compare` to tabulate.",
                elapsed, elapsed / 60)
    logger.info("#" * 64)


def main():
    parser = argparse.ArgumentParser(
        description="CBS-CitL dirty-calibration (NAR1-corrupted set A) sensitivity sweep.")
    parser.add_argument("--scenarios", default=DEFAULT_SCENARIOS,
                        help="Comma-separated scenario tokens (default: %(default)s).")
    parser.add_argument("--val-noise-levels", default=DEFAULT_VAL_NOISE,
                        help="Comma-separated NAR1 positive-flip fractions on the calibration "
                             "set (0.0 = clean-A anchor; default: %(default)s).")
    parser.add_argument("--num-boost-round", type=int, default=None,
                        help="Boosting budget per cell; default 1000 (hi_small) / 400 (elliptic).")
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA,
                        help="Conformal miscoverage gamma (default: %(default)s).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="Seed for the val corruption (default: %(default)d).")
    parser.add_argument("--rerun", action="store_true",
                        help="Recompute cells even if result.json exists.")
    datasets.add_data_argument(parser)
    args = parser.parse_args()
    set_dataset(args.data)

    run(
        scenarios_tokens=args.scenarios,
        val_levels=[float(v) for v in args.val_noise_levels.split(",") if v.strip()],
        num_boost_round=datasets.sensitivity_num_boost_round(
            args.data, args.num_boost_round, DEFAULT_NUM_BOOST_ROUND),
        gamma=args.gamma,
        seed=args.seed,
        rerun=args.rerun,
    )


if __name__ == "__main__":
    main()
