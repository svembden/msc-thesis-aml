# main/curvenet_dirty_val/run.py
"""
CurveNet dirty-validation sensitivity sweep (proposal subsec:curvenet appendix).

Question: CurveNet's outer search picks its weighting policy by scoring trials on the
val meta-set. The main runs assume that meta-set is CLEAN (the clean-calibration
assumption granted to cl/CitL). Does the learned policy survive when its OWN
supervision signal is noisy? Here we corrupt the val labels under the same NAR1
process (hidden positives) at increasing levels, re-run the search scored on the
DIRTY val, and evaluate the resulting model against the CLEAN test set.

For each (scenario, val_noise_level) we:
  * probe ONCE per scenario (descriptors don't depend on val) and reuse phi_z +
    the train binning across val-noise cells (cheap);
  * NAR1-corrupt the val labels in-memory (val is not in `label_corruption`);
  * run `curvenet._search_theta(..., val_score_y=dirty_val)` -> `_final_train`;
  * record test/val metrics vs CLEAN labels + the fitted policy.

`val_noise_level = 0.0` is the clean-val anchor (== the main method's scoring).
Results land per (scenario, val_<level>); `compare.py` tabulates the clean->dirty drop.

CLI:
    python -m main.curvenet_dirty_val.run
        [--scenarios NCAR:0.20,NAR1:0.70,NNAR-NN:0.30]
        [--val-noise-levels 0.0,0.30,0.70]
        [--probe-rounds 1000] [--num-boost-round 1000] [--n-trials 15]
        [--trial-rounds 400] [--seed 42] [--rerun]
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import psycopg

from main.methods import common, curvenet, scenarios as scn
from utility import DB_CONFIG, datasets
from utility.logger import get_logger

logger = get_logger(__name__)


DATASET = datasets.DEFAULT_DATASET
OUTPUT_ROOT = datasets.out_root(DATASET) / "curvenet_dirty_val"


def set_dataset(dataset: str) -> None:
    """Repoint the harness at a dataset (output dir + parquet/corruption source)."""
    global DATASET, OUTPUT_ROOT
    DATASET = datasets.validate(dataset)
    OUTPUT_ROOT = datasets.out_root(DATASET) / "curvenet_dirty_val"

DEFAULT_SCENARIOS = "NCAR:0.20,NAR1:0.70,NNAR-NN:0.30"
DEFAULT_VAL_NOISE = "0.0,0.30,0.70"
# Reduced from the pipeline's 2500: this is a RELATIVE dirty-vs-clean comparison at
# a shared (reduced) budget, not a reproduction of the main run's absolute numbers
# (mirrors cnlcu_sensitivity's 1000-round choice).
DEFAULT_PROBE_ROUNDS = 1000
DEFAULT_NUM_BOOST_ROUND = 1000
DEFAULT_N_TRIALS = 15
DEFAULT_TRIAL_ROUNDS = 400
DEFAULT_SEED = 42


def _nar1_corrupt_val(y_val, eps_pos: float, seed: int) -> np.ndarray:
    """NAR1 on val: flip ceil(eps_pos * n_pos) random positives -> negatives.

    Models the structural false-negative process (hidden positives) the same way
    NAR1 does on train, but in-memory (val is never in `label_corruption`). Returns
    an int8 copy; eps_pos = 0 is a no-op (clean-val anchor).
    """
    y = np.asarray(y_val, dtype=np.int8).copy()
    if eps_pos <= 0.0:
        return y
    pos_idx = np.flatnonzero(y == 1)
    n_flip = min(pos_idx.size, int(math.ceil(eps_pos * pos_idx.size)))
    if n_flip == 0:
        return y
    rng = np.random.default_rng(seed)
    flip = rng.choice(pos_idx, size=n_flip, replace=False)
    y[flip] = 0
    return y


def _run_cell(scenario, level, *, splits, y_noisy, phi_z,
              num_boost_round, n_trials, trial_rounds, seed, rerun):
    out_dir = OUTPUT_ROOT / scenario.label / f"val_{level:g}"
    result_path = out_dir / "result.json"
    if result_path.exists() and not rerun:
        logger.info("[%s | val=%g] already done -- skipping (use --rerun).",
                    scenario.label, level)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("=" * 64)
    logger.info("[curvenet-dirty | %s | val_noise=%g] start (rounds=%d, n_trials=%d)",
                scenario.label, level, num_boost_round, n_trials)
    logger.info("=" * 64)
    t0 = time.perf_counter()

    dirty_y_val = _nar1_corrupt_val(splits.y_val, level, seed)
    n_pos_before = int((np.asarray(splits.y_val) == 1).sum())
    n_pos_after = int((dirty_y_val == 1).sum())
    logger.info("[%s | val=%g] val positives %d -> %d (flipped %d).",
                scenario.label, level, n_pos_before, n_pos_after,
                n_pos_before - n_pos_after)

    best_theta, study_info = curvenet._search_theta(
        phi_z, splits, y_noisy, val_score_y=dirty_y_val, damping="sqrt",
        n_trials=n_trials, trial_rounds=trial_rounds, seed=seed)
    w_best = curvenet._weights(best_theta, phi_z, y_noisy, spw=study_info["spw"])
    (_booster, _evals, _trp, _vp, test_pred,
     _trm, val_metrics, test_metrics, _thr) = curvenet._final_train(
        splits, y_noisy, w_best, num_boost_round=num_boost_round)

    report = common.classification_report_at_thresholds(splits.y_test, test_pred)
    best_f1 = max(report, key=lambda r: r["f1"])
    b0, gamma, beta = curvenet._theta_vector(best_theta)
    coeffs = {"intercept": b0, "gamma": gamma,
              **{name: float(beta[j]) for j, name in enumerate(curvenet.DESCRIPTOR_NAMES)}}

    result = {
        "scenario": {"noise_method": scenario.noise_method,
                     "noise_level": scenario.noise_level, "label": scenario.label},
        "val_noise_level": float(level),
        "val_score": "clean" if level <= 0.0 else "dirty",
        "num_boost_round": int(num_boost_round),
        "test_metrics": test_metrics,         # vs CLEAN test
        "val_metrics": val_metrics,           # vs CLEAN val
        "test_best_f1": best_f1,
        "coefficients": coeffs,
        "study": study_info,                  # best_val_aucpr is vs the DIRTY val
        "elapsed_seconds": time.perf_counter() - t0,
    }
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    logger.info(
        "[%s | val=%g] DONE  CLEAN-test AUCPR=%.4f AUC=%.4f  bestF1=%.4f  "
        "(search's dirty-val AUCPR=%.4f)  in %.1fs -> %s",
        scenario.label, level, test_metrics["aucpr"], test_metrics["auc"],
        best_f1["f1"], study_info["best_val_aucpr"], result["elapsed_seconds"], result_path,
    )


def run(scenarios_tokens, val_levels, *, probe_rounds, num_boost_round,
        n_trials, trial_rounds, seed, rerun):
    pipeline_start = time.perf_counter()
    logger.info("#" * 64)
    logger.info("# CURVENET DIRTY-VAL SWEEP START (val_levels=%s, probe=%d, rounds=%d, trials=%d)",
                ",".join(f"{v:g}" for v in val_levels), probe_rounds, num_boost_round, n_trials)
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
            logger.info("[%s] oracle tau = %.6f -- probing once (reused across val levels).",
                        sc.label, tau)
            try:
                phi, _names, _info = curvenet._probe(
                    splits, y_noisy, probe_rounds=probe_rounds)
                phi_z, _mu, _sd = curvenet._standardise(phi)
            except Exception as e:
                logger.exception("[%s] probe FAILED: %s. Skipping scenario.", sc.label, e)
                continue
            for level in val_levels:
                try:
                    _run_cell(sc, level, splits=splits, y_noisy=y_noisy, phi_z=phi_z,
                              num_boost_round=num_boost_round,
                              n_trials=n_trials, trial_rounds=trial_rounds,
                              seed=seed, rerun=rerun)
                except Exception as e:  # keep going across cells
                    logger.exception("[%s | val=%g] FAILED: %s. Continuing.",
                                     sc.label, level, e)
            del phi, phi_z

    elapsed = time.perf_counter() - pipeline_start
    logger.info("#" * 64)
    logger.info("# CURVENET DIRTY-VAL SWEEP DONE in %.1fs (%.1f min). "
                "Run `python -m main.curvenet_dirty_val.compare` to tabulate.",
                elapsed, elapsed / 60)
    logger.info("#" * 64)


def main():
    parser = argparse.ArgumentParser(
        description="CurveNet dirty-validation (NAR1-corrupted meta-set) sensitivity sweep.")
    parser.add_argument("--scenarios", default=DEFAULT_SCENARIOS,
                        help="Comma-separated scenario tokens (default: %(default)s).")
    parser.add_argument("--val-noise-levels", default=DEFAULT_VAL_NOISE,
                        help="Comma-separated NAR1 positive-flip fractions on val "
                             "(0.0 = clean-val anchor; default: %(default)s).")
    parser.add_argument("--probe-rounds", type=int, default=None,
                        help="Probing boosting rounds; default 1000 (hi_small) / 400 (elliptic).")
    parser.add_argument("--num-boost-round", type=int, default=None,
                        help="Final-train boosting budget; default 1000 (hi_small) / 400 (elliptic).")
    parser.add_argument("--n-trials", type=int, default=DEFAULT_N_TRIALS,
                        help="Optuna trials per cell (default: %(default)d).")
    parser.add_argument("--trial-rounds", type=int, default=DEFAULT_TRIAL_ROUNDS,
                        help="Per-trial reduced boosting budget (default: %(default)d).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="Seed for val corruption + Optuna (default: %(default)d).")
    parser.add_argument("--rerun", action="store_true",
                        help="Recompute cells even if result.json exists.")
    datasets.add_data_argument(parser)
    args = parser.parse_args()
    set_dataset(args.data)

    run(
        scenarios_tokens=args.scenarios,
        val_levels=[float(v) for v in args.val_noise_levels.split(",") if v.strip()],
        probe_rounds=datasets.sensitivity_num_boost_round(
            args.data, args.probe_rounds, DEFAULT_PROBE_ROUNDS),
        num_boost_round=datasets.sensitivity_num_boost_round(
            args.data, args.num_boost_round, DEFAULT_NUM_BOOST_ROUND),
        n_trials=args.n_trials,
        trial_rounds=args.trial_rounds,
        seed=args.seed,
        rerun=args.rerun,
    )


if __name__ == "__main__":
    main()
