# main/sens_analysis_xgb/run.py
"""XGBoost hyperparameter × class-weighting sensitivity sweep.

The discrepancy-harness form of the old preprocess→tune→train→eval pipeline.
Instead of four stages it is now one `run.py` + one `compare.py` (cf.
`citl_gamma`, `smote_gower_discrepancy`): reuse the methods-pipeline splits
(`common.load_splits`) + noise injection (`common.apply_corruption`), then for
each scenario sweep a 2×2 config grid and ask **do the parameters move the
XGBoost result, weighted or unweighted?**

The grid (config name → param set × class weighting):

    untuned       library-ish defaults (`common.DEFAULT_XGB_PARAMS`), spw = 1
    untuned_sqrt  same params,                                        spw = sqrt((1-p̃)/p̃)
    tuned         the Optuna-found params (`TUNED_PARAMS`),           spw = 1
    tuned_sqrt    same tuned params,                                  spw = sqrt(...)

`p̃` is the NOISY train positive rate (the labels the model trains on), and the
sqrt-damped spw is the project's tuned `xgb_spw` scheme. Each cell trains with
early stopping on the (clean) val split, so `best_iteration` is recorded too —
that is the original purpose of this pipeline (justifying the methods pipeline's
fixed `NUM_BOOST_ROUND = 2500`). Metrics are always vs CLEAN labels.

The "tuned" params default to the inlined hi_small Optuna result; for another
dataset run `python -m main.sens_analysis_xgb.tune --data <d>` first (it writes
`best_params.json` next to the results, which this picks up automatically) or
pass `--params-json`.

CLI:
    python -m main.sens_analysis_xgb.run [--data elliptic]
        [--scenarios baseline,NCAR:0.20,NAR1:0.70]
        [--configs untuned,untuned_sqrt,tuned,tuned_sqrt]
        [--num-boost-round 5000] [--early-stopping-rounds 50]
        [--params-json PATH] [--rerun]
    python -m main.sens_analysis_xgb.compare [--data elliptic]
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import psycopg
import xgboost as xgb

from main.methods import common, scenarios as scn
from utility import DB_CONFIG, datasets
from utility.logger import get_logger

logger = get_logger(__name__)


DATASET = datasets.DEFAULT_DATASET
OUTPUT_ROOT = datasets.out_root(DATASET) / "sens_analysis_xgb"


def set_dataset(dataset: str) -> None:
    """Repoint the harness at a dataset (output dir + split/corruption source)."""
    global DATASET, OUTPUT_ROOT
    DATASET = datasets.validate(dataset)
    OUTPUT_ROOT = datasets.out_root(DATASET) / "sens_analysis_xgb"


DEFAULT_SCENARIOS = "baseline"
DEFAULT_NUM_BOOST_ROUND = 5000
DEFAULT_EARLY_STOPPING_ROUNDS = 50

# The "tuned" hyperparameters: the Optuna result from the hi_small search
# (regularization-heavy — the first unregularized run severely overfit). For a
# different dataset, `tune.py` writes a `best_params.json` that overrides this.
TUNED_PARAMS = {
    "objective":        "binary:logistic",
    "eval_metric":      ["aucpr", "auc", "logloss"],
    "tree_method":      "hist",
    "device":           "cpu",
    "max_depth":        7,
    "min_child_weight": 72.96187188738989,
    "gamma":            2.457104910124578,
    "reg_lambda":       2.3082151467405896,
    "reg_alpha":        0.5022161769961553,
    "subsample":        0.5389891944518591,
    "colsample_bytree": 0.9771559715746083,
    "learning_rate":    0.04731774632483353,
}

# config name -> (param-set key, weighted?)
CONFIGS = {
    "untuned":      ("untuned", False),
    "untuned_sqrt": ("untuned", True),
    "tuned":        ("tuned", False),
    "tuned_sqrt":   ("tuned", True),
}


def _resolve_tuned_params(params_json: str | None) -> dict:
    """Tuned param set: explicit --params-json > dataset best_params.json > inlined."""
    path = None
    if params_json:
        path = params_json
    elif (OUTPUT_ROOT / "best_params.json").exists():
        path = OUTPUT_ROOT / "best_params.json"
    if path is None:
        logger.info("Tuned params: inlined hi_small Optuna result (no best_params.json "
                    "for dataset=%s; run `tune --data %s` to tune it).", DATASET, DATASET)
        return dict(TUNED_PARAMS)
    with open(path, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    loaded.pop("scale_pos_weight", None)  # recomputed per cell
    logger.info("Tuned params: loaded %d keys from %s.", len(loaded), path)
    return loaded


def _sqrt_spw(y_noisy: np.ndarray) -> float:
    """sqrt-damped scale_pos_weight on the noisy train positive rate (xgb_spw scheme)."""
    p = float(np.mean(y_noisy))
    if p <= 0.0 or p >= 1.0:
        return 1.0
    return math.sqrt((1.0 - p) / p)


def _train_eval_cell(splits, y_noisy, param_set, weighted, spw, *,
                     num_boost_round, early_stopping_rounds):
    """Train one config with early stopping; eval the best-iteration slice vs CLEAN labels."""
    dtrain = xgb.QuantileDMatrix(splits.X_train, label=y_noisy, enable_categorical=True)
    dval = xgb.QuantileDMatrix(splits.X_val, label=splits.y_val, ref=dtrain,
                               enable_categorical=True)
    dtest = xgb.QuantileDMatrix(splits.X_test, label=splits.y_test, ref=dtrain,
                                enable_categorical=True)

    params = {**param_set, "scale_pos_weight": (spw if weighted else 1.0)}
    evals_result: dict = {}
    booster = xgb.train(
        params, dtrain, num_boost_round=num_boost_round,
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=early_stopping_rounds,
        verbose_eval=False, evals_result=evals_result,
    )
    best_iter = int(booster.best_iteration)
    # Score the best-iteration slice (deterministic, independent of predict's
    # default iteration handling) — the methods pipeline's model_opt idiom.
    sliced = booster[0: best_iter + 1]

    _, train_metrics = common.evaluate_split("train", sliced, dtrain, splits.y_train)
    _, val_metrics = common.evaluate_split("val", sliced, dval, splits.y_val)
    test_pred, test_metrics = common.evaluate_split("test", sliced, dtest, splits.y_test)
    report = common.classification_report_at_thresholds(splits.y_test, test_pred)
    best_f1 = max(report, key=lambda r: r["f1"])

    return {
        "scale_pos_weight": float(params["scale_pos_weight"]),
        "best_iteration": best_iter,
        "rounds_trained": len(evals_result["val"]["aucpr"]),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_best_f1": best_f1,
        "params": params,
    }


def _run_cell(scenario, config_name, splits, y_noisy, spw, tuned_params, *,
              num_boost_round, early_stopping_rounds, rerun):
    out_dir = OUTPUT_ROOT / scenario.label / config_name
    result_path = out_dir / "result.json"
    if result_path.exists() and not rerun:
        logger.info("[%s | %s] already done -- skipping (use --rerun).",
                    scenario.label, config_name)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    param_key, weighted = CONFIGS[config_name]
    param_set = tuned_params if param_key == "tuned" else common.DEFAULT_XGB_PARAMS

    logger.info("=" * 64)
    logger.info("[sens-xgb | %s | %s] start (params=%s, weighted=%s, max_rounds=%d)",
                scenario.label, config_name, param_key, weighted, num_boost_round)
    logger.info("=" * 64)
    t0 = time.perf_counter()

    cell = _train_eval_cell(
        splits, y_noisy, param_set, weighted, spw,
        num_boost_round=num_boost_round, early_stopping_rounds=early_stopping_rounds,
    )

    result = {
        "scenario": {"noise_method": scenario.noise_method,
                     "noise_level": scenario.noise_level, "label": scenario.label},
        "config": config_name,
        "param_set": param_key,
        "weighted": weighted,
        "num_boost_round": int(num_boost_round),
        "early_stopping_rounds": int(early_stopping_rounds),
        "elapsed_seconds": time.perf_counter() - t0,
        **cell,
    }
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    logger.info(
        "[%s | %s] DONE  best_iter=%d  test AUCPR=%.4f  AUC=%.4f  best_F1=%.4f  "
        "spw=%.2f  in %.1fs -> %s",
        scenario.label, config_name, cell["best_iteration"],
        cell["test_metrics"]["aucpr"], cell["test_metrics"]["auc"],
        cell["test_best_f1"]["f1"], cell["scale_pos_weight"],
        result["elapsed_seconds"], result_path,
    )


def run(scenarios_tokens, config_names, *, num_boost_round, early_stopping_rounds,
        params_json, rerun):
    bad = [c for c in config_names if c not in CONFIGS]
    if bad:
        raise SystemExit(f"unknown --configs {bad}; valid: {list(CONFIGS)}")

    pipeline_start = time.perf_counter()
    logger.info("#" * 64)
    logger.info("# SENS-XGB SWEEP START (dataset=%s, configs=%s, max_rounds=%d)",
                DATASET, ",".join(config_names), num_boost_round)
    logger.info("#" * 64)

    scenario_list = scn.parse_scenario_list(scenarios_tokens)
    if not scenario_list:
        raise SystemExit("no scenarios parsed from --scenarios.")
    logger.info("Scenarios: %s | configs: %s",
                ", ".join(s.label for s in scenario_list), config_names)

    tuned_params = _resolve_tuned_params(params_json)
    splits = common.load_splits(dataset=DATASET)
    with psycopg.connect(**DB_CONFIG) as conn:
        for sc in scenario_list:
            y_noisy = common.apply_corruption(
                splits.y_train, splits.tid_train, conn, sc.noise_method, sc.noise_level,
                dataset=DATASET)
            spw = _sqrt_spw(y_noisy)
            logger.info("[%s] noisy train pos_rate=%.6f -> sqrt-spw=%.2f",
                        sc.label, float(np.mean(y_noisy)), spw)
            for config_name in config_names:
                try:
                    _run_cell(sc, config_name, splits, y_noisy, spw, tuned_params,
                              num_boost_round=num_boost_round,
                              early_stopping_rounds=early_stopping_rounds, rerun=rerun)
                except Exception as e:  # keep going across cells
                    logger.exception("[%s | %s] FAILED: %s. Continuing.",
                                     sc.label, config_name, e)

    elapsed = time.perf_counter() - pipeline_start
    logger.info("#" * 64)
    logger.info("# SENS-XGB SWEEP DONE in %.1fs (%.1f min). "
                "Run `python -m main.sens_analysis_xgb.compare --data %s` to tabulate.",
                elapsed, elapsed / 60, DATASET)
    logger.info("#" * 64)


def main():
    parser = argparse.ArgumentParser(
        description="XGBoost tuned-vs-untuned × weighted-vs-unweighted sensitivity sweep.")
    parser.add_argument("--scenarios", default=DEFAULT_SCENARIOS,
                        help="Comma-separated scenario tokens (default: %(default)s).")
    parser.add_argument("--configs", default=",".join(CONFIGS),
                        help="Comma-separated config cells to run (default: all four).")
    parser.add_argument("--num-boost-round", type=int, default=DEFAULT_NUM_BOOST_ROUND,
                        help="Max boosting rounds; early stopping cuts it (default: %(default)d).")
    parser.add_argument("--early-stopping-rounds", type=int,
                        default=DEFAULT_EARLY_STOPPING_ROUNDS,
                        help="Early-stopping patience on val AUCPR (default: %(default)d).")
    parser.add_argument("--params-json", default=None,
                        help="Override the tuned param set (e.g. an elliptic best_params.json).")
    parser.add_argument("--rerun", action="store_true",
                        help="Recompute cells even if result.json exists.")
    datasets.add_data_argument(parser)
    args = parser.parse_args()
    set_dataset(args.data)

    run(
        scenarios_tokens=args.scenarios,
        config_names=[c.strip() for c in args.configs.split(",") if c.strip()],
        num_boost_round=args.num_boost_round,
        early_stopping_rounds=args.early_stopping_rounds,
        params_json=args.params_json,
        rerun=args.rerun,
    )


if __name__ == "__main__":
    main()
