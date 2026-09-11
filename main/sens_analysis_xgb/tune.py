# main/sens_analysis_xgb/tune.py
"""Optional Optuna tuning for the XGBoost sensitivity sweep's "tuned" cell.

Not part of the core run→compare flow (run.py ships a baked-in hi_small-tuned
default). Use this to produce a dataset-specific tuned param set: it reuses the
methods-pipeline splits (`common.load_splits`), runs TPE search with median
pruning over the regularization-focused space (subsampling train for speed),
and writes `best_params.json` into `data/out/<dataset>/sens_analysis_xgb/`,
which `run.py` then picks up automatically for its `tuned` / `tuned_sqrt`
cells (or pass it explicitly via `run --params-json`).

CLI:
    python -m main.sens_analysis_xgb.tune [--data elliptic]
        [--n-trials 30] [--subsample-rows 2000000] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import optuna
import xgboost as xgb
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

from main.methods import common
from utility import datasets
from utility.logger import get_logger

logger = get_logger(__name__)


DATASET = datasets.DEFAULT_DATASET
OUTPUT_ROOT = datasets.out_root(DATASET) / "sens_analysis_xgb"


def set_dataset(dataset: str) -> None:
    global DATASET, OUTPUT_ROOT
    DATASET = datasets.validate(dataset)
    OUTPUT_ROOT = datasets.out_root(DATASET) / "sens_analysis_xgb"


DEFAULT_N_TRIALS = 30
DEFAULT_SUBSAMPLE_ROWS = 2_000_000
DEFAULT_SEED = 42

# Per-trial budget. Searching, not refitting.
NUM_BOOST_ROUND = 2000
EARLY_STOPPING_ROUNDS = 30

PRUNER_WARMUP_STEPS = 100
PRUNER_INTERVAL_STEPS = 25
PRUNER_STARTUP_TRIALS = 5
TPE_STARTUP_TRIALS = 10

FIXED_PARAMS = {
    "objective":   "binary:logistic",
    "eval_metric": ["aucpr", "auc", "logloss"],
    "tree_method": "hist",
    "device":      "cpu",
    "seed":        42,
    "nthread":     -1,
}


# =========================================================
# DATA PREP
# =========================================================

def _stratified_subsample(X, y, n_rows, seed):
    """Stratified subsample preserving the original positive class ratio."""
    rng = np.random.default_rng(seed)
    y_arr = np.asarray(y)
    pos_idx = np.flatnonzero(y_arr == 1)
    neg_idx = np.flatnonzero(y_arr == 0)

    pos_rate = len(pos_idx) / len(y_arr)
    n_pos_target = min(max(round(n_rows * pos_rate), 1), len(pos_idx))
    n_neg_target = min(n_rows - n_pos_target, len(neg_idx))

    keep = np.sort(np.concatenate([
        rng.choice(pos_idx, size=n_pos_target, replace=False),
        rng.choice(neg_idx, size=n_neg_target, replace=False),
    ]))
    X_s = X.iloc[keep].reset_index(drop=True)
    y_s = y.iloc[keep].reset_index(drop=True)
    logger.info("Subsampled train: %d -> %d rows (pos=%d, neg=%d, pos_rate=%.6f).",
                len(X), len(X_s), n_pos_target, n_neg_target, pos_rate)
    return X_s, y_s


# =========================================================
# OPTUNA
# =========================================================

class _OptunaPruningCallback(xgb.callback.TrainingCallback):
    def __init__(self, trial):
        self.trial = trial

    def after_iteration(self, model, epoch, evals_log):
        self.trial.report(evals_log["val"]["aucpr"][-1], epoch)
        if self.trial.should_prune():
            raise optuna.TrialPruned()
        return False


def _make_objective(dtrain, dval, scale_pos_weight):
    def objective(trial):
        params = {
            **FIXED_PARAMS,
            "max_depth":        trial.suggest_int("max_depth", 3, 8),
            "min_child_weight": trial.suggest_float("min_child_weight", 5.0, 200.0, log=True),
            "gamma":            trial.suggest_float("gamma", 1e-3, 10.0, log=True),
            "reg_lambda":       trial.suggest_float("reg_lambda", 1.0, 100.0, log=True),
            "reg_alpha":        trial.suggest_float("reg_alpha", 1e-3, 1.0, log=True),
            "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "learning_rate":    trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
            "scale_pos_weight": scale_pos_weight,
        }
        t0 = time.perf_counter()
        evals_result = {}
        booster = xgb.train(
            params, dtrain, num_boost_round=NUM_BOOST_ROUND,
            evals=[(dval, "val")], early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            callbacks=[_OptunaPruningCallback(trial)], verbose_eval=False,
            evals_result=evals_result,
        )
        best_iter = booster.best_iteration
        best_val_aucpr = float(evals_result["val"]["aucpr"][best_iter])
        trial.set_user_attr("best_iteration", int(best_iter))
        trial.set_user_attr("elapsed_seconds", float(time.perf_counter() - t0))
        logger.info("Trial %d  AUCPR(val)=%.4f  best_iter=%d  %.1fs",
                    trial.number, best_val_aucpr, best_iter, time.perf_counter() - t0)
        return best_val_aucpr

    return objective


def _save_artifacts(study, scale_pos_weight):
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    rows = [{
        "trial_number": t.number, "state": t.state.name, "value": t.value,
        "best_iteration": t.user_attrs.get("best_iteration"),
        "elapsed_seconds": t.user_attrs.get("elapsed_seconds"), **t.params,
    } for t in study.trials]
    pd.DataFrame(rows).to_csv(OUTPUT_ROOT / "tuning_trials.csv", index=False, float_format="%.6f")

    summary = {
        "dataset": DATASET,
        "best_value": float(study.best_value),
        "best_trial_number": int(study.best_trial.number),
        "best_iteration": study.best_trial.user_attrs.get("best_iteration"),
        "best_params": study.best_params,
        "n_trials_total": len(study.trials),
        "n_trials_complete": sum(1 for t in study.trials if t.state.name == "COMPLETE"),
        "n_trials_pruned": sum(1 for t in study.trials if t.state.name == "PRUNED"),
    }
    with (OUTPUT_ROOT / "tuning_results.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    # best_params.json — run.py's `tuned` cell picks this up automatically.
    best_params_full = {**FIXED_PARAMS, **study.best_params, "scale_pos_weight": scale_pos_weight}
    with (OUTPUT_ROOT / "best_params.json").open("w", encoding="utf-8") as f:
        json.dump(best_params_full, f, indent=2, default=str)
    logger.info("Saved best params -> %s", OUTPUT_ROOT / "best_params.json")


def run_tuning(n_trials, subsample_rows, seed):
    pipeline_start = time.perf_counter()
    logger.info("#" * 60)
    logger.info("# TUNING START (dataset=%s, n_trials=%d, seed=%d)", DATASET, n_trials, seed)
    logger.info("#" * 60)

    splits = common.load_splits(dataset=DATASET)
    X_train, y_train = splits.X_train, splits.y_train
    X_val, y_val = splits.X_val, splits.y_val

    if subsample_rows and subsample_rows < len(X_train):
        X_train, y_train = _stratified_subsample(X_train, y_train, subsample_rows, seed)
    else:
        logger.info("No subsampling (using full train, n=%d).", len(X_train))

    pos_rate = float(y_train.mean())
    if pos_rate <= 0.0:
        raise RuntimeError("Train has zero positives — cannot tune.")
    scale_pos_weight = math.sqrt((1.0 - pos_rate) / pos_rate)
    logger.info("Train pos_rate=%.6f -> sqrt scale_pos_weight=%.2f", pos_rate, scale_pos_weight)

    dtrain = xgb.QuantileDMatrix(X_train, label=y_train, enable_categorical=True)
    dval = xgb.QuantileDMatrix(X_val, label=y_val, ref=dtrain, enable_categorical=True)

    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=seed, multivariate=True, n_startup_trials=TPE_STARTUP_TRIALS),
        pruner=MedianPruner(n_startup_trials=PRUNER_STARTUP_TRIALS,
                            n_warmup_steps=PRUNER_WARMUP_STEPS,
                            interval_steps=PRUNER_INTERVAL_STEPS),
        study_name=f"sens_xgb_{DATASET}",
    )
    study.optimize(_make_objective(dtrain, dval, scale_pos_weight),
                   n_trials=n_trials, show_progress_bar=False)

    logger.info("Best AUCPR(val)=%.4f at trial %d (best_iter=%s)",
                study.best_value, study.best_trial.number,
                study.best_trial.user_attrs.get("best_iteration"))
    _save_artifacts(study, scale_pos_weight)
    logger.info("# TUNING DONE in %.1fs", time.perf_counter() - pipeline_start)


def main():
    parser = argparse.ArgumentParser(description="Optuna tuning for the XGBoost sensitivity sweep.")
    parser.add_argument("--n-trials", type=int, default=DEFAULT_N_TRIALS,
                        help="Number of Optuna trials (default: %(default)d).")
    parser.add_argument("--subsample-rows", type=int, default=DEFAULT_SUBSAMPLE_ROWS,
                        help="Subsample train to this many rows (0 = no subsampling, "
                             "default: %(default)d).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="Seed for TPE + subsampling (default: %(default)d).")
    datasets.add_data_argument(parser)
    args = parser.parse_args()
    set_dataset(args.data)
    run_tuning(n_trials=args.n_trials, subsample_rows=args.subsample_rows, seed=args.seed)


if __name__ == "__main__":
    main()
