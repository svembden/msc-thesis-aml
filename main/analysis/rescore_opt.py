# main/analysis/rescore_opt.py
"""Test metrics at the post-hoc optimal iteration, for every finished run.

The benchmark's `method_runs` metrics come from the FULL fixed-budget
booster (2500 rounds hi_small / 800 elliptic); `optimal_iteration` in
`training_metadata.json` records the val-AUCPR-argmax slice but only with
train/val metrics. This one-shot rescores that slice on the clean TEST
split — the missing number needed to report "full budget vs post-hoc
optimal stopping" side by side.

Per (method, scenario) artifact dir:
    1. read `optimal_iteration` from `training_metadata.json`
       (fallback: recompute it from `training_history.csv`);
    2. load `model.json`, predict test with iteration_range=(0, n_trees)
       (prediction is binning-independent, so a plain DMatrix is exact);
    3. score vs clean test labels (AUC / AUCPR / log-loss + best-F1 row).

Output: `data/out/<dataset>/analysis/opt_test_metrics.csv`.

Incremental by model.json mtime — rerunning after the pending method
reruns recomputes exactly the refreshed scenarios. `--force` redoes all.

Usage:
    python -m main.analysis.rescore_opt --data hi_small
    python -m main.analysis.rescore_opt --data elliptic --method ulc --force
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from main.analysis import style
from main.methods import common
from utility import datasets
from utility.logger import get_logger

logger = get_logger(__name__)

OUT_NAME = "opt_test_metrics.csv"

COLUMNS = [
    "dataset", "method", "noise_method", "noise_level", "scenario",
    "opt_iteration", "opt_n_trees", "n_rounds_trained", "rounds_since_best",
    "val_aucpr_at_opt",
    "test_aucpr_opt", "test_auc_opt", "test_logloss_opt",
    "best_f1_opt", "best_f1_threshold_opt",
    "precision_at_best_f1_opt", "recall_at_best_f1_opt",
    "test_aucpr_full", "test_auc_full", "test_logloss_full",
    "opt_source", "model_mtime_ns",
]


def _load_test_split(dataset: str) -> tuple[pd.DataFrame, pd.Series]:
    """Test features + clean labels only (no need to pay for train/val)."""
    path = datasets.split_paths(dataset)["test"]
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — run main.methods.preprocess --data {dataset} first."
        )
    df = pd.read_parquet(path, engine="pyarrow")
    y = df["is_laundering"].astype("int8")
    X = df.drop(columns=["transaction_id", "is_laundering"])
    logger.info("Loaded %s test split: n=%d, pos=%d.", dataset, len(y), int(y.sum()))
    return X, y


def _evals_result_from_history(history_csv: Path) -> dict:
    """Invert save_training_history's `<split>_<metric>` CSV columns."""
    df = pd.read_csv(history_csv)
    evals: dict[str, dict[str, list]] = {}
    for col in df.columns:
        if col == "iteration":
            continue
        split, _, metric = col.partition("_")
        if metric:
            evals.setdefault(split, {})[metric] = df[col].tolist()
    return evals


def _optimal_iteration_info(scenario_dir: Path) -> tuple[dict, str] | None:
    """`optimal_iteration` block from metadata, else recomputed from history."""
    meta_path = scenario_dir / "training_metadata.json"
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        opt = meta.get("optimal_iteration")
        if opt and "n_trees" in opt:
            return {"opt": opt, "meta": meta}, "metadata"
    history_path = scenario_dir / "training_history.csv"
    if history_path.exists():
        evals = _evals_result_from_history(history_path)
        try:
            opt = common.compute_optimal_iteration(
                evals, metric="aucpr", maximize=True, split="val"
            )
        except ValueError as e:
            logger.warning("[%s] cannot recompute optimal iteration: %s",
                           scenario_dir, e)
            return None
        meta = {}
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
        return {"opt": opt, "meta": meta}, "history"
    return None


def _best_f1_row(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Best-F1 operating point over the shared threshold grid (quiet)."""
    best = {"f1": -1.0, "threshold": np.nan, "precision": np.nan, "recall": np.nan}
    pos = y_true == 1
    n_pos = int(pos.sum())
    for thr in common.PREDICTION_THRESHOLDS:
        pred_pos = y_pred >= thr
        tp = int(np.sum(pred_pos & pos))
        fp = int(np.sum(pred_pos & ~pos))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(n_pos, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        if f1 > best["f1"]:
            best = {"f1": f1, "threshold": float(thr),
                    "precision": prec, "recall": rec}
    return best


def _rescore_one(
    scenario_dir: Path,
    dataset: str,
    method: str,
    dtest: xgb.DMatrix,
    y_test: np.ndarray,
) -> dict | None:
    model_path = scenario_dir / "model.json"
    info = _optimal_iteration_info(scenario_dir)
    if info is None:
        logger.warning("[%s/%s] no optimal-iteration info (missing metadata AND "
                       "history) — skipping.", method, scenario_dir.name)
        return None
    payload, source = info
    opt, meta = payload["opt"], payload["meta"]

    booster = xgb.Booster()
    booster.load_model(str(model_path))
    n_in_model = booster.num_boosted_rounds()
    n_trees = min(int(opt["n_trees"]), n_in_model)
    if n_trees != int(opt["n_trees"]):
        logger.warning("[%s/%s] opt n_trees=%s exceeds model trees=%d — clamped.",
                       method, scenario_dir.name, opt["n_trees"], n_in_model)

    y_pred = booster.predict(dtest, iteration_range=(0, n_trees))

    aucpr = float(average_precision_score(y_test, y_pred))
    auc = float(roc_auc_score(y_test, y_pred))
    ll = float(log_loss(y_test, y_pred, labels=[0, 1]))
    f1_row = _best_f1_row(y_test, y_pred)

    full_test = (meta.get("metrics") or {}).get("test") or {}
    noise_method, noise_level = style.parse_scenario_dirname(scenario_dir.name)

    # Sanity: when the optimum IS the final round, the rescore must
    # reproduce the recorded full-budget test AUCPR (same trees, same rows).
    full_aucpr = full_test.get("aucpr")
    if n_trees == n_in_model and full_aucpr is not None:
        if abs(aucpr - float(full_aucpr)) > 1e-4:
            logger.warning(
                "[%s/%s] opt==full but rescored AUCPR %.6f != recorded %.6f",
                method, scenario_dir.name, aucpr, float(full_aucpr),
            )

    return {
        "dataset": dataset,
        "method": method,
        "noise_method": noise_method,
        "noise_level": noise_level,
        "scenario": scenario_dir.name,
        "opt_iteration": int(opt["iteration"]),
        "opt_n_trees": n_trees,
        "n_rounds_trained": int(opt["n_rounds_trained"]),
        "rounds_since_best": int(opt["rounds_since_best"]),
        "val_aucpr_at_opt": float(opt["best_score"]),
        "test_aucpr_opt": aucpr,
        "test_auc_opt": auc,
        "test_logloss_opt": ll,
        "best_f1_opt": f1_row["f1"],
        "best_f1_threshold_opt": f1_row["threshold"],
        "precision_at_best_f1_opt": f1_row["precision"],
        "recall_at_best_f1_opt": f1_row["recall"],
        "test_aucpr_full": full_test.get("aucpr", np.nan),
        "test_auc_full": full_test.get("auc", np.nan),
        "test_logloss_full": full_test.get("log_loss", np.nan),
        "opt_source": source,
        "model_mtime_ns": model_path.stat().st_mtime_ns,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    datasets.add_data_argument(parser)
    parser.add_argument("--method", action="append",
                        help="Restrict to one or more methods (repeatable).")
    parser.add_argument("--force", action="store_true",
                        help="Recompute every scenario, ignoring the cached CSV.")
    args = parser.parse_args()
    dataset = args.data

    out_dir = style.dataset_analysis_dir(dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / OUT_NAME

    cached: dict[tuple[str, str], dict] = {}
    if out_csv.exists() and not args.force:
        prev = pd.read_csv(out_csv)
        cached = {(r["method"], r["scenario"]): r.to_dict()
                  for _, r in prev.iterrows()}
        logger.info("Loaded %d cached rows from %s.", len(cached), out_csv)

    methods = args.method or [m for m in style.METHOD_ORDER]
    root = datasets.methods_output_root(dataset)

    X_test, y_test = _load_test_split(dataset)
    dtest = xgb.DMatrix(X_test, enable_categorical=True)
    y_test = y_test.to_numpy()
    del X_test

    rows: list[dict] = []
    n_new = n_cached = n_skipped = 0
    t0 = time.perf_counter()
    for method in methods:
        method_root = root / method
        if not method_root.exists():
            logger.warning("No artifact dir for method `%s` (%s) — skipping "
                           "(rerun pending?).", method, method_root)
            continue
        for scenario_dir in sorted(p for p in method_root.iterdir() if p.is_dir()):
            model_path = scenario_dir / "model.json"
            if not model_path.exists():
                logger.warning("[%s/%s] no model.json — skipping.",
                               method, scenario_dir.name)
                n_skipped += 1
                continue
            key = (method, scenario_dir.name)
            mtime = model_path.stat().st_mtime_ns
            prev_row = cached.get(key)
            if prev_row is not None and int(prev_row["model_mtime_ns"]) == mtime:
                rows.append(prev_row)
                n_cached += 1
                continue
            row = _rescore_one(scenario_dir, dataset, method, dtest, y_test)
            if row is None:
                n_skipped += 1
                continue
            rows.append(row)
            n_new += 1
            logger.info(
                "[%s/%s] opt iter=%d/%d  test AUCPR opt=%.4f vs full=%.4f  "
                "(%d done, %.0fs elapsed)",
                method, scenario_dir.name, row["opt_iteration"],
                row["n_rounds_trained"] - 1, row["test_aucpr_opt"],
                float(row["test_aucpr_full"]) if pd.notna(row["test_aucpr_full"]) else float("nan"),
                n_new, time.perf_counter() - t0,
            )

    if not rows:
        logger.warning("Nothing rescored for %s — no output written.", dataset)
        return

    df = pd.DataFrame(rows, columns=COLUMNS)
    method_rank = {m: i for i, m in enumerate(style.METHOD_ORDER)}
    scen_rank = {s: i for i, s in enumerate(style.SCENARIO_ORDER)}
    df = df.sort_values(
        by=["method", "scenario"],
        key=lambda col: (col.map(method_rank) if col.name == "method"
                         else col.map(scen_rank)),
        kind="stable",
    )
    df.to_csv(out_csv, index=False, float_format="%.6f")
    logger.info(
        "Rescore for `%s` complete in %.0fs: %d new, %d cached, %d skipped → %s",
        dataset, time.perf_counter() - t0, n_new, n_cached, n_skipped, out_csv,
    )


if __name__ == "__main__":
    main()
