# main/analysis/aggregate.py
"""Tidy cross-dataset CSVs for the Results figures and tables.

Reads `method_runs` (both datasets), the per-dataset opt rescore CSVs
(`main.analysis.rescore_opt`) and every `training_history.csv`, and writes
four tidy files under `data/out/analysis/`:

    results_long.csv     one row per (dataset, method, scenario, budget)
                         with test/val metrics, best-F1 operating point,
                         retention vs the method's own clean baseline and
                         a `stale` flag (pending-rerun rows).
                         budget = "full" (fixed 2500/800 rounds, the
                         primary reporting convention) or "opt" (post-hoc
                         val-AUCPR argmax slice, rescored on test).
    ranking_scenarios.csv  per-(dataset, budget, scenario) AUCPR ranks
    ranking_summary.csv    mean rank over the noise scenarios per method
    drift.csv            per-run val-AUCPR trajectory summary:
                         peak, final, (peak-final)/peak, peak position
    val_curves.csv       downsampled per-round val AUCPR (every 100
                         rounds hi_small / 25 elliptic, plus the argmax
                         and final rounds) with a %-of-budget x column

Usage:
    python -m main.analysis.aggregate
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import psycopg

from main.analysis import style
from main.analysis.rescore_opt import OUT_NAME as OPT_CSV_NAME
from utility import DB_CONFIG, datasets
from utility.logger import get_logger

logger = get_logger(__name__)

CURVE_STRIDE = {"hi_small": 100, "elliptic": 25}


# =========================================================
# SOURCES
# =========================================================

def _load_method_runs() -> pd.DataFrame:
    with psycopg.connect(**DB_CONFIG) as conn, conn.cursor() as cur:
        cur.execute("""
            SELECT dataset, method, noise_method, noise_level, finished_at,
                   num_boost_round, train_pos_rate_noisy, scale_pos_weight,
                   val_metrics, test_metrics, test_threshold_report
            FROM method_runs
        """)
        cols = [d.name for d in cur.description]
        rows = cur.fetchall()
    df = pd.DataFrame(rows, columns=cols)
    logger.info("Loaded %d method_runs rows.", len(df))
    return df


def _load_opt_csvs() -> pd.DataFrame:
    frames = []
    for dataset in datasets.VALID_DATASETS:
        path = style.dataset_analysis_dir(dataset) / OPT_CSV_NAME
        if not path.exists():
            logger.warning("Missing %s — run main.analysis.rescore_opt --data %s "
                           "first; opt rows for this dataset will be absent.",
                           path, dataset)
            continue
        frames.append(pd.read_csv(path))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    logger.info("Loaded %d opt-rescore rows.", len(df))
    return df


def _best_f1_from_report(report) -> dict:
    if isinstance(report, str):
        report = json.loads(report)
    if not report:
        return {"f1": np.nan, "threshold": np.nan,
                "precision": np.nan, "recall": np.nan}
    best = max(report, key=lambda r: r["f1"])
    return {"f1": best["f1"], "threshold": best["threshold"],
            "precision": best["precision"], "recall": best["recall"]}


def _json(value) -> dict:
    return json.loads(value) if isinstance(value, str) else (value or {})


# =========================================================
# RESULTS_LONG
# =========================================================

def build_results_long(runs: pd.DataFrame, opt: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in runs.iterrows():
        scenario = style.scenario_label(r["noise_method"], r["noise_level"])
        stale = style.is_stale(r["dataset"], r["method"], r["finished_at"])
        val_m, test_m = _json(r["val_metrics"]), _json(r["test_metrics"])
        f1 = _best_f1_from_report(r["test_threshold_report"])
        rows.append({
            "dataset": r["dataset"],
            "method": r["method"],
            "family": style.METHOD_FAMILY.get(r["method"], "?"),
            "noise_method": r["noise_method"],
            "noise_level": float(r["noise_level"]),
            "scenario": scenario,
            "budget": "full",
            "test_aucpr": test_m.get("aucpr", np.nan),
            "test_auc": test_m.get("auc", np.nan),
            "test_logloss": test_m.get("log_loss", np.nan),
            "val_aucpr": val_m.get("aucpr", np.nan),
            "best_f1": f1["f1"],
            "best_f1_threshold": f1["threshold"],
            "precision": f1["precision"],
            "recall": f1["recall"],
            "n_rounds": int(r["num_boost_round"]),
            "opt_iteration": np.nan,
            "finished_at": str(r["finished_at"]),
            "stale": stale,
        })

    # `finished_at`/staleness belongs to the RUN, not the budget variant.
    run_meta = {
        (row["dataset"], row["method"], row["scenario"]):
            (row["finished_at"], row["stale"])
        for row in rows
    }
    for _, r in opt.iterrows():
        finished_at, stale = run_meta.get(
            (r["dataset"], r["method"], r["scenario"]), (None, False)
        )
        rows.append({
            "dataset": r["dataset"],
            "method": r["method"],
            "family": style.METHOD_FAMILY.get(r["method"], "?"),
            "noise_method": r["noise_method"],
            "noise_level": float(r["noise_level"]),
            "scenario": r["scenario"],
            "budget": "opt",
            "test_aucpr": r["test_aucpr_opt"],
            "test_auc": r["test_auc_opt"],
            "test_logloss": r["test_logloss_opt"],
            "val_aucpr": r["val_aucpr_at_opt"],
            "best_f1": r["best_f1_opt"],
            "best_f1_threshold": r["best_f1_threshold_opt"],
            "precision": r["precision_at_best_f1_opt"],
            "recall": r["recall_at_best_f1_opt"],
            "n_rounds": int(r["opt_n_trees"]),
            "opt_iteration": int(r["opt_iteration"]),
            "finished_at": finished_at,
            "stale": stale,
        })

    df = pd.DataFrame(rows)

    # Retention vs the method's own clean baseline (same dataset+budget).
    base = (
        df[df["scenario"] == style.BASELINE_LABEL]
        .set_index(["dataset", "method", "budget"])["test_aucpr"]
        .rename("test_aucpr_baseline")
    )
    df = df.join(base, on=["dataset", "method", "budget"])
    df["retention"] = df["test_aucpr"] / df["test_aucpr_baseline"]

    method_rank = {m: i for i, m in enumerate(style.METHOD_ORDER)}
    scen_rank = {s: i for i, s in enumerate(style.SCENARIO_ORDER)}
    df = df.sort_values(
        by=["dataset", "budget", "method", "scenario"],
        key=lambda col: (col.map(method_rank) if col.name == "method"
                         else col.map(scen_rank) if col.name == "scenario"
                         else col),
        kind="stable",
    ).reset_index(drop=True)
    return df


# =========================================================
# RANKING
# =========================================================

def build_ranking(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    per = results.copy()
    per["rank"] = (
        per.groupby(["dataset", "budget", "scenario"])["test_aucpr"]
        .rank(ascending=False, method="average")
    )
    scen = per[["dataset", "budget", "scenario", "noise_method", "noise_level",
                "method", "family", "test_aucpr", "rank", "stale"]]

    noise_only = per[per["scenario"] != style.BASELINE_LABEL]
    summary = (
        noise_only.groupby(["dataset", "budget", "method", "family"])
        .agg(mean_rank=("rank", "mean"),
             mean_test_aucpr=("test_aucpr", "mean"),
             mean_retention=("retention", "mean"),
             n_scenarios=("rank", "count"),
             any_stale=("stale", "any"))
        .reset_index()
    )
    baseline_rank = (
        per[per["scenario"] == style.BASELINE_LABEL]
        .set_index(["dataset", "budget", "method"])["rank"]
        .rename("baseline_rank")
    )
    summary = summary.join(baseline_rank, on=["dataset", "budget", "method"])
    summary = summary.sort_values(["dataset", "budget", "mean_rank"]).reset_index(drop=True)
    return scen, summary


# =========================================================
# TRAINING-HISTORY DERIVATIVES
# =========================================================

def build_history_derivatives() -> tuple[pd.DataFrame, pd.DataFrame]:
    drift_rows, curve_rows = [], []
    for dataset in datasets.VALID_DATASETS:
        stride = CURVE_STRIDE[dataset]
        root = datasets.methods_output_root(dataset)
        for method in style.METHOD_ORDER:
            method_root = root / method
            if not method_root.exists():
                continue
            for scenario_dir in sorted(p for p in method_root.iterdir() if p.is_dir()):
                hist_path = scenario_dir / "training_history.csv"
                if not hist_path.exists():
                    continue
                hist = pd.read_csv(hist_path)
                if "val_aucpr" not in hist.columns:
                    logger.warning("[%s/%s/%s] no val_aucpr column — skipped.",
                                   dataset, method, scenario_dir.name)
                    continue
                val = hist["val_aucpr"].to_numpy(dtype=np.float64)
                n = len(val)
                peak_iter = int(np.argmax(val))
                peak, final = float(val[peak_iter]), float(val[-1])
                noise_method, noise_level = style.parse_scenario_dirname(scenario_dir.name)
                drift_rows.append({
                    "dataset": dataset,
                    "method": method,
                    "family": style.METHOD_FAMILY.get(method, "?"),
                    "noise_method": noise_method,
                    "noise_level": noise_level,
                    "scenario": scenario_dir.name,
                    "n_rounds": n,
                    "peak_iteration": peak_iter,
                    "peak_frac": peak_iter / max(n - 1, 1),
                    "val_aucpr_peak": peak,
                    "val_aucpr_final": final,
                    "rel_drift": (peak - final) / peak if peak > 0 else np.nan,
                })
                idx = sorted(set(range(0, n, stride)) | {peak_iter, n - 1})
                for i in idx:
                    curve_rows.append({
                        "dataset": dataset,
                        "method": method,
                        "family": style.METHOD_FAMILY.get(method, "?"),
                        "noise_method": noise_method,
                        "noise_level": noise_level,
                        "scenario": scenario_dir.name,
                        "iteration": i,
                        "frac_budget": i / max(n - 1, 1),
                        "val_aucpr": float(val[i]),
                        "is_opt": i == peak_iter,
                        "is_final": i == n - 1,
                    })
    drift = pd.DataFrame(drift_rows)
    curves = pd.DataFrame(curve_rows)
    logger.info("History derivatives: %d runs with curves, %d curve points.",
                len(drift), len(curves))
    return drift, curves


# =========================================================
# MAIN
# =========================================================

def main():
    style.ANALYSIS_OUT.mkdir(parents=True, exist_ok=True)

    runs = _load_method_runs()
    opt = _load_opt_csvs()

    results = build_results_long(runs, opt)
    out = style.ANALYSIS_OUT / "results_long.csv"
    results.to_csv(out, index=False, float_format="%.6f")
    logger.info("Wrote %d rows → %s", len(results), out)

    scen, summary = build_ranking(results)
    scen.to_csv(style.ANALYSIS_OUT / "ranking_scenarios.csv",
                index=False, float_format="%.6f")
    summary.to_csv(style.ANALYSIS_OUT / "ranking_summary.csv",
                   index=False, float_format="%.6f")
    logger.info("Wrote ranking_scenarios.csv (%d) and ranking_summary.csv (%d).",
                len(scen), len(summary))

    drift, curves = build_history_derivatives()
    drift.to_csv(style.ANALYSIS_OUT / "drift.csv", index=False, float_format="%.6f")
    curves.to_csv(style.ANALYSIS_OUT / "val_curves.csv", index=False, float_format="%.6f")
    logger.info("Wrote drift.csv (%d) and val_curves.csv (%d).",
                len(drift), len(curves))

    n_stale = int(results.loc[results["budget"] == "full", "stale"].sum())
    if n_stale:
        logger.warning(
            "%d full-budget rows are flagged STALE (pending reruns — see "
            "style.STALE_BEFORE). Figures hatch/drop them until rerun.", n_stale,
        )


if __name__ == "__main__":
    main()
