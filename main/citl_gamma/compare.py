# main/citl_gamma/compare.py
"""
Tabulate the CitL gamma sweep.

Reads every `data/out/citl_gamma/<scenario>/gamma_<value>/result.json` produced by `run.py`,
writes two CSVs, and logs a verdict justifying the fixed gamma=0.1 main-run choice:

    compare_long.csv     one row per (scenario, gamma): headline metrics + conformal
                         diagnostics (final q, prune-rate, clean-positive prune-rate).
    compare_spread.csv   one row per scenario: best gamma (by test AUCPR), the AUCPR at
                         gamma=0.1, and the spread across the grid (does gamma matter?).

CLI:
    python -m main.citl_gamma.compare
"""

from __future__ import annotations

import argparse

import json

import numpy as np
import pandas as pd

from main.methods import common
from utility import datasets
from utility.logger import get_logger

logger = get_logger(__name__)

DATASET = datasets.DEFAULT_DATASET
OUTPUT_ROOT = datasets.out_root(DATASET) / "citl_gamma"


def set_dataset(dataset: str) -> None:
    """Repoint the harness at a dataset (output dir + parquet/corruption source)."""
    global DATASET, OUTPUT_ROOT
    DATASET = datasets.validate(dataset)
    OUTPUT_ROOT = datasets.out_root(DATASET) / "citl_gamma"

# test-AUCPR spread below this (across the gamma grid) => gamma immaterial here.
ROBUST_AUCPR_SPREAD = 0.01
MAIN_GAMMA = 0.1


def _load_results() -> pd.DataFrame:
    rows = []
    for result_path in sorted(OUTPUT_ROOT.glob("*/*/result.json")):
        with result_path.open(encoding="utf-8") as f:
            r = json.load(f)
        info = r.get("citl", {})
        bc = info.get("by_class", {}) if isinstance(info, dict) else {}
        bf1 = r.get("test_best_f1", {})
        rows.append({
            "scenario": r["scenario"]["label"],
            "gamma": r["gamma"],
            "test_aucpr": r["test_metrics"]["aucpr"],
            "test_auc": r["test_metrics"]["auc"],
            "val_aucpr": r["val_metrics"]["aucpr"],
            "best_f1": bf1.get("f1"),
            "q_final": info.get("q_final"),
            "prune_rate_mean": info.get("prune_rate_mean"),
            "prune_rate_clean_pos": bc.get("prune_rate_clean_pos"),
            "num_boost_round": r.get("num_boost_round"),
        })
    if not rows:
        raise SystemExit(
            f"No result.json under {OUTPUT_ROOT}. Run `python -m main.citl_gamma.run` first.")
    return pd.DataFrame(rows)


def _spread_table(long: pd.DataFrame) -> pd.DataFrame:
    spread_rows = []
    for scenario, g in long.groupby("scenario"):
        gs = g.sort_values("gamma")
        best = gs.loc[gs["test_aucpr"].idxmax()]
        at_main = gs[np.isclose(gs["gamma"], MAIN_GAMMA)]
        spread_rows.append({
            "scenario": scenario,
            "n_gammas": len(gs),
            "best_gamma": float(best["gamma"]),
            "best_aucpr": float(best["test_aucpr"]),
            "aucpr_at_0.1": float(at_main["test_aucpr"].iloc[0]) if not at_main.empty else None,
            "gap_best_vs_0.1": (float(best["test_aucpr"]) - float(at_main["test_aucpr"].iloc[0]))
            if not at_main.empty else None,
            "aucpr_spread": float(gs["test_aucpr"].max() - gs["test_aucpr"].min()),
            "auc_spread": float(gs["test_auc"].max() - gs["test_auc"].min()),
        })
    return pd.DataFrame(spread_rows)


def main():
    parser = argparse.ArgumentParser()
    datasets.add_data_argument(parser)
    set_dataset(parser.parse_args().data)

    long = (_load_results()
            .sort_values(["scenario", "gamma"])
            .reset_index(drop=True))
    spread = _spread_table(long)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    long_path = OUTPUT_ROOT / "compare_long.csv"
    spread_path = OUTPUT_ROOT / "compare_spread.csv"
    long.to_csv(long_path, index=False, float_format="%.6f")
    spread.to_csv(spread_path, index=False, float_format="%.6f")

    logger.info("=" * 84)
    logger.info("CitL gamma sweep -- test AUCPR across the gamma grid")
    logger.info("=" * 84)
    for _, r in long.iterrows():
        logger.info("  %-14s gamma=%-5g  AUCPR=%.4f  AUC=%.4f  bestF1=%.4f  q_final=%s "
                    "prune=%.4f cleanPOS_prune=%s",
                    r["scenario"], r["gamma"], r["test_aucpr"], r["test_auc"],
                    r["best_f1"] if r["best_f1"] is not None else float("nan"),
                    f"{r['q_final']:.3f}" if r["q_final"] is not None else "NA",
                    r["prune_rate_mean"] if r["prune_rate_mean"] is not None else float("nan"),
                    f"{r['prune_rate_clean_pos']:.3f}" if r["prune_rate_clean_pos"] is not None else "NA")

    logger.info("-" * 84)
    logger.info("Per-scenario best gamma vs the fixed 0.1 (small gap + small spread => 0.1 defensible)")
    for _, r in spread.iterrows():
        logger.info("  %-14s best gamma=%.2f (AUCPR=%.4f)  @0.1=%s  gap=%s  AUCPR spread=%.4f",
                    r["scenario"], r["best_gamma"], r["best_aucpr"],
                    f"{r['aucpr_at_0.1']:.4f}" if r["aucpr_at_0.1"] is not None else "NA",
                    f"{r['gap_best_vs_0.1']:+.4f}" if r["gap_best_vs_0.1"] is not None else "NA",
                    r["aucpr_spread"])

    max_spread = float(spread["aucpr_spread"].max())
    worst = spread.loc[spread["aucpr_spread"].idxmax()]
    logger.info("-" * 84)
    logger.info(
        "VERDICT: largest test-AUCPR spread across gamma = %.4f (%s). %s",
        max_spread, worst["scenario"],
        "gamma is immaterial in this range -- the fixed 0.1 is well justified."
        if max_spread < ROBUST_AUCPR_SPREAD else
        "gamma matters in at least one regime -- report the per-scenario best gamma and the "
        "gap vs the fixed 0.1.")
    logger.info("Wrote %s and %s", long_path, spread_path)


if __name__ == "__main__":
    main()
