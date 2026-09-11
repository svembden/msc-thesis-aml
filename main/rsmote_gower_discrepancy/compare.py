# main/rsmote_gower_discrepancy/compare.py
"""
Tabulate the RSMOTE-NC Med2 vs Gower distance comparison.

Reads every `data/out/rsmote_gower_discrepancy/<scenario>/<distance>/result.json`
produced by `run.py`, writes two CSVs, and logs a verdict naming the winning
distance:

    compare_long.csv     one row per (scenario, distance) with the headline
                         metrics + resample diagnostics.
    compare_delta.csv    one row per scenario with the Gower - Med2 deltas
                         (test AUCPR / AUC / log_loss / best-F1).

CLI:
    python -m main.rsmote_gower_discrepancy.compare --data elliptic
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
OUTPUT_ROOT = datasets.out_root(DATASET) / "rsmote_gower_discrepancy"


def set_dataset(dataset: str) -> None:
    """Repoint the harness at a dataset (output dir + parquet/corruption source)."""
    global DATASET, OUTPUT_ROOT
    DATASET = datasets.validate(dataset)
    OUTPUT_ROOT = datasets.out_root(DATASET) / "rsmote_gower_discrepancy"

# Test-set metrics worth comparing head-to-head (Gower - Med2).
DELTA_METRICS = ("aucpr", "auc", "log_loss")
# |mean Gower-Med2 AUCPR| below this => distance looks immaterial for RSMOTE.
IMMATERIAL_AUCPR = 0.01


def _load_results() -> pd.DataFrame:
    rows = []
    for result_path in sorted(OUTPUT_ROOT.glob("*/*/result.json")):
        with result_path.open(encoding="utf-8") as f:
            r = json.load(f)
        ri = r.get("resample_info", {})
        bf1 = r.get("test_best_f1", {})
        rows.append({
            "scenario": r["scenario"]["label"],
            "distance": r["distance"],
            "test_aucpr": r["test_metrics"]["aucpr"],
            "test_auc": r["test_metrics"]["auc"],
            "test_log_loss": r["test_metrics"]["log_loss"],
            "val_aucpr": r["val_metrics"]["aucpr"],
            "best_f1": bf1.get("f1"),
            "best_f1_threshold": bf1.get("threshold"),
            "n_synthetic": ri.get("n_synthetic"),
            "n_noise_filtered": ri.get("n_noise_filtered"),
            "n_safe": ri.get("n_safe"),
            "n_borderline": ri.get("n_borderline"),
            "resample_seconds": ri.get("elapsed_seconds"),
            "num_boost_round": r.get("num_boost_round"),
        })
    if not rows:
        raise SystemExit(
            f"No result.json under {OUTPUT_ROOT}. Run `python -m "
            "main.rsmote_gower_discrepancy.run` first.")
    return pd.DataFrame(rows)


def _delta_table(long: pd.DataFrame) -> pd.DataFrame:
    """Gower - Med2 per scenario (rows that have both arms)."""
    delta_rows = []
    for scenario, g in long.groupby("scenario"):
        by_dist = g.set_index("distance")
        if not {"med2", "gower"}.issubset(by_dist.index):
            logger.warning("[%s] missing an arm (%s) -- skipping delta.",
                           scenario, sorted(by_dist.index))
            continue
        med, gow = by_dist.loc["med2"], by_dist.loc["gower"]
        row = {"scenario": scenario}
        for m in DELTA_METRICS:
            row[f"med2_test_{m}"] = med[f"test_{m}"]
            row[f"gower_test_{m}"] = gow[f"test_{m}"]
            row[f"delta_test_{m}"] = gow[f"test_{m}"] - med[f"test_{m}"]
        row["med2_best_f1"] = med["best_f1"]
        row["gower_best_f1"] = gow["best_f1"]
        row["delta_best_f1"] = (gow["best_f1"] or 0) - (med["best_f1"] or 0)
        delta_rows.append(row)
    return pd.DataFrame(delta_rows)


def main():
    parser = argparse.ArgumentParser()
    datasets.add_data_argument(parser)
    set_dataset(parser.parse_args().data)

    long = _load_results().sort_values(["scenario", "distance"]).reset_index(drop=True)
    delta = _delta_table(long)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    long_path = OUTPUT_ROOT / "compare_long.csv"
    delta_path = OUTPUT_ROOT / "compare_delta.csv"
    long.to_csv(long_path, index=False, float_format="%.6f")
    delta.to_csv(delta_path, index=False, float_format="%.6f")

    logger.info("=" * 72)
    logger.info("RSMOTE-NC Med2 vs Gower -- headline test metrics")
    logger.info("=" * 72)
    for _, r in long.iterrows():
        logger.info("  %-14s %-8s  AUCPR=%.4f  AUC=%.4f  bestF1=%.4f  (n_syn=%s)",
                    r["scenario"], r["distance"], r["test_aucpr"], r["test_auc"],
                    r["best_f1"] if r["best_f1"] is not None else float("nan"),
                    r["n_synthetic"])

    if not delta.empty:
        logger.info("-" * 72)
        logger.info("Gower - Med2 (negative AUCPR/AUC/F1 delta = Med2 better; "
                    "positive log_loss delta = Med2 better)")
        for _, r in delta.iterrows():
            logger.info("  %-14s  dAUCPR=%+.4f  dAUC=%+.4f  dlogloss=%+.4f  dF1=%+.4f",
                        r["scenario"], r["delta_test_aucpr"], r["delta_test_auc"],
                        r["delta_test_log_loss"], r["delta_best_f1"])
        mean_aucpr = float(np.mean(delta["delta_test_aucpr"]))
        mad_aucpr = float(np.mean(np.abs(delta["delta_test_aucpr"])))
        if mad_aucpr < IMMATERIAL_AUCPR:
            winner = ("distance looks immaterial for RSMOTE -- either is "
                      "defensible; keep Med2 for the clean SMOTE-NC/RSMOTE-NC ablation.")
        elif mean_aucpr < 0.0:
            winner = ("Med2 wins -- default RSMOTE to Med2 (unifies the distance "
                      "with SMOTE-NC and matches the reference's Euclidean).")
        else:
            winner = ("Gower wins for RSMOTE -- unexpected vs the SMOTE-NC result; "
                      "investigate before switching.")
        logger.info("-" * 72)
        logger.info("VERDICT: mean Gower-Med2 test AUCPR = %+.4f (mean |delta| = %.4f). %s",
                    mean_aucpr, mad_aucpr, winner)

    logger.info("Wrote %s and %s", long_path, delta_path)


if __name__ == "__main__":
    main()
