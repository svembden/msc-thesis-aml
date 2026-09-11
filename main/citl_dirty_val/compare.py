# main/citl_dirty_val/compare.py
"""
Tabulate the CitL dirty-calibration sensitivity sweep.

Reads every `data/out/citl_dirty_val/<scenario>/val_<level>/result.json` produced by
`run.py`, writes two CSVs, and logs a verdict on whether CitL survives a noisy calibration
set A:

    compare_long.csv    one row per (scenario, val_noise_level): CLEAN-test metrics + the
                        conformal diagnostics (final q, prune-rate, clean-positive prune-rate).
    compare_delta.csv   one row per (scenario, val_noise_level>0): drop in CLEAN-test AUCPR/AUC
                        vs that scenario's clean-A anchor (level 0.0).

CLI:
    python -m main.citl_dirty_val.compare
"""

from __future__ import annotations

import argparse

import json

import pandas as pd

from main.methods import common
from utility import datasets
from utility.logger import get_logger

logger = get_logger(__name__)

DATASET = datasets.DEFAULT_DATASET
OUTPUT_ROOT = datasets.out_root(DATASET) / "citl_dirty_val"


def set_dataset(dataset: str) -> None:
    """Repoint the harness at a dataset (output dir + parquet/corruption source)."""
    global DATASET, OUTPUT_ROOT
    DATASET = datasets.validate(dataset)
    OUTPUT_ROOT = datasets.out_root(DATASET) / "citl_dirty_val"

# CLEAN-test AUCPR drop below this (clean-A anchor -> dirtiest A) => "robust".
ROBUST_AUCPR_DROP = 0.01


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
            "val_noise_level": r["val_noise_level"],
            "calib": r["calib"],
            "test_aucpr": r["test_metrics"]["aucpr"],     # vs CLEAN test
            "test_auc": r["test_metrics"]["auc"],
            "val_aucpr_clean": r["val_metrics"]["aucpr"],  # vs CLEAN val
            "best_f1": bf1.get("f1"),
            "q_final": info.get("q_final"),
            "prune_rate_mean": info.get("prune_rate_mean"),
            "prune_rate_clean_pos": bc.get("prune_rate_clean_pos"),
            "num_boost_round": r.get("num_boost_round"),
        })
    if not rows:
        raise SystemExit(
            f"No result.json under {OUTPUT_ROOT}. Run `python -m "
            "main.citl_dirty_val.run` first.")
    return pd.DataFrame(rows)


def _delta_table(long: pd.DataFrame) -> pd.DataFrame:
    delta_rows = []
    for scenario, g in long.groupby("scenario"):
        anchor = g[g["val_noise_level"] <= 0.0]
        if anchor.empty:
            continue
        base_aucpr = float(anchor["test_aucpr"].iloc[0])
        base_auc = float(anchor["test_auc"].iloc[0])
        for _, r in g[g["val_noise_level"] > 0.0].sort_values("val_noise_level").iterrows():
            delta_rows.append({
                "scenario": scenario,
                "val_noise_level": r["val_noise_level"],
                "clean_anchor_aucpr": base_aucpr,
                "dirty_test_aucpr": r["test_aucpr"],
                "aucpr_drop": base_aucpr - r["test_aucpr"],
                "auc_drop": base_auc - r["test_auc"],
            })
    return pd.DataFrame(delta_rows)


def main():
    parser = argparse.ArgumentParser()
    datasets.add_data_argument(parser)
    set_dataset(parser.parse_args().data)

    long = (_load_results()
            .sort_values(["scenario", "val_noise_level"])
            .reset_index(drop=True))
    delta = _delta_table(long)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    long_path = OUTPUT_ROOT / "compare_long.csv"
    delta_path = OUTPUT_ROOT / "compare_delta.csv"
    long.to_csv(long_path, index=False, float_format="%.6f")
    delta.to_csv(delta_path, index=False, float_format="%.6f")

    logger.info("=" * 84)
    logger.info("CitL dirty-calibration -- CLEAN-test AUCPR as the calibration set A is NAR1-corrupted")
    logger.info("=" * 84)
    for _, r in long.iterrows():
        logger.info("  %-14s val=%-5g (%-5s)  CLEAN-test AUCPR=%.4f AUC=%.4f  bestF1=%.4f  "
                    "q_final=%s prune=%.4f cleanPOS_prune=%s",
                    r["scenario"], r["val_noise_level"], r["calib"],
                    r["test_aucpr"], r["test_auc"],
                    r["best_f1"] if r["best_f1"] is not None else float("nan"),
                    f"{r['q_final']:.3f}" if r["q_final"] is not None else "NA",
                    r["prune_rate_mean"] if r["prune_rate_mean"] is not None else float("nan"),
                    f"{r['prune_rate_clean_pos']:.3f}" if r["prune_rate_clean_pos"] is not None else "NA")

    if not delta.empty:
        logger.info("-" * 84)
        logger.info("CLEAN-test AUCPR drop vs the clean-A anchor (small => CitL survives a noisy A)")
        for _, r in delta.iterrows():
            logger.info("  %-14s val=%-5g  drop AUCPR=%+.4f  AUC=%+.4f",
                        r["scenario"], r["val_noise_level"], r["aucpr_drop"], r["auc_drop"])
        max_drop = float(delta["aucpr_drop"].max())
        worst = delta.loc[delta["aucpr_drop"].idxmax()]
        logger.info("-" * 84)
        logger.info(
            "VERDICT: largest CLEAN-test AUCPR drop = %+.4f (%s @ val=%g). %s",
            max_drop, worst["scenario"], worst["val_noise_level"],
            "CitL is robust to a noisy calibration set -- the clean-A assumption is not "
            "load-bearing here."
            if max_drop < ROBUST_AUCPR_DROP else
            "a noisy calibration set materially degrades CitL -- the clean-A assumption is "
            "load-bearing; report this as the upper-bound caveat.")
    logger.info("Wrote %s and %s", long_path, delta_path)


if __name__ == "__main__":
    main()
