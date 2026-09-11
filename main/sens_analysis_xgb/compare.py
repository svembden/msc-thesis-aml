# main/sens_analysis_xgb/compare.py
"""Tabulate the XGBoost hyperparameter × weighting sensitivity sweep.

Reads every `data/out/<dataset>/sens_analysis_xgb/<scenario>/<config>/result.json`
from `run.py` and writes:

    compare_long.csv     one row per (scenario, config): test/val metrics,
                         best_iteration, scale_pos_weight, best-F1.
    compare_effects.csv  per scenario, the isolated effect on test AUCPR of
                         (a) tuning the params (tuned − untuned, at each
                         weighting) and (b) class weighting (sqrt − unweighted,
                         at each param set).

Then logs a verdict: do the params matter? does weighting matter? and the
best_iteration range (the original justification for the methods pipeline's
fixed NUM_BOOST_ROUND).

CLI:
    python -m main.sens_analysis_xgb.compare [--data elliptic]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from utility import datasets
from utility.logger import get_logger

logger = get_logger(__name__)


DATASET = datasets.DEFAULT_DATASET
OUTPUT_ROOT = datasets.out_root(DATASET) / "sens_analysis_xgb"


def set_dataset(dataset: str) -> None:
    global DATASET, OUTPUT_ROOT
    DATASET = datasets.validate(dataset)
    OUTPUT_ROOT = datasets.out_root(DATASET) / "sens_analysis_xgb"


def _load_results() -> pd.DataFrame:
    rows = []
    for result_path in sorted(OUTPUT_ROOT.glob("*/*/result.json")):
        with result_path.open(encoding="utf-8") as f:
            r = json.load(f)
        bf1 = r.get("test_best_f1", {})
        rows.append({
            "scenario": r["scenario"]["label"],
            "config": r["config"],
            "param_set": r["param_set"],
            "weighted": bool(r["weighted"]),
            "best_iteration": r.get("best_iteration"),
            "scale_pos_weight": r.get("scale_pos_weight"),
            "test_aucpr": r["test_metrics"]["aucpr"],
            "test_auc": r["test_metrics"]["auc"],
            "test_log_loss": r["test_metrics"]["log_loss"],
            "val_aucpr": r["val_metrics"]["aucpr"],
            "best_f1": bf1.get("f1"),
            "best_f1_threshold": bf1.get("threshold"),
            "num_boost_round": r.get("num_boost_round"),
        })
    if not rows:
        raise SystemExit(
            f"No result.json under {OUTPUT_ROOT}. Run `python -m "
            f"main.sens_analysis_xgb.run --data {DATASET}` first.")
    return pd.DataFrame(rows)


def _effects_table(long: pd.DataFrame) -> pd.DataFrame:
    """Per-scenario isolated effects on test AUCPR (needs all four cells)."""
    rows = []
    for scenario, g in long.groupby("scenario"):
        by_cfg = g.set_index("config")["test_aucpr"].to_dict()
        if not set(("untuned", "untuned_sqrt", "tuned", "tuned_sqrt")).issubset(by_cfg):
            logger.warning("[%s] missing a cell (%s) — skipping effects.",
                           scenario, sorted(by_cfg))
            continue
        rows.append({
            "scenario": scenario,
            # tuning effect (hold weighting fixed)
            "tune_effect_unweighted": by_cfg["tuned"] - by_cfg["untuned"],
            "tune_effect_weighted":   by_cfg["tuned_sqrt"] - by_cfg["untuned_sqrt"],
            # weighting effect (hold params fixed)
            "weight_effect_untuned":  by_cfg["untuned_sqrt"] - by_cfg["untuned"],
            "weight_effect_tuned":    by_cfg["tuned_sqrt"] - by_cfg["tuned"],
            "best_config": max(by_cfg, key=by_cfg.get),
            "best_test_aucpr": max(by_cfg.values()),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Tabulate the XGBoost params × weighting sensitivity sweep.")
    datasets.add_data_argument(parser)
    set_dataset(parser.parse_args().data)

    long = _load_results().sort_values(["scenario", "config"]).reset_index(drop=True)
    effects = _effects_table(long)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    long_path = OUTPUT_ROOT / "compare_long.csv"
    effects_path = OUTPUT_ROOT / "compare_effects.csv"
    long.to_csv(long_path, index=False, float_format="%.6f")
    effects.to_csv(effects_path, index=False, float_format="%.6f")

    logger.info("=" * 78)
    logger.info("XGBoost sensitivity — test metrics per (scenario, config)  [dataset=%s]", DATASET)
    logger.info("=" * 78)
    for _, r in long.iterrows():
        logger.info("  %-14s %-13s  AUCPR=%.4f  AUC=%.4f  bestF1=%.4f  best_iter=%s  spw=%.2f",
                    r["scenario"], r["config"], r["test_aucpr"], r["test_auc"],
                    r["best_f1"] if r["best_f1"] is not None else float("nan"),
                    r["best_iteration"], r["scale_pos_weight"])

    if not effects.empty:
        logger.info("-" * 78)
        logger.info("Effects on test AUCPR (tuning = tuned-untuned; weighting = sqrt-unweighted):")
        for _, r in effects.iterrows():
            logger.info("  %-14s  tune[unw=%+.4f, w=%+.4f]  weight[untuned=%+.4f, tuned=%+.4f]  "
                        "best=%s (%.4f)",
                        r["scenario"], r["tune_effect_unweighted"], r["tune_effect_weighted"],
                        r["weight_effect_untuned"], r["weight_effect_tuned"],
                        r["best_config"], r["best_test_aucpr"])

        tune_mad = float(np.mean(np.abs(
            effects[["tune_effect_unweighted", "tune_effect_weighted"]].to_numpy())))
        weight_mad = float(np.mean(np.abs(
            effects[["weight_effect_untuned", "weight_effect_tuned"]].to_numpy())))
        logger.info("-" * 78)
        logger.info("VERDICT: mean |tuning effect| = %.4f AUCPR; mean |weighting effect| = %.4f AUCPR. "
                    "%s%s",
                    tune_mad, weight_mad,
                    "Tuning matters. " if tune_mad >= 0.01 else "Tuning ~immaterial. ",
                    "Weighting matters." if weight_mad >= 0.01 else "Weighting ~immaterial.")

    bi = long["best_iteration"].dropna()
    if not bi.empty:
        logger.info("best_iteration across all cells: min=%d  median=%d  max=%d "
                    "(methods pipeline uses a fixed 2500-round budget).",
                    int(bi.min()), int(bi.median()), int(bi.max()))

    logger.info("Wrote %s and %s", long_path, effects_path)


if __name__ == "__main__":
    main()
