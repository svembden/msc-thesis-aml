# main/analysis/calibration.py
"""Calibration data from `method_predictions`: reliability bins + ECE.

For every (method, scenario) the TEST-split predicted probabilities (from
the full-budget booster — that is what `method_predictions` stores) are
aggregated server-side into 15 equal-width probability bins via the
`idx_method_predictions_lookup` index, one indexed query per run, so the
328 GB table is never seq-scanned. From the bins:

    calibration_bins.csv   per (method, scenario, bin): n, mean predicted
                           probability, positive count
    ece.csv                expected calibration error
                           ECE = sum_b (n_b/N) |mean_p_b - frac_pos_b|

Caveat for the paper: under ~10^3:1 imbalance the standard ECE is
dominated by the near-zero-probability majority bin — the reliability
curves (figures.py: `reliability`) are the informative view; ECE is the
compact summary.

Incremental: existing (method, scenario) rows are skipped; `--force`
recomputes. Usage:
    python -m main.analysis.calibration --data elliptic
    python -m main.analysis.calibration --data hi_small
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import psycopg

from main.analysis import style
from main.methods.scenarios import build_scenarios
from utility import DB_CONFIG, datasets
from utility.logger import get_logger

logger = get_logger(__name__)

N_BINS = 15
BINS_NAME = "calibration_bins.csv"
ECE_NAME = "ece.csv"

_BIN_SQL = f"""
    SELECT least(width_bucket(y_pred_proba, 0.0, 1.0, {N_BINS}), {N_BINS}) AS bin,
           count(*)            AS n,
           avg(y_pred_proba)   AS mean_p,
           sum(y_true)         AS n_pos
    FROM method_predictions
    WHERE dataset = %s AND method = %s AND noise_method = %s
      AND noise_level = %s AND split = 'test'
    GROUP BY 1
    ORDER BY 1
"""


def _ece(bins: pd.DataFrame) -> float:
    n_total = bins["n"].sum()
    frac_pos = bins["n_pos"] / bins["n"]
    return float(((bins["n"] / n_total) * (bins["mean_p"] - frac_pos).abs()).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    datasets.add_data_argument(parser)
    parser.add_argument("--method", action="append",
                        help="Restrict to one or more methods (repeatable).")
    parser.add_argument("--force", action="store_true",
                        help="Recompute everything, ignoring cached bins.")
    args = parser.parse_args()
    dataset = args.data

    out_dir = style.dataset_analysis_dir(dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    bins_csv, ece_csv = out_dir / BINS_NAME, out_dir / ECE_NAME

    cached = pd.DataFrame()
    done: set[tuple[str, str]] = set()
    if bins_csv.exists() and not args.force:
        cached = pd.read_csv(bins_csv)
        done = set(zip(cached["method"], cached["scenario"]))
        logger.info("Loaded cached bins for %d runs.", len(done))

    methods = args.method or list(style.METHOD_ORDER)
    scenarios = build_scenarios(dataset=dataset)

    new_rows = []
    t0 = time.perf_counter()
    with psycopg.connect(**DB_CONFIG) as conn, conn.cursor() as cur:
        for method in methods:
            for scen in scenarios:
                if (method, scen.label) in done:
                    continue
                cur.execute(_BIN_SQL, (dataset, method, scen.noise_method,
                                       scen.noise_level))
                rows = cur.fetchall()
                if not rows:
                    logger.warning("[%s/%s] no test predictions — skipped.",
                                   method, scen.label)
                    continue
                for b, n, mean_p, n_pos in rows:
                    new_rows.append({
                        "method": method,
                        "noise_method": scen.noise_method,
                        "noise_level": scen.noise_level,
                        "scenario": scen.label,
                        "bin": int(b),
                        "n": int(n),
                        "mean_p": float(mean_p),
                        "n_pos": int(n_pos),
                    })
                logger.info("[%s/%s] binned (%.0fs elapsed).",
                            method, scen.label, time.perf_counter() - t0)

    bins = pd.concat([cached, pd.DataFrame(new_rows)], ignore_index=True) \
        if new_rows else cached
    if bins.empty:
        logger.warning("No calibration bins for %s — nothing written.", dataset)
        return

    method_rank = {m: i for i, m in enumerate(style.METHOD_ORDER)}
    scen_rank = {s: i for i, s in enumerate(style.SCENARIO_ORDER)}
    bins = bins.sort_values(
        by=["method", "scenario", "bin"],
        key=lambda col: (col.map(method_rank) if col.name == "method"
                         else col.map(scen_rank) if col.name == "scenario"
                         else col),
        kind="stable",
    )
    bins.to_csv(bins_csv, index=False, float_format="%.8f")

    ece = (
        bins.groupby(["method", "noise_method", "noise_level", "scenario"],
                     sort=False)
        .apply(_ece, include_groups=False)
        .rename("ece").reset_index()
    )
    ece["n"] = bins.groupby(["method", "scenario"], sort=False)["n"] \
        .sum().to_numpy()
    ece.to_csv(ece_csv, index=False, float_format="%.8f")
    logger.info("Calibration for `%s` done in %.0fs: %d runs → %s, %s",
                dataset, time.perf_counter() - t0,
                len(ece), bins_csv, ece_csv)


if __name__ == "__main__":
    main()
