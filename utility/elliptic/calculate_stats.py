# utility/elliptic/calculate_stats.py
"""Summary statistics + plots for the Elliptic++ transactions dataset.

    python -m utility.elliptic.calculate_stats

The Elliptic analogue of `utility/calculate_stats.py` (the HI-Small brief
analysis): a flat section/metric/value table exported to
`data/out/elliptic/analysis/summary_statistics.csv`, uploaded into the shared
`stats` table with `dataset='elliptic'`, plus plots under
`data/out/elliptic/analysis/plots/`. The per-time-step illicit-ratio plot is
the analogue of `transactions_per_day_laundering_ratio.png` and makes the
known step-43 dark-market-shutdown regime shift visible.
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psycopg
from scipy import stats as scipy_stats

from utility import DB_CONFIG
from utility.elliptic.features_schema import AUGMENTED_COLUMNS
from utility.logger import get_logger

logger = get_logger(__name__)

DATASET = "elliptic"
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ANALYSIS_DIR = PROJECT_ROOT / "data" / "out" / "elliptic" / "analysis"
PLOTS_DIR = ANALYSIS_DIR / "plots"
CSV_PATH = ANALYSIS_DIR / "summary_statistics.csv"
EDGELIST_CSV = PROJECT_ROOT / "data" / "raw" / "elliptic" / "txs_edgelist.csv"


# =========================================================
# QUERIES
# =========================================================

def _per_time_step(conn) -> pd.DataFrame:
    return pd.read_sql(
        """
        SELECT time_step,
               count(*)                                          AS total,
               count(*) FILTER (WHERE is_laundering)             AS illicit,
               count(*) FILTER (WHERE is_laundering = FALSE)     AS licit,
               count(*) FILTER (WHERE is_laundering IS NULL)     AS unknown
        FROM elliptic_transactions
        GROUP BY time_step
        ORDER BY time_step
        """,
        conn,
    )


def _augmented_features(conn) -> pd.DataFrame:
    cols = ", ".join(AUGMENTED_COLUMNS)
    return pd.read_sql(f"SELECT {cols} FROM elliptic_transaction_features", conn)


def _counts(conn) -> dict:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT class_label, count(*) FROM elliptic_transactions GROUP BY 1"
        )
        by_class = dict(cur.fetchall())
        any_aug_null = " OR ".join(f"f.{c} IS NULL" for c in AUGMENTED_COLUMNS)
        cur.execute(
            f"""
            SELECT
                count(*) FILTER (WHERE {any_aug_null})                              AS missing_aug,
                count(*) FILTER (WHERE ({any_aug_null}) AND t.is_laundering IS NOT NULL) AS missing_aug_labelled,
                count(*) FILTER (WHERE ({any_aug_null}) AND t.is_laundering)        AS missing_aug_illicit
            FROM elliptic_transaction_features f
            JOIN elliptic_transactions t USING (transaction_id)
            """
        )
        missing_aug, missing_aug_labelled, missing_aug_illicit = cur.fetchone()
    return {
        "illicit": by_class.get(1, 0),
        "licit": by_class.get(2, 0),
        "unknown": by_class.get(3, 0),
        "missing_aug": missing_aug,
        "missing_aug_labelled": missing_aug_labelled,
        "missing_aug_illicit": missing_aug_illicit,
    }


# =========================================================
# STATS
# =========================================================

def calculate_summary_statistics() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    with psycopg.connect(**DB_CONFIG) as conn:
        counts = _counts(conn)
        per_step = _per_time_step(conn)
        aug = _augmented_features(conn)

    n_illicit, n_licit, n_unknown = counts["illicit"], counts["licit"], counts["unknown"]
    n_total = n_illicit + n_licit + n_unknown
    n_labelled = n_illicit + n_licit

    n_edges = sum(1 for _ in open(EDGELIST_CSV, encoding="utf-8")) - 1 if EDGELIST_CSV.exists() else 0

    stats = {
        "transactions": {
            "num_transactions": n_total,
            "num_illicit": n_illicit,
            "num_licit": n_licit,
            "num_unknown": n_unknown,
            "num_labelled": n_labelled,
            "labelled_fraction": n_labelled / n_total,
            "illicit_ratio_labelled": n_illicit / n_labelled,
            "illicit_ratio_total": n_illicit / n_total,
            "num_time_steps": int(per_step["time_step"].max()),
            "num_edges": n_edges,
            "missing_augmented_total": counts["missing_aug"],
            "missing_augmented_labelled": counts["missing_aug_labelled"],
            "missing_augmented_illicit": counts["missing_aug_illicit"],
        },
        "per_time_step": {
            "avg_tx_per_step": float(per_step["total"].mean()),
            "median_tx_per_step": float(per_step["total"].median()),
            "max_tx_per_step": float(per_step["total"].max()),
            "std_tx_per_step": float(per_step["total"].std()),
            "avg_labelled_per_step": float((per_step["illicit"] + per_step["licit"]).mean()),
            "avg_illicit_per_step": float(per_step["illicit"].mean()),
            "last_step_with_illicit": int(per_step.loc[per_step["illicit"] > 0, "time_step"].max()),
            "steps_without_illicit": int((per_step["illicit"] == 0).sum()),
        },
        "augmented_features": {},
    }

    for col in AUGMENTED_COLUMNS:
        series = aug[col].dropna()
        stats["augmented_features"].update({
            f"avg_{col}": float(series.mean()),
            f"median_{col}": float(series.median()),
            f"min_{col}": float(series.min()),
            f"max_{col}": float(series.max()),
            f"std_{col}": float(series.std()),
            f"skewness_{col}": float(scipy_stats.skew(series)),
            f"kurtosis_{col}": float(scipy_stats.kurtosis(series)),
        })

    return stats, per_step, aug


def flatten_stats(stats: dict) -> list[dict]:
    return [
        {"section": section, "metric": metric, "value": value}
        for section, metrics in stats.items()
        for metric, value in metrics.items()
    ]


def export_stats_to_csv(stats: dict) -> pd.DataFrame:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(flatten_stats(stats))
    df.to_csv(CSV_PATH, index=False)
    logger.info("Stats exported to: %s", CSV_PATH)
    return df


def upload_stats_to_db(stats: dict) -> None:
    rows = flatten_stats(stats)
    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO stats (dataset, section, metric, value) VALUES (%s, %s, %s, %s)",
                [(DATASET, r["section"], r["metric"], float(r["value"])) for r in rows],
            )
        conn.commit()
    logger.info("Uploaded %d stat records into 'stats' (dataset='%s').", len(rows), DATASET)


# =========================================================
# VISUALIZATIONS
# =========================================================

def generate_visualizations(per_step: pd.DataFrame, aug: pd.DataFrame) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Class distribution
    plt.figure(figsize=(8, 5))
    counts = [per_step["illicit"].sum(), per_step["licit"].sum(), per_step["unknown"].sum()]
    bars = plt.bar(["illicit", "licit", "unknown"], counts, color=["tab:red", "tab:green", "tab:gray"])
    for bar, c in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{c:,}",
                 ha="center", va="bottom")
    plt.ylabel("transactions")
    plt.title("Elliptic++ class distribution")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "class_distribution.png", dpi=150)
    plt.close()

    # 2. Per-time-step labelled counts (stacked) — split-window context
    plt.figure(figsize=(12, 6))
    plt.bar(per_step["time_step"], per_step["licit"], label="licit", color="tab:green")
    plt.bar(per_step["time_step"], per_step["illicit"], bottom=per_step["licit"],
            label="illicit", color="tab:red")
    plt.xlabel("time step")
    plt.ylabel("labelled transactions")
    plt.title("Elliptic++ labelled transactions per time step")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "labelled_per_time_step.png", dpi=150)
    plt.close()

    # 3. Dual-axis: tx volume + illicit ratio among labelled
    #    (the analogue of transactions_per_day_laundering_ratio.png; the
    #     post-step-43 collapse of the red line is the known regime shift)
    labelled = per_step["illicit"] + per_step["licit"]
    ratio = per_step["illicit"] / labelled.replace(0, np.nan)
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.bar(per_step["time_step"], per_step["total"], color="tab:blue", alpha=0.5,
            label="all transactions")
    ax1.set_xlabel("time step")
    ax1.set_ylabel("transactions", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(per_step["time_step"], ratio, color="tab:red", marker="o",
             label="illicit ratio (labelled)")
    ax2.set_ylabel("illicit ratio among labelled", color="tab:red")
    ax2.axvline(43, color="black", linestyle="--", alpha=0.6)
    ax2.annotate("step 43", xy=(43, float(np.nanmax(ratio)) * 0.95), fontsize=9)
    fig.suptitle("Elliptic++ transactions per time step + illicit ratio")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "transactions_per_time_step_illicit_ratio.png", dpi=150)
    plt.close(fig)

    # 4. Amount-style distributions (log-x histograms)
    for col in ("total_btc", "fees"):
        series = aug[col].dropna()
        positive = series[series > 0]
        plt.figure(figsize=(10, 6))
        plt.hist(np.log10(positive), bins=80)
        plt.xlabel(f"log10({col})")
        plt.ylabel("transactions")
        plt.title(f"Elliptic++ {col} distribution (n>0: {len(positive):,} of {len(series):,})")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"{col}_distribution.png", dpi=150)
        plt.close()

    logger.info("Plots written to %s.", PLOTS_DIR)


# =========================================================
# MAIN
# =========================================================

def main() -> None:
    start = time.perf_counter()
    stats, per_step, aug = calculate_summary_statistics()

    df = export_stats_to_csv(stats)
    divider = "=" * 80
    logger.info("\n%s\nELLIPTIC++ SUMMARY STATISTICS\n%s\n%s\n%s",
                divider, divider, df.to_string(index=False), divider)

    generate_visualizations(per_step, aug)
    upload_stats_to_db(stats)
    logger.info("Elliptic++ stats pipeline complete in %.1fs.", time.perf_counter() - start)


if __name__ == "__main__":
    main()
