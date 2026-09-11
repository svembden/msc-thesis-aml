# utility/elliptic/calculate_correlations.py
"""Populate the `correlation` table for the Elliptic++ dataset.

    python -m utility.elliptic.calculate_correlations

Pairwise Pearson over the LABELLED rows (the modelling population): the 182
feature columns + `is_laundering` (the pruning rule in
main/methods/preprocess.py keeps, within each |r| >= threshold cluster, the
feature most correlated with the label, so the label pairs must be present).

Unlike the HI-Small computation (`utility/calculate_correlations.py`, a
chunked-BLAS stream over a Postgres view — needed at 5M rows), 46.6k x 183
fits trivially in memory, so this is a plain pandas `corr()` with
pairwise-complete observations. Same long-form output rows, tagged
`dataset='elliptic'`; the same `MIN_PERIODS` rule is applied for parity.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import psycopg

from utility import DB_CONFIG
from utility.elliptic.features_schema import ELLIPTIC_FEATURE_COLUMNS
from utility.logger import get_logger

logger = get_logger(__name__)

DATASET = "elliptic"
MIN_PERIODS = 10_000   # same NULL-below rule as the HI-Small computation
REPORT_THRESHOLD = 0.99  # log-only: pairs the preprocess pruning will act on


def _load_labelled() -> pd.DataFrame:
    cols = ", ".join(f"f.{c}" for c in ELLIPTIC_FEATURE_COLUMNS)
    sql = f"""
        SELECT t.is_laundering::int AS is_laundering, {cols}
        FROM elliptic_transaction_features f
        JOIN elliptic_transactions t USING (transaction_id)
        WHERE t.is_laundering IS NOT NULL
    """
    with psycopg.connect(**DB_CONFIG) as conn:
        df = pd.read_sql(sql, conn)
    logger.info("Loaded %d labelled rows x %d columns.", len(df), df.shape[1])
    return df


def main() -> None:
    start = time.perf_counter()
    df = _load_labelled()

    corr = df.corr(method="pearson", min_periods=MIN_PERIODS)
    notna = df.notna().to_numpy(dtype=np.int64)
    n_pairs = notna.T @ notna  # co-observed counts, aligned with df.columns

    columns = list(df.columns)
    rows = []
    n_above = 0
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            a, b = sorted((columns[i], columns[j]))
            value = corr.iat[i, j]
            value = None if pd.isna(value) else float(value)
            if value is not None and abs(value) >= REPORT_THRESHOLD:
                n_above += 1
            rows.append((DATASET, a, b, "pearson", value, int(n_pairs[i, j])))

    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM correlation WHERE dataset = %s", (DATASET,))
            logger.info("Cleared %d existing '%s' correlation rows.", cur.rowcount, DATASET)
            cur.executemany(
                "INSERT INTO correlation (dataset, col_a, col_b, method, value, n_pairs) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                rows,
            )
        conn.commit()

    logger.info(
        "Inserted %d correlation pairs (%d with |r| >= %.2f, feature-feature and "
        "label pairs included) in %.1fs.",
        len(rows), n_above, REPORT_THRESHOLD, time.perf_counter() - start,
    )


if __name__ == "__main__":
    main()
