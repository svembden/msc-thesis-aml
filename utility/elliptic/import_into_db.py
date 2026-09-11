# utility/elliptic/import_into_db.py
"""Ingest the Elliptic++ transactions dataset into PostgreSQL.

    python -m utility.elliptic.import_into_db

Reads `data/raw/elliptic/{txs_features.csv, txs_classes.csv}` and populates:

    elliptic_transactions          one row per transaction (all 203,769 —
                                   unknowns included so the dataset analysis
                                   can describe the full population; only
                                   labelled rows ever get a `data_split`,
                                   assigned later by
                                   `python -m utility.label_corruption --data elliptic`)
    elliptic_transaction_features  the 182 precomputed feature columns
                                   (93 local + 72 aggregated + 17 augmented)

Label encoding: class 1 = illicit -> is_laundering TRUE, 2 = licit -> FALSE,
3 = unknown -> NULL. `transaction_id = txId + ELLIPTIC_TID_OFFSET` (see
utility/elliptic/__init__.py); the raw txId is kept in `tx_id_original`.

The edgelist CSV is intentionally not ingested — the pipeline is tabular and
Elliptic++ features already encode the neighbourhood aggregates.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import psycopg

from utility import DB_CONFIG
from utility.elliptic import ELLIPTIC_TID_OFFSET
from utility.elliptic.features_schema import (
    AUGMENTED_COLUMNS,
    ELLIPTIC_FEATURE_COLUMNS,
    csv_to_db_column,
)
from utility.logger import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "elliptic"
FEATURES_CSV = RAW_DIR / "txs_features.csv"
CLASSES_CSV = RAW_DIR / "txs_classes.csv"

CSV_CHUNK_ROWS = 25_000

_FEATURE_COLUMN_DDL = ",\n    ".join(
    f"{col} DOUBLE PRECISION" for col in ELLIPTIC_FEATURE_COLUMNS
)

CREATE_SCHEMA_SQL = f"""
DROP TABLE IF EXISTS elliptic_transaction_features;
DROP TABLE IF EXISTS elliptic_transactions;

CREATE TABLE elliptic_transactions (
    transaction_id BIGINT   PRIMARY KEY,   -- txId + {ELLIPTIC_TID_OFFSET}
    tx_id_original BIGINT   NOT NULL UNIQUE,
    time_step      INTEGER  NOT NULL,
    class_label    SMALLINT NOT NULL,      -- 1 illicit, 2 licit, 3 unknown
    is_laundering  BOOLEAN,                -- NULL for unknown
    data_split     TEXT                    -- train/val/test (labelled only)
);

CREATE INDEX idx_elliptic_transactions_time_step
    ON elliptic_transactions (time_step);
CREATE INDEX idx_elliptic_transactions_data_split
    ON elliptic_transactions (data_split);

CREATE TABLE elliptic_transaction_features (
    transaction_id BIGINT PRIMARY KEY
        REFERENCES elliptic_transactions(transaction_id) ON DELETE CASCADE,
    {_FEATURE_COLUMN_DDL}
);
"""


def _load_classes() -> pd.Series:
    """txId -> class (1/2/3), validated."""
    classes = pd.read_csv(CLASSES_CSV)
    if list(classes.columns) != ["txId", "class"]:
        raise RuntimeError(f"Unexpected txs_classes.csv columns: {list(classes.columns)}")
    if not classes["class"].isin([1, 2, 3]).all():
        raise RuntimeError("txs_classes.csv contains classes outside {1, 2, 3}.")
    if classes["txId"].duplicated().any():
        raise RuntimeError("txs_classes.csv contains duplicate txIds.")
    counts = classes["class"].value_counts().to_dict()
    logger.info(
        "Loaded %d class rows (illicit=%d, licit=%d, unknown=%d).",
        len(classes), counts.get(1, 0), counts.get(2, 0), counts.get(3, 0),
    )
    return classes.set_index("txId")["class"]


def _validate_feature_header(columns: list[str]) -> None:
    if columns[:2] != ["txId", "Time step"]:
        raise RuntimeError(f"Unexpected leading columns: {columns[:2]}")
    mapped = [csv_to_db_column(c) for c in columns[2:]]
    if mapped != ELLIPTIC_FEATURE_COLUMNS:
        missing = set(ELLIPTIC_FEATURE_COLUMNS) - set(mapped)
        extra = set(mapped) - set(ELLIPTIC_FEATURE_COLUMNS)
        raise RuntimeError(
            f"txs_features.csv columns do not match features_schema "
            f"(missing={sorted(missing)}, extra={sorted(extra)})."
        )


def _copy_chunk(cur, chunk: pd.DataFrame, classes: pd.Series) -> None:
    txid = chunk["txId"].astype("int64")
    cls = txid.map(classes)
    if cls.isna().any():
        raise RuntimeError(
            f"{int(cls.isna().sum())} txIds in txs_features.csv have no class row."
        )
    cls = cls.astype("int64")

    tx_rows = pd.DataFrame({
        "transaction_id": txid + ELLIPTIC_TID_OFFSET,
        "tx_id_original": txid,
        "time_step": chunk["Time step"].astype("int64"),
        "class_label": cls,
        # CSV COPY: 't'/'f'/empty(=NULL)
        "is_laundering": cls.map({1: "t", 2: "f", 3: ""}),
    })
    with cur.copy(
        "COPY elliptic_transactions "
        "(transaction_id, tx_id_original, time_step, class_label, is_laundering) "
        "FROM STDIN (FORMAT csv)"
    ) as copy:
        copy.write(tx_rows.to_csv(index=False, header=False, na_rep=""))

    feat_rows = chunk.drop(columns=["txId", "Time step"]).copy()
    feat_rows.insert(0, "transaction_id", txid + ELLIPTIC_TID_OFFSET)
    feature_col_sql = ", ".join(ELLIPTIC_FEATURE_COLUMNS)
    with cur.copy(
        f"COPY elliptic_transaction_features (transaction_id, {feature_col_sql}) "
        f"FROM STDIN (FORMAT csv)"
    ) as copy:
        copy.write(feat_rows.to_csv(index=False, header=False, na_rep=""))


def _log_summary(cur) -> None:
    cur.execute(
        "SELECT class_label, count(*) FROM elliptic_transactions GROUP BY 1 ORDER BY 1"
    )
    by_class = dict(cur.fetchall())
    cur.execute("SELECT min(time_step), max(time_step) FROM elliptic_transactions")
    step_min, step_max = cur.fetchone()

    any_aug_null = " OR ".join(f"f.{c} IS NULL" for c in AUGMENTED_COLUMNS)
    cur.execute(
        f"""
        SELECT
            count(*) FILTER (WHERE {any_aug_null})                                   AS missing_aug,
            count(*) FILTER (WHERE ({any_aug_null}) AND t.is_laundering IS NOT NULL) AS missing_aug_labelled
        FROM elliptic_transaction_features f
        JOIN elliptic_transactions t USING (transaction_id)
        """
    )
    missing_aug, missing_aug_labelled = cur.fetchone()

    total = sum(by_class.values())
    labelled = by_class.get(1, 0) + by_class.get(2, 0)
    logger.info(
        "Ingest summary: %d transactions (illicit=%d, licit=%d, unknown=%d; "
        "labelled=%d = %.2f%%), time steps %d..%d.",
        total, by_class.get(1, 0), by_class.get(2, 0), by_class.get(3, 0),
        labelled, 100.0 * labelled / total, step_min, step_max,
    )
    logger.info(
        "Rows missing >=1 augmented feature: %d total, %d labelled "
        "(labelled+missing rows are excluded from data_split eligibility "
        "when the split is assigned).",
        missing_aug, missing_aug_labelled,
    )


def main() -> None:
    for path in (FEATURES_CSV, CLASSES_CSV):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found — download the Elliptic++ Transactions "
                f"Dataset into {RAW_DIR} first."
            )

    start = time.perf_counter()
    classes = _load_classes()

    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute(CREATE_SCHEMA_SQL)
            logger.info("Created elliptic_transactions + elliptic_transaction_features.")

            total_rows = 0
            header_checked = False
            for chunk in pd.read_csv(FEATURES_CSV, chunksize=CSV_CHUNK_ROWS):
                if not header_checked:
                    _validate_feature_header(list(chunk.columns))
                    header_checked = True
                _copy_chunk(cur, chunk, classes)
                total_rows += len(chunk)
                logger.info("  ...copied %d rows", total_rows)

            if total_rows != len(classes):
                raise RuntimeError(
                    f"txs_features.csv has {total_rows} rows but txs_classes.csv "
                    f"has {len(classes)} — refusing to commit."
                )
            _log_summary(cur)
        conn.commit()

    logger.info("Elliptic++ ingest complete in %.1fs.", time.perf_counter() - start)


if __name__ == "__main__":
    main()
