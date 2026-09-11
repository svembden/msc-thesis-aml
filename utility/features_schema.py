# features_schema.py
"""
DDL and column definitions for the transaction_features table.
All computed features land in a single table keyed by transaction_id.
"""

import time
import psycopg

from . import DB_CONFIG
from .logger import get_logger

logger = get_logger(__name__)


# =========================================================
# CONFIG (window definitions reused across modules)
# =========================================================

WINDOW_HOURS = [1, 3, 6, 12, 24]
GRAPH_WINDOWS_DAYS = [1, 3]
GRAPH_K_VALUES = [2, 3, 4, 5]
GRAPH_CYCLE_K_VALUES = [3, 4, 5]
PAGERANK_WINDOWS_DAYS = [1, 3, 7]


# =========================================================
# COLUMN GENERATORS (kept as data so each group can request
# its own column list when bulk-updating)
# =========================================================

G1_COLUMNS = [
    ("cross_bank", "BOOLEAN"),
    ("is_round_number", "BOOLEAN"),
    ("is_just_below_threshold", "BOOLEAN"),
    ("is_self_transfer", "BOOLEAN"),
    ("is_cross_currency", "BOOLEAN"),
    ("transaction_hour_of_day", "SMALLINT"),
    ("transaction_time_of_day", "TEXT"),
    ("transaction_day_of_week", "SMALLINT"),
    ("transaction_month", "SMALLINT"),
]


def _build_g2_columns():
    cols = []
    for h in WINDOW_HOURS:
        cols.append((f"transaction_count_{h}h_src", "INTEGER"))
        cols.append((f"transaction_count_{h}h_trg", "INTEGER"))
    for h in WINDOW_HOURS:
        cols.append((f"sent_log_transaction_sum_src_{h}h", "DOUBLE PRECISION"))
        cols.append((f"received_log_transaction_sum_src_{h}h", "DOUBLE PRECISION"))
        cols.append((f"sent_log_transaction_sum_trg_{h}h", "DOUBLE PRECISION"))
        cols.append((f"received_log_transaction_sum_trg_{h}h", "DOUBLE PRECISION"))
    return cols


G2_COLUMNS = _build_g2_columns()


def _build_g3_columns():
    cols = [
        ("transaction_count_src", "DOUBLE PRECISION"),
        ("transaction_count_trg", "DOUBLE PRECISION"),
    ]
    for direction in ("src", "trg"):
        for prefix in ("sent", "received"):
            cols.append((f"{prefix}_log_transaction_amount_sum_{direction}", "DOUBLE PRECISION"))
            cols.append((f"{prefix}_log_transaction_amount_usd_mean_{direction}", "DOUBLE PRECISION"))
            cols.append((f"{prefix}_log_transaction_amount_usd_variance_{direction}", "DOUBLE PRECISION"))
            cols.append((f"{prefix}_log_transaction_amount_usd_kurtosis_{direction}", "DOUBLE PRECISION"))
            cols.append((f"{prefix}_log_transaction_amount_usd_skewness_{direction}", "DOUBLE PRECISION"))
    cols.extend([
        ("transaction_unique_merchant_count_src", "DOUBLE PRECISION"),
        ("transaction_unique_merchant_count_trg", "DOUBLE PRECISION"),
        ("time_since_last_transaction_src", "DOUBLE PRECISION"),
        ("time_since_last_transaction_trg", "DOUBLE PRECISION"),
        ("is_new_connection", "BOOLEAN"),
        ("transaction_z_score", "DOUBLE PRECISION"),
    ])
    return cols


G3_COLUMNS = _build_g3_columns()


def _build_g4_columns():
    cols = []
    for window_d in GRAPH_WINDOWS_DAYS:
        w = f"{window_d}d"
        # node-level features (per src/trg side)
        for direction in ("src", "trg"):
            for k in GRAPH_K_VALUES:
                cols.append((f"in_degree_{k}_{direction}_{w}", "DOUBLE PRECISION"))
                cols.append((f"out_degree_{k}_{direction}_{w}", "DOUBLE PRECISION"))
                cols.append((f"max_{k}_{direction}_{w}", "DOUBLE PRECISION"))
                cols.append((f"mean_{k}_{direction}_{w}", "DOUBLE PRECISION"))
            for k in GRAPH_CYCLE_K_VALUES:
                cols.append((f"cycles_{k}_{direction}_{w}", "DOUBLE PRECISION"))
            cols.append((f"shared_neighbors_in_{direction}_{w}", "DOUBLE PRECISION"))
            cols.append((f"shared_neighbors_out_{direction}_{w}", "DOUBLE PRECISION"))
        # edge-level features (one per transaction pair)
        for k in GRAPH_K_VALUES:
            cols.append((f"W{k}_uv_{w}", "DOUBLE PRECISION"))
            cols.append((f"W{k}_vu_{w}", "DOUBLE PRECISION"))
            cols.append((f"recip_{k}_{w}", "DOUBLE PRECISION"))
            cols.append((f"asym_{k}_{w}", "DOUBLE PRECISION"))
    return cols


G4_COLUMNS = _build_g4_columns()


def _build_g5_columns():
    cols = []
    for window_d in PAGERANK_WINDOWS_DAYS:
        cols.append((f"pagerank_src_{window_d}d", "DOUBLE PRECISION"))
        cols.append((f"pagerank_trg_{window_d}d", "DOUBLE PRECISION"))
    cols.append(("pagerank_src", "DOUBLE PRECISION"))
    cols.append(("pagerank_trg", "DOUBLE PRECISION"))
    return cols


G5_COLUMNS = _build_g5_columns()


ALL_FEATURE_COLUMNS = G1_COLUMNS + G2_COLUMNS + G3_COLUMNS + G4_COLUMNS + G5_COLUMNS


# =========================================================
# DDL
# =========================================================

TABLE_NAME = "transaction_features"


def get_create_table_sql(table_name=TABLE_NAME):
    col_defs = ",\n    ".join(f"{name} {dtype}" for name, dtype in ALL_FEATURE_COLUMNS)
    return f"""
        DROP TABLE IF EXISTS {table_name} CASCADE;

        CREATE TABLE {table_name} (
            transaction_id BIGINT PRIMARY KEY
                REFERENCES transactions(transaction_id) ON DELETE CASCADE,
            {col_defs}
        );
    """


def create_features_table():
    sql = get_create_table_sql()
    start = time.perf_counter()
    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()
    elapsed = time.perf_counter() - start
    n_cols = len(ALL_FEATURE_COLUMNS) + 1
    logger.info(
        "Created '%s' table with %d columns in %.2fs (G1=%d, G2=%d, G3=%d, G4=%d, G5=%d).",
        TABLE_NAME, n_cols, elapsed,
        len(G1_COLUMNS), len(G2_COLUMNS), len(G3_COLUMNS),
        len(G4_COLUMNS), len(G5_COLUMNS),
    )


def ensure_supporting_indexes():
    """Add composite (account, ts) indexes that G2..G5 streaming queries rely on."""
    sql = """
        CREATE INDEX IF NOT EXISTS idx_transactions_from_acc_ts
            ON transactions(from_account_number, transaction_timestamp);
        CREATE INDEX IF NOT EXISTS idx_transactions_to_acc_ts
            ON transactions(to_account_number, transaction_timestamp);
    """
    start = time.perf_counter()
    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()
    logger.info(
        "Ensured composite (account, ts) indexes on transactions in %.2fs.",
        time.perf_counter() - start,
    )


if __name__ == "__main__":
    ensure_supporting_indexes()
    create_features_table()
