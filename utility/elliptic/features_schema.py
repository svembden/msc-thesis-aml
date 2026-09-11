# utility/elliptic/features_schema.py
"""Column lists for the Elliptic++ transactions feature table.

Mirrors the `utility/features_schema.py` convention: every consumer iterates
these lists, so a column-set change only ever touches this file.

The raw `txs_features.csv` has 184 columns:
    txId, Time step,
    Local_feature_1..93      (anonymized local tx features),
    Aggregate_feature_1..72  (anonymized 1-hop aggregates),
    + 17 named augmented features added by Elliptic++.

`Time step` (1..49) is split metadata — the temporal axis the train/val/test
split is anchored on — and is intentionally NOT a model feature (the same
convention as HI-Small dropping `transaction_timestamp` from the parquets).
"""

LOCAL_COLUMNS = [f"local_feature_{i}" for i in range(1, 94)]          # 93
AGGREGATE_COLUMNS = [f"aggregate_feature_{i}" for i in range(1, 73)]  # 72

# In raw-CSV order. All-continuous; there are NO categorical columns in this
# dataset (SMOTENC/RSMOTE-NC degenerate to their pure-Euclidean paths).
AUGMENTED_COLUMNS = [
    "in_txs_degree",
    "out_txs_degree",
    "total_btc",
    "fees",
    "size",
    "num_input_addresses",
    "num_output_addresses",
    "in_btc_min",
    "in_btc_max",
    "in_btc_mean",
    "in_btc_median",
    "in_btc_total",
    "out_btc_min",
    "out_btc_max",
    "out_btc_mean",
    "out_btc_median",
    "out_btc_total",
]                                                                     # 17

ELLIPTIC_FEATURE_COLUMNS = LOCAL_COLUMNS + AGGREGATE_COLUMNS + AUGMENTED_COLUMNS  # 182


def csv_to_db_column(csv_name: str) -> str:
    """Map a raw CSV header to its DB column name (snake_case, lowercase)."""
    return csv_name.strip().lower().replace(" ", "_")
