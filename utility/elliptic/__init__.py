# utility/elliptic/__init__.py
"""Elliptic++ transactions dataset: ingestion, schema, and analysis.

The second benchmark dataset (real Bitcoin transactions, Elmougy & Liu KDD
2023). Raw CSVs live in `data/raw/elliptic/`; the DB tables are
`elliptic_transactions` + `elliptic_transaction_features`.

`transaction_id` convention: HI-Small uses a BIGSERIAL in 1..~5.05M. To keep
one global id space (so the shared `method_predictions` PK stays unique
WITHOUT a 416M-row index rebuild — see utility/migrate_dataset_namespace.py),
Elliptic rows use `transaction_id = txId + ELLIPTIC_TID_OFFSET`. The original
Elliptic txId is preserved in `elliptic_transactions.tx_id_original` for
joins back to the raw CSVs / edgelist.
"""

# Disjoint from HI-Small's transaction_id range by ~995M of headroom; the
# largest Elliptic txId (~403M) stays far below the next power of ten.
ELLIPTIC_TID_OFFSET = 1_000_000_000
