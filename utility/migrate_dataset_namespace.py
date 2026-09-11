# utility/migrate_dataset_namespace.py
"""One-shot, idempotent migration: dataset-namespace the shared pipeline tables.

Run once when introducing the second benchmark dataset (Elliptic++):

    python -m utility.migrate_dataset_namespace

What it does:

  label_corruption    + dataset TEXT NOT NULL DEFAULT 'hi_small'
                      PK -> (dataset, noise_method, noise_level, transaction_id)
                      drop FK to transactions (Elliptic rows can't reference it)
  method_runs         + dataset, PK -> (dataset, method, noise_method, noise_level)
                      artifact_dir rows repointed data\\out\\methods -> data\\out\\hi_small\\methods
  method_predictions  + dataset, drop FK to transactions.
                      PK is intentionally KEPT at (method, noise_method, noise_level,
                      split, transaction_id): the table holds ~416M rows and a PK
                      rebuild would take hours / tens of GB. Uniqueness across
                      datasets is instead guaranteed by construction: Elliptic
                      transaction_ids are offset by +1_000_000_000 (see
                      utility/elliptic/import_into_db.py), disjoint from HI-Small's
                      BIGSERIAL range (1..~5.05M).
  correlation         + dataset, PK -> (dataset, col_a, col_b, method)
  stats, stats_cutoff + dataset

Safe to re-run: every step checks current state first.
"""

from __future__ import annotations

import time

import psycopg

from utility import DB_CONFIG
from utility.logger import get_logger

logger = get_logger(__name__)

OLD_ARTIFACT_PREFIX = r"data\out\methods"
NEW_ARTIFACT_PREFIX = r"data\out\hi_small\methods"


def _table_exists(cur, table: str) -> bool:
    cur.execute("SELECT 1 FROM pg_class WHERE relname = %s AND relkind = 'r'", (table,))
    return cur.fetchone() is not None


def _column_exists(cur, table: str, column: str) -> bool:
    cur.execute(
        "SELECT 1 FROM information_schema.columns WHERE table_name = %s AND column_name = %s",
        (table, column),
    )
    return cur.fetchone() is not None


def _pk_columns(cur, table: str) -> tuple[str, list[str]] | None:
    """Return (constraint_name, [columns...]) of the table's PK, or None."""
    cur.execute(
        """
        SELECT c.conname,
               ARRAY(SELECT a.attname
                     FROM unnest(c.conkey) WITH ORDINALITY AS k(attnum, ord)
                     JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = k.attnum
                     ORDER BY k.ord)
        FROM pg_constraint c
        WHERE c.conrelid = %s::regclass AND c.contype = 'p'
        """,
        (table,),
    )
    row = cur.fetchone()
    return (row[0], list(row[1])) if row else None


def _foreign_keys(cur, table: str) -> list[str]:
    cur.execute(
        "SELECT conname FROM pg_constraint WHERE conrelid = %s::regclass AND contype = 'f'",
        (table,),
    )
    return [r[0] for r in cur.fetchall()]


def _add_dataset_column(cur, table: str) -> None:
    if _column_exists(cur, table, "dataset"):
        logger.info("[%s] dataset column already present.", table)
        return
    # ADD COLUMN with a constant DEFAULT is metadata-only in PG11+ — instant
    # even on the ~416M-row method_predictions table.
    cur.execute(
        f"ALTER TABLE {table} ADD COLUMN dataset TEXT NOT NULL DEFAULT 'hi_small'"
    )
    logger.info("[%s] added dataset column (default 'hi_small').", table)


def _drop_foreign_keys(cur, table: str) -> None:
    for conname in _foreign_keys(cur, table):
        cur.execute(f"ALTER TABLE {table} DROP CONSTRAINT {conname}")
        logger.info("[%s] dropped FK %s.", table, conname)


def _set_pk(cur, table: str, columns: list[str]) -> None:
    current = _pk_columns(cur, table)
    if current is not None and current[1] == columns:
        logger.info("[%s] PK already (%s).", table, ", ".join(columns))
        return
    start = time.perf_counter()
    if current is not None:
        cur.execute(f"ALTER TABLE {table} DROP CONSTRAINT {current[0]}")
    cur.execute(f"ALTER TABLE {table} ADD PRIMARY KEY ({', '.join(columns)})")
    logger.info(
        "[%s] PK rebuilt as (%s) in %.1fs.",
        table, ", ".join(columns), time.perf_counter() - start,
    )


def _repoint_artifact_dirs(cur) -> None:
    cur.execute(
        """
        UPDATE method_runs
        SET artifact_dir = replace(artifact_dir, %s, %s)
        WHERE strpos(artifact_dir, %s) = 1
        """,
        (OLD_ARTIFACT_PREFIX, NEW_ARTIFACT_PREFIX, OLD_ARTIFACT_PREFIX),
    )
    logger.info("[method_runs] repointed %d artifact_dir row(s) to %s.",
                cur.rowcount, NEW_ARTIFACT_PREFIX)


def migrate() -> None:
    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            # --- label_corruption -------------------------------------
            _add_dataset_column(cur, "label_corruption")
            _drop_foreign_keys(cur, "label_corruption")
            _set_pk(cur, "label_corruption",
                    ["dataset", "noise_method", "noise_level", "transaction_id"])

            # --- method_runs -------------------------------------------
            _add_dataset_column(cur, "method_runs")
            _set_pk(cur, "method_runs",
                    ["dataset", "method", "noise_method", "noise_level"])
            _repoint_artifact_dirs(cur)

            # --- method_predictions (NO PK rebuild — see module docstring)
            _add_dataset_column(cur, "method_predictions")
            _drop_foreign_keys(cur, "method_predictions")

            # --- correlation -------------------------------------------
            _add_dataset_column(cur, "correlation")
            _set_pk(cur, "correlation", ["dataset", "col_a", "col_b", "method"])

            # --- stats tables ------------------------------------------
            for table in ("stats", "stats_cutoff"):
                if _table_exists(cur, table):
                    _add_dataset_column(cur, table)

        conn.commit()
    logger.info("Migration complete.")


if __name__ == "__main__":
    migrate()
