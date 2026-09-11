# main/methods/persistence.py
"""
DB persistence for the methods pipeline.

Owns two tables:

    method_runs        — one row per (method, noise_method, noise_level).
                         Source of truth for "is this scenario done?".
    method_predictions — one row per (method, scenario, split, transaction_id).
                         Holds the clean ground truth, the noisy training
                         label (NULL for val / test), and the predicted
                         probability.

Atomicity: predictions COPY first, run summary INSERT second, both
inside the *same* transaction so a half-written scenario is rolled back
on connection loss / Ctrl-C.

Helpers exposed:
    ensure_tables(conn)
    is_scenario_done(conn, method, noise_method, noise_level) -> bool
    delete_scenario(conn, method, noise_method, noise_level)
    list_scenarios(conn, method)               # status print
    commit(conn, method, scenario, splits, result, artifact_dir)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import psycopg
from psycopg.types.json import Json

from utility import datasets
from utility.logger import get_logger
from main.methods.scenarios import Scenario, BASELINE_METHOD, BASELINE_LEVEL

logger = get_logger(__name__)


METHOD_RUNS_TABLE = "method_runs"
METHOD_PREDICTIONS_TABLE = "method_predictions"


# =========================================================
# SCHEMA
# =========================================================

DDL = f"""
CREATE TABLE IF NOT EXISTS {METHOD_RUNS_TABLE} (
    dataset               TEXT             NOT NULL DEFAULT 'hi_small',
    method                TEXT             NOT NULL,
    noise_method          TEXT             NOT NULL,
    noise_level           DOUBLE PRECISION NOT NULL,
    finished_at           TIMESTAMP        NOT NULL DEFAULT NOW(),
    best_iteration        INTEGER          NOT NULL,
    num_boost_round       INTEGER          NOT NULL,
    train_pos_rate_noisy  DOUBLE PRECISION,
    scale_pos_weight      DOUBLE PRECISION,
    train_metrics         JSONB            NOT NULL,
    val_metrics           JSONB            NOT NULL,
    test_metrics          JSONB            NOT NULL,
    test_threshold_report JSONB,
    params                JSONB            NOT NULL,
    artifact_dir          TEXT             NOT NULL,
    PRIMARY KEY (dataset, method, noise_method, noise_level)
);

-- NOTE: the predictions PK deliberately has NO dataset column — rebuilding it
-- on the ~416M-row table is prohibitive (see utility/migrate_dataset_namespace.py).
-- Uniqueness across datasets holds by construction: Elliptic transaction_ids
-- live at +1_000_000_000, disjoint from HI-Small's BIGSERIAL range. There is
-- also no FK to `transactions` for the same reason.
CREATE TABLE IF NOT EXISTS {METHOD_PREDICTIONS_TABLE} (
    dataset        TEXT             NOT NULL DEFAULT 'hi_small',
    method         TEXT             NOT NULL,
    noise_method   TEXT             NOT NULL,
    noise_level    DOUBLE PRECISION NOT NULL,
    split          TEXT             NOT NULL,
    transaction_id BIGINT           NOT NULL,
    y_true         SMALLINT         NOT NULL,
    y_noisy        SMALLINT,
    y_pred_proba   DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (method, noise_method, noise_level, split, transaction_id)
);

CREATE INDEX IF NOT EXISTS idx_method_predictions_lookup
    ON {METHOD_PREDICTIONS_TABLE} (method, noise_method, noise_level, split);
"""


def ensure_tables(conn):
    start = time.perf_counter()
    with conn.cursor() as cur:
        cur.execute(DDL)
    conn.commit()
    logger.info("Ensured `%s` and `%s` tables in %.2fs.",
                METHOD_RUNS_TABLE, METHOD_PREDICTIONS_TABLE,
                time.perf_counter() - start)


# =========================================================
# RESUME / STATUS
# =========================================================

def is_scenario_done(
    conn, method: str, noise_method: str, noise_level: float,
    dataset: str = datasets.DEFAULT_DATASET,
) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT 1 FROM {METHOD_RUNS_TABLE} "
            f"WHERE dataset = %s AND method = %s AND noise_method = %s AND noise_level = %s",
            (dataset, method, noise_method, float(noise_level)),
        )
        return cur.fetchone() is not None


def delete_scenario(
    conn, method: str, noise_method: str, noise_level: float,
    dataset: str = datasets.DEFAULT_DATASET,
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            f"DELETE FROM {METHOD_PREDICTIONS_TABLE} "
            f"WHERE dataset = %s AND method = %s AND noise_method = %s AND noise_level = %s",
            (dataset, method, noise_method, float(noise_level)),
        )
        deleted_preds = cur.rowcount
        cur.execute(
            f"DELETE FROM {METHOD_RUNS_TABLE} "
            f"WHERE dataset = %s AND method = %s AND noise_method = %s AND noise_level = %s",
            (dataset, method, noise_method, float(noise_level)),
        )
        deleted_runs = cur.rowcount
    conn.commit()
    logger.info(
        "Deleted scenario %s @ %s/%.2f (dataset=%s): %d run row(s), %d prediction row(s).",
        method, noise_method, noise_level, dataset, deleted_runs, deleted_preds,
    )


def list_scenarios(
    conn, method: str, all_scenarios: List[Scenario],
    dataset: str = datasets.DEFAULT_DATASET,
) -> None:
    """Pretty-print scenario status (done / pending) for a method."""
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT noise_method, noise_level, finished_at,
                   test_metrics->>'aucpr' AS aucpr,
                   test_metrics->>'auc'   AS auc
            FROM {METHOD_RUNS_TABLE}
            WHERE dataset = %s AND method = %s
            """,
            (dataset, method),
        )
        rows = cur.fetchall()
    done = {(m, float(lvl)): (ts, aucpr, auc) for m, lvl, ts, aucpr, auc in rows}

    logger.info("Scenario status for method `%s`:", method)
    logger.info("  %-14s %-6s %-8s %-22s %-8s %-8s",
                "noise_method", "level", "state", "finished_at", "AUCPR", "AUC")
    for sc in all_scenarios:
        key = (sc.noise_method, sc.noise_level)
        if key in done:
            ts, aucpr, auc = done[key]
            logger.info(
                "  %-14s %-6.2f %-8s %-22s %-8s %-8s",
                sc.noise_method, sc.noise_level, "DONE",
                str(ts), aucpr or "-", auc or "-",
            )
        else:
            logger.info(
                "  %-14s %-6.2f %-8s %-22s %-8s %-8s",
                sc.noise_method, sc.noise_level, "PENDING",
                "-", "-", "-",
            )


# =========================================================
# COMMIT (predictions COPY + run-summary INSERT, atomic)
# =========================================================

def _stream_prediction_rows(
    dataset: str,
    method: str,
    noise_method: str,
    noise_level: float,
    split_name: str,
    tids: np.ndarray,
    y_true: Iterable[int],
    y_pred: np.ndarray,
    y_noisy: Iterable[int] | None,
) -> Iterable[Tuple]:
    """Yield COPY rows for one split. `y_noisy=None` → NULLs (val / test)."""
    y_true_arr = np.asarray(y_true, dtype=np.int8)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)
    y_noisy_arr = (
        np.asarray(y_noisy, dtype=np.int8) if y_noisy is not None else None
    )
    n = len(tids)
    if not (len(y_true_arr) == len(y_pred_arr) == n):
        raise AssertionError(
            f"length mismatch on split={split_name}: "
            f"tids={n}, y_true={len(y_true_arr)}, y_pred={len(y_pred_arr)}"
        )
    if y_noisy_arr is not None and len(y_noisy_arr) != n:
        raise AssertionError(
            f"y_noisy length {len(y_noisy_arr)} != n {n} on split={split_name}"
        )

    if y_noisy_arr is None:
        for i in range(n):
            yield (
                dataset, method, noise_method, noise_level, split_name,
                int(tids[i]), int(y_true_arr[i]), None, float(y_pred_arr[i]),
            )
    else:
        for i in range(n):
            yield (
                dataset, method, noise_method, noise_level, split_name,
                int(tids[i]), int(y_true_arr[i]), int(y_noisy_arr[i]),
                float(y_pred_arr[i]),
            )


def commit(
    conn,
    method: str,
    scenario: Scenario,
    splits,          # SplitData
    result,          # TrainResult
    artifact_dir: Path,
    dataset: str = datasets.DEFAULT_DATASET,
) -> None:
    """Atomically write predictions + run summary for a finished scenario."""
    start = time.perf_counter()
    dataset = datasets.validate(dataset)
    nm = scenario.noise_method
    lvl = float(scenario.noise_level)
    project_root = Path(__file__).resolve().parent.parent.parent
    try:
        artifact_dir_rel = str(artifact_dir.resolve().relative_to(project_root))
    except ValueError:
        artifact_dir_rel = str(artifact_dir)

    n_train = len(splits.tid_train)
    n_val = len(splits.tid_val)
    n_test = len(splits.tid_test)
    n_total = n_train + n_val + n_test

    # `with conn.transaction()` would be the idiomatic psycopg3 spelling
    # but `commit()` and rollback semantics on the parent connection work
    # the same with explicit COMMIT / ROLLBACK below — and we avoid the
    # extra context manager nesting.
    try:
        with conn.cursor() as cur:
            cur.execute("BEGIN;")

            copy_sql = (
                f"COPY {METHOD_PREDICTIONS_TABLE} "
                f"(dataset, method, noise_method, noise_level, split, "
                f" transaction_id, y_true, y_noisy, y_pred_proba) FROM STDIN"
            )
            with cur.copy(copy_sql) as copy:
                for row in _stream_prediction_rows(
                    dataset, method, nm, lvl, "train",
                    splits.tid_train, splits.y_train,
                    result.train_pred, result.y_train_noisy,
                ):
                    copy.write_row(row)
                for row in _stream_prediction_rows(
                    dataset, method, nm, lvl, "val",
                    splits.tid_val, splits.y_val,
                    result.val_pred, None,
                ):
                    copy.write_row(row)
                for row in _stream_prediction_rows(
                    dataset, method, nm, lvl, "test",
                    splits.tid_test, splits.y_test,
                    result.test_pred, None,
                ):
                    copy.write_row(row)

            # Final-iteration model = "best" iteration in our fixed-budget
            # regime. The column lets later analyses tell which budget the
            # row was trained under, even if we change NUM_BOOST_ROUND.
            best_iteration = int(result.num_boost_round)

            cur.execute(
                f"""
                INSERT INTO {METHOD_RUNS_TABLE}
                    (dataset, method, noise_method, noise_level,
                     best_iteration, num_boost_round,
                     train_pos_rate_noisy, scale_pos_weight,
                     train_metrics, val_metrics, test_metrics,
                     test_threshold_report, params, artifact_dir)
                VALUES
                    (%s, %s, %s, %s, %s, %s, %s, %s,
                     %s, %s, %s, %s, %s, %s)
                """,
                (
                    dataset, method, nm, lvl,
                    best_iteration, int(result.num_boost_round),
                    float(result.train_pos_rate_noisy),
                    float(result.scale_pos_weight),
                    Json(result.train_metrics),
                    Json(result.val_metrics),
                    Json(result.test_metrics),
                    Json(result.test_threshold_report),
                    Json(_sanitize_params(result.params_effective)),
                    artifact_dir_rel,
                ),
            )

            cur.execute("COMMIT;")
        logger.info(
            "[%s | %s @ %.2f | %s] committed %d prediction rows (train=%d, val=%d, test=%d) "
            "+ 1 run-summary row in %.2fs.",
            method, nm, lvl, dataset, n_total, n_train, n_val, n_test,
            time.perf_counter() - start,
        )
    except Exception:
        # Best-effort rollback — connection-level error may already have
        # invalidated the txn; the outer caller surfaces the exception.
        try:
            with conn.cursor() as cur:
                cur.execute("ROLLBACK;")
        except Exception:
            pass
        raise


def _sanitize_params(params: dict) -> dict:
    """JSON-safe copy of an XGBoost params dict (lists stay lists, ints
    stay ints, np floats become Python floats)."""
    out = {}
    for k, v in params.items():
        if isinstance(v, (list, tuple)):
            out[k] = list(v)
        elif isinstance(v, (np.floating,)):
            out[k] = float(v)
        elif isinstance(v, (np.integer,)):
            out[k] = int(v)
        else:
            out[k] = v
    return out
