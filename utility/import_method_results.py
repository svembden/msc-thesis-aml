# utility/import_method_results.py
"""One-shot: merge method results dumped from another machine into this DB.

Set the two CSV paths below (or pass --runs-csv / --predictions-csv), then:

    python -m utility.import_method_results

Expects the CSVs produced on the OLD (single-dataset) machine with:

    \\copy method_runs        TO 'method_runs.csv'        CSV HEADER
    \\copy method_predictions TO 'method_predictions.csv' CSV HEADER

(dump method_runs FIRST, predictions SECOND — predictions commit atomically
with their run row, so that ordering guarantees every run row in the dump has
its predictions in the later file).

Merge semantics — update-only, never destructive:
  * loads both CSVs into TEMP staging tables (auto-dropped);
  * inserts into method_runs with dataset='hi_small' and
    ON CONFLICT DO NOTHING — scenarios already present on THIS machine
    always win and are left untouched (run row AND predictions);
  * inserts predictions ONLY for the scenarios whose run row was newly
    added (RETURNING-join), so no conflict churn on the big table;
  * rewrites artifact_dir from the old layout (data\\out\\methods\\...) to
    the namespaced one (data\\out\\hi_small\\methods\\...);
  * everything runs in ONE transaction — any failure rolls back to the
    exact current state.

Pre-flight (manual, both machines — see thesis notes): label_corruption
per-scenario count+md5 signature and the data_split breakdown must match,
otherwise the imported runs are not comparable. This script does not check
that for you (the old DB is not reachable from here).
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import time
from pathlib import Path

import psycopg

from utility import DB_CONFIG
from utility.logger import get_logger

logger = get_logger(__name__)

# =========================================================
# SET THESE — paths to the CSVs copied from the other PC
# =========================================================

METHOD_RUNS_CSV = Path(r"D:\method_runs.csv")
METHOD_PREDICTIONS_CSV = Path(r"D:\method_predictions.csv")

# The old machine ran the single-dataset (HI-Small) pipeline.
DATASET = "hi_small"

OLD_ARTIFACT_PREFIX = r"data\out\methods"
NEW_ARTIFACT_PREFIX = r"data\out\hi_small\methods"

RUNS_COLUMNS = [
    "method", "noise_method", "noise_level", "finished_at",
    "best_iteration", "num_boost_round", "train_pos_rate_noisy",
    "scale_pos_weight", "train_metrics", "val_metrics", "test_metrics",
    "test_threshold_report", "params", "artifact_dir",
]
PREDICTIONS_COLUMNS = [
    "method", "noise_method", "noise_level", "split",
    "transaction_id", "y_true", "y_noisy", "y_pred_proba",
]
RUNS_JSON_COLUMNS = {
    "train_metrics", "val_metrics", "test_metrics",
    "test_threshold_report", "params",
}

STAGING_DDL = """
CREATE TEMP TABLE import_method_runs (
    method TEXT, noise_method TEXT, noise_level DOUBLE PRECISION,
    finished_at TIMESTAMP, best_iteration INTEGER, num_boost_round INTEGER,
    train_pos_rate_noisy DOUBLE PRECISION, scale_pos_weight DOUBLE PRECISION,
    train_metrics JSONB, val_metrics JSONB, test_metrics JSONB,
    test_threshold_report JSONB, params JSONB, artifact_dir TEXT
);
CREATE TEMP TABLE import_method_predictions (
    method TEXT, noise_method TEXT, noise_level DOUBLE PRECISION,
    split TEXT, transaction_id BIGINT,
    y_true SMALLINT, y_noisy SMALLINT, y_pred_proba DOUBLE PRECISION
);
"""

MERGE_SQL = f"""
WITH inserted AS (
    INSERT INTO method_runs (dataset, method, noise_method, noise_level, finished_at,
                             best_iteration, num_boost_round, train_pos_rate_noisy,
                             scale_pos_weight, train_metrics, val_metrics, test_metrics,
                             test_threshold_report, params, artifact_dir)
    SELECT %(dataset)s, method, noise_method, noise_level, finished_at,
           best_iteration, num_boost_round, train_pos_rate_noisy,
           scale_pos_weight, train_metrics, val_metrics, test_metrics,
           test_threshold_report, params,
           CASE WHEN strpos(artifact_dir, %(old_prefix)s) = 1
                THEN replace(artifact_dir, %(old_prefix)s, %(new_prefix)s)
                ELSE artifact_dir END
    FROM import_method_runs
    ON CONFLICT (dataset, method, noise_method, noise_level) DO NOTHING
    RETURNING method, noise_method, noise_level
),
pred_insert AS (
    INSERT INTO method_predictions (dataset, method, noise_method, noise_level, split,
                                    transaction_id, y_true, y_noisy, y_pred_proba)
    SELECT %(dataset)s, p.method, p.noise_method, p.noise_level, p.split,
           p.transaction_id, p.y_true, p.y_noisy, p.y_pred_proba
    FROM import_method_predictions p
    JOIN inserted i USING (method, noise_method, noise_level)
    RETURNING 1
)
SELECT
    (SELECT count(*) FROM import_method_runs)                       AS staged_runs,
    ARRAY(SELECT method || '/' || noise_method || ':' || noise_level
          FROM inserted ORDER BY 1)                                 AS new_scenarios,
    (SELECT count(*) FROM pred_insert)                              AS inserted_predictions,
    (SELECT count(*) FROM import_method_predictions)                AS staged_predictions;
"""

_COPY_CHUNK_BYTES = 8 * 1024 * 1024
_CORRUPT_MARKER = "'\""  # literal: single-quote immediately followed by double-quote

# Bare (unquoted) JSON literals that show up inside nested diagnostic dicts
# (e.g. params["_smote"]) which were themselves built with json-style
# true/false/null instead of Python's True/False/None. Only matches tokens
# not adjacent to a quote, so a legitimate quoted string value like 'true'
# is left untouched.
_JSON_LITERAL_RE = re.compile(r"""(?<![\w'"])(true|false|null)(?![\w'"])""")
_JSON_LITERAL_SUB = {"true": "True", "false": "False", "null": "None"}


def _pythonize_json_literals(value: str) -> str:
    return _JSON_LITERAL_RE.sub(lambda m: _JSON_LITERAL_SUB[m.group(1)], value)


def _runs_csv_is_corrupted(path: Path) -> bool:
    with path.open("r", encoding="utf-8") as f:
        sample = f.read(1 << 20)
    return _CORRUPT_MARKER in sample


def _repair_runs_csv(path: Path) -> Path:
    """Undo a pgAdmin CSV-export bug seen on the donor machine: JSONB cells
    got stringified as Python dict reprs (single-quoted, e.g. {'auc': 0.99})
    and then a buggy quote-fix pass inserted an extra `"` right after every
    `'` (turning `'auc'` into `'"auc'"`). That breaks CSV quoting — a lone
    `"` mid-field is no longer doubled/escaped — which is why a real CSV
    parser fragments these rows into far more fields than expected.

    The insertion only ever follows a `'`; the genuine CSV-quote delimiters
    wrapping each JSON cell are `"{`/`}"` and are never preceded by `'`. So a
    blanket `'"` -> `'` replace undoes the bug without touching real
    structure, leaving each JSON cell as a valid Python dict/list repr
    (parseable with ast.literal_eval), which is then re-serialized as real
    JSON for the JSONB columns.
    """
    repaired = path.with_name(path.stem + "_repaired.csv")
    with path.open("r", encoding="utf-8", newline="") as fin, \
         repaired.open("w", encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(RUNS_COLUMNS)
        n_rows = 0
        for lineno, raw_line in enumerate(fin, start=1):
            if not raw_line.strip():
                continue
            row = next(csv.reader([raw_line.replace(_CORRUPT_MARKER, "'")]))
            if row == RUNS_COLUMNS:
                continue  # a genuine (uncorrupted) header line
            if len(row) != len(RUNS_COLUMNS):
                raise SystemExit(
                    f"{path}:{lineno}: repair produced {len(row)} fields, "
                    f"expected {len(RUNS_COLUMNS)}: {row}"
                )
            fixed_row = [
                json.dumps(ast.literal_eval(_pythonize_json_literals(value)))
                if col in RUNS_JSON_COLUMNS else value
                for col, value in zip(RUNS_COLUMNS, row)
            ]
            writer.writerow(fixed_row)
            n_rows += 1
    logger.info("Repaired %s -> %s (%d data rows).", path, repaired, n_rows)
    return repaired


def _detect_header(path: Path, expected: list[str]) -> bool:
    """Return True if `path` starts with the expected header row, False if it
    starts straight with a data row in the expected column order (the other
    machine's dump omitted CSV HEADER). Raises on a genuine schema mismatch.
    """
    with path.open("r", encoding="utf-8", newline="") as f:
        try:
            first_row = next(csv.reader(f))
        except StopIteration:
            raise SystemExit(f"{path} is empty.")
    first_row = [c.strip() for c in first_row]
    if first_row == expected:
        return True
    if len(first_row) == len(expected) and first_row[0] != expected[0]:
        logger.warning(
            "%s has no header row (first row looks like data) — importing "
            "headerless, assuming column order %s.", path, expected,
        )
        return False
    raise SystemExit(
        f"{path} header does not match the expected old-schema column order.\n"
        f"  expected: {expected}\n"
        f"  found:    {first_row}\n"
        "The other machine's table layout differs — adjust RUNS_COLUMNS / "
        "PREDICTIONS_COLUMNS and the staging DDL to match its `\\d` output."
    )


def _copy_csv(cur, path: Path, table: str, has_header: bool) -> None:
    start = time.perf_counter()
    size_mb = path.stat().st_size / 1e6
    logger.info("Loading %s (%.0f MB) into %s ...", path, size_mb, table)
    header_sql = "HEADER true" if has_header else "HEADER false"
    with path.open("rb") as f, cur.copy(
        f"COPY {table} FROM STDIN (FORMAT csv, {header_sql})"
    ) as copy:
        while chunk := f.read(_COPY_CHUNK_BYTES):
            copy.write(chunk)
    logger.info("  ...staged in %.1fs.", time.perf_counter() - start)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge method_runs / method_predictions CSVs from another "
                    "machine into this DB (update-only, single transaction).")
    parser.add_argument("--runs-csv", type=Path, default=METHOD_RUNS_CSV)
    parser.add_argument("--predictions-csv", type=Path, default=METHOD_PREDICTIONS_CSV)
    args = parser.parse_args()

    for path in (args.runs_csv, args.predictions_csv):
        if not path.exists():
            raise SystemExit(f"CSV not found: {path} — set the path at the top of "
                             "utility/import_method_results.py or pass the CLI flag.")

    runs_csv = args.runs_csv
    if _runs_csv_is_corrupted(runs_csv):
        runs_csv = _repair_runs_csv(runs_csv)

    runs_has_header = _detect_header(runs_csv, RUNS_COLUMNS)
    predictions_has_header = _detect_header(args.predictions_csv, PREDICTIONS_COLUMNS)

    start = time.perf_counter()
    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute(STAGING_DDL)
            _copy_csv(cur, runs_csv, "import_method_runs", runs_has_header)
            _copy_csv(cur, args.predictions_csv, "import_method_predictions", predictions_has_header)

            logger.info("Merging (existing local scenarios always win) ...")
            cur.execute(MERGE_SQL, {
                "dataset": DATASET,
                "old_prefix": OLD_ARTIFACT_PREFIX,
                "new_prefix": NEW_ARTIFACT_PREFIX,
            })
            staged_runs, new_scenarios, inserted_preds, staged_preds = cur.fetchone()
        conn.commit()

    skipped = staged_runs - len(new_scenarios)
    logger.info("=" * 64)
    logger.info("Merge committed in %.1fs:", time.perf_counter() - start)
    logger.info("  run rows staged:      %d", staged_runs)
    logger.info("  scenarios ADDED:      %d", len(new_scenarios))
    for s in new_scenarios:
        logger.info("    + %s", s)
    logger.info("  scenarios skipped (already done here, left untouched): %d", skipped)
    logger.info("  prediction rows inserted: %d (of %d staged; the rest belong "
                "to skipped scenarios)", inserted_preds, staged_preds)
    logger.info("Verify with: python -m main.orchestrator --method <m> --list")
    logger.info("Remember to drag the matching artifact folders into "
                "data/out/hi_small/methods/<method>/<scenario>/ and, if the old "
                "version predates model_opt.json, run utility/backfill_model_opt.py.")


if __name__ == "__main__":
    main()
