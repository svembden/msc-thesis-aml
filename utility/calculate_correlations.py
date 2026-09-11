# calculate_correlations.py
"""
Pairwise Pearson correlation between every meaningful column of `transactions`
and `transaction_features`, persisted into a long-form `correlation` table.

Two responsibilities, gated by --regenerate-sql:

    1) (--regenerate-sql) Discover the live column lists and DISTINCT values
       for low-cardinality categoricals, then write sql/correlation.sql with:
            * DDL for the `correlation` result table
            * a `correlation_input` view that joins both tables and emits an
              all-numeric encoded matrix (NULLs replaced by NaN so the chunk
              loader can read the view directly into numpy float arrays).

    2) (default) Stream the view in fetchmany chunks, accumulate four running
       p×p matrices (N, S_x, S_xx, S_xy) via BLAS matmuls, and derive the
       pairwise-deletion Pearson correlation matrix from them in one closed
       form. Bulk-insert long-form rows into `correlation`.

Memory: peak ~1 GB on the default chunk size (50_000 rows). See module
constants below.

Usage:
    # First time, or after the schemas change:
    python -m utility.calculate_correlations --regenerate-sql
    psql -d postgres -f sql/correlation.sql

    # Then, to populate `correlation`:
    python -m utility.calculate_correlations
"""

import argparse
import io
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

from . import DB_CONFIG, EXCHANGE_RATES
from .features_schema import (
    G1_COLUMNS,
    G2_COLUMNS,
    G3_COLUMNS,
    G4_COLUMNS,
    G5_COLUMNS,
)
from .logger import get_logger

logger = get_logger(__name__)


# =========================================================
# CONFIGURATION
# =========================================================

CHUNK_SIZE = 50_000        # rows per fetchmany / matmul cycle
MIN_PERIODS = 10_000       # below this many co-observed pairs, value -> NULL
SQL_FILE = Path(__file__).resolve().parent.parent / "sql" / "correlation.sql"
PLOTS_DIR = Path(__file__).resolve().parent.parent / "data" / "out" / "hi_small" / "analysis" / "plots"
TOP_N_PAIRS = 500          # how many strongest pairs to dump to correlation_top.csv

CORRELATION_INPUT_VIEW = "correlation_input"
CORRELATION_TABLE = "correlation"

# Deterministic — produced by G1 in calculate_features.py
TIME_OF_DAY_VALUES = ["morning", "afternoon", "evening", "night"]


# =========================================================
# SQL GENERATION
# =========================================================

def _slugify(text):
    """Lowercase + collapse non-alphanumerics into single underscores."""
    text = (text or "").lower().strip()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text or "unknown"


def _coalesce(expr):
    """Wrap an expression so any NULL becomes float NaN (parsable by numpy)."""
    return f"COALESCE({expr}, 'NaN'::float8)"


def _fetch_distinct_payment_formats(conn):
    with conn.cursor() as cur:
        cur.execute("""
            SELECT DISTINCT payment_format
            FROM transactions
            WHERE payment_format IS NOT NULL
            ORDER BY payment_format
        """)
        return [row[0] for row in cur.fetchall()]


def _build_view_columns(payment_formats):
    """Return ordered [(out_name, sql_expr), ...] for the correlation_input SELECT list."""
    cols = []

    # ---------------- transactions: pass-through numerics ----------------
    cols.append(("transaction_timestamp_epoch",
                 _coalesce("EXTRACT(EPOCH FROM t.transaction_timestamp)::float8")))
    cols.append(("amount_received",            _coalesce("t.amount_received::float8")))
    cols.append(("amount_paid",                _coalesce("t.amount_paid::float8")))
    cols.append(("transaction_amount_usd",     _coalesce("t.transaction_amount_usd")))
    cols.append(("log_transaction_amount_usd", _coalesce("t.log_transaction_amount_usd")))
    cols.append(("is_laundering",              _coalesce("t.is_laundering::int::float8")))
    cols.append(("from_bank_id_freq",          _coalesce("fb.cnt")))
    cols.append(("to_bank_id_freq",            _coalesce("tb.cnt")))

    # ---------------- transactions: one-hot categoricals ----------------
    for currency in sorted(EXCHANGE_RATES.keys()):
        slug = _slugify(currency)
        cols.append((
            f"payment_currency__{slug}",
            _coalesce(f"(t.payment_currency = '{currency}')::int::float8"),
        ))
    for currency in sorted(EXCHANGE_RATES.keys()):
        slug = _slugify(currency)
        cols.append((
            f"receiving_currency__{slug}",
            _coalesce(f"(t.receiving_currency = '{currency}')::int::float8"),
        ))
    for fmt in payment_formats:
        slug = _slugify(fmt)
        # Escape single quotes in fmt to prevent SQL injection / breaking syntax.
        fmt_lit = fmt.replace("'", "''")
        cols.append((
            f"payment_format__{slug}",
            _coalesce(f"(t.payment_format = '{fmt_lit}')::int::float8"),
        ))
    for tod in TIME_OF_DAY_VALUES:
        cols.append((
            f"transaction_time_of_day__{tod}",
            _coalesce(f"(tf.transaction_time_of_day = '{tod}')::int::float8"),
        ))

    # ---------------- transaction_features ----------------
    boolean_g1 = {
        "cross_bank", "is_round_number", "is_just_below_threshold",
        "is_self_transfer", "is_cross_currency",
    }
    boolean_g3 = {"is_new_connection"}

    for name, _ in G1_COLUMNS:
        if name == "transaction_time_of_day":
            continue  # already one-hot encoded above
        if name in boolean_g1:
            cols.append((name, _coalesce(f"tf.{name}::int::float8")))
        else:
            cols.append((name, _coalesce(f"tf.{name}::float8")))

    for name, _ in G2_COLUMNS:
        cols.append((name, _coalesce(f"tf.{name}::float8")))

    for name, _ in G3_COLUMNS:
        if name in boolean_g3:
            cols.append((name, _coalesce(f"tf.{name}::int::float8")))
        else:
            cols.append((name, _coalesce(f"tf.{name}::float8")))

    for name, _ in G4_COLUMNS:
        cols.append((name, _coalesce(f"tf.{name}::float8")))

    for name, _ in G5_COLUMNS:
        cols.append((name, _coalesce(f"tf.{name}::float8")))

    return cols


def _build_correlation_sql(payment_formats):
    cols = _build_view_columns(payment_formats)
    select_lines = [f"    {expr} AS {name}" for name, expr in cols]
    select_body = ",\n".join(select_lines)

    return f"""\
-- =====================================================================
-- correlation.sql
-- =====================================================================
-- Auto-generated by utility/calculate_correlations.py with the
-- --regenerate-sql flag. Manual edits will be overwritten on next run.
--
-- Install:
--     psql -d postgres -f sql/correlation.sql
--
-- Then populate via Python:
--     python -m utility.calculate_correlations
-- =====================================================================


-- ---------------------------------------------------------------------
-- Query 1: result table
-- ---------------------------------------------------------------------

DROP TABLE IF EXISTS {CORRELATION_TABLE};

CREATE TABLE {CORRELATION_TABLE} (
    col_a   TEXT             NOT NULL,
    col_b   TEXT             NOT NULL,
    method  TEXT             NOT NULL DEFAULT 'pearson',
    value   DOUBLE PRECISION,
    n_pairs BIGINT,
    PRIMARY KEY (col_a, col_b, method)
);

CREATE INDEX idx_{CORRELATION_TABLE}_value_abs
    ON {CORRELATION_TABLE} ((ABS(value)) DESC);
CREATE INDEX idx_{CORRELATION_TABLE}_col_a
    ON {CORRELATION_TABLE} (col_a);
CREATE INDEX idx_{CORRELATION_TABLE}_col_b
    ON {CORRELATION_TABLE} (col_b);


-- ---------------------------------------------------------------------
-- Query 2: encoded join view
--
-- All columns are DOUBLE PRECISION; NULLs become NaN so the Python
-- streaming loader can read directly into numpy float arrays without
-- a None->NaN pre-pass.
-- ---------------------------------------------------------------------

DROP VIEW IF EXISTS {CORRELATION_INPUT_VIEW};

CREATE VIEW {CORRELATION_INPUT_VIEW} AS
WITH
    bank_freq_from AS (
        SELECT from_bank_id AS bank, COUNT(*)::float8 AS cnt
        FROM transactions
        GROUP BY from_bank_id
    ),
    bank_freq_to AS (
        SELECT to_bank_id AS bank, COUNT(*)::float8 AS cnt
        FROM transactions
        GROUP BY to_bank_id
    )
SELECT
{select_body}
FROM transactions t
JOIN transaction_features tf USING (transaction_id)
LEFT JOIN bank_freq_from fb ON fb.bank = t.from_bank_id
LEFT JOIN bank_freq_to   tb ON tb.bank = t.to_bank_id;
"""


def regenerate_sql_file():
    start = time.perf_counter()
    logger.info("Querying DB for distinct payment_format values...")
    with psycopg.connect(**DB_CONFIG) as conn:
        payment_formats = _fetch_distinct_payment_formats(conn)
    logger.info("Found %d distinct payment_format values: %s",
                len(payment_formats), payment_formats)

    sql = _build_correlation_sql(payment_formats)
    n_cols = len(_build_view_columns(payment_formats))
    SQL_FILE.parent.mkdir(parents=True, exist_ok=True)
    SQL_FILE.write_text(sql, encoding="utf-8")

    logger.info(
        "Wrote %s (%d bytes, %d encoded columns) in %.2fs.",
        SQL_FILE, len(sql), n_cols, time.perf_counter() - start,
    )


# =========================================================
# COLUMN-NAME DISCOVERY
# =========================================================

def _column_names(conn):
    """Return the encoded column names in the order PostgreSQL emits them."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_name = %s
            ORDER BY ordinal_position
            """,
            (CORRELATION_INPUT_VIEW,),
        )
        return [row[0] for row in cur.fetchall()]


# =========================================================
# STREAMING PEARSON
# =========================================================

def _stream_chunks(conn, chunk_size):
    """
    Yield (chunk_idx, Xc, Mc) for each fetchmany batch of correlation_input.

        Xc : (n_chunk, p) float32, NaNs replaced by 0 (so that BLAS multiplies
             zero-out missing contributions).
        Mc : (n_chunk, p) float32, 1 where data present, 0 where NaN.

    Server-side cursor (named) so PostgreSQL streams results without
    materializing the full result set.
    """
    with conn.cursor(name="corr_stream") as cur:
        cur.execute(f"SELECT * FROM {CORRELATION_INPUT_VIEW}")
        chunk_idx = 0
        while True:
            rows = cur.fetchmany(chunk_size)
            if not rows:
                break
            Xc_raw = np.asarray(rows, dtype=np.float32)
            del rows
            Mc = (~np.isnan(Xc_raw)).astype(np.float32)
            Xc = np.where(np.isnan(Xc_raw), np.float32(0.0), Xc_raw)
            del Xc_raw
            yield chunk_idx, Xc, Mc
            chunk_idx += 1


def _pairwise_pearson_streaming(conn, p, min_periods, chunk_size):
    """
    Streaming pairwise Pearson with NaN deletion.

    Maintains four float64 accumulators (p×p):
        N    pair counts (rows where both cols are non-NaN)
        S_x  per-pair partial sums of x  (asymmetric: S_x[i,j] = Σ x_i over P_ij)
        S_xx per-pair partial sums of x² (asymmetric similarly)
        S_xy per-pair partial sums of x_i * x_j (symmetric)

    After all chunks, derives the correlation matrix in closed form.
    """
    N    = np.zeros((p, p), dtype=np.float64)
    S_x  = np.zeros((p, p), dtype=np.float64)
    S_xx = np.zeros((p, p), dtype=np.float64)
    S_xy = np.zeros((p, p), dtype=np.float64)

    total_rows = 0
    chunk_idx = -1
    pipeline_start = time.perf_counter()

    for chunk_idx, Xc, Mc in _stream_chunks(conn, chunk_size):
        t = time.perf_counter()
        N    += np.asarray(Mc.T @ Mc,           dtype=np.float64)
        S_x  += np.asarray(Xc.T @ Mc,           dtype=np.float64)
        S_xx += np.asarray((Xc * Xc).T @ Mc,    dtype=np.float64)
        S_xy += np.asarray(Xc.T @ Xc,           dtype=np.float64)
        total_rows += len(Xc)
        del Xc, Mc
        if chunk_idx == 0 or (chunk_idx + 1) % 5 == 0:
            logger.info(
                "Chunk %3d: BLAS done in %.2fs (cumulative rows: %d, elapsed: %.1fs)",
                chunk_idx, time.perf_counter() - t,
                total_rows, time.perf_counter() - pipeline_start,
            )

    if chunk_idx == -1:
        raise RuntimeError(f"View '{CORRELATION_INPUT_VIEW}' returned no rows.")

    logger.info(
        "Aggregated %d chunks (%d rows) in %.2fs.",
        chunk_idx + 1, total_rows, time.perf_counter() - pipeline_start,
    )

    # ---- Derive correlation from accumulators (closed form, p² ops) ----
    t = time.perf_counter()
    with np.errstate(invalid="ignore", divide="ignore"):
        S_x_T  = S_x.T
        S_xx_T = S_xx.T
        numerator = N * S_xy - S_x * S_x_T
        var_i_num = N * S_xx   - S_x   * S_x       # = N² · Var(X_i)   over P_ij
        var_j_num = N * S_xx_T - S_x_T * S_x_T     # = N² · Var(X_j)   over P_ij
        denom = np.sqrt(var_i_num * var_j_num)
        corr = np.where(denom > 0, numerator / denom, np.nan)

    insufficient = N < min_periods
    corr[insufficient] = np.nan

    # Force diagonal exactly to 1.0 for columns that have data (numerical
    # noise can make self-correlation 0.9999... otherwise).
    diag_n = N.diagonal()
    diag_corr = np.where(diag_n >= min_periods, 1.0, np.nan)
    np.fill_diagonal(corr, diag_corr)

    logger.info("Derived correlation matrix in %.2fs.", time.perf_counter() - t)
    return corr, N


# =========================================================
# BULK INSERT
# =========================================================

def _bulk_insert(conn, corr, n_pairs, col_names):
    """TRUNCATE correlation; COPY long-form rows in. Emits col_a <= col_b
    only (matrix is symmetric). Diagonal entries kept (value=1.0)."""
    p = len(col_names)
    if corr.shape != (p, p):
        raise AssertionError(f"corr shape {corr.shape} vs expected ({p}, {p})")

    start = time.perf_counter()

    buffer = io.StringIO()
    n_emitted = 0
    for i in range(p):
        a = col_names[i]
        for j in range(i, p):
            b = col_names[j]
            r = float(corr[i, j])
            n = int(n_pairs[i, j])
            # Postgres COPY text format uses backslash-N as the NULL placeholder
            # (an empty string would be parsed as a literal value and rejected
            # by the double-precision column).
            r_str = "\\N" if (np.isnan(r) or not np.isfinite(r)) else f"{r:.10f}"
            buffer.write(f"{a}\t{b}\tpearson\t{r_str}\t{n}\n")
            n_emitted += 1
    payload = buffer.getvalue()

    with conn.cursor() as cur:
        cur.execute(f"TRUNCATE {CORRELATION_TABLE}")
        with cur.copy(
            f"COPY {CORRELATION_TABLE} (col_a, col_b, method, value, n_pairs) "
            "FROM STDIN"
        ) as copy:
            copy.write(payload)
    conn.commit()

    logger.info(
        "Inserted %d rows into %s in %.2fs.",
        n_emitted, CORRELATION_TABLE, time.perf_counter() - start,
    )


# =========================================================
# VISUALIZATION
# =========================================================

def _correlation_table_populated(conn):
    """True iff the correlation table exists AND has at least one row."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT EXISTS (
                SELECT 1 FROM information_schema.tables
                WHERE table_name = %s
            )
            """,
            (CORRELATION_TABLE,),
        )
        if not cur.fetchone()[0]:
            return False
        cur.execute(f"SELECT EXISTS (SELECT 1 FROM {CORRELATION_TABLE} LIMIT 1)")
        return cur.fetchone()[0]


def _load_correlation_matrix(conn):
    """
    Read the correlation table and return (matrix (p×p float32 with NaN),
    names list). Row/column order matches the natural order of
    correlation_input.
    """
    names = _column_names(conn)
    p = len(names)
    name_idx = {n: i for i, n in enumerate(names)}

    with conn.cursor() as cur:
        cur.execute(
            f"SELECT col_a, col_b, value FROM {CORRELATION_TABLE} "
            f"WHERE method = 'pearson'"
        )
        rows = cur.fetchall()

    matrix = np.full((p, p), np.nan, dtype=np.float32)
    for col_a, col_b, value in rows:
        if value is None:
            continue
        i = name_idx.get(col_a)
        j = name_idx.get(col_b)
        if i is None or j is None:
            continue
        v = float(value)
        matrix[i, j] = v
        matrix[j, i] = v  # symmetric
    return matrix, names, rows


def _write_heatmap_png(matrix, names, output_path):
    """Save a labeled PNG heatmap covering the full matrix."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = len(names)
    # ~0.12 inch per column → ~29 inches for 240 cols (manageable in viewers).
    fig_size = max(20.0, p * 0.12)
    label_fs = max(3.0, min(8.0, 1500.0 / p))

    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    im = ax.imshow(
        matrix, cmap="RdBu_r", vmin=-1.0, vmax=1.0,
        aspect="equal", interpolation="nearest",
    )
    ax.set_xticks(range(p))
    ax.set_yticks(range(p))
    ax.set_xticklabels(names, rotation=90, fontsize=label_fs)
    ax.set_yticklabels(names, fontsize=label_fs)
    ax.set_title(
        f"Pairwise Pearson correlation ({p}×{p})  "
        f"— NaN cells = pair below MIN_PERIODS",
        fontsize=12,
    )
    cbar = plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    cbar.set_label("Pearson r")
    fig.tight_layout()
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _write_heatmap_xlsx(matrix, names, output_path):
    """
    Write the correlation matrix to an .xlsx workbook with a built-in
    Excel 3-color conditional formatting (blue → white → red, [-1, 1]).

    Falls back to CSV if openpyxl isn't installed.
    """
    try:
        import openpyxl
        from openpyxl.utils import get_column_letter
        from openpyxl.formatting.rule import ColorScaleRule
    except ImportError as e:
        logger.warning(
            "openpyxl not installed (%s); writing %s.csv instead.",
            e, output_path.stem,
        )
        csv_path = output_path.with_suffix(".csv")
        pd.DataFrame(matrix, index=names, columns=names).to_csv(
            csv_path, float_format="%.6f",
        )
        return csv_path

    p = len(names)
    wb = openpyxl.Workbook(write_only=False)
    ws = wb.active
    ws.title = "correlation"

    # Headers.
    ws.cell(row=1, column=1, value="")
    for j, name in enumerate(names):
        ws.cell(row=1, column=j + 2, value=name)
    for i, name in enumerate(names):
        ws.cell(row=i + 2, column=1, value=name)

    # Data.
    for i in range(p):
        for j in range(p):
            v = float(matrix[i, j])
            if np.isnan(v):
                continue
            ws.cell(row=i + 2, column=j + 2, value=v)

    # Conditional formatting: 3-color scale across [-1, 1].
    last_col_letter = get_column_letter(p + 1)
    data_range = f"B2:{last_col_letter}{p + 1}"
    rule = ColorScaleRule(
        start_type="num", start_value=-1, start_color="FF3B4CC0",  # blue
        mid_type="num",   mid_value=0,    mid_color="FFF7F7F7",    # near-white
        end_type="num",   end_value=1,    end_color="FFB40426",    # red
    )
    ws.conditional_formatting.add(data_range, rule)

    # Cosmetic: freeze top row + first column, narrow data columns, narrow row header.
    ws.freeze_panes = "B2"
    ws.column_dimensions["A"].width = 38
    for j in range(2, p + 2):
        ws.column_dimensions[get_column_letter(j)].width = 6

    wb.save(output_path)
    return output_path


def _write_top_pairs_csv(rows, output_path, top_n=TOP_N_PAIRS):
    """Save the strongest |r| pairs (excluding diagonal + NaN) for quick browsing."""
    df = pd.DataFrame(rows, columns=["col_a", "col_b", "value"])
    df = df[df["col_a"] != df["col_b"]].dropna(subset=["value"])
    df["abs_value"] = df["value"].abs()
    df = df.sort_values("abs_value", ascending=False).head(top_n)
    df = df[["col_a", "col_b", "value", "abs_value"]]
    df.to_csv(output_path, index=False, float_format="%.6f")


def _generate_visualizations(conn, output_dir=PLOTS_DIR):
    """
    Read the populated correlation table and produce:
        plots/correlation_heatmap.png   labeled full-matrix heatmap
        plots/correlation_matrix.xlsx   pivoted matrix with conditional formatting
        plots/correlation_top.csv       strongest pairs sorted by |r|
    """
    start = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Generating correlation visualizations in %s/ ...", output_dir)

    t = time.perf_counter()
    matrix, names, rows = _load_correlation_matrix(conn)
    logger.info(
        "Loaded %d rows into a %d×%d matrix in %.2fs.",
        len(rows), len(names), len(names), time.perf_counter() - t,
    )

    t = time.perf_counter()
    png_path = output_dir / "correlation_heatmap.png"
    _write_heatmap_png(matrix, names, png_path)
    logger.info("PNG heatmap → %s   (%.2fs)", png_path, time.perf_counter() - t)

    t = time.perf_counter()
    xlsx_path = output_dir / "correlation_matrix.xlsx"
    written = _write_heatmap_xlsx(matrix, names, xlsx_path)
    logger.info("Excel matrix → %s   (%.2fs)", written, time.perf_counter() - t)

    t = time.perf_counter()
    top_path = output_dir / "correlation_top.csv"
    _write_top_pairs_csv(rows, top_path)
    logger.info("Top-%d pairs → %s   (%.2fs)",
                TOP_N_PAIRS, top_path, time.perf_counter() - t)

    logger.info("Visualizations done in %.2fs.", time.perf_counter() - start)


# =========================================================
# ENTRY POINT
# =========================================================

def run_correlation_pipeline(regenerate_sql=False, force=False,
                             chunk_size=CHUNK_SIZE, min_periods=MIN_PERIODS):
    pipeline_start = time.perf_counter()
    logger.info("#" * 60)
    logger.info("# CORRELATION PIPELINE START")
    logger.info("#" * 60)

    if regenerate_sql:
        regenerate_sql_file()
        logger.info(
            "Now run:  psql -d %s -f sql/correlation.sql  to (re)install the view.",
            DB_CONFIG.get("dbname", "postgres"),
        )
        return

    with psycopg.connect(**DB_CONFIG) as conn:
        # Short-circuit: if correlation is already populated and the user did
        # NOT pass --force, skip the 15-minute recompute and jump straight to
        # producing visualizations from whatever is already in the table.
        if _correlation_table_populated(conn) and not force:
            logger.info(
                "`%s` table is already populated; skipping recompute. "
                "Use --force to recompute.",
                CORRELATION_TABLE,
            )
            _generate_visualizations(conn)
            logger.info("#" * 60)
            logger.info(
                "# CORRELATION PIPELINE DONE in %.2fs (visualization-only)",
                time.perf_counter() - pipeline_start,
            )
            logger.info("#" * 60)
            return

        names = _column_names(conn)
        if not names:
            raise RuntimeError(
                f"View '{CORRELATION_INPUT_VIEW}' not found. Run with "
                "--regenerate-sql first, then `\\i sql/correlation.sql` in psql."
            )
        logger.info(
            "Discovered %d encoded columns in %s.", len(names),
            CORRELATION_INPUT_VIEW,
        )

        corr, n_pairs = _pairwise_pearson_streaming(
            conn, p=len(names),
            min_periods=min_periods,
            chunk_size=chunk_size,
        )
        _bulk_insert(conn, corr, n_pairs, names)

        # Always emit visualizations after a successful compute.
        _generate_visualizations(conn)

    logger.info("#" * 60)
    logger.info(
        "# CORRELATION PIPELINE DONE in %.2fs (%.1f min)",
        time.perf_counter() - pipeline_start,
        (time.perf_counter() - pipeline_start) / 60,
    )
    logger.info("#" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Compute pairwise Pearson correlation matrix.",
    )
    parser.add_argument(
        "--regenerate-sql", action="store_true",
        help="Re-generate sql/correlation.sql from current schemas, then exit.",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Recompute the correlation matrix even if the table is already "
             "populated. Without this flag, an already-populated table is "
             "left alone and we only re-generate the heatmap / Excel / top-N.",
    )
    parser.add_argument(
        "--chunk-size", type=int, default=CHUNK_SIZE,
        help=f"Rows per streaming chunk (default {CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--min-periods", type=int, default=MIN_PERIODS,
        help=f"Min co-observed pairs to emit a value (default {MIN_PERIODS}).",
    )
    args = parser.parse_args()

    run_correlation_pipeline(
        regenerate_sql=args.regenerate_sql,
        force=args.force,
        chunk_size=args.chunk_size,
        min_periods=args.min_periods,
    )


if __name__ == "__main__":
    main()
