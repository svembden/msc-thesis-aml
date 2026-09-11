# utility/label_corruption.py
"""
Label-corruption pipeline.

For every (method, level) combination this module decides which TRAINING
transaction_ids to flip and persists that decision to a `label_corruption`
table.  The corrupted label of a flipped row is implicitly `NOT
transactions.is_laundering` — so downstream code never has to materialize a
second labels column per scenario, just JOIN against this table.

Two side effects on the schema:

    1) `transactions.data_split TEXT` is added (idempotent).  Under the
       global cutoff (`CUTOFF_TIMESTAMP`) rows are sorted temporally and
       sliced 60 / 20 / 20 into 'train' / 'val' / 'test'.  Rows after the
       cutoff stay NULL.  Matches `main/sens_analysis_xgb/preprocess.py` semantics.

    2) `label_corruption (noise_method, noise_level, transaction_id)` —
       one row per flipped train transaction.  Val and test are never
       touched.

Methods:

    NCAR     — flips a fraction ε of *all* train labels uniformly at random
               (independent of class).  Symmetric noise stress-test.
    NAR1     — flips a fraction ε⁺ of train *positive* labels uniformly at
               random.  Models the structural false-negative mechanism in
               which laundering cases that were never investigated stay
               labelled legitimate.
    NNAR-NN  — for each positive train instance computes the Gower-distance
               ratio  d_intra / d_inter  (nearest same-class / nearest
               opposite-class neighbour). Flips the top ε⁺ positives by
               ratio — boundary instances by construction.
    NNAR-P   — clusters the train positives in Gower space, then flips
               whole clusters in a seeded random order until ε⁺ is reached.
               Models cluster-dependent / patternwise label noise: entire
               laundering typologies that the monitoring system never
               investigated. Levels are nested by construction
               (NNAR-P:0.10 ⊂ NNAR-P:0.20 ⊂ NNAR-P:0.30).

CLI:
    python -m utility.label_corruption
    python -m utility.label_corruption --resplit         # repopulate data_split
    python -m utility.label_corruption --skip-nnar       # skip NNAR-NN
    python -m utility.label_corruption --skip-nnar-p     # skip NNAR-P
    python -m utility.label_corruption --only NNAR-P     # run ONLY NNAR-P (skip the others)
    python -m utility.label_corruption --force-table     # DROP+CREATE label_corruption
"""

import argparse
import io
import time

import numpy as np
import pandas as pd
import psycopg
from scipy.stats import rankdata
from sklearn.cluster import AgglomerativeClustering

from . import DB_CONFIG, datasets
from .elliptic.features_schema import AUGMENTED_COLUMNS, ELLIPTIC_FEATURE_COLUMNS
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

# Mirror main/sens_analysis_xgb/preprocess.py exactly so train/val/test boundaries line up.
CUTOFF_TIMESTAMP = "2022-09-11 00:00:00"
TRAIN_FRACTION = 0.60
VAL_FRACTION = 0.20

# --- Elliptic++ split (--data elliptic) -------------------------------------
# Literature-anchored time-step windows instead of the row-fraction cutoff:
# train = steps 1..34 (the canonical Weber et al. train window), val = 35..41,
# test = 42..49 — so the known step-43 dark-market-shutdown regime shift lands
# in test (acknowledged caveat). Only labelled rows with a complete augmented
# feature block are split-eligible; everything else keeps data_split NULL
# (the same role NULL plays for HI-Small's post-cutoff rows).
ELLIPTIC_TRAIN_MAX_STEP = 34
ELLIPTIC_VAL_MAX_STEP = 41
# CitL's Mondrian calibration needs >= ~50 observed positives in the (clean)
# val set; fail loudly at split time rather than mysteriously inside citl.
ELLIPTIC_MIN_VAL_POSITIVES = 50

# Reproducibility seed for the random samplers (NCAR + NAR1). NNAR-NN is
# deterministic given the feature matrix — no seed needed.
RANDOM_SEED = 42

# Noise scenario grids — see methodology Section "Label Corruption".
NCAR_LEVELS    = (0.05, 0.10, 0.20, 0.30)
NAR1_LEVELS    = (0.10, 0.30, 0.50, 0.70, 0.90)
NNAR_NN_LEVELS = (0.10, 0.20, 0.30)
NNAR_P_LEVELS  = (0.10, 0.20, 0.30)

# NNAR-NN: number of positives per distance-batch when sweeping over the
# train set.  Per-batch peak memory ≈ B × N_train × 4 bytes (float32 distance
# matrix).  At N_train ≈ 3M, B = 30 ≈ 360 MB / batch — safe on 16 GB hosts.
NNAR_BATCH_POSITIVES = 30

# NNAR-P: number of clusters to cut the positive train set into. With
# n_pos ≈ 2,300, K=50 gives mean cluster size ~46 — fine enough that the three
# ε⁺ levels each require distinctly different numbers of clusters (≈5/10/15).
# K=20 with average-linkage produced severely uneven clusters (some holding >30%
# of positives each), causing all three ε⁺ levels to select the same 4 clusters.
NNAR_P_N_CLUSTERS = 50

# DB-side identifiers.
DATA_SPLIT_COLUMN = "data_split"
LABEL_CORRUPTION_TABLE = "label_corruption"

# Streaming chunk size for the feature SELECT.
DB_CHUNK_ROWS = 250_000

# Categorical / boolean columns are treated as 0/1 mismatch in Gower.  Numeric
# columns are min-max normalized to [0, 1] before the absolute-difference sum.
RAW_CATEGORICAL_COLUMNS = (
    "payment_currency",
    "receiving_currency",
    "payment_format",
)
BOOLEAN_FEATURE_NAMES = {
    "cross_bank",
    "is_round_number",
    "is_just_below_threshold",
    "is_self_transfer",
    "is_cross_currency",
    "is_new_connection",
}
TEXT_FEATURE_NAMES = {
    "transaction_time_of_day",
}


# =========================================================
# SCHEMA HELPERS
# =========================================================

def _add_data_split_column(conn):
    """Idempotently add the `data_split` column + supporting index."""
    start = time.perf_counter()
    with conn.cursor() as cur:
        cur.execute(f"""
            ALTER TABLE transactions
            ADD COLUMN IF NOT EXISTS {DATA_SPLIT_COLUMN} TEXT;
        """)
        cur.execute(f"""
            CREATE INDEX IF NOT EXISTS idx_transactions_data_split
                ON transactions ({DATA_SPLIT_COLUMN});
        """)
    conn.commit()
    logger.info(
        "Ensured column `transactions.%s` (+index) in %.2fs.",
        DATA_SPLIT_COLUMN, time.perf_counter() - start,
    )


def _data_split_already_populated(conn):
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT EXISTS (SELECT 1 FROM transactions "
            f"WHERE {DATA_SPLIT_COLUMN} IS NOT NULL LIMIT 1)"
        )
        return cur.fetchone()[0]


def _populate_data_split(conn):
    """Temporal 60/20/20 split under CUTOFF_TIMESTAMP.

    ORDER BY (transaction_timestamp, transaction_id) is used so ties break
    deterministically and the assignment is reproducible across re-runs.
    Rows AT or AFTER the cutoff keep `data_split` NULL.
    """
    start = time.perf_counter()
    with conn.cursor() as cur:
        cur.execute(
            "SELECT COUNT(*) FROM transactions WHERE transaction_timestamp < %s",
            (CUTOFF_TIMESTAMP,),
        )
        n_total = cur.fetchone()[0]
    train_end = int(n_total * TRAIN_FRACTION)
    val_end = int(n_total * (TRAIN_FRACTION + VAL_FRACTION))
    logger.info(
        "Cutoff < %s: %d rows. Boundaries (1-based): train=[1, %d], val=[%d, %d], test=[%d, %d].",
        CUTOFF_TIMESTAMP, n_total,
        train_end, train_end + 1, val_end, val_end + 1, n_total,
    )

    with conn.cursor() as cur:
        # Reset to NULL first so re-runs with shifted boundaries can't leave
        # stale labels behind in rows that fell out of train/val/test.
        cur.execute(f"UPDATE transactions SET {DATA_SPLIT_COLUMN} = NULL;")
        cur.execute(f"""
            WITH ranked AS (
                SELECT transaction_id,
                       ROW_NUMBER() OVER (
                           ORDER BY transaction_timestamp ASC, transaction_id ASC
                       ) AS rn
                FROM transactions
                WHERE transaction_timestamp < %s
            )
            UPDATE transactions t
            SET {DATA_SPLIT_COLUMN} = CASE
                WHEN r.rn <= %s THEN 'train'
                WHEN r.rn <= %s THEN 'val'
                ELSE                  'test'
            END
            FROM ranked r
            WHERE r.transaction_id = t.transaction_id;
        """, (CUTOFF_TIMESTAMP, train_end, val_end))
        n_updated = cur.rowcount

        cur.execute(f"""
            SELECT {DATA_SPLIT_COLUMN}, COUNT(*),
                   SUM(is_laundering::int)::float8 / NULLIF(COUNT(*), 0) AS rate
            FROM transactions
            WHERE {DATA_SPLIT_COLUMN} IS NOT NULL
            GROUP BY {DATA_SPLIT_COLUMN}
            ORDER BY {DATA_SPLIT_COLUMN};
        """)
        breakdown = cur.fetchall()
    conn.commit()

    logger.info(
        "Populated data_split in %.2fs (rows updated: %d).",
        time.perf_counter() - start, n_updated,
    )
    for split, count, rate in breakdown:
        logger.info(
            "  %-5s  rows=%d  laundering_rate=%.6f", split, count, float(rate),
        )


# =========================================================
# ELLIPTIC SPLIT  (--data elliptic)
# =========================================================

def _elliptic_split_eligibility_sql() -> str:
    """Rows eligible for a data_split: labelled AND complete augmented block.

    The 519 labelled rows missing >= 1 augmented feature (all licit — see the
    ingest summary) are treated like unlabelled rows: data_split stays NULL,
    so neither training nor evaluation ever sees a NaN-degraded row.
    """
    all_aug_present = " AND ".join(f"f.{c} IS NOT NULL" for c in AUGMENTED_COLUMNS)
    return f"""
        SELECT t.transaction_id
        FROM elliptic_transactions t
        JOIN elliptic_transaction_features f USING (transaction_id)
        WHERE t.is_laundering IS NOT NULL AND {all_aug_present}
    """


def _elliptic_data_split_already_populated(conn):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT EXISTS (SELECT 1 FROM elliptic_transactions "
            "WHERE data_split IS NOT NULL LIMIT 1)"
        )
        return cur.fetchone()[0]


def _populate_data_split_elliptic(conn):
    """Assign `elliptic_transactions.data_split` by time-step windows."""
    start = time.perf_counter()
    with conn.cursor() as cur:
        cur.execute("UPDATE elliptic_transactions SET data_split = NULL;")
        cur.execute(f"""
            UPDATE elliptic_transactions t
            SET data_split = CASE
                WHEN t.time_step <= %s THEN 'train'
                WHEN t.time_step <= %s THEN 'val'
                ELSE                        'test'
            END
            FROM ({_elliptic_split_eligibility_sql()}) e
            WHERE e.transaction_id = t.transaction_id;
        """, (ELLIPTIC_TRAIN_MAX_STEP, ELLIPTIC_VAL_MAX_STEP))
        n_updated = cur.rowcount

        cur.execute("""
            SELECT data_split, COUNT(*),
                   SUM(is_laundering::int)                                   AS positives,
                   SUM(is_laundering::int)::float8 / NULLIF(COUNT(*), 0)     AS rate
            FROM elliptic_transactions
            WHERE data_split IS NOT NULL
            GROUP BY data_split
            ORDER BY data_split;
        """)
        breakdown = cur.fetchall()
        cur.execute("""
            SELECT COUNT(*) FROM elliptic_transactions
            WHERE is_laundering IS NOT NULL AND data_split IS NULL
        """)
        n_excluded = cur.fetchone()[0]
    conn.commit()

    logger.info(
        "Populated elliptic data_split in %.2fs (rows updated: %d): "
        "train=steps 1..%d, val=%d..%d, test=%d..49. "
        "%d labelled rows excluded (incomplete augmented features).",
        time.perf_counter() - start, n_updated,
        ELLIPTIC_TRAIN_MAX_STEP, ELLIPTIC_TRAIN_MAX_STEP + 1, ELLIPTIC_VAL_MAX_STEP,
        ELLIPTIC_VAL_MAX_STEP + 1, n_excluded,
    )
    val_positives = 0
    for split, count, positives, rate in breakdown:
        if split == "val":
            val_positives = int(positives)
        logger.info(
            "  %-5s  rows=%d  positives=%d  illicit_rate=%.6f",
            split, count, int(positives), float(rate),
        )
    if val_positives < ELLIPTIC_MIN_VAL_POSITIVES:
        raise RuntimeError(
            f"Elliptic val window holds only {val_positives} illicit rows "
            f"(< {ELLIPTIC_MIN_VAL_POSITIVES} needed for CitL Mondrian "
            f"calibration) — shift ELLIPTIC_VAL_MAX_STEP and re-run with --resplit."
        )


def _create_label_corruption_table(conn, force=False):
    """Create the `label_corruption` table (`force` drops it first).

    No FK to `transactions`: the table holds rows for BOTH datasets and
    Elliptic transaction_ids reference `elliptic_transactions` instead
    (see utility/migrate_dataset_namespace.py).
    """
    start = time.perf_counter()
    with conn.cursor() as cur:
        if force:
            cur.execute(f"DROP TABLE IF EXISTS {LABEL_CORRUPTION_TABLE};")
            logger.info("Dropped existing `%s` (--force-table).", LABEL_CORRUPTION_TABLE)
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {LABEL_CORRUPTION_TABLE} (
                dataset        TEXT             NOT NULL DEFAULT 'hi_small',
                noise_method   TEXT             NOT NULL,
                noise_level    DOUBLE PRECISION NOT NULL,
                transaction_id BIGINT           NOT NULL,
                PRIMARY KEY (dataset, noise_method, noise_level, transaction_id)
            );
            CREATE INDEX IF NOT EXISTS idx_label_corruption_method_level
                ON {LABEL_CORRUPTION_TABLE} (noise_method, noise_level);
            CREATE INDEX IF NOT EXISTS idx_label_corruption_tid
                ON {LABEL_CORRUPTION_TABLE} (transaction_id);
        """)
    conn.commit()
    logger.info(
        "Ensured `%s` (+indexes) in %.2fs.",
        LABEL_CORRUPTION_TABLE, time.perf_counter() - start,
    )


# =========================================================
# CORRUPTION WRITER
# =========================================================

def _delete_existing_scenario(conn, method, level, dataset=datasets.DEFAULT_DATASET):
    with conn.cursor() as cur:
        cur.execute(
            f"DELETE FROM {LABEL_CORRUPTION_TABLE} "
            f"WHERE dataset = %s AND noise_method = %s AND noise_level = %s",
            (dataset, method, float(level)),
        )
        deleted = cur.rowcount
    conn.commit()
    if deleted:
        logger.info(
            "[%s @ %.2f] cleared %d existing rows.", method, level, deleted,
        )


def _write_corruption(conn, method, level, transaction_ids, dataset=datasets.DEFAULT_DATASET):
    """COPY-bulk-load the chosen transaction_ids for one (method, level) scenario."""
    if len(transaction_ids) == 0:
        logger.warning("[%s @ %.2f] no transactions to flip — skipping write.",
                       method, level)
        return
    start = time.perf_counter()
    buf = io.StringIO()
    for tid in transaction_ids:
        buf.write(f"{dataset}\t{method}\t{float(level)}\t{int(tid)}\n")
    payload = buf.getvalue()
    with conn.cursor() as cur:
        with cur.copy(
            f"COPY {LABEL_CORRUPTION_TABLE} "
            f"(dataset, noise_method, noise_level, transaction_id) FROM STDIN"
        ) as copy:
            copy.write(payload)
    conn.commit()
    logger.info(
        "[%s @ %.2f] wrote %d flipped IDs in %.2fs.",
        method, level, len(transaction_ids), time.perf_counter() - start,
    )


# =========================================================
# TRAIN ID / LABEL LOADER (used by NCAR + NAR1)
# =========================================================

def _load_train_ids_and_labels(conn, dataset=datasets.DEFAULT_DATASET):
    """Return (tids, labels) for `data_split = 'train'` rows, in deterministic order."""
    start = time.perf_counter()
    if dataset == datasets.ELLIPTIC:
        sql = """
            SELECT transaction_id, is_laundering
            FROM elliptic_transactions
            WHERE data_split = 'train'
            ORDER BY time_step ASC, transaction_id ASC
        """
    else:
        sql = f"""
            SELECT transaction_id, is_laundering
            FROM transactions
            WHERE {DATA_SPLIT_COLUMN} = 'train'
            ORDER BY transaction_timestamp ASC, transaction_id ASC
        """
    with conn.cursor(name="lc_load_ids") as cur:
        cur.execute(sql)
        rows = cur.fetchall()
    tids = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
    labels = np.fromiter((bool(r[1]) for r in rows), dtype=bool, count=len(rows))
    logger.info(
        "Loaded %d train ids (positives: %d, rate %.6f) in %.2fs.",
        len(tids), int(labels.sum()), float(labels.mean()),
        time.perf_counter() - start,
    )
    return tids, labels


# =========================================================
# NCAR
# =========================================================

def run_ncar(conn, tids, labels, levels=NCAR_LEVELS, dataset=datasets.DEFAULT_DATASET):
    logger.info("=" * 60)
    logger.info("NCAR  (uniform random over all train labels)")
    logger.info("=" * 60)
    rng = np.random.default_rng(RANDOM_SEED)
    n = len(tids)
    for level in levels:
        _delete_existing_scenario(conn, "NCAR", level, dataset=dataset)
        n_flip = int(round(level * n))
        chosen = rng.choice(n, size=n_flip, replace=False)
        chosen_tids = tids[chosen]
        n_pos_flipped = int(labels[chosen].sum())
        n_neg_flipped = n_flip - n_pos_flipped
        logger.info(
            "NCAR ε=%.2f: flipping %d / %d train labels  "
            "(pos→neg: %d, neg→pos: %d).",
            level, n_flip, n, n_pos_flipped, n_neg_flipped,
        )
        _write_corruption(conn, "NCAR", level, chosen_tids, dataset=dataset)


# =========================================================
# NAR1
# =========================================================

def run_nar1(conn, tids, labels, levels=NAR1_LEVELS, dataset=datasets.DEFAULT_DATASET):
    logger.info("=" * 60)
    logger.info("NAR1  (uniform random within positive train class)")
    logger.info("=" * 60)
    rng = np.random.default_rng(RANDOM_SEED + 1)
    pos_idx = np.where(labels)[0]
    n_pos = len(pos_idx)
    if n_pos == 0:
        logger.error("NAR1: no positives in train — aborting NAR1.")
        return
    for level in levels:
        _delete_existing_scenario(conn, "NAR1", level, dataset=dataset)
        n_flip = int(round(level * n_pos))
        chosen = rng.choice(n_pos, size=n_flip, replace=False)
        chosen_tids = tids[pos_idx[chosen]]
        logger.info(
            "NAR1 ε⁺=%.2f: flipping %d / %d positive train labels.",
            level, n_flip, n_pos,
        )
        _write_corruption(conn, "NAR1", level, chosen_tids, dataset=dataset)


# =========================================================
# NNAR-NN  (Gower-distance boundary targeting)
# =========================================================

def _build_train_features_sql():
    """SELECT (transaction_id, is_laundering, all features) for train rows.

    Mirrors `main/sens_analysis_xgb/preprocess.py`'s feature list so the distance is computed
    on the same column universe the classifier consumes — `transaction_id`
    is added (preprocess intentionally drops it) and the row filter switches
    from the cutoff timestamp to the materialised data_split column.
    """
    feature_cols = (
        [name for name, _ in G1_COLUMNS]
        + [name for name, _ in G2_COLUMNS]
        + [name for name, _ in G3_COLUMNS]
        + [name for name, _ in G4_COLUMNS]
        + [name for name, _ in G5_COLUMNS]
    )
    tx_cols = [
        "t.transaction_id",
        "t.is_laundering",
        "t.amount_received::float8 AS amount_received",
        "t.amount_paid::float8 AS amount_paid",
        "t.log_transaction_amount_usd",
        "t.payment_currency",
        "t.receiving_currency",
        "t.payment_format",
    ]
    feat_cols = [f"tf.{name}" for name in feature_cols]
    cols_str = ",\n    ".join(tx_cols + feat_cols)
    return f"""
        SELECT
    {cols_str}
        FROM transactions t
        JOIN transaction_features tf USING (transaction_id)
        WHERE t.{DATA_SPLIT_COLUMN} = 'train'
        ORDER BY t.transaction_timestamp ASC, t.transaction_id ASC
    """


def _build_train_features_sql_elliptic():
    """Elliptic analogue of `_build_train_features_sql`.

    All 182 precomputed feature columns; every one is numeric, so
    `_prepare_arrays_for_gower` yields cat_d = 0 and the Gower distance
    degenerates to the normalized-Manhattan mean — no code change needed.
    """
    feat_cols = ",\n    ".join(f"f.{c}" for c in ELLIPTIC_FEATURE_COLUMNS)
    return f"""
        SELECT
            t.transaction_id,
            t.is_laundering,
    {feat_cols}
        FROM elliptic_transactions t
        JOIN elliptic_transaction_features f USING (transaction_id)
        WHERE t.data_split = 'train'
        ORDER BY t.time_step ASC, t.transaction_id ASC
    """


def _load_train_features_df(conn, dataset=datasets.DEFAULT_DATASET):
    """Stream the train features in chunks and concat to a DataFrame."""
    start = time.perf_counter()
    if dataset == datasets.ELLIPTIC:
        sql = _build_train_features_sql_elliptic()
    else:
        sql = _build_train_features_sql()
    logger.info("Loading train features for NNAR-NN ...")

    chunks = []
    with conn.cursor(name="lc_load_features") as cur:
        cur.execute(sql)
        cols = [d.name for d in cur.description]
        while True:
            rows = cur.fetchmany(DB_CHUNK_ROWS)
            if not rows:
                break
            chunks.append(pd.DataFrame(rows, columns=cols))
            logger.info(
                "Fetched chunk %d (%d rows, cumulative %d).",
                len(chunks), len(rows), sum(len(c) for c in chunks),
            )
    df = pd.concat(chunks, ignore_index=True)
    logger.info(
        "Loaded %d train rows × %d cols in %.2fs (~%.0f MB).",
        len(df), df.shape[1], time.perf_counter() - start,
        df.memory_usage(deep=True).sum() / 1e6,
    )
    return df


def _prepare_arrays_for_gower(df):
    """Split a train DataFrame into Gower-ready numpy arrays.

    Returns
    -------
    tids       : (N,)  int64
    labels     : (N,)  bool
    X_num      : (N, num_d) float32, each column min-max normalized to [0, 1]
    X_cat      : (N, cat_d) int32 codes
    total_d    : num_d + cat_d  — used as the Gower denominator
    """
    start = time.perf_counter()
    tids = df["transaction_id"].to_numpy(dtype=np.int64)
    labels = df["is_laundering"].astype(bool).to_numpy()

    # Drop bookkeeping cols; everything else is a Gower input.
    data = df.drop(columns=["transaction_id", "is_laundering"])

    numeric_cols = []
    categorical_cols = []
    for col in data.columns:
        # Treat raw categorical text + transaction_time_of_day + boolean
        # G-features as 0/1 mismatch components.
        if col in RAW_CATEGORICAL_COLUMNS or col in TEXT_FEATURE_NAMES:
            categorical_cols.append(col)
            continue
        if col in BOOLEAN_FEATURE_NAMES or data[col].dtype == bool:
            categorical_cols.append(col)
            continue
        numeric_cols.append(col)

    N = len(data)
    num_d = len(numeric_cols)
    cat_d = len(categorical_cols)
    logger.info(
        "Gower inputs: %d numeric features, %d categorical/boolean features (total %d).",
        num_d, cat_d, num_d + cat_d,
    )

    # ---- Numeric block ----
    X_num = np.zeros((N, num_d), dtype=np.float32)
    n_nan_imputed = 0
    n_constant = 0
    for j, col in enumerate(numeric_cols):
        # psycopg may surface Decimal / Numeric — coerce safely.
        arr = pd.to_numeric(data[col], errors="coerce").to_numpy(dtype=np.float64)
        nan_mask = ~np.isfinite(arr)
        if nan_mask.any():
            n_nan_imputed += int(nan_mask.sum())
            med = np.nanmedian(arr) if not np.isnan(arr).all() else 0.0
            arr = np.where(nan_mask, med, arr)
        a_min = arr.min()
        a_max = arr.max()
        rng = a_max - a_min
        if rng > 0:
            arr = (arr - a_min) / rng
        else:
            n_constant += 1
            arr = np.zeros_like(arr)
        X_num[:, j] = arr.astype(np.float32, copy=False)
    if n_nan_imputed:
        logger.info("Imputed %d NaN values via per-column median.", n_nan_imputed)
    if n_constant:
        logger.info(
            "Zeroed %d constant numeric columns (no Gower contribution).", n_constant,
        )

    # ---- Categorical block ----
    X_cat = np.zeros((N, cat_d), dtype=np.int32)
    for j, col in enumerate(categorical_cols):
        codes, _ = pd.factorize(data[col].astype(object), sort=False, use_na_sentinel=True)
        X_cat[:, j] = codes.astype(np.int32, copy=False)

    total_d = num_d + cat_d
    if total_d == 0:
        raise RuntimeError("No features available for Gower distance.")
    logger.info(
        "Prepared arrays in %.2fs (X_num=%.0f MB, X_cat=%.0f MB).",
        time.perf_counter() - start,
        X_num.nbytes / 1e6, X_cat.nbytes / 1e6,
    )
    return tids, labels, X_num, X_cat, total_d


def _compute_gower_ratios(X_num, X_cat, labels, total_d):
    """For each positive p:
        d_intra[p] = min Gower distance from p to other positives in the train set
        d_inter[p] = min Gower distance from p to negatives  in the train set
        ratio[p]   = d_intra[p] / d_inter[p]

    Higher ratio → boundary-proximate positive (close to a negative, far from
    its own class).  Computed in chunks of NNAR_BATCH_POSITIVES positives per
    pass; per-batch peak memory ≈ batch × N × float32.
    """
    start = time.perf_counter()
    N = len(labels)
    pos_idx = np.where(labels)[0]
    n_pos = len(pos_idx)
    if n_pos < 2:
        raise RuntimeError(
            f"NNAR-NN needs ≥ 2 positives to compute intra-class distance "
            f"(got {n_pos}).",
        )
    logger.info(
        "Computing Gower ratios: %d positives, %d total train rows, "
        "%d numeric + %d categorical features, batch=%d.",
        n_pos, N, X_num.shape[1], X_cat.shape[1], NNAR_BATCH_POSITIVES,
    )

    pos_mask = labels
    neg_mask = ~labels

    d_intra = np.full(n_pos, np.inf, dtype=np.float32)
    d_inter = np.full(n_pos, np.inf, dtype=np.float32)

    num_d = X_num.shape[1]
    cat_d = X_cat.shape[1]
    inv_total_d = np.float32(1.0 / total_d)

    n_batches = (n_pos + NNAR_BATCH_POSITIVES - 1) // NNAR_BATCH_POSITIVES
    log_every = max(1, n_batches // 20)

    for batch_no, batch_start in enumerate(range(0, n_pos, NNAR_BATCH_POSITIVES)):
        b_t = time.perf_counter()
        batch = pos_idx[batch_start: batch_start + NNAR_BATCH_POSITIVES]
        B = len(batch)

        # Accumulate per-feature contributions into a (B, N) distance matrix.
        dist = np.zeros((B, N), dtype=np.float32)
        pos_num = X_num[batch]  # (B, num_d)
        for j in range(num_d):
            # outer abs(diff): (B, 1) vs (N,) → (B, N)
            dist += np.abs(X_num[:, j][None, :] - pos_num[:, j][:, None])
        pos_cat = X_cat[batch]  # (B, cat_d)
        for j in range(cat_d):
            dist += (X_cat[:, j][None, :] != pos_cat[:, j][:, None]).astype(np.float32)
        dist *= inv_total_d

        # Self-mask.
        for i, p in enumerate(batch):
            dist[i, p] = np.inf

        # Two passes: minimum over positives, minimum over negatives.
        # Materialising via masking is faster than np.where on huge arrays
        # because it copies only the relevant slice.
        d_intra[batch_start: batch_start + B] = dist[:, pos_mask].min(axis=1)
        d_inter[batch_start: batch_start + B] = dist[:, neg_mask].min(axis=1)
        del dist

        if (batch_no + 1) % log_every == 0 or batch_no == n_batches - 1:
            elapsed = time.perf_counter() - start
            done = batch_start + B
            rate = done / max(elapsed, 1e-9)
            eta = (n_pos - done) / max(rate, 1e-9)
            logger.info(
                "NNAR-NN progress: positives %d / %d (%.1f%%)  "
                "batch=%.2fs, elapsed=%.1fs, ETA=%.1fs.",
                done, n_pos, 100.0 * done / n_pos,
                time.perf_counter() - b_t, elapsed, eta,
            )

    # Guard against zero d_inter (a positive sitting on top of a negative);
    # ratio = +inf means "maximally boundary-like" — selected first anyway.
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.where(d_inter > 0, d_intra / d_inter, np.inf).astype(np.float32)

    finite = ratios[np.isfinite(ratios)]
    logger.info(
        "Gower ratios computed in %.2fs. ratio stats — "
        "finite=%d, inf=%d, min=%.4f, p50=%.4f, p90=%.4f, max=%.4f.",
        time.perf_counter() - start,
        finite.size, int((~np.isfinite(ratios)).sum()),
        float(finite.min()) if finite.size else float("nan"),
        float(np.median(finite)) if finite.size else float("nan"),
        float(np.percentile(finite, 90)) if finite.size else float("nan"),
        float(finite.max()) if finite.size else float("nan"),
    )
    return ratios


def run_nnar_nn(conn, tids, labels, X_num, X_cat, total_d, levels=NNAR_NN_LEVELS,
                dataset=datasets.DEFAULT_DATASET):
    """Compute and persist NNAR-NN scenarios.

    Caller is responsible for loading the train features and preparing the
    Gower arrays (`_load_train_features_df` + `_prepare_arrays_for_gower`),
    so the same arrays can be reused by `run_nnar_p` without re-loading.
    """
    logger.info("=" * 60)
    logger.info("NNAR-NN  (Gower-distance boundary targeting on positives)")
    logger.info("=" * 60)

    ratios = _compute_gower_ratios(X_num, X_cat, labels, total_d)

    pos_idx = np.where(labels)[0]
    n_pos = len(pos_idx)
    # Sort positives by ratio descending — biggest ratios first (most boundary-like).
    order = np.argsort(-ratios, kind="stable")
    ranked_pos_tids = tids[pos_idx[order]]

    for level in levels:
        _delete_existing_scenario(conn, "NNAR-NN", level, dataset=dataset)
        n_flip = int(round(level * n_pos))
        chosen_tids = ranked_pos_tids[:n_flip]
        logger.info(
            "NNAR-NN ε⁺=%.2f: flipping top %d / %d positives (by Gower ratio).",
            level, n_flip, n_pos,
        )
        _write_corruption(conn, "NNAR-NN", level, chosen_tids, dataset=dataset)


# =========================================================
# NNAR-P  (cluster-dependent / patternwise positive flip)
# =========================================================

def _compute_positive_gower_matrix(X_num_pos, X_cat_pos, total_d):
    """Full (n_pos, n_pos) Gower distance matrix on positives only.

    Same per-pair formula as `_compute_gower_ratios` — sum of |Δ| over the
    min-max-normalised numerics + sum of `!=` over the categoricals, divided
    by `total_d`. At n_pos ≈ 2,700 the matrix is ~30 MB, so a single
    vectorised broadcast is fine; no batching needed.
    """
    start = time.perf_counter()
    n_pos = X_num_pos.shape[0]
    num_d = X_num_pos.shape[1]
    cat_d = X_cat_pos.shape[1]
    inv_total_d = np.float32(1.0 / total_d)

    D = np.zeros((n_pos, n_pos), dtype=np.float32)
    for j in range(num_d):
        col = X_num_pos[:, j]
        D += np.abs(col[None, :] - col[:, None])
    for j in range(cat_d):
        col = X_cat_pos[:, j]
        D += (col[None, :] != col[:, None]).astype(np.float32)
    D *= inv_total_d
    # Symmetrise exactly (defends against tiny float drift) and zero the diag.
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)

    logger.info(
        "NNAR-P: computed positive Gower matrix (%d × %d, %.1f MB) in %.2fs.",
        n_pos, n_pos, D.nbytes / 1e6, time.perf_counter() - start,
    )
    return D


def _rank_normalize_columns(X):
    """Per-column average-rank normalisation to [0, 1] (rank-Gower preprocessing).

    Ranks are invariant to any monotone per-column transform, so applying this
    on top of the min-max-normalised block is identical to ranking the raw
    values; constant columns rank to a constant and contribute 0 to distances,
    matching the min-max path's behaviour.
    """
    n = X.shape[0]
    denom = float(max(n - 1, 1))
    out = np.empty_like(X, dtype=np.float32)
    for j in range(X.shape[1]):
        out[:, j] = (rankdata(X[:, j], method="average") - 1.0) / denom
    return out


def _cluster_positives(D, n_clusters=NNAR_P_N_CLUSTERS):
    """Agglomerative clustering on a precomputed Gower distance matrix.

    Average linkage tends to give more balanced clusters than complete or
    single linkage; ward is unavailable for precomputed (non-Euclidean)
    distances. Deterministic given D.
    """
    start = time.perf_counter()
    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric="precomputed",
        linkage="average",
    )
    labels = model.fit_predict(D).astype(np.int32)
    sizes = np.bincount(labels, minlength=n_clusters)
    logger.info(
        "NNAR-P: clustered %d positives into %d groups in %.2fs "
        "(size min=%d, p50=%d, max=%d).",
        D.shape[0], n_clusters, time.perf_counter() - start,
        int(sizes.min()), int(np.median(sizes)), int(sizes.max()),
    )
    return labels


def run_nnar_p(conn, tids, labels, X_num, X_cat, total_d, levels=NNAR_P_LEVELS,
               dataset=datasets.DEFAULT_DATASET):
    """Cluster-and-flip patternwise positive corruption.

    Pipeline:
        1. Slice (X_num, X_cat) to the positive rows.
        2. Compute the positive-only Gower distance matrix.
        3. Agglomerative cluster into NNAR_P_N_CLUSTERS clusters.
        4. Shuffle cluster IDs (seeded) and, per ε⁺ level, accumulate clusters
           in shuffled order until cumulative size ≥ ε⁺·n_pos. Levels are
           nested by construction (same shuffle reused across levels).

    Each level's actual flip count may overshoot the target by at most the
    size of the last cluster added; the achieved fraction is logged.
    """
    logger.info("=" * 60)
    logger.info("NNAR-P  (patternwise positive flip via Gower clustering)")
    logger.info("=" * 60)

    pos_idx = np.where(labels)[0]
    n_pos = len(pos_idx)
    if n_pos < NNAR_P_N_CLUSTERS:
        logger.error(
            "NNAR-P: need ≥ %d positives to form %d clusters (got %d) — aborting.",
            NNAR_P_N_CLUSTERS, NNAR_P_N_CLUSTERS, n_pos,
        )
        return

    X_num_pos = X_num[pos_idx]
    X_cat_pos = X_cat[pos_idx]

    if dataset == datasets.ELLIPTIC:
        # Elliptic's augmented features are extremely heavy-tailed (kurtosis up to
        # ~1e3), so min-max normalisation compresses almost all mass to ~0 and
        # average linkage merges ~80% of the positives into one mega-cluster —
        # NNAR-P:0.20/0.30 then flip ALL train positives (eps+=1.00, identical
        # scenarios; see notes/elliptic_port_notes.md). Rank-normalising each
        # numeric column (average ranks -> [0,1]) before the Gower sum removes the
        # tail pathology while keeping the metric shape, linkage, K and seed
        # unchanged. Verified offline (2026-08-02): achieved eps+ =
        # 0.100/0.205/0.350 vs targets 0.10/0.20/0.30, levels nested.
        # hi_small keeps plain min-max: its clustering already hits the targets
        # and its label_corruption rows are NOT regenerated.
        logger.info("NNAR-P: rank-normalising numeric columns before Gower (dataset=%s).", dataset)
        X_num_pos = _rank_normalize_columns(X_num_pos)

    D = _compute_positive_gower_matrix(X_num_pos, X_cat_pos, total_d)
    cluster_labels = _cluster_positives(D, n_clusters=NNAR_P_N_CLUSTERS)
    del D

    # Group positive-row indices by cluster ID.
    cluster_members = {
        int(c): np.where(cluster_labels == c)[0]
        for c in np.unique(cluster_labels)
    }

    # Seeded shuffle of cluster IDs. NCAR uses RANDOM_SEED+0, NAR1 uses +1,
    # NNAR-NN is seedless (deterministic from features), so NNAR-P uses +2.
    rng = np.random.default_rng(RANDOM_SEED + 2)
    cluster_order = np.array(sorted(cluster_members.keys()), dtype=np.int32)
    rng.shuffle(cluster_order)
    logger.info(
        "NNAR-P: shuffled cluster order = %s (sizes = %s).",
        cluster_order.tolist(),
        [int(cluster_members[int(c)].size) for c in cluster_order],
    )

    prev_set: set | None = None      # nesting check: chosen tids of the previous level
    prev_level = None
    for level in levels:
        _delete_existing_scenario(conn, "NNAR-P", level, dataset=dataset)
        target = int(round(level * n_pos))
        chosen_clusters = []
        chosen_local = []
        cumulative = 0
        skipped_clusters = []

        for c in cluster_order:
            if cumulative >= target:
                break
            members = cluster_members[int(c)]
            size = int(members.size)
            
            # If adding this cluster overshoots the target excessively (>20%), skip it for now
            if cumulative + size > target * 1.20:
                skipped_clusters.append(int(c))
                continue
            
            chosen_clusters.append(int(c))
            chosen_local.append(members)
            cumulative += size

        # If we skipped so many that we fell short, dip into the skipped ones
        # (smallest first) — but only if the cluster still fits the same 1.2x
        # overshoot cap; otherwise accept the undershoot. The uncapped dip is
        # what swallowed elliptic's 2,781-row mega-cluster when level 0.20 fell
        # 11 flips short of its target, overshooting eps+ from 0.20 to 1.00.
        if cumulative < target:
            skipped_clusters.sort(key=lambda x: int(cluster_members[x].size))
            for c in skipped_clusters:
                if cumulative >= target:
                    break
                members = cluster_members[c]
                if cumulative + int(members.size) > target * 1.20:
                    continue
                chosen_clusters.append(c)
                chosen_local.append(members)
                cumulative += int(members.size)
            if cumulative < target:
                logger.warning(
                    "NNAR-P ε⁺=%.2f: fallback capped at 1.2×target — accepting "
                    "undershoot (achieved %d < target %d).",
                    level, cumulative, target,
                )

        chosen_local_idx = np.concatenate(chosen_local) if chosen_local else np.array([], dtype=np.int64)
        chosen_tids = tids[pos_idx[chosen_local_idx]]
        achieved = chosen_local_idx.size / n_pos if n_pos else 0.0
        logger.info(
            "NNAR-P ε⁺=%.2f: target=%d, achieved=%d (%.4f) via clusters %s.",
            level, target, int(chosen_local_idx.size), achieved, chosen_clusters,
        )
        _write_corruption(conn, "NNAR-P", level, chosen_tids, dataset=dataset)

        # Nesting invariant (downstream analyses depend on 0.10 ⊂ 0.20 ⊂ 0.30).
        # The shared shuffle usually guarantees it, but the 1.2×-cap skip rule can
        # break it for some clusterings — check and log at generation time.
        cur_set = set(chosen_tids.tolist())
        if prev_set is not None:
            if prev_set <= cur_set:
                logger.info("NNAR-P nesting OK: ε⁺=%.2f ⊆ ε⁺=%.2f.", prev_level, level)
            else:
                logger.warning(
                    "NNAR-P NESTING VIOLATION: ε⁺=%.2f ⊄ ε⁺=%.2f (%d flipped ids "
                    "of the lower level are missing from the higher one).",
                    prev_level, level, len(prev_set - cur_set),
                )
        prev_set, prev_level = cur_set, level


# =========================================================
# ORCHESTRATOR
# =========================================================

ALL_METHODS = ("NCAR", "NAR1", "NNAR-NN", "NNAR-P")


def run_label_corruption_pipeline(
    resplit=False,
    skip_nnar=False,
    skip_nnar_p=False,
    only=None,
    force_table=False,
    dataset=datasets.DEFAULT_DATASET,
):
    """Run the corruption pipeline.

    `only` (optional): a single method name from ALL_METHODS. If set, only
    that method is computed and the others are skipped entirely (any other
    --skip-* flags are ignored). Useful for re-running just one scenario
    family without touching the rest.
    """
    dataset = datasets.validate(dataset)
    pipeline_start = time.perf_counter()
    logger.info("#" * 60)
    logger.info("# LABEL CORRUPTION PIPELINE START (dataset=%s)", dataset)
    logger.info("#" * 60)
    if dataset == datasets.ELLIPTIC:
        logger.info(
            "Config: split=time steps 1..%d / %d..%d / %d..49, seed=%d.",
            ELLIPTIC_TRAIN_MAX_STEP, ELLIPTIC_TRAIN_MAX_STEP + 1,
            ELLIPTIC_VAL_MAX_STEP, ELLIPTIC_VAL_MAX_STEP + 1, RANDOM_SEED,
        )
    else:
        logger.info(
            "Config: cutoff=%s, split=%.2f/%.2f/%.2f, seed=%d.",
            CUTOFF_TIMESTAMP, TRAIN_FRACTION, VAL_FRACTION,
            round(1.0 - TRAIN_FRACTION - VAL_FRACTION, 6), RANDOM_SEED,
        )

    if only is not None:
        if only not in ALL_METHODS:
            raise SystemExit(
                f"--only must be one of {ALL_METHODS!r}; got {only!r}.",
            )
        logger.info("--only %s: skipping all other methods.", only)
        do_ncar    = (only == "NCAR")
        do_nar1    = (only == "NAR1")
        do_nnar_nn = (only == "NNAR-NN")
        do_nnar_p  = (only == "NNAR-P")
    else:
        do_ncar    = True
        do_nar1    = True
        do_nnar_nn = not skip_nnar
        do_nnar_p  = not skip_nnar_p

    with psycopg.connect(**DB_CONFIG) as conn:
        # 1) Schema bootstrap (split assignment is dataset-specific).
        if dataset == datasets.ELLIPTIC:
            if resplit or not _elliptic_data_split_already_populated(conn):
                _populate_data_split_elliptic(conn)
            else:
                logger.info(
                    "elliptic data_split already populated; skipping recompute "
                    "(pass --resplit to force).",
                )
        else:
            _add_data_split_column(conn)
            if resplit or not _data_split_already_populated(conn):
                _populate_data_split(conn)
            else:
                logger.info(
                    "data_split already populated; skipping recompute "
                    "(pass --resplit to force).",
                )

        _create_label_corruption_table(conn, force=force_table)

        # 2) NCAR + NAR1 share the same lightweight (tids, labels) load.
        if do_ncar or do_nar1:
            tids, labels = _load_train_ids_and_labels(conn, dataset=dataset)
            if do_ncar:
                run_ncar(conn, tids, labels, NCAR_LEVELS, dataset=dataset)
            else:
                logger.info("Skipping NCAR.")
            if do_nar1:
                run_nar1(conn, tids, labels, NAR1_LEVELS, dataset=dataset)
            else:
                logger.info("Skipping NAR1.")
            del tids, labels
        else:
            logger.info("Skipping both NCAR and NAR1.")

        # 3) NNAR-NN and NNAR-P both need the full feature matrix on the
        #    train set. Load + prepare once, then dispatch.
        if do_nnar_nn or do_nnar_p:
            df = _load_train_features_df(conn, dataset=dataset)
            tids, labels, X_num, X_cat, total_d = _prepare_arrays_for_gower(df)
            del df

            if do_nnar_nn:
                run_nnar_nn(conn, tids, labels, X_num, X_cat, total_d, NNAR_NN_LEVELS,
                            dataset=dataset)
            else:
                logger.info("Skipping NNAR-NN.")

            if do_nnar_p:
                run_nnar_p(conn, tids, labels, X_num, X_cat, total_d, NNAR_P_LEVELS,
                           dataset=dataset)
            else:
                logger.info("Skipping NNAR-P.")

            del tids, labels, X_num, X_cat
        else:
            logger.info("Skipping both NNAR-NN and NNAR-P: no feature load needed.")

        # 4) Final per-scenario summary from DB.
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT noise_method, noise_level, COUNT(*)
                FROM {LABEL_CORRUPTION_TABLE}
                WHERE dataset = %s
                GROUP BY noise_method, noise_level
                ORDER BY noise_method, noise_level
            """, (dataset,))
            summary = cur.fetchall()

    logger.info("-" * 60)
    logger.info("Scenarios in `%s` (dataset=%s):", LABEL_CORRUPTION_TABLE, dataset)
    for method, level, count in summary:
        logger.info("  %-8s  ε=%.2f  flipped=%d", method, float(level), count)

    elapsed = time.perf_counter() - pipeline_start
    logger.info("#" * 60)
    logger.info(
        "# LABEL CORRUPTION PIPELINE DONE in %.2fs (%.1f min)",
        elapsed, elapsed / 60,
    )
    logger.info("#" * 60)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compute and persist label-corruption scenarios "
            "(NCAR / NAR1 / NNAR-NN / NNAR-P) for the AML thesis."
        ),
    )
    parser.add_argument(
        "--resplit", action="store_true",
        help="Repopulate transactions.data_split even if already set.",
    )
    parser.add_argument(
        "--skip-nnar", action="store_true",
        help="Skip the NNAR-NN scenario (the expensive Gower pass).",
    )
    parser.add_argument(
        "--skip-nnar-p", action="store_true",
        help="Skip the NNAR-P scenario (positive-only Gower clustering).",
    )
    parser.add_argument(
        "--only",
        choices=list(ALL_METHODS),
        default=None,
        help="Run only the named method and skip the others. Overrides "
             "--skip-* flags. Use when re-running a single scenario family.",
    )
    parser.add_argument(
        "--force-table", action="store_true",
        help="DROP and recreate the label_corruption table from scratch "
             "(WARNING: the table holds BOTH datasets' scenarios).",
    )
    datasets.add_data_argument(parser)
    args = parser.parse_args()

    run_label_corruption_pipeline(
        resplit=args.resplit,
        skip_nnar=args.skip_nnar,
        skip_nnar_p=args.skip_nnar_p,
        only=args.only,
        force_table=args.force_table,
        dataset=args.data,
    )


if __name__ == "__main__":
    main()
