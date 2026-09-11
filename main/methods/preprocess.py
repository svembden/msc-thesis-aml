# main/methods/preprocess.py
"""
Noise-aware preprocess for the methods pipeline.

Same pipeline as `main/sens_analysis_xgb/preprocess.py` (cutoff → load →
feature_list filter → categorical cast → correlation prune → temporal
60/20/20 split → parquet) with **one difference**: `transaction_id` is
carried through to each parquet, so the orchestrator can join train rows
against the `label_corruption` table.

Stages (executed in order):
    1. Load the joined data (cutoff applied in SQL).
    2. Separate the binary target `is_laundering` AND the `transaction_id`
       identifier from the feature matrix — both stored aside so they can
       be re-attached when writing the parquet.
    3. Honor `data/feature_list.csv` — drop any feature marked `included=false`.
    4. Cast the four low-cardinality categorical columns to `pandas.Categorical`.
    5. Greedy correlation pruning at |r| >= CORRELATION_THRESHOLD.
    6. Sort by `transaction_timestamp` and split 60 / 20 / 20 by row position.
    7. Persist to `data/out/methods/_data/{train,val,test}.parquet` plus a
       `preprocess_metadata.json`. Each parquet has columns:
           transaction_id (int64), is_laundering (int8), <features ...>.

CLI:
    python -m main.methods.preprocess           # use parquet cache if present
    python -m main.methods.preprocess --force   # rebuild from DB
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import psycopg

from main.methods.common import (
    METADATA_PATH,
    METHODS_DATA_DIR,
    TEST_PATH,
    TRAIN_PATH,
    VAL_PATH,
)
from utility import DB_CONFIG, datasets
from utility.elliptic.features_schema import ELLIPTIC_FEATURE_COLUMNS
from utility.features_schema import (
    G1_COLUMNS,
    G2_COLUMNS,
    G3_COLUMNS,
    G4_COLUMNS,
    G5_COLUMNS,
)
from utility.logger import get_logger

logger = get_logger(__name__)


# =========================================================
# CONFIGURATION
# =========================================================

CUTOFF_TIMESTAMP = "2022-09-11 00:00:00"
CORRELATION_THRESHOLD = 0.99
TRAIN_FRACTION = 0.60
VAL_FRACTION = 0.20

CATEGORICAL_COLUMNS = [
    "payment_currency",
    "receiving_currency",
    "payment_format",
    "transaction_time_of_day",
]

FEATURE_LIST_PATH = METHODS_DATA_DIR.parent.parent.parent / "feature_list.csv"

# Raw-load cache (skips the long DB load on retries). Deleted by --force.
RAW_CACHE_PATH = METHODS_DATA_DIR / "_raw_loaded.parquet"

DB_CHUNK_ROWS = 250_000


# =========================================================
# FEATURE LIST  (honor `included` flag)
# =========================================================

def _load_feature_list_excluded():
    """Return the set of feature names whose `included` flag is not `true`."""
    if not FEATURE_LIST_PATH.exists():
        logger.warning("feature_list.csv not found at %s; no exclusions applied.",
                       FEATURE_LIST_PATH)
        return set()

    df = pd.read_csv(
        FEATURE_LIST_PATH,
        comment="#",
        skip_blank_lines=True,
        on_bad_lines="warn",
        engine="python",
    )
    df = df[df["feature"].notna() & df["included"].notna()].copy()
    df = df[~df["feature"].str.startswith(("--", "k ="), na=False)]
    df["included"] = df["included"].astype(str).str.strip().str.lower()
    excluded = set(df.loc[df["included"] != "true", "feature"].tolist())
    logger.info("feature_list.csv: %d rows total, %d excluded.",
                len(df), len(excluded))
    return excluded


# =========================================================
# DB LOAD
# =========================================================

def _all_feature_column_names():
    return (
        [name for name, _ in G1_COLUMNS]
        + [name for name, _ in G2_COLUMNS]
        + [name for name, _ in G3_COLUMNS]
        + [name for name, _ in G4_COLUMNS]
        + [name for name, _ in G5_COLUMNS]
    )


def _build_select_sql():
    """Same column list as sens_analysis_xgb, plus `transaction_id`."""
    feature_cols = _all_feature_column_names()
    tx_cols = [
        "t.transaction_id",                            # NEW — carried through
        "t.transaction_timestamp",
        "t.amount_received::float8 AS amount_received",
        "t.amount_paid::float8 AS amount_paid",
        "t.transaction_amount_usd",
        "t.log_transaction_amount_usd",
        "t.is_laundering",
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
        WHERE t.transaction_timestamp < '{CUTOFF_TIMESTAMP}'
    """


def _load_data():
    sql = _build_select_sql()
    logger.info("Loading joined data from DB (cutoff < %s)...", CUTOFF_TIMESTAMP)
    start = time.perf_counter()

    chunks = []
    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor(name="methods_preprocess_load") as cur:
            cur.execute(sql)
            cols = [d.name for d in cur.description]
            while True:
                rows = cur.fetchmany(DB_CHUNK_ROWS)
                if not rows:
                    break
                chunks.append(pd.DataFrame(rows, columns=cols))
                logger.info(
                    "Fetched chunk %d (%d rows, cumulative %d)",
                    len(chunks), len(rows), sum(len(c) for c in chunks),
                )

    df = pd.concat(chunks, ignore_index=True)
    logger.info(
        "Loaded %d rows × %d columns in %.2fs (memory: ~%.0f MB).",
        len(df), df.shape[1], time.perf_counter() - start,
        df.memory_usage(deep=True).sum() / 1e6,
    )
    return df


# =========================================================
# CORRELATION PRUNING
# =========================================================

def _prune_correlated_features(
    numeric_features,
    threshold=CORRELATION_THRESHOLD,
    dataset=datasets.DEFAULT_DATASET,
):
    """Greedy clustering on the populated `correlation` table."""
    with psycopg.connect(**DB_CONFIG) as conn:
        high_corr_df = pd.read_sql(
            f"""
            SELECT col_a, col_b, ABS(value) AS abs_r
            FROM correlation
            WHERE method='pearson'
              AND dataset='{datasets.validate(dataset)}'
              AND ABS(value) >= {threshold}
              AND col_a <> col_b
            """,
            conn,
        )
        target_corr_df = pd.read_sql(
            f"""
            SELECT
                CASE WHEN col_a='is_laundering' THEN col_b ELSE col_a END AS feature,
                ABS(value) AS abs_target_corr
            FROM correlation
            WHERE method='pearson'
              AND dataset='{datasets.validate(dataset)}'
              AND 'is_laundering' IN (col_a, col_b)
              AND col_a <> col_b
            """,
            conn,
        )

    feat_set = set(numeric_features)
    high_corr_df = high_corr_df[
        high_corr_df["col_a"].isin(feat_set) & high_corr_df["col_b"].isin(feat_set)
    ].reset_index(drop=True)
    logger.info(
        "Correlation pruning input: %d numeric features, %d redundant pairs (|r| >= %.2f).",
        len(feat_set), len(high_corr_df), threshold,
    )

    corr_lookup = {}
    for _, row in high_corr_df.iterrows():
        a, b, r = row["col_a"], row["col_b"], float(row["abs_r"])
        corr_lookup[(a, b)] = r
        corr_lookup[(b, a)] = r

    priority = dict(zip(target_corr_df["feature"], target_corr_df["abs_target_corr"]))
    ordered = sorted(numeric_features, key=lambda c: -priority.get(c, 0.0))

    kept = []
    kept_set = set()
    dropped = []
    for feat in ordered:
        rival = next((k for k in kept_set if (feat, k) in corr_lookup), None)
        if rival is None:
            kept.append(feat)
            kept_set.add(feat)
        else:
            dropped.append({
                "dropped": feat,
                "kept_in_favor_of": rival,
                "abs_r": corr_lookup[(feat, rival)],
                "dropped_target_corr": float(priority.get(feat, 0.0)),
                "kept_target_corr": float(priority.get(rival, 0.0)),
            })

    logger.info(
        "Correlation pruning result: kept %d, dropped %d.",
        len(kept), len(dropped),
    )
    return kept, dropped


# =========================================================
# SPLIT / PERSIST
# =========================================================

def _temporal_split(X, y, tid, ts, train_frac=TRAIN_FRACTION, val_frac=VAL_FRACTION):
    """Stable-sort by timestamp, slice 60/20/20 by row position. `tid` rides along."""
    order = np.argsort(ts.to_numpy(), kind="mergesort")  # stable sort
    X = X.iloc[order].reset_index(drop=True)
    y = y.iloc[order].reset_index(drop=True)
    tid = tid.iloc[order].reset_index(drop=True)

    n = len(X)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    def _slice(a, b):
        return (
            X.iloc[a:b].reset_index(drop=True),
            y.iloc[a:b].reset_index(drop=True),
            tid.iloc[a:b].reset_index(drop=True),
        )

    return _slice(0, train_end), _slice(train_end, val_end), _slice(val_end, n)


def _save_split(name, X, y, tid, path):
    df = X.copy()
    df.insert(0, "transaction_id", tid.astype("int64").to_numpy())
    df["is_laundering"] = y.astype("int8")
    df.to_parquet(path, engine="pyarrow", index=False)
    pos = int(y.sum())
    logger.info(
        "Wrote %s: %d rows × %d cols (pos rate %.5f) → %s",
        name, len(df), df.shape[1], pos / max(len(y), 1), path,
    )


def _save_metadata(metadata, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)
    logger.info("Wrote preprocess metadata → %s", output_path)


# =========================================================
# MEMORY UTILS
# =========================================================

def _shrink_floats(df):
    """Downcast float64 → float32 for memory + parquet size savings.
    transaction_id (int64) and is_laundering (int8) are unaffected.
    """
    f64_cols = df.select_dtypes(include="float64").columns
    for c in f64_cols:
        df[c] = df[c].astype("float32")
    return df


# =========================================================
# ELLIPTIC BRANCH
# =========================================================
# Same output contract as the HI-Small flow (parquets carrying
# `transaction_id` + `is_laundering` + features, plus metadata json), but the
# inputs differ: features are Elliptic++'s precomputed 182 columns (no
# feature_list, no categorical columns), and the temporal split is the
# literature-anchored time-step windows already materialised in
# `elliptic_transactions.data_split` by `utility.label_corruption --data
# elliptic` — so the split here is a plain column lookup, not a re-derivation.

def _load_data_elliptic():
    feat_cols = ",\n    ".join(f"f.{c}" for c in ELLIPTIC_FEATURE_COLUMNS)
    sql = f"""
        SELECT
            t.transaction_id,
            t.time_step,
            t.data_split,
            t.is_laundering::int AS is_laundering,
    {feat_cols}
        FROM elliptic_transactions t
        JOIN elliptic_transaction_features f USING (transaction_id)
        WHERE t.data_split IS NOT NULL
        ORDER BY t.time_step ASC, t.transaction_id ASC
    """
    start = time.perf_counter()
    with psycopg.connect(**DB_CONFIG) as conn:
        df = pd.read_sql(sql, conn)
    if df.empty:
        raise RuntimeError(
            "elliptic_transactions.data_split is unpopulated — run "
            "`python -m utility.label_corruption --data elliptic` first."
        )
    logger.info(
        "Loaded %d labelled elliptic rows × %d columns in %.2fs.",
        len(df), df.shape[1], time.perf_counter() - start,
    )
    return df


def _run_preprocess_elliptic(force=False):
    pipeline_start = time.perf_counter()
    logger.info("#" * 60)
    logger.info("# METHODS PREPROCESS PIPELINE START (dataset=elliptic)")
    logger.info("#" * 60)

    paths = datasets.split_paths(datasets.ELLIPTIC)
    paths["train"].parent.mkdir(parents=True, exist_ok=True)

    cache_complete = all(
        paths[k].exists() for k in ("train", "val", "test", "metadata")
    )
    if cache_complete and not force:
        logger.info(
            "Cache present (%s). Skipping rebuild. Use --force to rebuild from DB.",
            paths["train"].parent,
        )
        return

    # 1) Load (no raw cache: the DB load is seconds at this size).
    df = _load_data_elliptic()

    # 2) Separate bookkeeping columns. `time_step` is split metadata only —
    #    dropped from the features, mirroring HI-Small's transaction_timestamp.
    y = df["is_laundering"].astype("int8")
    tid = df["transaction_id"].astype("int64")
    split_col = df["data_split"]
    step_col = df["time_step"]
    df = df.drop(columns=["is_laundering", "transaction_id", "data_split", "time_step"])

    # 3) No feature_list.csv and no categorical columns for this dataset.
    logger.info("Elliptic features are all-continuous: no feature_list filter, "
                "no categorical cast.")

    # 4) Correlation pruning (same greedy rule + threshold as HI-Small).
    _, dropped_pairs = _prune_correlated_features(
        list(df.columns), threshold=CORRELATION_THRESHOLD, dataset=datasets.ELLIPTIC,
    )
    cols_to_drop_corr = [d["dropped"] for d in dropped_pairs]
    df = df.drop(columns=cols_to_drop_corr)

    # 5) Memory shrink + split by the materialised data_split column.
    df = _shrink_floats(df)
    step_bounds = {}
    split_frames = {}
    for name in ("train", "val", "test"):
        mask = (split_col == name).to_numpy()
        split_frames[name] = (
            df.loc[mask].reset_index(drop=True),
            y.loc[mask].reset_index(drop=True),
            tid.loc[mask].reset_index(drop=True),
        )
        steps = step_col.loc[mask]
        step_bounds[name] = [int(steps.min()), int(steps.max())]

    (X_train, y_train, tid_train) = split_frames["train"]
    (X_val, y_val, tid_val) = split_frames["val"]
    (X_test, y_test, tid_test) = split_frames["test"]

    pos_rate_train = float(y_train.mean())
    scale_pos_weight = (
        (1.0 - pos_rate_train) / pos_rate_train if pos_rate_train > 0 else 1.0
    )
    logger.info(
        "Train pos_rate = %.6f → scale_pos_weight (raw) = %.2f",
        pos_rate_train, scale_pos_weight,
    )

    # 6) Persist.
    _save_split("train", X_train, y_train, tid_train, paths["train"])
    _save_split("val",   X_val,   y_val,   tid_val,   paths["val"])
    _save_split("test",  X_test,  y_test,  tid_test,  paths["test"])

    final_features = sorted(df.columns.tolist())
    n_total = len(y)
    metadata = {
        "dataset": datasets.ELLIPTIC,
        "split_method": "time_step_windows",
        "time_step_bounds": step_bounds,
        "correlation_threshold": CORRELATION_THRESHOLD,
        "split_fractions": {
            "train": len(X_train) / n_total,
            "val":   len(X_val) / n_total,
            "test":  len(X_test) / n_total,
        },
        "rows_labelled_split_eligible": int(n_total),
        "split_sizes": {
            "train": int(len(X_train)),
            "val":   int(len(X_val)),
            "test":  int(len(X_test)),
        },
        "split_laundering_rate": {
            "train": float(y_train.mean()),
            "val":   float(y_val.mean()),
            "test":  float(y_test.mean()),
        },
        "scale_pos_weight_train_raw": scale_pos_weight,
        "dropped_by_feature_list": [],
        "dropped_by_correlation": dropped_pairs,
        "categorical_columns": [],
        "final_feature_count": len(final_features),
        "final_features": final_features,
        "carries_transaction_id": True,
    }
    _save_metadata(metadata, paths["metadata"])

    logger.info("#" * 60)
    logger.info(
        "# METHODS PREPROCESS PIPELINE DONE (elliptic) in %.2fs",
        time.perf_counter() - pipeline_start,
    )
    logger.info("#" * 60)


# =========================================================
# ORCHESTRATOR
# =========================================================

def run_preprocess(force=False, output_dir=None, dataset=datasets.DEFAULT_DATASET):
    if datasets.validate(dataset) == datasets.ELLIPTIC:
        if output_dir is not None:
            raise ValueError("output_dir override is not supported for --data elliptic.")
        _run_preprocess_elliptic(force=force)
        return

    pipeline_start = time.perf_counter()
    logger.info("#" * 60)
    logger.info("# METHODS PREPROCESS PIPELINE START")
    logger.info("#" * 60)

    output_dir = METHODS_DATA_DIR if output_dir is None else output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    cache_complete = all(p.exists() for p in (TRAIN_PATH, VAL_PATH, TEST_PATH, METADATA_PATH))
    if cache_complete and not force:
        logger.info(
            "Cache present (%s). Skipping rebuild. Use --force to rebuild from DB.",
            output_dir,
        )
        return

    # 0) Fail-fast on feature_list.csv before paying for the DB load.
    excluded_set = _load_feature_list_excluded()

    # 1) Load — with intermediate parquet cache.
    if force and RAW_CACHE_PATH.exists():
        logger.info("--force given; removing raw load cache at %s", RAW_CACHE_PATH)
        RAW_CACHE_PATH.unlink()

    if RAW_CACHE_PATH.exists():
        logger.info("Loading raw-load cache from %s (skipping DB).", RAW_CACHE_PATH)
        t = time.perf_counter()
        df = pd.read_parquet(RAW_CACHE_PATH, engine="pyarrow")
        logger.info(
            "Loaded raw cache in %.2fs: %d rows × %d cols.",
            time.perf_counter() - t, len(df), df.shape[1],
        )
    else:
        df = _load_data()
        try:
            t = time.perf_counter()
            df.to_parquet(RAW_CACHE_PATH, engine="pyarrow", index=False)
            logger.info(
                "Saved raw-load cache (%d rows) to %s in %.2fs.",
                len(df), RAW_CACHE_PATH, time.perf_counter() - t,
            )
        except Exception as e:
            logger.warning("Could not write raw-load cache: %s", e)
    rows_after_cutoff = len(df)

    # 2) Separate target + transaction_id (neither is a model feature).
    y = df["is_laundering"].astype("int8")
    tid = df["transaction_id"].astype("int64")
    df = df.drop(columns=["is_laundering", "transaction_id"])

    # 3) Honor feature_list.csv.
    dropped_by_feature_list = [c for c in excluded_set if c in df.columns]
    if dropped_by_feature_list:
        df = df.drop(columns=dropped_by_feature_list)
        logger.info(
            "Dropped %d columns per feature_list.csv (included=false): %s",
            len(dropped_by_feature_list), dropped_by_feature_list,
        )

    # 4) Cast categoricals.
    cast_categoricals = []
    for col in CATEGORICAL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype("category")
            cast_categoricals.append({
                "column": col,
                "n_levels": int(df[col].cat.categories.size),
                "levels": df[col].cat.categories.tolist(),
            })
            logger.info(
                "Cast %s → category (%d levels).",
                col, df[col].cat.categories.size,
            )

    # 5) Correlation pruning (numeric features only).
    numeric_features = [
        c for c in df.columns
        if c not in CATEGORICAL_COLUMNS and c != "transaction_timestamp"
    ]
    _, dropped_pairs = _prune_correlated_features(
        numeric_features, threshold=CORRELATION_THRESHOLD,
    )
    cols_to_drop_corr = [d["dropped"] for d in dropped_pairs]
    df = df.drop(columns=cols_to_drop_corr)

    # 6) Memory shrink.
    df = _shrink_floats(df)

    # 7) Sort + temporal split (timestamp held aside, then dropped).
    ts = df["transaction_timestamp"]
    df = df.drop(columns=["transaction_timestamp"])
    (X_train, y_train, tid_train), (X_val, y_val, tid_val), (X_test, y_test, tid_test) = \
        _temporal_split(df, y, tid, ts, TRAIN_FRACTION, VAL_FRACTION)

    pos_rate_train = float(y_train.mean())
    scale_pos_weight = (
        (1.0 - pos_rate_train) / pos_rate_train if pos_rate_train > 0 else 1.0
    )
    logger.info(
        "Train pos_rate = %.6f → scale_pos_weight (raw) = %.2f",
        pos_rate_train, scale_pos_weight,
    )

    # 8) Persist.
    _save_split("train", X_train, y_train, tid_train, TRAIN_PATH)
    _save_split("val",   X_val,   y_val,   tid_val,   VAL_PATH)
    _save_split("test",  X_test,  y_test,  tid_test,  TEST_PATH)

    final_features = sorted(df.columns.tolist())
    metadata = {
        "cutoff_timestamp": CUTOFF_TIMESTAMP,
        "correlation_threshold": CORRELATION_THRESHOLD,
        "split_fractions": {
            "train": TRAIN_FRACTION,
            "val": VAL_FRACTION,
            "test": round(1.0 - TRAIN_FRACTION - VAL_FRACTION, 6),
        },
        "rows_after_cutoff": int(rows_after_cutoff),
        "split_sizes": {
            "train": int(len(X_train)),
            "val":   int(len(X_val)),
            "test":  int(len(X_test)),
        },
        "split_laundering_rate": {
            "train": float(y_train.mean()),
            "val":   float(y_val.mean()),
            "test":  float(y_test.mean()),
        },
        "scale_pos_weight_train_raw": scale_pos_weight,
        "dropped_by_feature_list": dropped_by_feature_list,
        "dropped_by_correlation": dropped_pairs,
        "categorical_columns": cast_categoricals,
        "final_feature_count": len(final_features),
        "final_features": final_features,
        "carries_transaction_id": True,
    }
    _save_metadata(metadata, METADATA_PATH)

    logger.info("#" * 60)
    logger.info(
        "# METHODS PREPROCESS PIPELINE DONE in %.2fs",
        time.perf_counter() - pipeline_start,
    )
    logger.info("#" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Noise-aware preprocess (keeps transaction_id) for the methods pipeline.",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-run from DB even if parquet cache exists.",
    )
    datasets.add_data_argument(parser)
    args = parser.parse_args()
    run_preprocess(force=args.force, dataset=args.data)


if __name__ == "__main__":
    main()
