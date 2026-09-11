# graph_features.py
"""
Graph-based features for the transaction_features table.

Two phases:

    G4  Walk-based features at lookback windows {1d, 3d}:
            in_degree_k, out_degree_k, max_k, mean_k, cycles_k,
            shared_neighbors_in/out, Wk_uv, Wk_vu, recip_k, asym_k
        Computed per snapshot date D using transactions in [D - window, D).

    G5  PageRank at lookback windows {1d, 3d, 7d} (same per-snapshot scheme),
        plus an EWMA PageRank using a single 30-day time-decayed graph
        anchored at the last day of the dataset (decay half-life
        EWMA_HALF_LIFE_DAYS).

All sparse-matrix work is done with scipy.sparse on per-snapshot adjacency
matrices (only accounts that actually appear in the snapshot's edges) so
matrix sizes stay small even though the global account universe is large.
After every multiply we drop entries below a relative epsilon to keep
W^k sparse.
"""

import math
import time
from datetime import timedelta

import numpy as np
import pandas as pd
import psycopg
import scipy.sparse as sp

from . import DB_CONFIG
from .logger import get_logger
from .features_schema import (
    G4_COLUMNS,
    GRAPH_K_VALUES,
    GRAPH_CYCLE_K_VALUES,
    GRAPH_WINDOWS_DAYS,
    PAGERANK_WINDOWS_DAYS,
)
from .calculate_features import (
    EWMA_HALF_LIFE_DAYS,
    bulk_upsert_features,
)

logger = get_logger(__name__)


# ============================================================
# CONFIG
# ============================================================

SPARSE_EPS_RELATIVE = 1e-6     # threshold |entry| < eps * max(|.|) after each multiply
PAGERANK_ALPHA = 0.85
PAGERANK_MAX_ITER = 100
PAGERANK_TOL = 1e-6
EWMA_GRAPH_LOOKBACK_DAYS = 30  # bound the EWMA SQL scan
G4_WRITE_FLUSH = 200_000        # rows to buffer per window before flushing


# ============================================================
# DATA FETCHING
# ============================================================

def _get_unique_snapshot_dates():
    """Sorted list of date objects on which transactions occur."""
    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT DISTINCT DATE(transaction_timestamp) AS d
                FROM transactions
                ORDER BY d
            """)
            return [r[0] for r in cur.fetchall()]


def _fetch_window_edges(start_ts, end_ts):
    """
    Aggregated edges (u, v, weight) for transactions in [start_ts, end_ts),
    where weight is the sum of log(amount_usd). Using log amounts (instead of
    raw USD) keeps W^k entries on a manageable scale: raw amounts compound
    multiplicatively across hops and produce values up to ~10^25 after 5 hops,
    log amounts grow only linearly in path length.

    GREATEST(..., 0.0) clips per-row negatives that arise for sub-$1
    transactions so the resulting graph weight stays non-negative
    (required by PageRank).

    Empty windows return an empty DataFrame.
    """
    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT from_account_number AS u,
                       to_account_number   AS v,
                       SUM(GREATEST(log_transaction_amount_usd, 0.0)) AS w
                FROM transactions
                WHERE transaction_timestamp >= %s
                  AND transaction_timestamp <  %s
                  AND log_transaction_amount_usd IS NOT NULL
                GROUP BY from_account_number, to_account_number
                """,
                (start_ts, end_ts),
            )
            rows = cur.fetchall()
    return pd.DataFrame(rows, columns=["u", "v", "w"])


def _fetch_decayed_window_edges(end_ts, half_life_days, lookback_days=EWMA_GRAPH_LOOKBACK_DAYS):
    """Time-decayed edge weights anchored at end_ts (used by G5 EWMA PageRank).
    Same log-amount weighting as _fetch_window_edges, multiplied by an
    exponential time-decay factor."""
    lam = math.log(2.0) / (half_life_days * 86400.0)
    start_ts = end_ts - timedelta(days=lookback_days)
    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT from_account_number AS u,
                       to_account_number   AS v,
                       SUM(
                           GREATEST(log_transaction_amount_usd, 0.0)
                           * EXP(-{lam} * EXTRACT(EPOCH FROM (%s - transaction_timestamp)))
                       ) AS w
                FROM transactions
                WHERE transaction_timestamp >= %s
                  AND transaction_timestamp <  %s
                  AND log_transaction_amount_usd IS NOT NULL
                GROUP BY from_account_number, to_account_number
                """,
                (end_ts, start_ts, end_ts),
            )
            rows = cur.fetchall()
    return pd.DataFrame(rows, columns=["u", "v", "w"])


def _fetch_transactions_on_date(d):
    """Transactions on date d: returns DataFrame with (transaction_id, from_acc, to_acc)."""
    next_d = d + timedelta(days=1)
    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT transaction_id, from_account_number, to_account_number
                FROM transactions
                WHERE transaction_timestamp >= %s
                  AND transaction_timestamp <  %s
                ORDER BY transaction_id
                """,
                (d, next_d),
            )
            rows = cur.fetchall()
    return pd.DataFrame(rows, columns=["transaction_id", "from_acc", "to_acc"])


# ============================================================
# SPARSE-MATRIX UTILITIES
# ============================================================

def _build_sparse_matrix(edges_df):
    """
    From an edge list (u, v, w) build a row-stochastic transition matrix W
    where rows are sources and columns are targets.

    Row-normalization (W := D^-1 W with D = diag(row-sums)) turns each row v
    into a probability distribution over targets weighted by v's log-amount
    activity share. Consequences:
      * W^k entries are bounded in [0, 1] (k-step random-walk probabilities).
      * No more multiplicative magnitude blow-up across hops; eliminates the
        ~10^11+ values seen with raw or sum-of-log edge weights.
      * Dangling nodes (out-degree 0) keep an all-zero row, so W^k for those
        rows is also zero.

    Returns (W_row_stochastic, acc_to_idx).
    """
    if edges_df.empty:
        return sp.csr_matrix((0, 0)), {}

    accounts = pd.Index(pd.unique(pd.concat([edges_df["u"], edges_df["v"]])))
    acc_to_idx = {a: i for i, a in enumerate(accounts)}
    n = len(accounts)

    rows = edges_df["u"].map(acc_to_idx).to_numpy()
    cols = edges_df["v"].map(acc_to_idx).to_numpy()
    data = edges_df["w"].astype(np.float64).to_numpy()

    W = sp.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()

    out_deg = np.asarray(W.sum(axis=1)).flatten()
    out_deg_safe = np.where(out_deg > 0, out_deg, 1.0)
    W = (sp.diags(1.0 / out_deg_safe) @ W).tocsr()

    return W, acc_to_idx


def _threshold_sparse(M, eps_relative=SPARSE_EPS_RELATIVE):
    """Drop entries with |value| < eps_relative * max(|values|)."""
    M = M.tocsr()
    if M.nnz == 0:
        return M
    max_val = float(np.max(np.abs(M.data)))
    if max_val == 0.0:
        return M
    eps = max_val * eps_relative
    M.data[np.abs(M.data) < eps] = 0
    M.eliminate_zeros()
    return M


def _matrix_powers(W, k_values):
    """Return {k: W^k} for k in k_values; threshold after each multiply."""
    powers = {1: W}
    max_k = max(k_values)
    prev = W
    for k in range(2, max_k + 1):
        Wk = (prev @ W).tocsr()
        Wk = _threshold_sparse(Wk)
        powers[k] = Wk
        prev = Wk
    return {k: powers[k] for k in k_values}


def _csr_diag(M):
    """Faster diagonal extraction than M.diagonal() for very sparse CSR."""
    return np.asarray(M.diagonal()).flatten()


def _row_max(M):
    """Row-wise max of nonzero entries (0 for empty rows)."""
    n = M.shape[0]
    if M.nnz == 0:
        return np.zeros(n)
    rm = M.max(axis=1)  # sparse matrix nx1
    return np.asarray(rm.todense()).flatten()


def _row_mean_of_nonzeros(M):
    """Mean of nonzero entries per row (0 for empty rows)."""
    M = M.tocsr()
    nnz_per_row = np.diff(M.indptr).astype(np.float64)
    sum_per_row = np.asarray(M.sum(axis=1)).flatten()
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(nnz_per_row > 0, sum_per_row / np.maximum(nnz_per_row, 1.0), 0.0)
    return mean


def _build_lookup_dict(M):
    """Sparse matrix -> dict {(u_idx, v_idx): value} for O(1) random access."""
    M_coo = M.tocoo()
    if M_coo.nnz == 0:
        return {}
    rows = M_coo.row.tolist()
    cols = M_coo.col.tolist()
    vals = M_coo.data.tolist()
    return {(r, c): v for r, c, v in zip(rows, cols, vals)}


def _padded_indices(account_series, acc_to_idx, n_accounts):
    """
    Map a pandas Series of account IDs to integer indices.
    Accounts not in the snapshot get the sentinel index n_accounts (so we
    can safely index into a padded value array of length n_accounts+1).
    """
    return account_series.map(acc_to_idx).fillna(n_accounts).astype(int).to_numpy()


# ============================================================
# G4 — WALK-BASED FEATURES
# ============================================================

def _compute_g4_node_features(powers, S_in, S_out):
    """
    Per-node features from the row-stochastic powers W^k.

    Under row-stochastic W:
      * in_degree_k(v)  = column sum of W^k = total k-step random-walk
        probability mass arriving at v from any starting node
        (interpretable as an expected number of arrivals if one walker
        starts at each account). Range [0, n_active].
      * out_degree_k(v) = COUNT of distinct accounts reachable from v in k
        steps with above-threshold probability (i.e. nnz of the v-th row of
        W^k). The row SUM is trivially ~1 for non-dangling rows under
        row-stochastic W and carries no signal, so we use the nnz instead.
      * max_k(v), mean_k(v), cycles_k(v): direct probability quantities
        (max k-step transition probability from v, mean over reachable
        targets, return-to-self probability). All in [0, 1].
      * shared_neighbors_in/out: nnz-per-row of S_out / S_in
        (gather/scatter co-occurrence counts; range [0, n_active]).
    """
    feats = {}
    for k, Wk in powers.items():
        Wk = Wk.tocsr()
        feats[f"in_degree_{k}"] = np.asarray(Wk.sum(axis=0)).flatten()
        feats[f"out_degree_{k}"] = np.diff(Wk.indptr).astype(np.float64)
        feats[f"max_{k}"] = _row_max(Wk)
        feats[f"mean_{k}"] = _row_mean_of_nonzeros(Wk)
        if k in GRAPH_CYCLE_K_VALUES:
            feats[f"cycles_{k}"] = _csr_diag(Wk)
    feats["shared_neighbors_in"] = np.diff(S_out.tocsr().indptr).astype(np.float64)
    feats["shared_neighbors_out"] = np.diff(S_in.tocsr().indptr).astype(np.float64)
    return feats


def _process_g4_snapshot(window_d, snapshot_date, col_names_for_window):
    """
    Compute all G4 features for transactions on snapshot_date using a window
    of width window_d ending just before snapshot_date.
    Returns a list of tuples (transaction_id, *values_in_col_order).
    """
    overall = time.perf_counter()
    end_ts = snapshot_date
    start_ts = snapshot_date - timedelta(days=window_d)

    edges_df = _fetch_window_edges(start_ts, end_ts)
    if edges_df.empty:
        logger.info(
            "G4[%dd][%s]: empty window (no preceding edges); features = NULL.",
            window_d, snapshot_date,
        )
        # Still need to insert NULLs for transactions on this date so they exist?
        # transaction_features rows are already created by G1; leaving these
        # window's columns as NULL (their default) is the right behavior.
        return []

    t = time.perf_counter()
    W, acc_to_idx = _build_sparse_matrix(edges_df)
    n = W.shape[0]
    logger.info(
        "G4[%dd][%s]: W built  n=%d, nnz=%d   (%.2fs).",
        window_d, snapshot_date, n, W.nnz, time.perf_counter() - t,
    )

    t = time.perf_counter()
    powers = _matrix_powers(W, GRAPH_K_VALUES)
    logger.info(
        "G4[%dd][%s]: powers   nnz=%s   (%.2fs).",
        window_d, snapshot_date,
        {k: powers[k].nnz for k in GRAPH_K_VALUES},
        time.perf_counter() - t,
    )

    t = time.perf_counter()
    S_in = _threshold_sparse((W.T @ W).tocsr())
    S_out = _threshold_sparse((W @ W.T).tocsr())
    logger.info(
        "G4[%dd][%s]: S_in nnz=%d, S_out nnz=%d   (%.2fs).",
        window_d, snapshot_date, S_in.nnz, S_out.nnz, time.perf_counter() - t,
    )

    node_feats = _compute_g4_node_features(powers, S_in, S_out)
    # Pad each per-node array with a trailing 0 so missing accounts can be
    # indexed cheaply via the n-sentinel.
    node_feats_padded = {k: np.append(v, 0.0) for k, v in node_feats.items()}

    # Edge-feature lookup tables (one per power).
    lookups = {k: _build_lookup_dict(powers[k]) for k in GRAPH_K_VALUES}

    txs = _fetch_transactions_on_date(snapshot_date)
    if txs.empty:
        return []

    u_idx = _padded_indices(txs["from_acc"], acc_to_idx, n)
    v_idx = _padded_indices(txs["to_acc"], acc_to_idx, n)

    # Vectorize per-node feature gather.
    w_str = f"{window_d}d"
    columns = {}
    for direction, idx_arr in (("src", u_idx), ("trg", v_idx)):
        for k in GRAPH_K_VALUES:
            columns[f"in_degree_{k}_{direction}_{w_str}"] = node_feats_padded[f"in_degree_{k}"][idx_arr]
            columns[f"out_degree_{k}_{direction}_{w_str}"] = node_feats_padded[f"out_degree_{k}"][idx_arr]
            columns[f"max_{k}_{direction}_{w_str}"] = node_feats_padded[f"max_{k}"][idx_arr]
            columns[f"mean_{k}_{direction}_{w_str}"] = node_feats_padded[f"mean_{k}"][idx_arr]
        for k in GRAPH_CYCLE_K_VALUES:
            columns[f"cycles_{k}_{direction}_{w_str}"] = node_feats_padded[f"cycles_{k}"][idx_arr]
        columns[f"shared_neighbors_in_{direction}_{w_str}"] = node_feats_padded["shared_neighbors_in"][idx_arr]
        columns[f"shared_neighbors_out_{direction}_{w_str}"] = node_feats_padded["shared_neighbors_out"][idx_arr]

    # Edge features (W^k[u,v], W^k[v,u], recip, asym) — dict-based lookups.
    n_tx = len(txs)
    valid_pair = (u_idx != n) & (v_idx != n)
    for k in GRAPH_K_VALUES:
        Wuv = np.zeros(n_tx, dtype=np.float64)
        Wvu = np.zeros(n_tx, dtype=np.float64)
        lk = lookups[k]
        if lk:
            u_arr = u_idx
            v_arr = v_idx
            for i in range(n_tx):
                if not valid_pair[i]:
                    continue
                Wuv[i] = lk.get((int(u_arr[i]), int(v_arr[i])), 0.0)
                Wvu[i] = lk.get((int(v_arr[i]), int(u_arr[i])), 0.0)
        columns[f"W{k}_uv_{w_str}"] = Wuv
        columns[f"W{k}_vu_{w_str}"] = Wvu
        columns[f"recip_{k}_{w_str}"] = np.minimum(Wuv, Wvu)
        columns[f"asym_{k}_{w_str}"] = np.abs(Wuv - Wvu)

    # Assemble row tuples in column order.
    arrays = [columns[c] for c in col_names_for_window]
    tx_ids = txs["transaction_id"].to_numpy()
    rows_out = [
        (int(tx_ids[i]),) + tuple(float(a[i]) for a in arrays)
        for i in range(n_tx)
    ]

    logger.info(
        "G4[%dd][%s]: %d txs assembled   (total %.2fs).",
        window_d, snapshot_date, len(rows_out), time.perf_counter() - overall,
    )
    return rows_out


def run_g4_walk_features():
    pipeline_start = time.perf_counter()
    logger.info("=" * 60)
    logger.info("G4: walk-based graph features (windows = %s).", GRAPH_WINDOWS_DAYS)
    logger.info("=" * 60)

    snapshot_dates = _get_unique_snapshot_dates()
    logger.info("G4: %d unique snapshot dates: %s ... %s",
                len(snapshot_dates),
                snapshot_dates[0] if snapshot_dates else "n/a",
                snapshot_dates[-1] if snapshot_dates else "n/a")

    for window_d in GRAPH_WINDOWS_DAYS:
        w_start = time.perf_counter()
        w_str = f"{window_d}d"
        cols_for_window = [c for c in G4_COLUMNS if c[0].endswith(f"_{w_str}")]
        col_names = [c[0] for c in cols_for_window]
        logger.info(
            "G4[%s]: writing %d columns over %d snapshots.",
            w_str, len(col_names), len(snapshot_dates),
        )

        buffer = []
        for snap in snapshot_dates:
            buffer.extend(_process_g4_snapshot(window_d, snap, col_names))
            if len(buffer) >= G4_WRITE_FLUSH:
                bulk_upsert_features(buffer, cols_for_window, label=f"g4_{w_str}")
                buffer = []
        if buffer:
            bulk_upsert_features(buffer, cols_for_window, label=f"g4_{w_str}")
        logger.info("G4[%s]: window done in %.2fs.", w_str, time.perf_counter() - w_start)

    elapsed = time.perf_counter() - pipeline_start
    logger.info("G4: completed in %.2fs (%.1f min).", elapsed, elapsed / 60)


# ============================================================
# G5 — PAGERANK FEATURES
# ============================================================

def _pagerank(W, alpha=PAGERANK_ALPHA, max_iter=PAGERANK_MAX_ITER, tol=PAGERANK_TOL):
    """
    PageRank via power iteration with explicit dangling-node redistribution.
    W: weighted adjacency (row=source, col=target), non-negative.
    """
    n = W.shape[0]
    if n == 0:
        return np.zeros(0)

    out_deg = np.asarray(W.sum(axis=1)).flatten()
    is_dangling = out_deg == 0
    safe_deg = np.where(out_deg > 0, out_deg, 1.0)
    D_inv = sp.diags(1.0 / safe_deg)
    P = (D_inv @ W).tocsr()
    P_T = P.T.tocsr()  # used as P^T @ r each iteration

    r = np.full(n, 1.0 / n)
    base = (1.0 - alpha) / n
    has_dangling = bool(is_dangling.any())

    for it in range(max_iter):
        dangling_sum = float(r[is_dangling].sum()) if has_dangling else 0.0
        r_new = alpha * (P_T @ r) + (alpha * dangling_sum / n) + base
        if np.linalg.norm(r_new - r, 1) < tol:
            r = r_new
            break
        r = r_new
    return r


def _process_g5_window_snapshot(window_d, snapshot_date):
    """One snapshot of windowed PageRank. Returns list of update tuples."""
    end_ts = snapshot_date
    start_ts = snapshot_date - timedelta(days=window_d)
    t = time.perf_counter()

    edges_df = _fetch_window_edges(start_ts, end_ts)
    if edges_df.empty:
        logger.info("G5[%dd][%s]: empty window; PR = NULL.", window_d, snapshot_date)
        return []

    W, acc_to_idx = _build_sparse_matrix(edges_df)
    pr = _pagerank(W)
    pr_padded = np.append(pr, 0.0)
    n = W.shape[0]

    txs = _fetch_transactions_on_date(snapshot_date)
    if txs.empty:
        return []

    u_idx = _padded_indices(txs["from_acc"], acc_to_idx, n)
    v_idx = _padded_indices(txs["to_acc"], acc_to_idx, n)
    pr_src = pr_padded[u_idx]
    pr_trg = pr_padded[v_idx]
    tx_ids = txs["transaction_id"].to_numpy()

    rows_out = [(int(tx_ids[i]), float(pr_src[i]), float(pr_trg[i])) for i in range(len(tx_ids))]
    logger.info(
        "G5[%dd][%s]: PR done  (n=%d, txs=%d)   (%.2fs).",
        window_d, snapshot_date, n, len(rows_out), time.perf_counter() - t,
    )
    return rows_out


def _run_g5_windowed():
    snapshot_dates = _get_unique_snapshot_dates()
    for window_d in PAGERANK_WINDOWS_DAYS:
        w_str = f"{window_d}d"
        cols = [
            (f"pagerank_src_{w_str}", "DOUBLE PRECISION"),
            (f"pagerank_trg_{w_str}", "DOUBLE PRECISION"),
        ]
        buffer = []
        for snap in snapshot_dates:
            buffer.extend(_process_g5_window_snapshot(window_d, snap))
            if len(buffer) >= G4_WRITE_FLUSH:
                bulk_upsert_features(buffer, cols, label=f"g5_pr_{w_str}")
                buffer = []
        if buffer:
            bulk_upsert_features(buffer, cols, label=f"g5_pr_{w_str}")


def _run_g5_ewma():
    snapshot_dates = _get_unique_snapshot_dates()
    if not snapshot_dates:
        return
    end_ts = snapshot_dates[-1] + timedelta(days=1)

    t = time.perf_counter()
    logger.info(
        "G5: EWMA PageRank: building decayed graph "
        "(half_life=%.1fd, lookback=%dd, anchor=%s)...",
        EWMA_HALF_LIFE_DAYS, EWMA_GRAPH_LOOKBACK_DAYS, end_ts,
    )
    edges_df = _fetch_decayed_window_edges(end_ts, EWMA_HALF_LIFE_DAYS,
                                           lookback_days=EWMA_GRAPH_LOOKBACK_DAYS)
    if edges_df.empty:
        logger.warning("G5: EWMA edge query returned no rows; skipping EWMA PR.")
        return

    W, acc_to_idx = _build_sparse_matrix(edges_df)
    n = W.shape[0]
    logger.info(
        "G5: EWMA W  n=%d, nnz=%d  (built in %.2fs).",
        n, W.nnz, time.perf_counter() - t,
    )

    t = time.perf_counter()
    pr = _pagerank(W)
    pr_padded = np.append(pr, 0.0)
    logger.info("G5: EWMA PR computed in %.2fs.", time.perf_counter() - t)

    cols = [("pagerank_src", "DOUBLE PRECISION"), ("pagerank_trg", "DOUBLE PRECISION")]

    # Stream all transactions and apply PR via vectorized numpy gather.
    t = time.perf_counter()
    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor(name="g5_ewma_apply") as cur:
            cur.itersize = 100_000
            cur.execute("""
                SELECT transaction_id, from_account_number, to_account_number
                FROM transactions
            """)
            buffer_chunk = []
            chunk_size = 200_000
            applied = 0
            for tx_id, from_acc, to_acc in cur:
                u = acc_to_idx.get(from_acc, n)
                v = acc_to_idx.get(to_acc, n)
                buffer_chunk.append((int(tx_id), float(pr_padded[u]), float(pr_padded[v])))
                if len(buffer_chunk) >= chunk_size:
                    bulk_upsert_features(buffer_chunk, cols, label="g5_pr_ewma")
                    applied += len(buffer_chunk)
                    buffer_chunk = []
            if buffer_chunk:
                bulk_upsert_features(buffer_chunk, cols, label="g5_pr_ewma")
                applied += len(buffer_chunk)

    logger.info("G5: EWMA PR applied to %d transactions in %.2fs.",
                applied, time.perf_counter() - t)


def run_g5_pagerank_features():
    pipeline_start = time.perf_counter()
    logger.info("=" * 60)
    logger.info(
        "G5: PageRank features (windows = %s + EWMA half-life %.1fd).",
        PAGERANK_WINDOWS_DAYS, EWMA_HALF_LIFE_DAYS,
    )
    logger.info("=" * 60)

    _run_g5_windowed()
    _run_g5_ewma()

    elapsed = time.perf_counter() - pipeline_start
    logger.info("G5: completed in %.2fs (%.1f min).", elapsed, elapsed / 60)


if __name__ == "__main__":
    run_g4_walk_features()
    run_g5_pagerank_features()
