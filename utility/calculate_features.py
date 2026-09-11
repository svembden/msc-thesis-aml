# calculate_features.py
"""
End-to-end feature engineering pipeline. Populates the transaction_features
table from data already loaded into entities/accounts/transactions.

Pipeline (run in this order; each phase only writes its own columns):

    G1  Direct per-row features            (pure SQL, single statement)
    G2  Time-window counts and log-sums    (pandas + numpy, batched UPDATE)
    G3  EWMA running history features      (sequential pass, batched UPDATE)
    G4  Walk-based graph features          (graph_features.py)
    G5  PageRank + EWMA-graph features     (graph_features.py)
"""

import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import psycopg

from . import DB_CONFIG
from .logger import get_logger
from .features_schema import (
    G2_COLUMNS,
    G3_COLUMNS,
    TABLE_NAME,
    WINDOW_HOURS,
    create_features_table,
    ensure_supporting_indexes,
)

logger = get_logger(__name__)


# =========================================================
# CONFIGURATION
# =========================================================

EWMA_HALF_LIFE_DAYS = 7.0
EWMA_LAMBDA_PER_SEC = math.log(2.0) / (EWMA_HALF_LIFE_DAYS * 86400.0)

JUST_BELOW_THRESHOLDS_USD = (1000.0, 2000.0, 3000.0, 5000.0, 10000.0)
JUST_BELOW_BAND = 0.98  # flag if amount is in [band * T, T)
ROUND_NUMBER_DIVISOR = 100  # amount_paid % 100 == 0  (in original currency)

# Higher-order-moment safeguards (skewness / kurtosis / z-score).
# Skew & kurt are statistically meaningless at very low effective sample weight,
# and even with stable Welford updates the standardized form (M3 / σ³, M4 / σ⁴)
# explodes for near-constant histories. Three independent guards:
MIN_EWMA_WEIGHT_FOR_HIGHER_MOMENTS = 5.0  # skew/kurt = NULL below this effective W
VARIANCE_FLOOR = 1e-8                     # skew/kurt/z-score = NULL/0 below this var
MOMENT_CLIP = 20.0                        # skew/kurt clipped to [-20, 20]
Z_SCORE_CLIP = 20.0                       # z-score clipped to [-20, 20]

WRITE_BATCH_SIZE = 50_000


# =========================================================
# SHARED HELPERS
# =========================================================

def bulk_upsert_features(rows, columns, label):
    """
    Push computed values into transaction_features via a TEMP staging table:
        1. CREATE TEMP TABLE _staging_<label> (transaction_id, <columns...>)
        2. COPY rows in (streamed — `rows` may be a generator)
        3. UPDATE transaction_features tf SET ... FROM _staging_<label>

    rows : iterable of tuples (transaction_id, *values_in_columns_order)
    columns : list of (col_name, col_type) tuples
    """
    col_names = [c[0] for c in columns]
    col_defs = ", ".join(f"{n} {t}" for n, t in columns)
    cols_sql = ", ".join(["transaction_id"] + col_names)
    set_clause = ", ".join(f"{n} = s.{n}" for n in col_names)
    staging = f"_staging_{label}"

    start = time.perf_counter()
    n_written = 0
    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute(f"""
                CREATE TEMP TABLE {staging} (
                    transaction_id BIGINT PRIMARY KEY,
                    {col_defs}
                ) ON COMMIT DROP
            """)

            with cur.copy(f"COPY {staging} ({cols_sql}) FROM STDIN") as copy:
                for row in rows:
                    copy.write_row(row)
                    n_written += 1

            if n_written == 0:
                conn.rollback()
                logger.warning("[%s] no rows to write.", label)
                return

            cur.execute(f"""
                UPDATE {TABLE_NAME} tf
                SET {set_clause}
                FROM {staging} s
                WHERE tf.transaction_id = s.transaction_id
            """)
            updated = cur.rowcount

        conn.commit()

    logger.info(
        "[%s] wrote %d rows × %d columns in %.2fs (UPDATE matched %d).",
        label, n_written, len(columns), time.perf_counter() - start, updated,
    )


def _load_transactions_df():
    """Load the columns G2/G3 need, sorted by (timestamp, transaction_id)."""
    start = time.perf_counter()
    logger.info("Loading transaction stream from DB...")

    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    transaction_id,
                    transaction_timestamp,
                    from_account_number,
                    to_account_number,
                    log_transaction_amount_usd
                FROM transactions
                ORDER BY transaction_timestamp, transaction_id
            """)
            cols = [d.name for d in cur.description]
            rows = cur.fetchall()

    df = pd.DataFrame(rows, columns=cols)
    df["transaction_timestamp"] = pd.to_datetime(df["transaction_timestamp"])
    # Float columns may arrive as Decimal; force float64.
    df["log_transaction_amount_usd"] = pd.to_numeric(
        df["log_transaction_amount_usd"], errors="coerce"
    ).astype(np.float64)

    logger.info(
        "Loaded %d transactions in %.2fs (memory: ~%.0f MB).",
        len(df), time.perf_counter() - start,
        df.memory_usage(deep=True).sum() / 1e6,
    )
    return df


# =========================================================
# G1 — DIRECT PER-ROW FEATURES (pure SQL)
# =========================================================

G1_INSERT_SQL = f"""
INSERT INTO {TABLE_NAME} (
    transaction_id,
    cross_bank,
    is_round_number,
    is_just_below_threshold,
    is_self_transfer,
    is_cross_currency,
    transaction_hour_of_day,
    transaction_time_of_day,
    transaction_day_of_week,
    transaction_month
)
SELECT
    t.transaction_id,
    (t.from_bank_id <> t.to_bank_id) AS cross_bank,
    (t.amount_paid::numeric % {ROUND_NUMBER_DIVISOR} = 0) AS is_round_number,
    (
        (t.transaction_amount_usd >= {JUST_BELOW_THRESHOLDS_USD[0] * JUST_BELOW_BAND}
         AND t.transaction_amount_usd <  {JUST_BELOW_THRESHOLDS_USD[0]}) OR
        (t.transaction_amount_usd >= {JUST_BELOW_THRESHOLDS_USD[1] * JUST_BELOW_BAND}
         AND t.transaction_amount_usd <  {JUST_BELOW_THRESHOLDS_USD[1]}) OR
        (t.transaction_amount_usd >= {JUST_BELOW_THRESHOLDS_USD[2] * JUST_BELOW_BAND}
         AND t.transaction_amount_usd <  {JUST_BELOW_THRESHOLDS_USD[2]}) OR
        (t.transaction_amount_usd >= {JUST_BELOW_THRESHOLDS_USD[3] * JUST_BELOW_BAND}
         AND t.transaction_amount_usd <  {JUST_BELOW_THRESHOLDS_USD[3]}) OR
        (t.transaction_amount_usd >= {JUST_BELOW_THRESHOLDS_USD[4] * JUST_BELOW_BAND}
         AND t.transaction_amount_usd <  {JUST_BELOW_THRESHOLDS_USD[4]})
    ) AS is_just_below_threshold,
    (af.entity_id = at.entity_id) AS is_self_transfer,
    (t.payment_currency <> t.receiving_currency) AS is_cross_currency,
    EXTRACT(HOUR FROM t.transaction_timestamp)::SMALLINT AS transaction_hour_of_day,
    CASE
        WHEN EXTRACT(HOUR FROM t.transaction_timestamp) BETWEEN  6 AND 11 THEN 'morning'
        WHEN EXTRACT(HOUR FROM t.transaction_timestamp) BETWEEN 12 AND 17 THEN 'afternoon'
        WHEN EXTRACT(HOUR FROM t.transaction_timestamp) BETWEEN 18 AND 23 THEN 'evening'
        ELSE 'night'
    END AS transaction_time_of_day,
    EXTRACT(DOW   FROM t.transaction_timestamp)::SMALLINT AS transaction_day_of_week,
    EXTRACT(MONTH FROM t.transaction_timestamp)::SMALLINT AS transaction_month
FROM transactions t
JOIN accounts af ON af.account_number = t.from_account_number
JOIN accounts at ON at.account_number = t.to_account_number;
"""


def run_g1_direct_features():
    start = time.perf_counter()
    logger.info("=" * 60)
    logger.info("G1: direct per-row features (pure SQL).")
    logger.info("=" * 60)

    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute(G1_INSERT_SQL)
            inserted = cur.rowcount
        conn.commit()

    logger.info(
        "G1: inserted %d rows with 9 direct features in %.2fs.",
        inserted, time.perf_counter() - start,
    )


# =========================================================
# G2 — TIME-WINDOW FEATURES (rolling counts and log-sums)
# =========================================================

def _build_account_series(timestamps_sec, accounts, log_values):
    """
    For each unique account, return a sorted ascending pair (ts_array, cumsum_of_logs).
    Cumsum has one extra leading zero so cumsum[j_right] - cumsum[j_left] gives the
    sum over [j_left, j_right) directly.

    Inputs are aligned arrays of length n; the global df is assumed sorted by ts.
    """
    codes, uniques = pd.factorize(accounts, sort=False)
    sort_order = np.argsort(codes, kind="stable")
    sorted_codes = codes[sort_order]
    boundaries = np.concatenate(
        [[0], np.where(np.diff(sorted_codes) != 0)[0] + 1, [len(codes)]]
    )

    series = {}
    for g in range(len(boundaries) - 1):
        s, e = boundaries[g], boundaries[g + 1]
        if s == e:
            continue
        idx = sort_order[s:e]
        acc = uniques[sorted_codes[s]]
        sub_ts = timestamps_sec[idx]
        sub_vals = log_values[idx]
        cumsum = np.empty(len(sub_vals) + 1, dtype=np.float64)
        cumsum[0] = 0.0
        np.cumsum(sub_vals, out=cumsum[1:])
        series[acc] = (sub_ts, cumsum)
    return series


def _lookup_window_features(series, query_accounts, query_times, windows_sec):
    """
    For each row i: count and sum of values in series[query_accounts[i]]
    within [query_times[i] - w, query_times[i]) for each w in windows_sec.

    Returns dict {w_seconds: (count_arr int32, sum_arr float64)}.
    Rows whose account is not in series get zeros.
    """
    n = len(query_accounts)
    results = {
        w: (np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.float64))
        for w in windows_sec
    }

    codes, uniques = pd.factorize(query_accounts, sort=False)
    sort_order = np.argsort(codes, kind="stable")
    sorted_codes = codes[sort_order]
    boundaries = np.concatenate(
        [[0], np.where(np.diff(sorted_codes) != 0)[0] + 1, [n]]
    )

    for g in range(len(boundaries) - 1):
        s, e = boundaries[g], boundaries[g + 1]
        if s == e:
            continue
        acc = uniques[sorted_codes[s]]
        if acc not in series:
            continue
        idx = sort_order[s:e]
        sub_ts, cumsum = series[acc]
        q_ts = query_times[idx]

        # j_right: first index in sub_ts >= q_ts (excludes same-ts rows -> no leakage)
        j_right = np.searchsorted(sub_ts, q_ts, side="left")

        for w in windows_sec:
            j_left = np.searchsorted(sub_ts, q_ts - w, side="left")
            count = (j_right - j_left).astype(np.int32)
            window_sum = cumsum[j_right] - cumsum[j_left]
            results[w][0][idx] = count
            results[w][1][idx] = window_sum

    return results


def run_g2_time_window_features(df=None):
    start = time.perf_counter()
    logger.info("=" * 60)
    logger.info(
        "G2: time-window features (windows = %s).",
        ", ".join(f"{h}h" for h in WINDOW_HOURS),
    )
    logger.info("=" * 60)

    if df is None:
        df = _load_transactions_df()

    ts_sec = (df["transaction_timestamp"].astype("int64") // 10 ** 9).to_numpy()
    from_acc = df["from_account_number"].to_numpy()
    to_acc = df["to_account_number"].to_numpy()
    log_usd = np.nan_to_num(df["log_transaction_amount_usd"].to_numpy(), nan=0.0)
    tx_ids = df["transaction_id"].to_numpy()

    # Build per-account "sent" and "received" series in parallel.
    def _build_sent():
        return _build_account_series(ts_sec, from_acc, log_usd)

    def _build_received():
        return _build_account_series(ts_sec, to_acc, log_usd)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_sent = ex.submit(_build_sent)
        f_recv = ex.submit(_build_received)
        sent_series = f_sent.result()
        recv_series = f_recv.result()
    logger.info(
        "G2: built per-account series (sent=%d accounts, received=%d accounts) in %.2fs.",
        len(sent_series), len(recv_series), time.perf_counter() - t0,
    )

    windows_sec = [h * 3600 for h in WINDOW_HOURS]

    # Four lookup passes (src-as-sender, src-as-receiver, trg-as-sender, trg-as-receiver).
    # Run the two src-side passes in parallel, then the two trg-side passes.
    def _do(label, series, accounts, query_ts):
        t = time.perf_counter()
        out = _lookup_window_features(series, accounts, query_ts, windows_sec)
        logger.info("G2: %s lookup done in %.2fs.", label, time.perf_counter() - t)
        return out

    with ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(_do, "src_sent",     sent_series, from_acc, ts_sec)
        f2 = ex.submit(_do, "src_received", recv_series, from_acc, ts_sec)
        src_sent_res, src_recv_res = f1.result(), f2.result()

    with ThreadPoolExecutor(max_workers=2) as ex:
        f3 = ex.submit(_do, "trg_sent",     sent_series, to_acc, ts_sec)
        f4 = ex.submit(_do, "trg_received", recv_series, to_acc, ts_sec)
        trg_sent_res, trg_recv_res = f3.result(), f4.result()

    # Free per-account series before assembling the output frame.
    del sent_series, recv_series

    # Assemble per-row output in column order matching G2_COLUMNS.
    n = len(df)
    column_arrays = {}
    for h, w in zip(WINDOW_HOURS, windows_sec):
        column_arrays[f"transaction_count_{h}h_src"] = (
            src_sent_res[w][0] + src_recv_res[w][0]
        )
        column_arrays[f"transaction_count_{h}h_trg"] = (
            trg_sent_res[w][0] + trg_recv_res[w][0]
        )
    for h, w in zip(WINDOW_HOURS, windows_sec):
        column_arrays[f"sent_log_transaction_sum_src_{h}h"]     = src_sent_res[w][1]
        column_arrays[f"received_log_transaction_sum_src_{h}h"] = src_recv_res[w][1]
        column_arrays[f"sent_log_transaction_sum_trg_{h}h"]     = trg_sent_res[w][1]
        column_arrays[f"received_log_transaction_sum_trg_{h}h"] = trg_recv_res[w][1]

    del src_sent_res, src_recv_res, trg_sent_res, trg_recv_res

    col_order = [c[0] for c in G2_COLUMNS]
    logger.info("G2: assembling output rows (%d rows, %d columns)...", n, len(col_order))

    arrays = [column_arrays[c] for c in col_order]

    # Bulk-convert to Python lists first (one ndarray.tolist() call is far
    # faster than per-element float()/int() in a Python loop), then zip.
    tx_id_list = tx_ids.tolist()
    array_lists = [a.tolist() for a in arrays]

    def _row_iter():
        for combined in zip(tx_id_list, *array_lists):
            yield combined

    bulk_upsert_features(_row_iter(), G2_COLUMNS, label="g2")

    logger.info("G2: total elapsed %.2fs.", time.perf_counter() - start)


# =========================================================
# G3 — EWMA RUNNING-HISTORY FEATURES
# =========================================================

class _EWMAState:
    """
    Time-decayed weighted streaming central moments using Pébay's stable update
    (Pébay 2008, generalized Welford). Stores (W, mean, M2, M3, M4) directly so
    central moments never need to be recovered by subtraction of large raw
    moments — eliminates the catastrophic cancellation that destroys precision
    in skewness/kurtosis when amounts are clustered.

    Time decay is applied as a uniform reweighting between updates: multiplying
    every weight by exp(-λ Δt) leaves the weighted mean unchanged and scales
    M2, M3, M4 by the same factor (each is a weighted sum of (x - μ)^k).
    """
    __slots__ = ("W", "mean", "M2", "M3", "M4", "last_ts")

    def __init__(self):
        self.W = 0.0
        self.mean = 0.0
        self.M2 = 0.0
        self.M3 = 0.0
        self.M4 = 0.0
        self.last_ts = None

    def _decay(self, ts_sec, lam):
        if self.last_ts is None:
            return 1.0
        dt = ts_sec - self.last_ts
        if dt <= 0:
            return 1.0
        return math.exp(-lam * dt)

    def query(self, ts_sec, lam):
        """
        Return (W, sum_x, mean, variance, skewness, kurtosis_excess) at time
        ts_sec WITHOUT including any current sample. Returns None if no prior
        data.

        skewness / kurtosis are returned as None when:
          * effective weight W < MIN_EWMA_WEIGHT_FOR_HIGHER_MOMENTS, OR
          * variance < VARIANCE_FLOOR
        and otherwise clipped to [-MOMENT_CLIP, MOMENT_CLIP].
        """
        if self.last_ts is None or self.W <= 0:
            return None
        decay = self._decay(ts_sec, lam)
        W = self.W * decay
        if W <= 0:
            return None
        mean = self.mean
        M2 = self.M2 * decay
        M3 = self.M3 * decay
        M4 = self.M4 * decay

        sum_x = mean * W
        variance = M2 / W if W > 0 else 0.0
        if variance < 0.0:
            variance = 0.0

        if W >= MIN_EWMA_WEIGHT_FOR_HIGHER_MOMENTS and variance > VARIANCE_FLOOR:
            std = math.sqrt(variance)
            skew = (M3 / W) / (std * std * std)
            kurt = (M4 / W) / (variance * variance) - 3.0
            if skew > MOMENT_CLIP:
                skew = MOMENT_CLIP
            elif skew < -MOMENT_CLIP:
                skew = -MOMENT_CLIP
            if kurt > MOMENT_CLIP:
                kurt = MOMENT_CLIP
            elif kurt < -MOMENT_CLIP:
                kurt = -MOMENT_CLIP
        else:
            skew = None
            kurt = None

        return (W, sum_x, mean, variance, skew, kurt)

    def update(self, ts_sec, x, lam):
        """Add one sample x with effective weight 1.0 at time ts_sec."""
        if self.last_ts is None or self.W <= 0:
            # First sample: a single-point distribution has zero spread.
            self.W = 1.0
            self.mean = x
            self.M2 = 0.0
            self.M3 = 0.0
            self.M4 = 0.0
            self.last_ts = ts_sec
            return

        decay = self._decay(ts_sec, lam)
        Wp = self.W * decay
        M2p = self.M2 * decay
        M3p = self.M3 * decay
        M4p = self.M4 * decay
        # mean is invariant under a uniform reweighting of all observations.

        # Pébay weighted Welford for adding a single sample with weight 1
        # (n_A = Wp, n_B = 1; M_2B = M_3B = M_4B = 0 for a single point).
        # IMPORTANT: update M4 first, then M3, then M2 — each formula uses the
        # OLD lower-order moments.
        W_new = Wp + 1.0
        delta = x - self.mean
        delta2 = delta * delta
        delta3 = delta2 * delta
        delta4 = delta3 * delta

        M4_new = (
            M4p
            + delta4 * Wp * (Wp * Wp - Wp + 1.0) / (W_new ** 3)
            + 6.0 * delta2 * M2p / (W_new * W_new)
            - 4.0 * delta * M3p / W_new
        )
        M3_new = (
            M3p
            + delta3 * Wp * (Wp - 1.0) / (W_new * W_new)
            - 3.0 * delta * M2p / W_new
        )
        M2_new = M2p + delta2 * Wp / W_new

        self.W = W_new
        self.mean = self.mean + delta / W_new
        self.M2 = M2_new
        self.M3 = M3_new
        self.M4 = M4_new
        self.last_ts = ts_sec


def _ewma_unique_count(state, ts_sec, lam, is_new):
    """
    Decayed unique-counterparty count.
    state: dict {"count": float, "last_ts": int|None}
    Returns (feature_value_BEFORE_update, new_state).
    """
    if state["last_ts"] is None:
        feature = 0.0
        new_count = 1.0 if is_new else 0.0
    else:
        decay = math.exp(-lam * (ts_sec - state["last_ts"]))
        feature = state["count"] * decay
        new_count = feature + (1.0 if is_new else 0.0)
    state["count"] = new_count
    state["last_ts"] = ts_sec
    return feature


def run_g3_running_history_features(df=None):
    start = time.perf_counter()
    logger.info("=" * 60)
    logger.info(
        "G3: EWMA running history features (half-life = %.1f days).",
        EWMA_HALF_LIFE_DAYS,
    )
    logger.info("=" * 60)

    if df is None:
        df = _load_transactions_df()

    # Pull arrays out for tight inner loop.
    ts_sec = (df["transaction_timestamp"].astype("int64") // 10 ** 9).to_numpy()
    from_acc = df["from_account_number"].to_numpy()
    to_acc = df["to_account_number"].to_numpy()
    log_usd_raw = df["log_transaction_amount_usd"].to_numpy()
    tx_ids = df["transaction_id"].to_numpy()
    n = len(df)
    lam = EWMA_LAMBDA_PER_SEC

    # Per-account state.
    sent_state = {}        # acc -> _EWMAState (account as sender of log_usd)
    rcv_state = {}         # acc -> _EWMAState (account as receiver of log_usd)
    last_active_ts = {}    # acc -> int (last ts this account participated in any tx)
    counterparties = {}    # acc -> set of counterparty accounts (undirected)
    merchant_state = {}    # acc -> {"count": float, "last_ts": int}

    col_order = [c[0] for c in G3_COLUMNS]
    col_index = {name: i for i, name in enumerate(col_order)}
    n_cols = len(col_order)

    rows_buffer = []
    flushed = 0
    log_every = max(1, n // 20)
    inner_start = time.perf_counter()

    for i in range(n):
        t = int(ts_sec[i])
        a = from_acc[i]   # source account
        b = to_acc[i]     # target account
        x = log_usd_raw[i]
        if x is None or (isinstance(x, float) and math.isnan(x)):
            x = None  # no log amount; skip moment updates but still track timing/connections

        out = [None] * n_cols

        # ---- EWMA moment features (sent_*_src, received_*_src, sent_*_trg, received_*_trg)
        # Source side
        s_a_sent = sent_state.get(a)
        s_a_rcv = rcv_state.get(a)
        s_b_sent = sent_state.get(b)
        s_b_rcv = rcv_state.get(b)

        a_sent_q = s_a_sent.query(t, lam) if s_a_sent else None
        a_rcv_q = s_a_rcv.query(t, lam) if s_a_rcv else None
        b_sent_q = s_b_sent.query(t, lam) if s_b_sent else None
        b_rcv_q = s_b_rcv.query(t, lam) if s_b_rcv else None

        # transaction_count_src/trg = sent_count + received_count for that account
        def _count(q):
            return q[0] if q else 0.0

        out[col_index["transaction_count_src"]] = _count(a_sent_q) + _count(a_rcv_q)
        out[col_index["transaction_count_trg"]] = _count(b_sent_q) + _count(b_rcv_q)

        def _fill(prefix, direction, q):
            if q is None:
                return  # leave as None / NULL
            _, S1, mean, var, skew, kurt = q
            out[col_index[f"{prefix}_log_transaction_amount_sum_{direction}"]] = S1
            out[col_index[f"{prefix}_log_transaction_amount_usd_mean_{direction}"]] = mean
            out[col_index[f"{prefix}_log_transaction_amount_usd_variance_{direction}"]] = var
            out[col_index[f"{prefix}_log_transaction_amount_usd_kurtosis_{direction}"]] = kurt
            out[col_index[f"{prefix}_log_transaction_amount_usd_skewness_{direction}"]] = skew

        _fill("sent",     "src", a_sent_q)
        _fill("received", "src", a_rcv_q)
        _fill("sent",     "trg", b_sent_q)
        _fill("received", "trg", b_rcv_q)

        # ---- transaction_z_score: standardize current log_usd against source's sent history.
        # Gated by VARIANCE_FLOOR (NULL when prior history is essentially constant) and
        # clipped to ±Z_SCORE_CLIP to prevent runaway values from tiny-variance accounts.
        if a_sent_q is not None and x is not None:
            _, _, mean, var, _, _ = a_sent_q
            if var > VARIANCE_FLOOR:
                z = (x - mean) / math.sqrt(var)
                if z > Z_SCORE_CLIP:
                    z = Z_SCORE_CLIP
                elif z < -Z_SCORE_CLIP:
                    z = -Z_SCORE_CLIP
                out[col_index["transaction_z_score"]] = z

        # ---- time_since_last_transaction (seconds since each account last participated
        # in any transaction, sent or received).
        last_a_active = last_active_ts.get(a)
        last_b_active = last_active_ts.get(b)
        if last_a_active is not None:
            out[col_index["time_since_last_transaction_src"]] = float(t - last_a_active)
        if last_b_active is not None:
            out[col_index["time_since_last_transaction_trg"]] = float(t - last_b_active)

        # ---- is_new_connection (undirected: target unseen by source so far)
        a_set = counterparties.get(a)
        is_new = (a_set is None) or (b not in a_set)
        out[col_index["is_new_connection"]] = bool(is_new)

        # ---- transaction_unique_merchant_count_src / _trg (decayed unique counterparty count)
        a_merch = merchant_state.setdefault(a, {"count": 0.0, "last_ts": None})
        b_merch = merchant_state.setdefault(b, {"count": 0.0, "last_ts": None})
        is_new_for_a = is_new
        b_set = counterparties.get(b)
        is_new_for_b = (b_set is None) or (a not in b_set)
        out[col_index["transaction_unique_merchant_count_src"]] = _ewma_unique_count(
            a_merch, t, lam, is_new_for_a
        )
        out[col_index["transaction_unique_merchant_count_trg"]] = _ewma_unique_count(
            b_merch, t, lam, is_new_for_b
        )

        # ---------- UPDATE STATES (after computing all features) ----------
        if x is not None:
            (sent_state.setdefault(a, _EWMAState())).update(t, x, lam)
            (rcv_state.setdefault(b, _EWMAState())).update(t, x, lam)
        last_active_ts[a] = t
        last_active_ts[b] = t
        if a_set is None:
            counterparties[a] = {b}
        else:
            a_set.add(b)
        if b_set is None:
            counterparties[b] = {a}
        else:
            b_set.add(a)

        rows_buffer.append((int(tx_ids[i]), *out))

        if len(rows_buffer) >= WRITE_BATCH_SIZE:
            bulk_upsert_features(rows_buffer, G3_COLUMNS, label="g3")
            flushed += len(rows_buffer)
            rows_buffer = []

        if (i + 1) % log_every == 0:
            elapsed = time.perf_counter() - inner_start
            rate = (i + 1) / max(elapsed, 1e-6)
            logger.info(
                "G3: progress %d / %d  (%.1f%%, %.0f rows/s, elapsed %.1fs).",
                i + 1, n, 100.0 * (i + 1) / n, rate, elapsed,
            )

    if rows_buffer:
        bulk_upsert_features(rows_buffer, G3_COLUMNS, label="g3")
        flushed += len(rows_buffer)

    elapsed = time.perf_counter() - start
    logger.info(
        "G3: completed (%d rows, %d feature columns) in %.2fs (%.0f rows/s).",
        flushed, len(G3_COLUMNS), elapsed, flushed / max(elapsed, 1e-6),
    )


# =========================================================
# FULL PIPELINE
# =========================================================

def run_full_feature_pipeline(skip_graph=False):
    """
    End-to-end feature computation. Recreates the transaction_features table
    from scratch each run.
    """
    pipeline_start = time.perf_counter()
    logger.info("#" * 60)
    logger.info("# FEATURE PIPELINE START")
    logger.info("#" * 60)

    ensure_supporting_indexes()
    create_features_table()

    run_g1_direct_features()

    df = _load_transactions_df()
    run_g2_time_window_features(df=df)
    run_g3_running_history_features(df=df)
    del df

    if not skip_graph:
        # Imported lazily so the heavier scipy import doesn't run for G1-G3-only invocations.
        from .graph_features import run_g4_walk_features, run_g5_pagerank_features
        run_g4_walk_features()
        run_g5_pagerank_features()

    elapsed = time.perf_counter() - pipeline_start
    logger.info("#" * 60)
    logger.info("# FEATURE PIPELINE DONE in %.2fs (%.1f min)", elapsed, elapsed / 60)
    logger.info("#" * 60)


if __name__ == "__main__":
    run_full_feature_pipeline()
