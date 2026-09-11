-- =====================================================================
-- 0. Coverage and class balance
--    What to look for: n_features == n_transactions; laundering_pct
--    matches what you expect for HI-Small (~0.1%).
-- =====================================================================
SELECT
    (SELECT COUNT(*)                          FROM transactions)         AS n_transactions,
    (SELECT COUNT(*)                          FROM transaction_features) AS n_features,
    (SELECT COUNT(*) FILTER (WHERE is_laundering) FROM transactions)     AS n_laundering,
    (SELECT 100.0 * AVG(is_laundering::int)  FROM transactions)::numeric(8,5) AS laundering_pct;


-- =====================================================================
-- 1. G1 booleans: prevalence and laundering rate by class
--    What to look for:
--      * pct_true should be plausible (cross_bank ~30-60%,
--        is_self_transfer small, is_round_number a few %, is_just_below_threshold tiny)
--      * lndr_pct_true vs lndr_pct_false: a feature with no signal
--        will show ~equal rates. Big gaps = useful feature.
-- =====================================================================
WITH j AS (
    SELECT tf.cross_bank, tf.is_round_number, tf.is_just_below_threshold,
           tf.is_self_transfer, tf.is_cross_currency, tf.is_new_connection,
           t.is_laundering::int AS y
    FROM transaction_features tf
    JOIN transactions t USING (transaction_id)
)
SELECT feat,
       ROUND(100.0 * pct_true, 4)        AS pct_true,
       ROUND(100.0 * lndr_when_true, 4)  AS lndr_pct_when_true,
       ROUND(100.0 * lndr_when_false, 4) AS lndr_pct_when_false,
       ROUND(lndr_when_true / NULLIF(lndr_when_false, 0), 2) AS rel_risk
FROM (
    SELECT 'cross_bank'              AS feat, AVG(cross_bank::int)              AS pct_true, AVG(y) FILTER (WHERE cross_bank)              AS lndr_when_true, AVG(y) FILTER (WHERE NOT cross_bank)              AS lndr_when_false FROM j
    UNION ALL SELECT 'is_round_number',          AVG(is_round_number::int),          AVG(y) FILTER (WHERE is_round_number),          AVG(y) FILTER (WHERE NOT is_round_number)          FROM j
    UNION ALL SELECT 'is_just_below_threshold',  AVG(is_just_below_threshold::int),  AVG(y) FILTER (WHERE is_just_below_threshold),  AVG(y) FILTER (WHERE NOT is_just_below_threshold)  FROM j
    UNION ALL SELECT 'is_self_transfer',         AVG(is_self_transfer::int),         AVG(y) FILTER (WHERE is_self_transfer),         AVG(y) FILTER (WHERE NOT is_self_transfer)         FROM j
    UNION ALL SELECT 'is_cross_currency',        AVG(is_cross_currency::int),        AVG(y) FILTER (WHERE is_cross_currency),        AVG(y) FILTER (WHERE NOT is_cross_currency)        FROM j
    UNION ALL SELECT 'is_new_connection',        AVG(is_new_connection::int),        AVG(y) FILTER (WHERE is_new_connection),        AVG(y) FILTER (WHERE NOT is_new_connection)        FROM j
) s
ORDER BY rel_risk DESC NULLS LAST;


-- =====================================================================
-- 2. G1 time-of-day & day-of-week distribution + laundering rate
--    What to look for: any obvious time skew. Laundering at night /
--    weekends is a known pattern; if rates are flat that's also fine.
-- =====================================================================
SELECT transaction_time_of_day,
       COUNT(*)                            AS n,
       ROUND(100.0 * AVG(is_laundering::int), 4) AS lndr_pct
FROM transaction_features tf
JOIN transactions t USING (transaction_id)
GROUP BY transaction_time_of_day
ORDER BY n DESC;

SELECT transaction_day_of_week,
       COUNT(*)                            AS n,
       ROUND(100.0 * AVG(is_laundering::int), 4) AS lndr_pct
FROM transaction_features tf
JOIN transactions t USING (transaction_id)
GROUP BY transaction_day_of_week
ORDER BY transaction_day_of_week;


-- =====================================================================
-- 3. G2 time-window counts: max + tail percentiles
--    What to look for:
--      * Sanity: 1h count <= 3h <= 6h <= 12h <= 24h (monotone, by definition)
--      * MAX values: extremely large counts can indicate a bot-account.
--      * If p999 << max, the tail is fat — xgboost handles it but worth noting.
-- =====================================================================
SELECT 'count_1h_src'  AS feat, MIN(transaction_count_1h_src),  MAX(transaction_count_1h_src),  ROUND(AVG(transaction_count_1h_src)::numeric, 2) AS avg, percentile_cont(0.50) WITHIN GROUP (ORDER BY transaction_count_1h_src)  AS p50, percentile_cont(0.99) WITHIN GROUP (ORDER BY transaction_count_1h_src)  AS p99, percentile_cont(0.999) WITHIN GROUP (ORDER BY transaction_count_1h_src)  AS p999 FROM transaction_features
UNION ALL SELECT 'count_24h_src', MIN(transaction_count_24h_src), MAX(transaction_count_24h_src), ROUND(AVG(transaction_count_24h_src)::numeric, 2), percentile_cont(0.50) WITHIN GROUP (ORDER BY transaction_count_24h_src), percentile_cont(0.99) WITHIN GROUP (ORDER BY transaction_count_24h_src), percentile_cont(0.999) WITHIN GROUP (ORDER BY transaction_count_24h_src) FROM transaction_features
UNION ALL SELECT 'count_1h_trg', MIN(transaction_count_1h_trg), MAX(transaction_count_1h_trg), ROUND(AVG(transaction_count_1h_trg)::numeric, 2), percentile_cont(0.50) WITHIN GROUP (ORDER BY transaction_count_1h_trg), percentile_cont(0.99) WITHIN GROUP (ORDER BY transaction_count_1h_trg), percentile_cont(0.999) WITHIN GROUP (ORDER BY transaction_count_1h_trg) FROM transaction_features
UNION ALL SELECT 'count_24h_trg', MIN(transaction_count_24h_trg), MAX(transaction_count_24h_trg), ROUND(AVG(transaction_count_24h_trg)::numeric, 2), percentile_cont(0.50) WITHIN GROUP (ORDER BY transaction_count_24h_trg), percentile_cont(0.99) WITHIN GROUP (ORDER BY transaction_count_24h_trg), percentile_cont(0.999) WITHIN GROUP (ORDER BY transaction_count_24h_trg) FROM transaction_features;


-- =====================================================================
-- 4. G2 log-sum tails (looking for absurd outliers and the 0-only rate)
--    What to look for:
--      * pct_zero high is OK (most accounts have empty windows for short windows)
--      * MAX shouldn't be wildly large — log-USD per tx is ~5–12, so a
--        24h sum of <~10000 implies hundreds of txs in 24h.
-- =====================================================================
SELECT 'sent_log_sum_src_1h'  AS feat,
    ROUND(100.0 * AVG((sent_log_transaction_sum_src_1h = 0)::int), 2)  AS pct_zero,
    MIN(sent_log_transaction_sum_src_1h)                              AS min,
    MAX(sent_log_transaction_sum_src_1h)                              AS max,
    percentile_cont(0.99)  WITHIN GROUP (ORDER BY sent_log_transaction_sum_src_1h)  AS p99,
    percentile_cont(0.999) WITHIN GROUP (ORDER BY sent_log_transaction_sum_src_1h) AS p999
FROM transaction_features
UNION ALL SELECT 'sent_log_sum_src_24h',
    ROUND(100.0 * AVG((sent_log_transaction_sum_src_24h = 0)::int), 2),
    MIN(sent_log_transaction_sum_src_24h), MAX(sent_log_transaction_sum_src_24h),
    percentile_cont(0.99)  WITHIN GROUP (ORDER BY sent_log_transaction_sum_src_24h),
    percentile_cont(0.999) WITHIN GROUP (ORDER BY sent_log_transaction_sum_src_24h)
FROM transaction_features
UNION ALL SELECT 'received_log_sum_src_24h',
    ROUND(100.0 * AVG((received_log_transaction_sum_src_24h = 0)::int), 2),
    MIN(received_log_transaction_sum_src_24h), MAX(received_log_transaction_sum_src_24h),
    percentile_cont(0.99)  WITHIN GROUP (ORDER BY received_log_transaction_sum_src_24h),
    percentile_cont(0.999) WITHIN GROUP (ORDER BY received_log_transaction_sum_src_24h)
FROM transaction_features;


-- =====================================================================
-- 5. G3 EWMA moments — distribution + clip-rate + NULL rate
--    KEY CHECK: kurtosis should now be tame (clipped at ±20).
--    If pct_clipped is large (>5%) the clip is masking real signal —
--    investigate the underlying accounts.
-- =====================================================================
SELECT 'sent_*_src' AS metric_group,
    COUNT(*) FILTER (WHERE sent_log_transaction_amount_usd_mean_src     IS NULL) AS n_null_mean,
    COUNT(*) FILTER (WHERE sent_log_transaction_amount_usd_variance_src IS NULL) AS n_null_var,
    COUNT(*) FILTER (WHERE sent_log_transaction_amount_usd_skewness_src IS NULL) AS n_null_skew,
    COUNT(*) FILTER (WHERE sent_log_transaction_amount_usd_kurtosis_src IS NULL) AS n_null_kurt,
    COUNT(*) FILTER (WHERE ABS(sent_log_transaction_amount_usd_skewness_src) >= 19.999) AS n_skew_clipped,
    COUNT(*) FILTER (WHERE ABS(sent_log_transaction_amount_usd_kurtosis_src) >= 19.999) AS n_kurt_clipped,
    ROUND(MIN(sent_log_transaction_amount_usd_kurtosis_src)::numeric, 3) AS kurt_min,
    ROUND(MAX(sent_log_transaction_amount_usd_kurtosis_src)::numeric, 3) AS kurt_max,
    ROUND(AVG(sent_log_transaction_amount_usd_kurtosis_src)::numeric, 3) AS kurt_avg
FROM transaction_features;
-- Repeat for received_*_src, sent_*_trg, received_*_trg by editing the column names.


-- =====================================================================
-- 6. G3 z-score: distribution + clip rate
--    KEY CHECK: pct_clipped should be small (<<1%). If the floor caps a lot,
--    revisit Z_SCORE_CLIP. Distribution should be ~symmetric around 0.
-- =====================================================================
SELECT
    COUNT(*) FILTER (WHERE transaction_z_score IS NULL)         AS n_null,
    COUNT(*) FILTER (WHERE transaction_z_score = 20.0)          AS n_clipped_high,
    COUNT(*) FILTER (WHERE transaction_z_score = -20.0)         AS n_clipped_low,
    ROUND(AVG(transaction_z_score)::numeric, 4)                 AS avg,
    ROUND(STDDEV(transaction_z_score)::numeric, 4)              AS stddev,
    percentile_cont(0.01)  WITHIN GROUP (ORDER BY transaction_z_score) AS p01,
    percentile_cont(0.50)  WITHIN GROUP (ORDER BY transaction_z_score) AS p50,
    percentile_cont(0.99)  WITHIN GROUP (ORDER BY transaction_z_score) AS p99,
    ROUND(100.0 * AVG(is_laundering::int) FILTER (WHERE transaction_z_score >  3),  4) AS lndr_pct_when_z_gt_3,
    ROUND(100.0 * AVG(is_laundering::int) FILTER (WHERE transaction_z_score < -3),  4) AS lndr_pct_when_z_lt_neg3
FROM transaction_features tf JOIN transactions t USING (transaction_id);


-- =====================================================================
-- 7. G3 unique merchant count + time_since_last
--    What to look for:
--      * unique_merchant_count: should be ≥ 0, mostly small (single digits).
--        Very large values would mean a hub account with many counterparties.
--      * time_since_last: log-scale buckets. Tons of <60s values are
--        plausible for fraud bursts but should be a small minority overall.
-- =====================================================================
SELECT 'unique_merchant_src' AS feat,
       MIN(transaction_unique_merchant_count_src)                      AS min,
       MAX(transaction_unique_merchant_count_src)                      AS max,
       ROUND(AVG(transaction_unique_merchant_count_src)::numeric, 3)   AS avg,
       percentile_cont(0.99)  WITHIN GROUP (ORDER BY transaction_unique_merchant_count_src) AS p99,
       percentile_cont(0.999) WITHIN GROUP (ORDER BY transaction_unique_merchant_count_src) AS p999
FROM transaction_features
UNION ALL SELECT 'unique_merchant_trg',
       MIN(transaction_unique_merchant_count_trg),
       MAX(transaction_unique_merchant_count_trg),
       ROUND(AVG(transaction_unique_merchant_count_trg)::numeric, 3),
       percentile_cont(0.99)  WITHIN GROUP (ORDER BY transaction_unique_merchant_count_trg),
       percentile_cont(0.999) WITHIN GROUP (ORDER BY transaction_unique_merchant_count_trg)
FROM transaction_features;

-- log-binned time-since-last for src
SELECT
    CASE
        WHEN time_since_last_transaction_src IS NULL          THEN 'NULL (first ever)'
        WHEN time_since_last_transaction_src < 60             THEN '< 1 min'
        WHEN time_since_last_transaction_src < 3600           THEN '< 1 h'
        WHEN time_since_last_transaction_src < 86400          THEN '< 1 d'
        WHEN time_since_last_transaction_src < 7*86400        THEN '< 1 w'
        ELSE '>= 1 w'
    END AS bucket,
    COUNT(*)                                       AS n,
    ROUND(100.0 * AVG(is_laundering::int), 4)      AS lndr_pct
FROM transaction_features tf JOIN transactions t USING (transaction_id)
GROUP BY 1
ORDER BY MIN(time_since_last_transaction_src) NULLS FIRST;


-> We were here

-- =====================================================================
-- 8. G4 walk-feature scale (THE post-fix sanity check)
--    KEY CHECK: after switching to log-amount weights, MAX values for
--    in_degree_k / out_degree_k / Wk_uv must be MUCH smaller than the
--    pre-fix 1.79e16. For k=5 expect at most ~1e6-1e8, not 1e20+.
-- =====================================================================
SELECT k, side, time_window, max_val, p999, p99, avg, n_nonzero
FROM (
    SELECT 2 AS k, 'in_src' AS side, '1d' AS time_window,
        MAX(in_degree_2_src_1d) AS max_val,
        percentile_cont(0.999) WITHIN GROUP (ORDER BY in_degree_2_src_1d) AS p999,
        percentile_cont(0.99)  WITHIN GROUP (ORDER BY in_degree_2_src_1d) AS p99,
        AVG(in_degree_2_src_1d) AS avg,
        COUNT(*) FILTER (WHERE in_degree_2_src_1d > 0) AS n_nonzero
    FROM transaction_features

    UNION ALL

    SELECT 5, 'in_src', '1d',
        MAX(in_degree_5_src_1d),
        percentile_cont(0.999) WITHIN GROUP (ORDER BY in_degree_5_src_1d),
        percentile_cont(0.99)  WITHIN GROUP (ORDER BY in_degree_5_src_1d),
        AVG(in_degree_5_src_1d),
        COUNT(*) FILTER (WHERE in_degree_5_src_1d > 0)
    FROM transaction_features

    UNION ALL

    SELECT 5, 'out_trg', '1d',
        MAX(out_degree_5_trg_1d),
        percentile_cont(0.999) WITHIN GROUP (ORDER BY out_degree_5_trg_1d),
        percentile_cont(0.99)  WITHIN GROUP (ORDER BY out_degree_5_trg_1d),
        AVG(out_degree_5_trg_1d),
        COUNT(*) FILTER (WHERE out_degree_5_trg_1d > 0)
    FROM transaction_features

    UNION ALL

    SELECT 2, 'out_trg', '3d',
        MAX(out_degree_2_trg_3d),
        percentile_cont(0.999) WITHIN GROUP (ORDER BY out_degree_2_trg_3d),
        percentile_cont(0.99)  WITHIN GROUP (ORDER BY out_degree_2_trg_3d),
        AVG(out_degree_2_trg_3d),
        COUNT(*) FILTER (WHERE out_degree_2_trg_3d > 0)
    FROM transaction_features

    UNION ALL

    SELECT 5, 'mean_trg', '3d',
        MAX(mean_5_trg_3d),
        percentile_cont(0.999) WITHIN GROUP (ORDER BY mean_5_trg_3d),
        percentile_cont(0.99)  WITHIN GROUP (ORDER BY mean_5_trg_3d),
        AVG(mean_5_trg_3d),
        COUNT(*) FILTER (WHERE mean_5_trg_3d > 0)
    FROM transaction_features
) s
ORDER BY k, side, time_window;


-- =====================================================================
-- 9. G4 edge features (Wk_uv, Wk_vu, recip, asym)
--    What to look for:
--      * pct_nonzero: small (most random tx-pairs have no k-step path)
--      * recip mostly small; asym should dwarf recip on average
--        (one-way flows are the norm in a directed graph).
-- =====================================================================
SELECT 'k=2,1d' AS combo,
       ROUND(100.0 * AVG((W2_uv_1d > 0)::int), 4) AS pct_uv_nonzero,
       ROUND(100.0 * AVG((W2_vu_1d > 0)::int), 4) AS pct_vu_nonzero,
       ROUND(AVG(W2_uv_1d)::numeric, 4)            AS avg_uv,
       ROUND(AVG(recip_2_1d)::numeric, 4)          AS avg_recip,
       ROUND(AVG(asym_2_1d)::numeric, 4)           AS avg_asym,
       MAX(W2_uv_1d)                               AS max_uv
FROM transaction_features
UNION ALL SELECT 'k=5,3d',
       ROUND(100.0 * AVG((W5_uv_3d > 0)::int), 4),
       ROUND(100.0 * AVG((W5_vu_3d > 0)::int), 4),
       ROUND(AVG(W5_uv_3d)::numeric, 4),
       ROUND(AVG(recip_5_3d)::numeric, 4),
       ROUND(AVG(asym_5_3d)::numeric, 4),
       MAX(W5_uv_3d)
FROM transaction_features;


-- =====================================================================
-- 10. G5 PageRank distribution per window
--     What to look for:
--       * Sum-per-snapshot ≈ 1 in expectation (PR is a probability),
--         so individual values are tiny (~1/n_active_accounts on that day).
--       * Max should not be > 0.5 (would imply one node owns half the mass).
-- =====================================================================
SELECT 'pr_src_1d' AS feat,
       MIN(pagerank_src_1d), MAX(pagerank_src_1d),
       AVG(pagerank_src_1d), STDDEV(pagerank_src_1d),
       percentile_cont(0.99)  WITHIN GROUP (ORDER BY pagerank_src_1d) AS p99,
       percentile_cont(0.999) WITHIN GROUP (ORDER BY pagerank_src_1d) AS p999
FROM transaction_features
UNION ALL SELECT 'pr_src_7d',
       MIN(pagerank_src_7d), MAX(pagerank_src_7d),
       AVG(pagerank_src_7d), STDDEV(pagerank_src_7d),
       percentile_cont(0.99)  WITHIN GROUP (ORDER BY pagerank_src_7d),
       percentile_cont(0.999) WITHIN GROUP (ORDER BY pagerank_src_7d)
FROM transaction_features
UNION ALL SELECT 'pr_src_ewma',
       MIN(pagerank_src), MAX(pagerank_src),
       AVG(pagerank_src), STDDEV(pagerank_src),
       percentile_cont(0.99)  WITHIN GROUP (ORDER BY pagerank_src),
       percentile_cont(0.999) WITHIN GROUP (ORDER BY pagerank_src)
FROM transaction_features;


-- =====================================================================
-- 11. Top-suspect spot check — the 50 most "extreme" transactions by
--     several risk dimensions, with their actual labels.
--     Useful for eyeballing whether high-value features track laundering.
-- =====================================================================
SELECT t.transaction_id, t.transaction_timestamp, t.is_laundering,
       tf.transaction_z_score,
       tf.transaction_count_1h_src,
       tf.is_just_below_threshold,
       tf.is_new_connection,
       tf.pagerank_src_1d,
       tf.out_degree_2_src_1d
FROM transaction_features tf
JOIN transactions t USING (transaction_id)
WHERE
       tf.transaction_z_score >= 10
    OR tf.transaction_count_1h_src >= 50
    OR tf.is_just_below_threshold
ORDER BY t.is_laundering DESC, tf.transaction_z_score DESC NULLS LAST
LIMIT 50;