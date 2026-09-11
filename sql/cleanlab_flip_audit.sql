-- =====================================================================
-- Cleanlab relabel audit — were the flips correct? (per scenario)
--
-- The cl / cl_spw methods relabel suspect train labels by FLIPPING them.
-- We never logged which rows were flipped, but everything needed to
-- reconstruct that is already persisted — no rerun required:
--
--   method_predictions (split = 'train') gives, per transaction_id:
--     y_true   = CLEAN ground truth
--     y_noisy  = the POST-cleanlab label the model actually trained on
--                (i.e. the relabeled vector; see main/methods/cl.py)
--
--   The PRE-cleanlab injected label is recoverable as
--     injected = y_true XOR (transaction_id IN label_corruption[nm,lvl])
--   because our noise is just an XOR of clean labels with that flip mask.
--
-- A row was flipped by cleanlab where  relabeled <> injected.
-- Since cleanlab only flips (post = 1 - injected), a flip is CORRECT
-- exactly when it lands on the clean truth (relabeled = y_true), which
-- happens iff the row was genuinely injected noise. A flip on a clean
-- row introduces FRESH noise.
--
-- Caveat: the earliest ~17% temporal block gets no OOF prediction and is
-- never eligible for flagging, so `noise_recovery_pct` is a lower bound
-- on what cleanlab could reach. `flip_precision_pct` is exact.
-- =====================================================================


-- =====================================================================
-- 1. Per-scenario summary — one row per (method, noise_method, level).
--    n_flips / n_pos_to_neg / n_neg_to_pos should match the
--    "[cl] cleanlab flagged N suspect labels" log line for that scenario.
-- =====================================================================
WITH cl_train AS (
    SELECT
        mp.method,
        mp.noise_method,
        mp.noise_level,
        mp.transaction_id,
        mp.y_true                                       AS clean,
        mp.y_noisy                                      AS relabeled,   -- POST-cleanlab
        -- PRE-cleanlab injected label: flip clean iff tid is in the mask.
        CASE WHEN lc.transaction_id IS NOT NULL
             THEN (1 - mp.y_true)::smallint ELSE mp.y_true END AS injected,
        (lc.transaction_id IS NOT NULL)                 AS was_noise
    FROM method_predictions mp
    LEFT JOIN label_corruption lc
           ON lc.noise_method   = mp.noise_method
          AND lc.noise_level    = mp.noise_level
          AND lc.transaction_id = mp.transaction_id
    WHERE mp.method IN ('cl', 'cl_spw')
      AND mp.split  = 'train'
),
flags AS (
    SELECT *,
        (relabeled <> injected)                          AS flipped_by_cl,
        (relabeled <> injected) AND (relabeled = clean)  AS correct_flip,
        (relabeled <> injected) AND (relabeled <> clean) AS bad_flip
    FROM cl_train
)
SELECT
    method,
    noise_method,
    noise_level,
    COUNT(*)                                              AS n_train,
    COUNT(*) FILTER (WHERE was_noise)                     AS n_injected,   -- real noise present
    COUNT(*) FILTER (WHERE flipped_by_cl)                 AS n_flips,      -- cleanlab relabels
    COUNT(*) FILTER (WHERE correct_flip)                  AS n_correct,    -- recovered truth
    COUNT(*) FILTER (WHERE bad_flip)                      AS n_bad,        -- introduced noise
    -- of the flips, what fraction hit real noise (exact):
    ROUND(100.0 * COUNT(*) FILTER (WHERE correct_flip)
                / NULLIF(COUNT(*) FILTER (WHERE flipped_by_cl), 0), 2)  AS flip_precision_pct,
    -- of the injected noise, what fraction cleanlab recovered (lower bound,
    -- first temporal block is uncoverable):
    ROUND(100.0 * COUNT(*) FILTER (WHERE correct_flip)
                / NULLIF(COUNT(*) FILTER (WHERE was_noise), 0), 2)      AS noise_recovery_pct,
    -- direction breakdown, matching the [cl] log line:
    --   pos→neg = noisy label was 1, relabeled to 0
    --   neg→pos = noisy label was 0, relabeled to 1
    COUNT(*) FILTER (WHERE flipped_by_cl AND injected = 1)              AS n_pos_to_neg,
    COUNT(*) FILTER (WHERE correct_flip  AND injected = 1)              AS n_pos_to_neg_ok,
    COUNT(*) FILTER (WHERE flipped_by_cl AND injected = 0)              AS n_neg_to_pos,
    COUNT(*) FILTER (WHERE correct_flip  AND injected = 0)              AS n_neg_to_pos_ok
FROM flags
GROUP BY method, noise_method, noise_level
ORDER BY method, noise_method, noise_level;


-- =====================================================================
-- 2. Drill-down — list the individual flipped rows for ONE scenario so
--    you can eyeball them. Edit the three WHERE values before running.
--      was_noise = TRUE  → correct flip (recovered injected noise)
--      was_noise = FALSE → bad flip (cleanlab corrupted a clean label)
-- =====================================================================
SELECT
    mp.transaction_id,
    mp.y_true                                   AS clean,
    CASE WHEN lc.transaction_id IS NOT NULL
         THEN (1 - mp.y_true)::smallint ELSE mp.y_true END AS injected,         -- pre-cleanlab
    mp.y_noisy                                  AS relabeled,                   -- post-cleanlab
    (lc.transaction_id IS NOT NULL)             AS was_noise,                   -- TRUE = correct flip
    ROUND(mp.y_pred_proba::numeric, 4)          AS final_train_proba           -- final model, NOT the OOF prob cleanlab used
FROM method_predictions mp
LEFT JOIN label_corruption lc
       ON lc.noise_method   = mp.noise_method
      AND lc.noise_level    = mp.noise_level
      AND lc.transaction_id = mp.transaction_id
WHERE mp.method       = 'cl'          -- <-- 'cl' or 'cl_spw'
  AND mp.noise_method = 'NAR1'        -- <-- noise_method
  AND mp.noise_level  = 0.50          -- <-- noise_level
  AND mp.split        = 'train'
  AND mp.y_noisy <> CASE WHEN lc.transaction_id IS NOT NULL
                         THEN 1 - mp.y_true ELSE mp.y_true END   -- flipped only
ORDER BY was_noise, mp.y_pred_proba DESC;
