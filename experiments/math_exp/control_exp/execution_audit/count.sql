-- Source side only. One preselected route, clock convention and exact OR near definition.
-- Input contract: docs/math_dev/pilot_rialzi_eseguibili.md. No raw records leave the source.
WITH matched AS (
    SELECT t.cell, a.*, date(a.cutoff_ms / 1000, 'unixepoch') AS utc_day,
           row_number() OVER (
               PARTITION BY t.cell, a.chain_id, a.sender, a.nonce
               ORDER BY a.cutoff_ms, a.attempt_seq
           ) AS position_in_cell
    FROM attempts AS a JOIN targets AS t
      ON t.active_slot = a.active_slot AND t.visible_versions = a.visible_versions
     AND t.age_band = a.age_band AND t.expensive = a.expensive AND t.full = a.full
     AND t.wide_cap = a.wide_cap
     AND ((:definition = 'exact' AND t.prev_q_wei = a.prev_q_wei AND t.q_wei = a.q_wei)
       OR (:definition = 'near' AND t.prev_band = a.prev_band AND t.bid_band = a.bid_band
           AND t.delta_band = a.delta_band AND t.pct_band = a.pct_band))
    WHERE a.chain_id = 1 AND a.route = :route AND a.clock = :clock
      AND a.cutoff_ms >= unixepoch('2026-06-01') * 1000
      AND a.cutoff_ms < unixepoch('2026-07-06') * 1000
      AND a.eligible_raise = 1
), first_per_nonce AS (
    SELECT *,
        outcome1 IN ('old','new','other','none') AS canonical1,
        outcome5 IN ('old','new','other','none') AS canonical5,
        admission IN ('accepted','rejected') AND resident IN (0,1) AS node_known,
        ready_old IN (0,1) AND ready_new IN (0,1) AS race_known
    FROM matched WHERE position_in_cell = 1
), levels AS (
    SELECT *, 'canonical' AS evidence, canonical1 AS usable FROM first_per_nonce
    UNION ALL
    SELECT *, 'node', canonical1 AND node_known FROM first_per_nonce
    UNION ALL
    SELECT *, 'race', canonical1 AND node_known AND race_known FROM first_per_nonce
), counts AS (
    SELECT cell, evidence, count(*) AS n,
           count(DISTINCT CASE WHEN usable THEN parent_hash END) AS parents,
           count(DISTINCT CASE WHEN usable THEN utc_day END) AS days,
           sum(usable) AS resolved1, sum(canonical5) AS resolved5,
           sum(admission = 'accepted') AS accepted, sum(admission = 'rejected') AS rejected,
           sum(outcome5 = 'old') AS old5, sum(outcome5 = 'new') AS new5,
           sum(outcome5 = 'other') AS other5, sum(outcome5 = 'none') AS none5,
           sum(admission = 'accepted' AND ready_new = 1) AS accepted_ready,
           sum(admission = 'accepted' AND ready_new = 0) AS accepted_unavailable,
           sum(ready_new = 0 AND first_ready_offset = 2) AS one_block_late,
           sum(ready_old = 1 AND ready_new = 1) AS both_ready,
           sum(ready_new = 0) AS new_unavailable, sum(ready_new = 1) AS new_ready
    FROM levels GROUP BY cell, evidence
)
SELECT cell, evidence, n, parents, days, resolved1, resolved5, n - resolved5 AS unknown5,
       accepted, rejected, n - accepted - rejected AS admission_unknown,
       accepted_ready, accepted_unavailable,
       accepted - accepted_ready - accepted_unavailable AS accepted_unknown,
       old5, new5, other5, none5, both_ready, one_block_late, new_unavailable, new_ready,
       n - new_unavailable - new_ready AS new_ready_unknown
FROM counts ORDER BY evidence, cell;
