-- Grafana Stat panel: each entry counts once within the selected time range.
SELECT avg(CASE WHEN decision = 'overrule' THEN 1.0 ELSE 0.0 END) AS disagreement_rate
FROM overrules
WHERE id IN (
    SELECT max(id) FROM overrules
    WHERE $__timeFilter(created_at)
    GROUP BY posting_id
);
