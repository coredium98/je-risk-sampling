-- Grafana Stat panel (PostgreSQL, Table format, Percent 0.0–1.0).
-- Across all reviewed entries, the greatest feedback ID per posting ID counts.
-- NULL means no reviewed entries. Unreviewed entries are outside the denominator.
SELECT avg(CASE WHEN decision = 'overrule' THEN 1.0 ELSE 0.0 END) AS disagreement_rate
FROM overrules
WHERE id IN (SELECT max(id) FROM overrules GROUP BY posting_id);
