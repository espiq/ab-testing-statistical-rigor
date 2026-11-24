SELECT treatment_key, metric_id, days, count(*) AS n
FROM staging.asos
GROUP BY ALL
HAVING count(*) > 1;
