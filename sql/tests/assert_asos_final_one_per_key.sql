SELECT treatment_key, metric_id
FROM marts.asos_final
GROUP BY ALL
HAVING count(*) > 1;
