-- Analysis-ready snapshots: drop warm-up / empty rows, rows without variances and rows
-- after a telemetry loss, then compute the Welch statistic and the relative lift with its
-- delta-method standard error.
CREATE OR REPLACE TABLE marts.asos_snapshots AS
WITH valid AS (
    SELECT *
    FROM staging.asos
    WHERE NOT is_empty AND NOT missing_variance AND NOT count_decreased
      AND n_c >= 1000 AND n_t >= 1000 AND mean_c > 0
),
stats AS (
    SELECT
        *,
        mean_t - mean_c AS diff,
        sqrt(var_t / n_t + var_c / n_c) AS se_diff,
        mean_t / mean_c - 1 AS rel_lift,
        sqrt(var_t / n_t / mean_c ^ 2 + mean_t ^ 2 * var_c / n_c / mean_c ^ 4) AS se_rel
    FROM valid
)
SELECT
    *,
    diff / se_diff AS z,
    row_number() OVER w AS look,
    count(*) OVER (PARTITION BY treatment_key, metric_id) AS n_looks,
    (n_c + n_t)::DOUBLE / max(n_c + n_t) OVER (PARTITION BY treatment_key, metric_id)
        AS info_frac
FROM stats
WHERE se_diff > 0
WINDOW w AS (PARTITION BY treatment_key, metric_id ORDER BY days)
ORDER BY treatment_key, metric_id, days;
