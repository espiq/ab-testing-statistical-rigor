-- One row per (experiment, variant, metric, snapshot). Statistics are cumulative from the
-- start of the experiment. A treatment is identified by experiment_id + variant_id.
-- Quality flags are added here and acted on in the marts, never silently dropped.
CREATE OR REPLACE TABLE staging.asos AS
WITH base AS (
    SELECT
        experiment_id,
        variant_id::INTEGER AS variant_id,
        experiment_id || '-' || variant_id::VARCHAR AS treatment_key,
        metric_id::INTEGER AS metric_id,
        time_since_start::DOUBLE AS days,
        count_c::BIGINT AS n_c,
        count_t::BIGINT AS n_t,
        mean_c, mean_t, variance_c AS var_c, variance_t AS var_t
    FROM raw.asos
)
SELECT
    *,
    n_t::DOUBLE / nullif(n_c + n_t, 0) AS share_t,
    (n_c = 0 OR n_t = 0) AS is_empty,
    (var_c IS NULL OR var_t IS NULL) AS missing_variance,
    -- cumulative user counts should never fall; a fall means lost telemetry
    coalesce(n_t < lag(n_t) OVER w OR n_c < lag(n_c) OVER w, false) AS count_decreased
FROM base
WINDOW w AS (PARTITION BY treatment_key, metric_id ORDER BY days);
