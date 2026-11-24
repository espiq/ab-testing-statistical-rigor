-- The fixed-horizon result: last valid snapshot of every treatment x metric.
CREATE OR REPLACE TABLE marts.asos_final AS
SELECT *
FROM marts.asos_snapshots
QUALIFY row_number() OVER (PARTITION BY treatment_key, metric_id ORDER BY days DESC) = 1
ORDER BY experiment_id, variant_id, metric_id;
