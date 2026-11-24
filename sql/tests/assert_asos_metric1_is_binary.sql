-- Metric 1 behaves as a proportion: its variance must equal p(1 - p) up to n / (n - 1).
SELECT * FROM marts.asos_snapshots
WHERE metric_id = 1
  AND (abs(var_c - mean_c * (1 - mean_c)) > 1e-3 OR abs(var_t - mean_t * (1 - mean_t)) > 1e-3);
