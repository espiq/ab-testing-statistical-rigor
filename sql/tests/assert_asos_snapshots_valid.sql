SELECT * FROM marts.asos_snapshots
WHERE n_c < 1000 OR n_t < 1000 OR se_diff IS NULL OR se_diff <= 0 OR info_frac > 1 + 1e-12;
