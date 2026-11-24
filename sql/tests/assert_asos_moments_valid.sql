SELECT * FROM staging.asos
WHERE var_c < 0 OR var_t < 0 OR mean_c < 0 OR mean_t < 0 OR n_c < 0 OR n_t < 0;
