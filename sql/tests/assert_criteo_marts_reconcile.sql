-- Every mart must account for every user exactly once.
WITH totals AS (
    SELECT 'arms' AS src, sum(n) AS n FROM marts.criteo_arms
    UNION ALL SELECT 'cells', sum(n) FROM marts.criteo_cells
    UNION ALL SELECT 'blocks', sum(n) FROM marts.criteo_file_blocks
    UNION ALL SELECT 'bins_' || feature, sum(n) FROM marts.criteo_feature_bins GROUP BY feature
)
SELECT * FROM totals WHERE n <> (SELECT count(*) FROM staging.criteo);
