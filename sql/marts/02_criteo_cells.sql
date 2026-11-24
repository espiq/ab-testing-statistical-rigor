-- Sufficient statistics for every discrete analysis: with binary data, the table
-- treatment x exposure x visit x conversion *is* the dataset (a nonparametric bootstrap is
-- a multinomial draw over these cells; a permutation test is hypergeometric).
CREATE OR REPLACE TABLE marts.criteo_cells AS
SELECT treatment, exposure, visit, conversion, count(*) AS n
FROM staging.criteo
GROUP BY ALL
ORDER BY ALL;
