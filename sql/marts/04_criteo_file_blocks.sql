-- Treatment share along the order of the published file (100 equal blocks). A single
-- randomised test would give a flat line at the design ratio.
CREATE OR REPLACE TABLE marts.criteo_file_blocks AS
SELECT
    block,
    count(*) AS n,
    sum(treatment) AS treated,
    avg(treatment) AS treatment_share,
    avg(visit) AS visit_rate,
    avg(f0) AS f0_mean
FROM (SELECT *, ntile(100) OVER (ORDER BY user_id) AS block FROM staging.criteo)
GROUP BY block
ORDER BY block;
