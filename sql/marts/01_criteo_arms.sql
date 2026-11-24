CREATE OR REPLACE TABLE marts.criteo_arms AS
SELECT
    treatment,
    count(*) AS n,
    sum(visit) AS visits,
    sum(conversion) AS conversions,
    sum(exposure) AS exposed,
    avg(visit) AS visit_rate,
    avg(conversion) AS conversion_rate,
    avg(exposure) AS exposure_rate
FROM staging.criteo
GROUP BY treatment
ORDER BY treatment;
