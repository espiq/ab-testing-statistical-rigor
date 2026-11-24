-- Quintile bins of every feature, by arm. Cut points are exact quantiles (quantile_disc)
-- and ties stay in one bin, so heavily discrete features get fewer than five bins.
-- The Python HTE code uses the same rule (abx.hte.quantile_bins).
CREATE OR REPLACE TABLE marts.criteo_feature_bins AS
WITH long AS (
    UNPIVOT (
        SELECT user_id, treatment, visit, conversion, exposure,
               f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11
        FROM staging.criteo
    )
    ON f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11
    INTO NAME feature VALUE x
),
cuts AS (
    SELECT feature, list_distinct(quantile_disc(x, [0.2, 0.4, 0.6, 0.8])) AS cut
    FROM long
    GROUP BY feature
),
binned AS (
    SELECT l.*, 1 + len(list_filter(c.cut, lambda q: q < l.x)) AS raw_bin
    FROM long AS l
    JOIN cuts AS c USING (feature)
),
agg AS (
    SELECT
        feature,
        raw_bin,
        treatment,
        min(x) AS x_min,
        max(x) AS x_max,
        count(*) AS n,
        sum(visit) AS visits,
        sum(conversion) AS conversions,
        sum(exposure) AS exposed
    FROM binned
    GROUP BY feature, raw_bin, treatment
)
SELECT
    dense_rank() OVER (PARTITION BY feature ORDER BY raw_bin) AS bin,
    * EXCLUDE (raw_bin)
FROM agg
ORDER BY feature, bin, treatment;
