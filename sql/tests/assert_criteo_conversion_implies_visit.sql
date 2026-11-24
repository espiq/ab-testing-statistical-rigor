-- The funnel is nested: a conversion without a visit would break the ratio metric.
SELECT * FROM staging.criteo WHERE conversion = 1 AND visit = 0;
