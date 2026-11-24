-- One-sided non-compliance: control users can never see the ad. The IV analysis needs it.
SELECT * FROM staging.criteo WHERE treatment = 0 AND exposure = 1;
