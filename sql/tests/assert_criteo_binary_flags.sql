SELECT * FROM staging.criteo
WHERE treatment NOT IN (0, 1) OR exposure NOT IN (0, 1)
   OR visit NOT IN (0, 1) OR conversion NOT IN (0, 1);
