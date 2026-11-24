-- One row per user, typed. user_id preserves the order of the published file, which is
-- itself evidence: the file is a concatenation of several incrementality tests.
CREATE OR REPLACE TABLE staging.criteo AS
SELECT
    row_number() OVER () AS user_id,
    f0::DOUBLE AS f0, f1::DOUBLE AS f1, f2::DOUBLE AS f2, f3::DOUBLE AS f3,
    f4::DOUBLE AS f4, f5::DOUBLE AS f5, f6::DOUBLE AS f6, f7::DOUBLE AS f7,
    f8::DOUBLE AS f8, f9::DOUBLE AS f9, f10::DOUBLE AS f10, f11::DOUBLE AS f11,
    treatment::UTINYINT AS treatment,
    exposure::UTINYINT AS exposure,
    visit::UTINYINT AS visit,
    conversion::UTINYINT AS conversion
FROM raw.criteo;
