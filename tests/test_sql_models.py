"""Run the real SQL models and data tests on a small synthetic warehouse.

Checks the SQL logic (quantile bins with ties, Welch statistics, information fractions,
quality flags) and that the data tests catch the violations they exist for, without the
300 MB download.
"""

import duckdb
import numpy as np
import pandas as pd
import pytest

from abx.config import SQL_DIR
from abx.criteo_analysis import quantile_bins
from abx.warehouse import DataTestError, run_data_tests, run_sql_dir

RNG = np.random.default_rng(1)


def _criteo(n=3000) -> pd.DataFrame:
    df = pd.DataFrame({f"f{i}": RNG.normal(size=n).round(2) for i in range(12)})
    df["f1"] = np.where(RNG.random(n) < 0.9, 10.0, RNG.normal(12, 1, n).round(2))  # heavy ties
    df["treatment"] = (RNG.random(n) < 0.85).astype(int)
    df["exposure"] = df.treatment * (RNG.random(n) < 0.1)
    df["visit"] = (RNG.random(n) < 0.05 + 0.3 * df.exposure).astype(int)
    df["conversion"] = df.visit * (RNG.random(n) < 0.1)
    return df


def _asos() -> pd.DataFrame:
    rows = []
    for exp in ("aaa111", "bbb222"):
        for metric in (1, 2):
            for k, day in enumerate(np.arange(1, 11)):
                n = 5000 * (k + 1)
                p_c, p_t = 0.2, 0.21
                mc, mt = (p_c, p_t) if metric == 1 else (3.0, 3.1)
                vc, vt = (p_c * (1 - p_c), p_t * (1 - p_t)) if metric == 1 else (9.0, 9.5)
                rows.append(
                    dict(
                        experiment_id=exp,
                        variant_id=1,
                        metric_id=metric,
                        time_since_start=float(day),
                        count_c=float(n),
                        count_t=float(n),
                        mean_c=mc,
                        mean_t=mt,
                        variance_c=vc,
                        variance_t=vt,
                    )
                )
    df = pd.DataFrame(rows)
    # telemetry loss: a cumulative count that falls
    i = df.index[(df.experiment_id == "bbb222") & (df.metric_id == 2) & (df.time_since_start == 6)]
    df.loc[i, "count_t"] = 100.0
    return df


def _build(criteo: pd.DataFrame, asos: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    for schema in ("raw", "staging", "marts"):
        con.execute(f"CREATE SCHEMA {schema}")
    con.register("c_df", criteo)
    con.register("a_df", asos)
    con.execute("CREATE TABLE raw.criteo AS SELECT * FROM c_df")
    con.execute("CREATE TABLE raw.asos AS SELECT * FROM a_df")
    run_sql_dir(con, SQL_DIR / "staging")
    run_sql_dir(con, SQL_DIR / "marts")
    return con


@pytest.fixture(scope="module")
def built():
    crit = _criteo()
    con = _build(crit, _asos())
    return con, crit


def test_all_data_tests_pass_on_clean_data(built):
    con, _ = built
    assert all(v == 0 for v in run_data_tests(con).values())


def test_feature_bins_keep_ties_together_and_match_python(built):
    con, crit = built
    fb = con.execute("SELECT * FROM marts.criteo_feature_bins").df()
    for f in ("f0", "f1"):
        sql = fb[fb.feature == f].groupby("bin").n.sum().values
        py = np.bincount(quantile_bins(crit[f].values))[1:]
        assert np.array_equal(sql, py)
    # f1 is 90% one value: it cannot have five bins, and its tied value sits in a single bin
    f1 = fb[fb.feature == "f1"]
    assert f1.bin.max() < 5
    assert (f1.x_min.le(10.0) & f1.x_max.ge(10.0)).groupby(f1.bin).any().sum() == 1


def test_asos_statistics_and_flags(built):
    con, _ = built
    s = con.execute("SELECT * FROM marts.asos_snapshots").df()
    r = s[(s.metric_id == 2)].iloc[0]
    assert r.z == pytest.approx(0.1 / np.sqrt(9.5 / r.n_t + 9.0 / r.n_c))
    assert r.rel_lift == pytest.approx(0.1 / 3.0)
    stg = con.execute("SELECT * FROM staging.asos").df()
    assert stg.count_decreased.sum() == 1
    # the snapshot after telemetry loss is excluded from the analysis mart
    bad = s[(s.treatment_key == "bbb222-1") & (s.metric_id == 2)]
    assert 6.0 not in bad.days.values
    assert s.groupby(["treatment_key", "metric_id"]).info_frac.max().eq(1).all()


def test_data_test_catches_exposed_control_users():
    crit = _criteo(500)
    crit.loc[crit.index[crit.treatment == 0][:3], "exposure"] = 1
    con = _build(crit, _asos())
    with pytest.raises(DataTestError, match="no_exposure_in_control"):
        run_data_tests(con)


def test_data_test_catches_conversion_without_visit():
    crit = _criteo(500)
    i = crit.index[crit.visit == 0][0]
    crit.loc[i, "conversion"] = 1
    con = _build(crit, _asos())
    with pytest.raises(DataTestError, match="conversion_implies_visit"):
        run_data_tests(con)
