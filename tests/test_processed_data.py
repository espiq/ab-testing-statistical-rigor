"""Data contracts on the committed marts in data/processed."""

import pytest

from abx.config import DATA_PROCESSED
from abx.warehouse import read_mart

pytestmark = pytest.mark.skipif(
    not (DATA_PROCESSED / "criteo_cells.parquet").exists(), reason="marts not built"
)


def test_criteo_arms_cover_every_user():
    arms = read_mart("criteo_arms")
    assert set(arms.treatment) == {0, 1}
    assert arms.n.sum() == 13_979_592  # dataset card


def test_criteo_cells_reconcile_with_arms():
    cells, arms = read_mart("criteo_cells"), read_mart("criteo_arms")
    by_arm = cells.groupby("treatment").n.sum()
    assert (by_arm.values == arms.sort_values("treatment").n.values).all()
    assert not ((cells.treatment == 0) & (cells.exposure == 1)).any()


def test_asos_final_is_one_row_per_treatment_metric():
    f = read_mart("asos_final")
    assert not f.duplicated(["treatment_key", "metric_id"]).any()
    assert f.metric_id.isin([1, 2, 3, 4]).all()
    assert (f.se_diff > 0).all()


def test_asos_snapshots_are_ordered_looks():
    s = read_mart("asos_snapshots")
    g = s.sort_values("days").groupby(["treatment_key", "metric_id"])
    assert g.look.apply(lambda v: (v.diff().dropna() == 1).all()).all()
    assert (s.info_frac <= 1 + 1e-12).all()
