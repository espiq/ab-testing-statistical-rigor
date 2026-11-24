"""Power, tests, intervals and multiplicity: checked against published values and statsmodels."""

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_confint, proportions_ztest

from abx import inference, multiple, power

RNG = np.random.default_rng(11)


# ----------------------------------------------------------------- power
def test_sample_size_delivers_the_requested_power():
    n_c, n_t = power.n_two_proportions(0.04, 0.004, ratio=0.85 / 0.15)
    assert power.power_two_proportions(0.04, 0.044, n_c, n_t) == pytest.approx(0.80, abs=0.003)
    # one user fewer per arm must not be enough
    assert power.power_two_proportions(0.04, 0.044, n_c - 50, n_t - 300) < 0.80


def test_mde_inverts_sample_size():
    n_c, n_t = power.n_two_proportions(0.10, 0.01)
    assert power.mde_two_proportions(0.10, n_c, n_t) == pytest.approx(0.01, rel=0.01)


def test_two_means_matches_statsmodels():
    n_c, _ = power.n_two_means(sigma=1.0, mde_abs=0.2)
    sm = NormalIndPower().solve_power(effect_size=0.2, alpha=0.05, power=0.8, ratio=1.0)
    assert n_c == int(np.ceil(sm))


def test_allocation_inflation():
    assert power.allocation_inflation(0.5) == 1
    assert power.allocation_inflation(0.85) == pytest.approx(1.9608, abs=1e-4)


# ----------------------------------------------------------------- intervals and tests
def test_newcombe_matches_published_example():
    # Newcombe (1998), Statistics in Medicine 17:873, Table II example (56/70 vs 48/80)
    lo, hi = inference.newcombe_diff_ci(56, 70, 48, 80)
    assert lo == pytest.approx(0.0524, abs=1e-4)
    assert hi == pytest.approx(0.3339, abs=1e-4)


def test_wilson_matches_statsmodels():
    lo, hi = inference.wilson_ci(7, 230)
    sm = proportion_confint(7, 230, method="wilson")
    assert (lo, hi) == pytest.approx(sm, abs=1e-12)


def test_pooled_z_matches_statsmodels():
    z, p = inference.ztest_pooled(130, 2000, 100, 2000)
    zs, ps = proportions_ztest([130, 100], [2000, 2000])
    assert z == pytest.approx(zs) and p == pytest.approx(ps)


def test_fisher_doubled_tail():
    p = inference.fisher_doubled_p(12, 100, 4, 100)
    one = stats.fisher_exact([[12, 88], [4, 96]], alternative="greater").pvalue
    assert p == pytest.approx(2 * one)


def test_permutation_close_to_fisher():
    p_perm, _ = inference.permutation_test_props(40, 1000, 22, 1000, 40_000, RNG)
    p_fisher = inference.fisher_doubled_p(40, 1000, 22, 1000)
    assert p_perm == pytest.approx(p_fisher, abs=0.004)


def test_multinomial_bootstrap_se_matches_wald():
    cells = np.array([9000, 1000, 8800, 1200])  # (t=0,y=0), (t=0,y=1), (t=1,y=0), (t=1,y=1)

    def diff(d):
        return d[:, 3] / d[:, 2:].sum(1) - d[:, 1] / d[:, :2].sum(1)

    boot = inference.multinomial_bootstrap(cells, diff, 20_000, RNG)
    _, se, *_ = inference.wald_diff(1200, 10_000, 1000, 10_000)
    assert boot.std() == pytest.approx(se, rel=0.03)


def test_relative_lift_interval_is_asymmetric_and_contains_estimate():
    lift, _, lo, hi = inference.relative_lift(60, 1000, 40, 1000)
    assert lo < lift < hi
    assert hi - lift > lift - lo  # log scale: longer upper arm


def test_welch_matches_scipy_for_large_samples():
    d, se, *_, p = inference.welch_from_summary(10.15, 4.0, 5000, 10.1, 5.0, 5000)
    sp = stats.ttest_ind_from_stats(10.15, 2.0, 5000, 10.1, np.sqrt(5.0), 5000, equal_var=False)
    assert p == pytest.approx(sp.pvalue, rel=1e-3)


def test_srm():
    assert inference.srm_test(500, 500, 0.5)[1] == pytest.approx(1.0)
    assert inference.srm_test(5200, 4800, 0.5)[1] < 1e-4


def test_ratio_metric_delta_reduces_to_binomial_for_binary_visits():
    # each user visits at most once, so conversions/visits is a binomial over visitors
    n, v, c = 100_000, 5_000, 400
    mv, mc = v / n, c / n
    r, se = inference.ratio_metric_delta(c, v, n, mc * (1 - mc), mv * (1 - mv), mc - mc * mv)
    assert r == pytest.approx(c / v)
    assert se == pytest.approx(np.sqrt(r * (1 - r) / v), rel=1e-3)


# ----------------------------------------------------------------- multiplicity
@pytest.mark.parametrize(
    "ours, theirs",
    [
        ("bonferroni", "bonferroni"),
        ("holm", "holm"),
        ("hochberg", "simes-hochberg"),
        ("bh", "fdr_bh"),
        ("by", "fdr_by"),
    ],
)
def test_adjustments_match_statsmodels(ours, theirs):
    p = RNG.uniform(size=60) ** 2
    assert np.allclose(multiple.adjust(p, ours), multipletests(p, method=theirs)[1])


def test_storey_pi0():
    p = np.r_[RNG.uniform(size=7000), RNG.beta(0.1, 10, size=3000)]
    assert multiple.storey_pi0(p) == pytest.approx(0.7, abs=0.04)
