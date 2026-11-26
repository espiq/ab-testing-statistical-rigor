"""Bayesian and sequential methods: closed forms, published boundaries and simulated error rates."""

import numpy as np
import pytest
from statsmodels.stats.meta_analysis import combine_effects

from abx import bayes, sequential

RNG = np.random.default_rng(5)


# ----------------------------------------------------------------- Bayes
def test_probability_of_superiority_exact_vs_monte_carlo():
    exact = bayes.prob_superiority_exact(1 + 30, 1 + 170, 1 + 20, 1 + 180)
    mc = bayes.beta_ab_summary(30, 200, 20, 200, rng=RNG)["p_t_better"]
    assert mc == pytest.approx(exact, abs=0.003)


def test_symmetric_data_gives_even_odds_and_equal_losses():
    s = bayes.beta_ab_summary(50, 1000, 50, 1000, rng=RNG)
    assert s["p_t_better"] == pytest.approx(0.5, abs=0.005)
    assert s["loss_ship_t"] == pytest.approx(s["loss_keep_c"], rel=0.05)


def test_hdi_of_normal():
    lo, hi = bayes.hdi(RNG.standard_normal(400_000))
    assert (lo, hi) == pytest.approx((-1.96, 1.96), abs=0.02)


def test_normal_posterior_precision_weighting():
    m, sd = bayes.normal_posterior(est=2.0, se=1.0, prior_mean=0.0, prior_sd=1.0)
    assert m == pytest.approx(1.0) and sd == pytest.approx(np.sqrt(0.5))


def test_dersimonian_laird_matches_statsmodels():
    y = RNG.normal(0.01, 0.02, 40)
    s = RNG.uniform(0.005, 0.02, 40)
    mu, _, tau2 = bayes.dersimonian_laird(y, s)
    res = combine_effects(y, s**2, method_re="dl")
    assert tau2 == pytest.approx(res.tau2, rel=1e-6)
    assert mu == pytest.approx(res.mean_effect_re, rel=1e-6)


def test_hierarchical_shrinks_noisy_units_more():
    y = np.array([0.05, 0.05, -0.02, 0.0, 0.01, 0.03])
    s = np.array([0.001, 0.05, 0.01, 0.01, 0.01, 0.01])
    h = bayes.hierarchical_normal(y, s)
    # same estimate, 50x noisier: pulled much closer to the population mean
    assert h["shrinkage"][1] > 10 * h["shrinkage"][0]
    assert h["theta_mean"][0] == pytest.approx(0.05, abs=1e-3)


def test_spike_and_slab_recovers_share_of_nulls():
    n = 3000
    nonnull = RNG.random(n) < 0.3
    theta = np.where(nonnull, RNG.normal(0, 0.02, n), 0.0)
    s = np.full(n, 0.005)
    fit = bayes.spike_slab_eb(theta + RNG.normal(0, s), s)
    assert fit["pi0"] == pytest.approx(0.7, abs=0.04)
    assert fit["tau"] == pytest.approx(0.02, rel=0.1)


# ----------------------------------------------------------------- sequential
def test_obrien_fleming_matches_published_boundaries():
    # Lan-DeMets O'Brien-Fleming, K = 5 equally spaced, alpha = 0.025 per side
    # (Jennison & Turnbull 2000; gsDesign / rpact): 4.877 3.357 2.680 2.290 2.031
    b = sequential.gs_boundaries(np.arange(1, 6) / 5, 0.05, "obrien_fleming", grid=8001)
    assert b == pytest.approx([4.877, 3.357, 2.680, 2.290, 2.031], abs=0.005)


def test_pocock_spending_boundaries():
    b = sequential.gs_boundaries(np.arange(1, 6) / 5, 0.05, "pocock", grid=8001)
    assert b == pytest.approx([2.438, 2.427, 2.410, 2.397, 2.386], abs=0.005)


def test_single_look_is_fixed_horizon():
    assert sequential.gs_boundaries(np.array([1.0]))[0] == pytest.approx(1.95996, abs=1e-4)


def test_boundaries_need_increasing_information():
    with pytest.raises(ValueError):
        sequential.gs_boundaries(np.array([0.5, 0.5, 1.0]))


def test_spending_controls_type_one_error_and_naive_peeking_does_not():
    sim = sequential.simulate_peeking([10], reps=20_000, rng=RNG, msprt_tau2=10.0)
    assert sim["obrien_fleming"][0] == pytest.approx(0.05, abs=0.006)
    assert sim["pocock"][0] == pytest.approx(0.05, abs=0.006)
    assert sim["naive"][0] > 0.17
    assert sim["msprt"][0] < 0.05


def test_msprt_is_always_valid_under_continuous_monitoring():
    reps, looks = 4000, 500
    n = np.arange(1, looks + 1)
    est = np.cumsum(RNG.standard_normal((reps, looks)), axis=1) / n  # running means
    se = 1 / np.sqrt(n)
    p = np.array([sequential.always_valid_p(e, se, tau2=0.1)[-1] for e in est])
    assert np.mean(p < 0.05) < 0.05


def test_confidence_sequence_is_wider_than_fixed_ci():
    lo, hi = sequential.always_valid_ci(0.0, 0.01, tau2=1e-3)
    assert hi > 1.96 * 0.01
