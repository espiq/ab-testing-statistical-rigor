"""Causal estimators on synthetic experiments with a known answer.

The data-generating process mimics Criteo's problem: the treatment share depends on a
feature that also drives the outcome (a stack of tests with different allocations), and
only some treated users are exposed.
"""

import numpy as np
import pytest

from abx import causal

N = 120_000


@pytest.fixture(scope="module")
def experiment():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(N, 3)).astype(np.float32)
    e_true = 1 / (1 + np.exp(-(1.2 + 0.8 * x[:, 0])))  # allocation depends on x0
    t = (rng.random(N) < e_true).astype(np.int8)
    complier = rng.random(N) < 0.3
    d = (t * complier).astype(np.int8)  # one-sided non-compliance
    base = 1 / (1 + np.exp(-(-2.0 + 1.0 * x[:, 0])))  # outcome also depends on x0
    effect = 0.04 + 0.20 * (x[:, 1] > 0)  # heterogeneous: 0.04 or 0.24 for compliers
    p = np.clip(base + d * effect, 0, 1)
    y = (rng.random(N) < p).astype(np.int8)
    lift = np.clip(base + effect, 0, 1) - base  # effect on the probability scale
    true_ate = np.mean(complier * lift)
    true_cace = np.mean(lift[complier])
    nuis = causal.crossfit_nuisances(x, t, {"y": y, "d": d}, n_folds=2, train_rows=N, seed=1)
    return {
        "x": x,
        "t": t.astype(float),
        "d": d.astype(float),
        "y": y.astype(float),
        "ate": true_ate,
        "cace": true_cace,
        "nuis": nuis,
    }


def test_naive_is_biased_and_aipw_is_not(experiment):
    e = experiment
    n = e["nuis"]
    res = {
        r["method"]: r
        for r in causal.ate_estimators(e["t"], e["y"], n["e"], n["mu1_y"], n["mu0_y"])
    }
    naive, aipw = res["Difference in means"], res["AIPW (doubly robust)"]
    assert abs(naive["estimate"] - e["ate"]) > 4 * naive["se"]
    assert abs(aipw["estimate"] - e["ate"]) < 3 * aipw["se"]
    assert abs(res["IPW (Hajek)"]["estimate"] - e["ate"]) < 3 * res["IPW (Hajek)"]["se"]


def test_cace_recovers_complier_effect(experiment):
    e = experiment
    n = e["nuis"]
    y1, y0 = causal.aipw_scores(e["t"], e["y"], n["e"], n["mu1_y"], n["mu0_y"])
    d1, d0 = causal.aipw_scores(e["t"], e["d"], n["e"], n["mu1_d"], n["mu0_d"])
    cace, se = causal.ratio_of_scores(y1 - y0, d1 - d0)
    assert abs(cace - e["cace"]) < 3 * se


def test_blp_detects_real_heterogeneity(experiment):
    e = experiment
    n = e["nuis"]
    y1, y0 = causal.aipw_scores(e["t"], e["y"], n["e"], n["mu1_y"], n["mu0_y"])
    blp = causal.blp_test(y1 - y0, n["mu1_y"] - n["mu0_y"])
    assert blp["p_het"] < 0.01
    assert 0.3 < blp["beta_het"] < 1.7


def test_c2st_flags_dependent_assignment_only(experiment):
    e = experiment
    assert causal.c2st(e["nuis"]["e"], e["t"])["p_value"] < 1e-6
    rng = np.random.default_rng(0)
    t_random = rng.permutation(e["t"])
    assert causal.c2st(e["nuis"]["e"], t_random)["p_value"] > 0.001


def test_wald_iv_delta_method():
    cace, se = causal.wald_iv(0.01, 0.001, 0.04, 0.0005)
    assert cace == pytest.approx(0.25)
    assert se == pytest.approx(np.sqrt(0.001**2 + 0.25**2 * 0.0005**2) / 0.04)
