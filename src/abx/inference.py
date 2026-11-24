"""Frequentist inference for A/B tests: tests, confidence intervals and validity checks.

Everything is written for sufficient statistics (counts, means, variances), so the same
code serves 14M Criteo users and the aggregated ASOS snapshots, and is vectorised over
simulated replicates. Conventions: index ``t`` = treatment, ``c`` = control; differences
are treatment minus control; tests are two-sided.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats

Z975 = float(stats.norm.ppf(0.975))


@dataclass
class Estimate:
    method: str
    estimate: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float

    def as_dict(self) -> dict:
        return asdict(self)


def _p_from_z(z):
    return 2 * stats.norm.sf(np.abs(z))


# ----------------------------------------------------------------- two proportions
def ztest_pooled(x_t, n_t, x_c, n_c):
    """Classical two-proportion z-test (pooled SE under H0). Returns (z, p)."""
    x_t, x_c = np.asarray(x_t, float), np.asarray(x_c, float)
    p = (x_t + x_c) / (n_t + n_c)
    se = np.sqrt(p * (1 - p) * (1 / n_t + 1 / n_c))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (x_t / n_t - x_c / n_c) / se, 0.0)
    return z, _p_from_z(z)


def wald_diff(x_t, n_t, x_c, n_c, level: float = 0.95):
    """Wald (unpooled) CI and test for p_t - p_c. Returns (diff, se, lo, hi, p)."""
    x_t, x_c = np.asarray(x_t, float), np.asarray(x_c, float)
    pt, pc = x_t / n_t, x_c / n_c
    d = pt - pc
    se = np.sqrt(pt * (1 - pt) / n_t + pc * (1 - pc) / n_c)
    z = stats.norm.ppf(0.5 + level / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(se > 0, _p_from_z(d / se), 1.0)
    return d, se, d - z * se, d + z * se, p


def wilson_ci(x, n, level: float = 0.95):
    """Wilson score interval for one proportion."""
    x = np.asarray(x, float)
    z = stats.norm.ppf(0.5 + level / 2)
    p = x / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def newcombe_diff_ci(x_t, n_t, x_c, n_c, level: float = 0.95):
    """Newcombe (1998) hybrid score interval for p_t - p_c (method 10).

    Good coverage for rare events, where the Wald interval undercovers.
    """
    x_t, x_c = np.asarray(x_t, float), np.asarray(x_c, float)
    pt, pc = x_t / n_t, x_c / n_c
    lt, ut = wilson_ci(x_t, n_t, level)
    lc, uc = wilson_ci(x_c, n_c, level)
    d = pt - pc
    lo = d - np.sqrt((pt - lt) ** 2 + (uc - pc) ** 2)
    hi = d + np.sqrt((ut - pt) ** 2 + (pc - lc) ** 2)
    return lo, hi


def agresti_caffo_ci(x_t, n_t, x_c, n_c, level: float = 0.95):
    """Agresti-Caffo (2000): add one success and one failure to each arm, then Wald."""
    _, _, lo, hi, _ = wald_diff(np.asarray(x_t) + 1, n_t + 2, np.asarray(x_c) + 1, n_c + 2, level)
    return lo, hi


def fisher_doubled_p(x_t, n_t, x_c, n_c):
    """Fisher's exact (conditional) test, two-sided by doubling the smaller tail.

    Conditional on the total number of successes, the successes in the treated arm are
    hypergeometric under H0: this is also the exact permutation distribution.
    """
    x_t, x_c = np.asarray(x_t), np.asarray(x_c)
    k = x_t + x_c
    dist = stats.hypergeom(n_t + n_c, k, n_t)
    lower = dist.cdf(x_t)
    upper = dist.sf(x_t - 1)
    return np.minimum(1.0, 2 * np.minimum(lower, upper))


def relative_lift(x_t, n_t, x_c, n_c, level: float = 0.95):
    """Relative lift p_t / p_c - 1 with a CI from the delta method on the log ratio.

    The log scale makes the sampling distribution more symmetric than the raw ratio, so the
    interval is asymmetric around the point estimate, as it should be.
    Returns (lift, se_log, lo, hi).
    """
    pt, pc = x_t / n_t, x_c / n_c
    se_log = np.sqrt((1 - pt) / x_t + (1 - pc) / x_c)
    z = stats.norm.ppf(0.5 + level / 2)
    log_rr = np.log(pt / pc)
    return pt / pc - 1, se_log, np.exp(log_rr - z * se_log) - 1, np.exp(log_rr + z * se_log) - 1


def permutation_test_props(x_t, n_t, x_c, n_c, reps: int, rng: np.random.Generator):
    """Monte Carlo permutation test of p_t = p_c using |difference| as statistic.

    Relabelling users at random keeps the total successes fixed, so the successes that land
    in the treated arm are hypergeometric: we can draw 10^4 permutations of 14M users exactly
    without ever shuffling them.
    """
    k = x_t + x_c
    sims = rng.hypergeometric(k, n_t + n_c - k, n_t, size=reps)
    diff_obs = abs(x_t / n_t - x_c / n_c)
    diff_sim = np.abs(sims / n_t - (k - sims) / n_c)
    return float((1 + np.sum(diff_sim >= diff_obs - 1e-15)) / (reps + 1)), diff_sim


# ----------------------------------------------------------------- two means
def welch_from_summary(m_t, v_t, n_t, m_c, v_c, n_c, level: float = 0.95):
    """Welch difference in means from summary statistics (large-sample normal reference).

    Returns (diff, se, lo, hi, z, p). Vectorised.
    """
    d = np.asarray(m_t) - np.asarray(m_c)
    se = np.sqrt(np.asarray(v_t) / n_t + np.asarray(v_c) / n_c)
    z = d / se
    q = stats.norm.ppf(0.5 + level / 2)
    return d, se, d - q * se, d + q * se, z, _p_from_z(z)


def ratio_of_means_delta(m_t, v_t, n_t, m_c, v_c, n_c, level: float = 0.95):
    """Relative lift m_t/m_c - 1 with a first-order delta-method SE (independent arms)."""
    lift = m_t / m_c - 1
    se = np.sqrt(v_t / n_t / m_c**2 + m_t**2 * v_c / n_c / m_c**4)
    q = stats.norm.ppf(0.5 + level / 2)
    return lift, se, lift - q * se, lift + q * se


def ratio_metric_delta(sum_y, sum_x, n, var_y, var_x, cov_xy):
    """Delta-method variance of a ratio metric R = sum(Y) / sum(X) within one arm.

    Used when the analysis unit (user) differs from the metric's denominator unit (e.g.
    conversions per visit): treating visits as independent would understate the variance.
    ``var_*``/``cov_xy`` are per-user moments. Returns (R, se).
    """
    mx, my = sum_x / n, sum_y / n
    r = my / mx
    var_r = (var_y - 2 * r * cov_xy + r**2 * var_x) / (n * mx**2)
    return r, np.sqrt(var_r)


# ----------------------------------------------------------------- validity checks
def srm_test(n_t: int, n_c: int, expected_share_t: float):
    """Sample ratio mismatch: chi-square goodness of fit of the arm sizes (1 df)."""
    n = n_t + n_c
    exp = np.array([expected_share_t, 1 - expected_share_t]) * n
    chi2 = float(np.sum((np.array([n_t, n_c]) - exp) ** 2 / exp))
    return chi2, float(stats.chi2.sf(chi2, 1))


def smd(mean_t, var_t, mean_c, var_c):
    """Standardised mean difference with the pooled (average-variance) SD."""
    return (mean_t - mean_c) / np.sqrt((var_t + var_c) / 2)


def multinomial_bootstrap(counts: np.ndarray, stat, reps: int, rng: np.random.Generator):
    """Nonparametric bootstrap for data that live in a finite set of cells.

    Resampling N users with replacement is exactly a multinomial draw of the N users
    over the cells, so the bootstrap of 14M users costs ``reps`` x (#cells) numbers.
    ``stat`` maps a (reps, cells) array of counts to a (reps,) array of statistics.
    """
    counts = np.asarray(counts)
    draws = rng.multinomial(counts.sum(), counts / counts.sum(), size=reps)
    return stat(draws)


def percentile_ci(samples: np.ndarray, level: float = 0.95):
    a = (1 - level) / 2
    return float(np.quantile(samples, a)), float(np.quantile(samples, 1 - a))
