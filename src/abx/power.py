"""Sample size, power and minimum detectable effect (MDE).

Normal-approximation formulas for two independent proportions and two means, with
unequal allocation, plus a Monte Carlo power check for rare events, where the normal
approximation is least trustworthy.

Notation: ``n_c`` control users, ``n_t`` treated users, ``r = n_t / n_c``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import optimize, stats


def _z(q: float) -> float:
    return float(stats.norm.ppf(q))


def n_two_proportions(
    p0: float, mde_abs: float, alpha: float = 0.05, power: float = 0.80, ratio: float = 1.0
) -> tuple[int, int]:
    """Users per arm (n_c, n_t) to detect ``p1 = p0 + mde_abs`` with a two-sided z-test.

    Pooled variance under H0, unpooled under H1 (Fleiss, Levin & Paik 2003, eq. 4.14).
    """
    p1 = p0 + mde_abs
    pbar = (p0 + ratio * p1) / (1 + ratio)
    za, zb = _z(1 - alpha / 2), _z(power)
    num = za * np.sqrt(pbar * (1 - pbar) * (1 + 1 / ratio)) + zb * np.sqrt(
        p0 * (1 - p0) + p1 * (1 - p1) / ratio
    )
    n_c = int(np.ceil((num / mde_abs) ** 2))
    return n_c, int(np.ceil(ratio * n_c))


def power_two_proportions(p0: float, p1: float, n_c: float, n_t: float, alpha: float = 0.05):
    """Power of the two-sided pooled z-test (normal approximation)."""
    d = p1 - p0
    pbar = (n_c * p0 + n_t * p1) / (n_c + n_t)
    se0 = np.sqrt(pbar * (1 - pbar) * (1 / n_c + 1 / n_t))
    se1 = np.sqrt(p0 * (1 - p0) / n_c + p1 * (1 - p1) / n_t)
    za = _z(1 - alpha / 2)
    return stats.norm.cdf((np.abs(d) - za * se0) / se1) + stats.norm.cdf(
        (-np.abs(d) - za * se0) / se1
    )


def mde_two_proportions(
    p0: float, n_c: float, n_t: float, alpha: float = 0.05, power: float = 0.80
) -> float:
    """Smallest absolute uplift detectable with the given power (solved numerically)."""
    hi = min(1 - p0, 1.0) - 1e-12
    return float(
        optimize.brentq(
            lambda d: power_two_proportions(p0, p0 + d, n_c, n_t, alpha) - power, 1e-12, hi
        )
    )


def n_two_means(
    sigma: float, mde_abs: float, alpha: float = 0.05, power: float = 0.80, ratio: float = 1.0
) -> tuple[int, int]:
    """Users per arm for a difference in means with common SD ``sigma``."""
    za, zb = _z(1 - alpha / 2), _z(power)
    n_c = int(np.ceil((za + zb) ** 2 * sigma**2 * (1 + 1 / ratio) / mde_abs**2))
    return n_c, int(np.ceil(ratio * n_c))


def mde_from_se(se: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """MDE of any asymptotically normal estimator with standard error ``se``."""
    return (_z(1 - alpha / 2) + _z(power)) * se


def allocation_inflation(share_t: float) -> float:
    """Sample-size multiplier of an unbalanced split relative to 50/50 (equal variances).

    Var(diff) is proportional to 1/(N s (1 - s)), minimised at s = 0.5.
    """
    return 0.25 / (share_t * (1 - share_t))


def simulate_power(
    p0: float,
    p1: float,
    n_c: int,
    n_t: int,
    test: Callable[[np.ndarray, int, np.ndarray, int], np.ndarray],
    reps: int = 20_000,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> float:
    """Monte Carlo power: share of simulated experiments where ``test`` rejects.

    ``test(x_t, n_t, x_c, n_c)`` must be vectorised over the success counts and return
    two-sided p-values.
    """
    rng = rng or np.random.default_rng()
    x_t = rng.binomial(n_t, p1, reps)
    x_c = rng.binomial(n_c, p0, reps)
    return float(np.mean(test(x_t, n_t, x_c, n_c) < alpha))
