"""Sequential testing: why peeking breaks fixed-horizon tests, and two fixes.

1. **Group-sequential designs** with Lan-DeMets alpha-spending (O'Brien-Fleming or
   Pocock type). Boundaries are computed exactly, by recursive numerical integration of
   the Brownian motion that the cumulative z-statistic follows (Armitage, McPherson &
   Rowe 1969; Jennison & Turnbull 2000, ch. 19), for any set of information fractions.
2. **mSPRT** (Johari, Pekelis & Walsh 2017; Robbins 1970): a normal-mixture likelihood
   ratio gives *always-valid* p-values, so one may look after every user and stop at any
   time without inflating the type I error.

Plus Monte Carlo of naive peeking to show how the false-positive rate grows with looks.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize, signal, stats


# ----------------------------------------------------------------- alpha spending
def spend_obrien_fleming(t, alpha: float = 0.05):
    """Lan-DeMets O'Brien-Fleming-type spending, alpha/2 per side (gsDesign/rpact convention)."""
    t = np.asarray(t, float)
    return 2 * (2 - 2 * stats.norm.cdf(stats.norm.ppf(1 - alpha / 4) / np.sqrt(t)))


def spend_pocock(t, alpha: float = 0.05):
    """Lan-DeMets Pocock-type spending."""
    t = np.asarray(t, float)
    return alpha * np.log(1 + (np.e - 1) * t)


SPENDING = {"obrien_fleming": spend_obrien_fleming, "pocock": spend_pocock}


def gs_boundaries(
    info: np.ndarray, alpha: float = 0.05, spending: str = "obrien_fleming", grid: int = 4001
) -> np.ndarray:
    """Two-sided symmetric z-boundaries c_k for looks at information fractions ``info``.

    Works on the score scale S(t) = Z(t) sqrt(t), a standard Brownian motion under H0.
    The sub-density of S at look k on the continuation region is propagated with a
    Gaussian convolution; c_k solves P(first crossing at k) = alpha(t_k) - alpha(t_{k-1}).
    """
    info = np.asarray(info, float)
    if np.any(np.diff(info) <= 0) or info[0] <= 0:
        raise ValueError("information fractions must be positive and strictly increasing")
    spent = np.diff(np.concatenate([[0.0], SPENDING[spending](info, alpha)]))
    half = 8.0 * np.sqrt(info[-1])
    s = np.linspace(-half, half, grid)
    ds = s[1] - s[0]
    bounds = np.empty(info.size)
    dens = None
    t_prev = 0.0
    for k, (t, a_k) in enumerate(zip(info, spent)):
        sd = np.sqrt(t - t_prev)
        if dens is None:
            dens = stats.norm.pdf(s, scale=sd)
        else:
            offsets = np.arange(-(grid - 1), grid) * ds
            kernel = stats.norm.pdf(offsets, scale=sd) * ds
            # full convolution; element grid-1+i is the new density at s[i]
            dens = signal.fftconvolve(dens, kernel)[grid - 1 : 2 * grid - 1].clip(min=0)

        def cross(c, dens=dens, t=t):
            return np.sum(dens[np.abs(s) >= c * np.sqrt(t)]) * ds

        if a_k <= 1e-15 or cross(7.9) > a_k:
            c_k = 8.0
        else:
            c_k = optimize.brentq(lambda c, cross=cross, a_k=a_k: cross(c) - a_k, 1e-6, 7.9)
        bounds[k] = c_k
        dens = np.where(np.abs(s) < c_k * np.sqrt(t), dens, 0.0)
        t_prev = t
    return bounds


# ----------------------------------------------------------------- mSPRT
def msprt_lambda(diff, se, tau2: float):
    """Normal-mixture likelihood ratio for H0: delta = 0, mixing delta ~ N(0, tau2).

    With an estimate ``diff`` of variance ``se**2`` (Johari et al. 2017, eq. 11):
    Lambda = sqrt(V / (V + tau2)) exp(tau2 diff^2 / (2 V (V + tau2))).
    """
    v = np.asarray(se, float) ** 2
    d = np.asarray(diff, float)
    log_l = 0.5 * np.log(v / (v + tau2)) + tau2 * d**2 / (2 * v * (v + tau2))
    return np.exp(np.minimum(log_l, 700))


def always_valid_p(diff, se, tau2: float) -> np.ndarray:
    """Sequence of always-valid p-values p_n = min(p_{n-1}, 1 / Lambda_n)."""
    lam = msprt_lambda(diff, se, tau2)
    return np.minimum.accumulate(np.minimum(1.0, 1.0 / lam))


def always_valid_ci(diff, se, tau2: float, alpha: float = 0.05):
    """Confidence sequence: the set of delta0 with Lambda(diff - delta0) < 1/alpha.

    Solving for delta0 gives a half-width that shrinks like sqrt(log n / n), so it is wider
    than a fixed-horizon CI at any single look: that is the price of looking freely.
    """
    v = np.asarray(se, float) ** 2
    half = np.sqrt((2 * v * (v + tau2) / tau2) * (np.log(1 / alpha) - 0.5 * np.log(v / (v + tau2))))
    d = np.asarray(diff, float)
    return d - half, d + half


# ----------------------------------------------------------------- simulation
def simulate_peeking(
    n_looks_list, reps: int = 20_000, alpha: float = 0.05, rng=None, msprt_tau2: float = 1.0
) -> dict:
    """False-positive rate under H0 when checking a z-test at K equally spaced looks.

    For each K: naive (|Z| > 1.96 at any look), O'Brien-Fleming and Pocock spending, and
    mSPRT on a unit-variance-per-look stream (tau2 in those units).
    """
    rng = rng or np.random.default_rng()
    z_crit = stats.norm.ppf(1 - alpha / 2)
    out = {"looks": [], "naive": [], "obrien_fleming": [], "pocock": [], "msprt": []}
    for k in n_looks_list:
        t = np.arange(1, k + 1) / k
        incr = rng.standard_normal((reps, k)) * np.sqrt(1 / k)
        s = np.cumsum(incr, axis=1)  # Brownian motion at t
        z = s / np.sqrt(t)
        out["looks"].append(k)
        out["naive"].append(float(np.mean(np.any(np.abs(z) > z_crit, axis=1))))
        for name in ("obrien_fleming", "pocock"):
            b = gs_boundaries(t, alpha, name, grid=2001)
            out[name].append(float(np.mean(np.any(np.abs(z) > b, axis=1))))
        # diff estimate at t is S/t with variance 1/t (unit information at t = 1)
        lam = msprt_lambda(s / t, np.sqrt(1 / t), msprt_tau2)
        out["msprt"].append(float(np.mean(np.any(lam >= 1 / alpha, axis=1))))
    return out
