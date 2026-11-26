"""Bayesian A/B testing.

* Beta-Binomial model for conversion-type metrics: posterior of each arm, probability of
  superiority (exact for small counts, Monte Carlo otherwise), credible intervals, the
  expected loss decision rule (Stucchio 2015) and a region of practical equivalence (ROPE).
* Normal-normal model for any asymptotically normal estimate (e.g. a doubly robust
  effect), with a sceptical prior.
* Hierarchical normal model for a programme of experiments: DerSimonian-Laird and a
  full Bayesian treatment with a grid posterior over the between-experiment SD tau
  (Gelman et al., BDA3 section 5.4), giving partial pooling ("shrinkage") of every effect.
"""

from __future__ import annotations

import numpy as np
from scipy import special, stats


# ----------------------------------------------------------------- Beta-Binomial
def beta_posterior(x: int, n: int, prior: tuple[float, float] = (1.0, 1.0)):
    return prior[0] + x, prior[1] + n - x


def prob_superiority_exact(a_t: int, b_t: float, a_c: float, b_c: float) -> float:
    """P(p_t > p_c) for independent Beta posteriors; exact when ``a_t`` is an integer.

    Closed form (Miller 2015): sum_{i<a_t} B(a_c+i, b_c+b_t) / ((b_t+i) B(1+i, b_t) B(a_c, b_c)).
    Cost grows with a_t, so it is used to validate the Monte Carlo version.
    """
    i = np.arange(int(a_t))
    log_terms = (
        special.betaln(a_c + i, b_c + b_t)
        - np.log(b_t + i)
        - special.betaln(1 + i, b_t)
        - special.betaln(a_c, b_c)
    )
    return float(np.exp(special.logsumexp(log_terms)))


def hdi(samples: np.ndarray, mass: float = 0.95) -> tuple[float, float]:
    """Highest-density interval of a unimodal sample."""
    s = np.sort(samples)
    k = int(np.floor(mass * s.size))
    widths = s[k:] - s[: s.size - k]
    i = int(np.argmin(widths))
    return float(s[i]), float(s[i + k])


def beta_ab_summary(
    x_t: int,
    n_t: int,
    x_c: int,
    n_c: int,
    prior: tuple[float, float] = (1.0, 1.0),
    prior_c: tuple[float, float] | None = None,
    draws: int = 400_000,
    rope: float = 0.01,
    rng: np.random.Generator | None = None,
) -> dict:
    """Posterior summary of a two-arm conversion test.

    Expected loss of shipping the treatment = E[max(p_c - p_t, 0)]: the conversion rate we
    expect to give up if we ship it and are wrong. Ship when it falls below a threshold
    of caring (a decision rule, not a significance test).
    """
    rng = rng or np.random.default_rng()
    a_t, b_t = beta_posterior(x_t, n_t, prior)
    a_c, b_c = beta_posterior(x_c, n_c, prior_c or prior)
    pt = rng.beta(a_t, b_t, draws)
    pc = rng.beta(a_c, b_c, draws)
    diff = pt - pc
    lift = pt / pc - 1
    return {
        "post_mean_t": a_t / (a_t + b_t),
        "post_mean_c": a_c / (a_c + b_c),
        "p_t_better": float(np.mean(diff > 0)),
        "diff_mean": float(diff.mean()),
        "diff_ci": tuple(np.quantile(diff, [0.025, 0.975])),
        "lift_median": float(np.median(lift)),
        "lift_ci": tuple(np.quantile(lift, [0.025, 0.975])),
        "lift_hdi": hdi(lift),
        "p_lift_in_rope": float(np.mean(np.abs(lift) < rope)),
        "p_lift_above_rope": float(np.mean(lift > rope)),
        "loss_ship_t": float(np.mean(np.maximum(pc - pt, 0))),
        "loss_keep_c": float(np.mean(np.maximum(pt - pc, 0))),
        "_lift_draws": lift,
    }


# ----------------------------------------------------------------- normal-normal
def normal_posterior(est: float, se: float, prior_mean: float, prior_sd: float):
    """Conjugate update of a N(prior_mean, prior_sd^2) prior with a N(est, se^2) likelihood."""
    w = prior_sd**-2 / (prior_sd**-2 + se**-2)
    mean = w * prior_mean + (1 - w) * est
    sd = (prior_sd**-2 + se**-2) ** -0.5
    return mean, sd


# ----------------------------------------------------------------- hierarchical
def dersimonian_laird(y, s) -> tuple[float, float, float]:
    """Random-effects meta-analysis. Returns (mu, se_mu, tau^2)."""
    y, s = np.asarray(y, float), np.asarray(s, float)
    w = 1 / s**2
    mu_fe = np.sum(w * y) / np.sum(w)
    q = np.sum(w * (y - mu_fe) ** 2)
    c = np.sum(w) - np.sum(w**2) / np.sum(w)
    tau2 = max(0.0, (q - (y.size - 1)) / c)
    w_re = 1 / (s**2 + tau2)
    mu = np.sum(w_re * y) / np.sum(w_re)
    return float(mu), float(np.sqrt(1 / np.sum(w_re))), float(tau2)


def hierarchical_normal(y, s, tau_grid: np.ndarray | None = None, tau_scale: float | None = None):
    """Full Bayes for y_i ~ N(theta_i, s_i^2), theta_i ~ N(mu, tau^2).

    Flat prior on mu, half-Cauchy(0, tau_scale) prior on tau, evaluated on a grid
    (BDA3 eqs. 5.17-5.21). Returns the tau posterior and, for every unit, the posterior
    mean, SD and P(theta_i > 0) of its true effect, integrated over tau.
    """
    y, s = np.asarray(y, float), np.asarray(s, float)
    spread = float(np.std(y))
    tau_scale = tau_scale or spread
    if tau_grid is None:
        tau_grid = np.linspace(1e-6, 4 * spread, 800)
    log_post = np.empty(tau_grid.size)
    mu_hat = np.empty(tau_grid.size)
    v_mu = np.empty(tau_grid.size)
    for j, tau in enumerate(tau_grid):
        w = 1 / (s**2 + tau**2)
        v_mu[j] = 1 / w.sum()
        mu_hat[j] = v_mu[j] * np.sum(w * y)
        log_post[j] = (
            np.log(stats.halfcauchy.pdf(tau, scale=tau_scale))
            + 0.5 * np.log(v_mu[j])
            + np.sum(0.5 * np.log(w) - 0.5 * w * (y - mu_hat[j]) ** 2)
        )
    p_tau = np.exp(log_post - log_post.max())
    p_tau /= p_tau.sum()

    # theta_i | tau, y ~ N(shrunk mean, V); combine over the tau grid as a mixture
    prec_y = 1 / s[None, :] ** 2
    prec_t = 1 / tau_grid[:, None] ** 2
    shrink = prec_t / (prec_y + prec_t)  # B_i(tau): weight on the population mean
    m = (1 - shrink) * y[None, :] + shrink * mu_hat[:, None]
    v = 1 / (prec_y + prec_t) + shrink**2 * v_mu[:, None]
    post_mean = p_tau @ m
    post_var = p_tau @ (v + m**2) - post_mean**2
    p_pos = p_tau @ stats.norm.sf(0, loc=m, scale=np.sqrt(v))
    return {
        "tau_grid": tau_grid,
        "tau_post": p_tau,
        "tau_mean": float(p_tau @ tau_grid),
        "tau_ci": _grid_quantiles(tau_grid, p_tau, [0.025, 0.975]),
        "mu_mean": float(p_tau @ mu_hat),
        "mu_sd": float(np.sqrt(p_tau @ (v_mu + mu_hat**2) - (p_tau @ mu_hat) ** 2)),
        "theta_mean": post_mean,
        "theta_sd": np.sqrt(post_var),
        "p_positive": p_pos,
        "shrinkage": p_tau @ shrink,
    }


def _grid_quantiles(grid, prob, qs):
    cdf = np.cumsum(prob)
    return tuple(float(np.interp(q, cdf, grid)) for q in qs)


def spike_slab_eb(y, s) -> dict:
    """Empirical Bayes with a spike-and-slab prior: theta_i = 0 w.p. pi0, else N(0, tau^2).

    Most product changes do nothing; a normal prior cannot say that, so it under-shrinks
    the many near-zero estimates. (pi0, tau) are fitted by maximum marginal likelihood.
    Returns the fit and, per unit, P(non-null | y) and the posterior mean.
    """
    y, s = np.asarray(y, float), np.asarray(s, float)

    def components(pi0, tau):
        null = stats.norm.pdf(y, 0, s)
        slab = stats.norm.pdf(y, 0, np.sqrt(s**2 + tau**2))
        return pi0 * null, (1 - pi0) * slab

    def nll(par):
        pi0 = special.expit(par[0])
        tau = np.exp(par[1])
        a, b = components(pi0, tau)
        return -np.sum(np.log(a + b + 1e-300))

    from scipy import optimize

    best = min(
        (
            optimize.minimize(nll, [special.logit(p0), np.log(t0)], method="Nelder-Mead")
            for p0 in (0.3, 0.6, 0.9)
            for t0 in (np.std(y) / 2, np.std(y), 2 * np.std(y))
        ),
        key=lambda r: r.fun,
    )
    pi0, tau = float(special.expit(best.x[0])), float(np.exp(best.x[1]))
    a, b = components(pi0, tau)
    p_nonnull = b / (a + b)
    post_mean = p_nonnull * y * tau**2 / (tau**2 + s**2)
    return {
        "pi0": pi0,
        "tau": tau,
        "loglik": -float(best.fun),
        "p_nonnull": p_nonnull,
        "post_mean": post_mean,
    }
