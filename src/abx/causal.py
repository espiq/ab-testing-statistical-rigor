"""Causal estimators for an imperfectly randomised experiment with non-compliance.

* **Balance diagnostics**: a classifier two-sample test (C2ST): if pre-treatment
  features predict the arm better than chance (out-of-fold AUC > 0.5), assignment was not
  independent of the features.
* **Doubly robust AIPW** with cross-fitting (Robins, Rotnitzky & Zhao 1994; Chernozhukov
  et al. 2018). Consistent if either the propensity or the outcome model is right; with
  cross-fitting, flexible ML nuisance models do not bias the standard errors.
* **CACE / LATE** under one-sided non-compliance (Bloom 1984; Angrist, Imbens & Rubin
  1996): effect of the ad on users who would actually see it = ITT_Y / ITT_D.
* **Heterogeneity**: GATES and the best linear predictor (BLP) test (Chernozhukov,
  Demirer, Duflo & Fernandez-Val 2018) on out-of-fold CATE predictions.

Every estimate is a mean of per-user scores, so standard errors come from influence
functions: se = sd(score) / sqrt(n). Ratios use the delta method on the scores.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

log = logging.getLogger(__name__)
Z975 = float(stats.norm.ppf(0.975))


def _fit_predict_proba(x_tr, y_tr, x_te, seed: int) -> np.ndarray:
    if y_tr.min() == y_tr.max():  # e.g. exposure in control is always 0
        return np.full(x_te.shape[0], float(y_tr[0]))
    model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.08,
        max_leaf_nodes=31,
        min_samples_leaf=200,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=seed,
    )
    model.fit(x_tr, y_tr)
    return model.predict_proba(x_te)[:, 1]


def crossfit_nuisances(
    x: np.ndarray,
    t: np.ndarray,
    outcomes: dict[str, np.ndarray],
    n_folds: int = 3,
    train_rows: int = 2_000_000,
    clip: tuple[float, float] = (0.01, 0.99),
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Out-of-fold propensity e(x) and outcome models mu_1(x), mu_0(x) for each outcome.

    Each fold is predicted by models trained on (a random sample of) the other folds, so
    no user's own outcome is ever used to predict it.
    """
    rng = np.random.default_rng(seed)
    n = t.size
    fold = rng.integers(0, n_folds, n).astype(np.int8)
    out: dict[str, np.ndarray] = {"fold": fold, "e": np.empty(n)}
    for name in outcomes:
        out[f"mu1_{name}"] = np.empty(n)
        out[f"mu0_{name}"] = np.empty(n)
    for k in range(n_folds):
        test = np.flatnonzero(fold == k)
        train = np.flatnonzero(fold != k)
        if train.size > train_rows:
            train = np.sort(rng.choice(train, train_rows, replace=False))
        xtr, ttr, xte = x[train], t[train], x[test]
        log.info(
            "fold %d: propensity (train %s, predict %s)", k, f"{train.size:,}", f"{test.size:,}"
        )
        out["e"][test] = _fit_predict_proba(xtr, ttr, xte, seed + k)
        for name, y in outcomes.items():
            ytr = y[train]
            log.info("fold %d: outcome models for %s", k, name)
            out[f"mu1_{name}"][test] = _fit_predict_proba(xtr[ttr == 1], ytr[ttr == 1], xte, seed)
            out[f"mu0_{name}"][test] = _fit_predict_proba(xtr[ttr == 0], ytr[ttr == 0], xte, seed)
    out["e"] = np.clip(out["e"], *clip)
    return out


# ----------------------------------------------------------------- scores
def aipw_scores(t, y, e, mu1, mu0) -> tuple[np.ndarray, np.ndarray]:
    """Per-user AIPW scores for E[Y(1)] and E[Y(0)]. Their difference scores the ATE."""
    psi1 = mu1 + t * (y - mu1) / e
    psi0 = mu0 + (1 - t) * (y - mu0) / (1 - e)
    return psi1, psi0


def mean_se(score: np.ndarray) -> tuple[float, float]:
    return float(score.mean()), float(score.std(ddof=1) / np.sqrt(score.size))


def summarise(name: str, est: float, se: float) -> dict:
    z = est / se
    return {
        "method": name,
        "estimate": est,
        "se": se,
        "ci_low": est - Z975 * se,
        "ci_high": est + Z975 * se,
        "p_value": float(2 * stats.norm.sf(abs(z))),
    }


def ratio_of_scores(num: np.ndarray, den: np.ndarray) -> tuple[float, float]:
    """Estimate mean(num)/mean(den) and its delta-method SE from per-unit scores."""
    m_num, m_den = num.mean(), den.mean()
    r = m_num / m_den
    infl = (num - r * den) / m_den
    return float(r), float(infl.std(ddof=1) / np.sqrt(num.size))


def ate_estimators(t, y, e, mu1, mu0) -> list[dict]:
    """Naive difference, Hajek IPW, outcome regression and AIPW for one outcome."""
    t = t.astype(float)
    n = t.size
    res = []
    d_naive = y[t == 1].mean() - y[t == 0].mean()
    se_naive = np.sqrt(
        y[t == 1].var(ddof=1) / (t == 1).sum() + y[t == 0].var(ddof=1) / (t == 0).sum()
    )
    res.append(summarise("Difference in means", d_naive, se_naive))

    # Hajek IPW: normalised weights, scored through its influence function
    w1, w0 = t / e, (1 - t) / (1 - e)
    m1, m0 = np.sum(w1 * y) / w1.sum(), np.sum(w0 * y) / w0.sum()
    infl = w1 * (y - m1) / w1.mean() - w0 * (y - m0) / w0.mean()
    res.append(summarise("IPW (Hajek)", m1 - m0, infl.std(ddof=1) / np.sqrt(n)))

    res.append(summarise("Outcome regression", *_or_se(mu1 - mu0, t, y, mu1, mu0, e)))
    psi1, psi0 = aipw_scores(t, y, e, mu1, mu0)
    res.append(summarise("AIPW (doubly robust)", *mean_se(psi1 - psi0)))
    return res


def _or_se(tau, t, y, mu1, mu0, e):
    # Plug-in regression estimate; the AIPW influence function gives an honest SE for it.
    psi1, psi0 = aipw_scores(t, y, e, mu1, mu0)
    return float(tau.mean()), float((psi1 - psi0).std(ddof=1) / np.sqrt(t.size))


def relative_lift_aipw(psi1: np.ndarray, psi0: np.ndarray) -> tuple[float, float]:
    """theta1/theta0 - 1 with the delta-method SE from the AIPW scores."""
    r, se = ratio_of_scores(psi1, psi0)
    return r - 1, se


# ----------------------------------------------------------------- non-compliance
def wald_iv(itt_y: float, se_y: float, itt_d: float, se_d: float, cov_yd: float = 0.0):
    """CACE = ITT_Y / ITT_D with a delta-method SE."""
    cace = itt_y / itt_d
    var = (se_y**2 - 2 * cace * cov_yd + cace**2 * se_d**2) / itt_d**2
    return cace, float(np.sqrt(var))


# ----------------------------------------------------------------- diagnostics
def c2st(e_oof: np.ndarray, t: np.ndarray) -> dict:
    """Classifier two-sample test from out-of-fold propensities.

    Under H0 (assignment independent of x) the AUC is ~ N(0.5, (n1 + n0 + 1) / (12 n1 n0)),
    the null distribution of the Mann-Whitney statistic.
    """
    auc = float(roc_auc_score(t, e_oof))
    n1, n0 = int(t.sum()), int(t.size - t.sum())
    se0 = np.sqrt((n1 + n0 + 1) / (12 * n1 * n0))
    z = (auc - 0.5) / se0
    return {"auc": auc, "se_null": float(se0), "z": float(z), "p_value": float(stats.norm.sf(z))}


def blp_test(score: np.ndarray, tau_hat: np.ndarray) -> dict:
    """Best linear predictor of the CATE: regress the AIPW score on [1, tau_hat - mean].

    beta1 estimates the ATE; beta2 = 1 if tau_hat is perfectly calibrated and 0 if it
    captures no heterogeneity. A significant beta2 > 0 is evidence of real heterogeneity.
    HC0 standard errors.
    """
    xc = tau_hat - tau_hat.mean()
    x = np.column_stack([np.ones_like(xc), xc])
    xtx_inv = np.linalg.inv(x.T @ x)
    beta = xtx_inv @ (x.T @ score)
    resid = score - x @ beta
    meat = (x * resid[:, None] ** 2).T @ x
    cov = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.diag(cov))
    return {
        "beta_ate": float(beta[0]),
        "se_ate": float(se[0]),
        "beta_het": float(beta[1]),
        "se_het": float(se[1]),
        "p_het": float(stats.norm.sf(beta[1] / se[1])),  # one-sided: H1 beta2 > 0
    }


def gates(score: np.ndarray, tau_hat: np.ndarray, groups: int = 10) -> list[dict]:
    """Group average treatment effects by quantile of the predicted CATE."""
    edges = np.quantile(tau_hat, np.linspace(0, 1, groups + 1))
    g = np.clip(np.searchsorted(edges, tau_hat, side="right") - 1, 0, groups - 1)
    rows = []
    for k in range(groups):
        est, se = mean_se(score[g == k])
        rows.append(
            {
                "group": k + 1,
                "tau_hat_mean": float(tau_hat[g == k].mean()),
                "estimate": est,
                "se": se,
                "n": int((g == k).sum()),
            }
        )
    return rows
