"""Multiple-comparison corrections, implemented from scratch (and tested against statsmodels).

* Family-wise error rate (FWER): Bonferroni, Holm (step-down), Hochberg (step-up).
* False discovery rate (FDR): Benjamini-Hochberg (independence / PRDS) and
  Benjamini-Yekutieli (any dependence).
* Storey's estimate of the share of true nulls, pi0.

All return adjusted p-values in the original order: reject H_i iff p_adj_i <= alpha.
"""

from __future__ import annotations

import numpy as np


def bonferroni(p) -> np.ndarray:
    p = np.asarray(p, float)
    return np.minimum(1.0, p * p.size)


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    m = p.size
    order = np.argsort(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(1.0, adj)
    return out


def hochberg(p) -> np.ndarray:
    p = np.asarray(p, float)
    m = p.size
    order = np.argsort(p)[::-1]
    adj = np.minimum.accumulate((np.arange(m) + 1) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(1.0, adj)
    return out


def benjamini_hochberg(p) -> np.ndarray:
    p = np.asarray(p, float)
    m = p.size
    order = np.argsort(p)[::-1]
    ranks = m - np.arange(m)  # rank of each p in ascending order
    adj = np.minimum.accumulate(p[order] * m / ranks)
    out = np.empty(m)
    out[order] = np.minimum(1.0, adj)
    return out


def benjamini_yekutieli(p) -> np.ndarray:
    p = np.asarray(p, float)
    c_m = np.sum(1.0 / np.arange(1, p.size + 1))
    return np.minimum(1.0, benjamini_hochberg(p) * c_m)


METHODS = {
    "none": lambda p: np.asarray(p, float),
    "bonferroni": bonferroni,
    "holm": holm,
    "hochberg": hochberg,
    "bh": benjamini_hochberg,
    "by": benjamini_yekutieli,
}


def adjust(p, method: str) -> np.ndarray:
    return METHODS[method](p)


def storey_pi0(p, lam: float = 0.5) -> float:
    """Storey (2002): share of true nulls, from the flat right tail of the p-value histogram."""
    p = np.asarray(p, float)
    return float(min(1.0, np.mean(p > lam) / (1 - lam)))
