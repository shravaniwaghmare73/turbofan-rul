"""Scoring, prediction intervals, a maintenance policy built on them, and drift checks.

* RMSE and the PHM08 score. The score penalises late predictions (predicted RUL above the
  truth: the engine fails before it is pulled) more than early ones:
  s = sum(exp(-d/13) - 1) for d < 0, sum(exp(d/10) - 1) for d >= 0, d = predicted - true.
* Split conformal intervals: residuals on engines held out from training give a band that
  covers the true RUL with probability >= 1 - alpha, if new engines resemble the calibration
  ones. Conformalised quantile regression (Romano et al., 2019) does the same with intervals
  whose width adapts to each engine.
* A maintenance rule: pull an engine when its RUL estimate (or the lower end of its
  interval) falls to a horizon H. Counted against the truth: missed failures (true RUL <= H,
  not pulled) and early pulls (pulled while true RUL > H).
* Drift: per-feature population stability index, and a domain classifier's AUC at telling
  new data from training data (0.5 = indistinguishable).
"""

from __future__ import annotations

import math

import numpy as np


def rmse(pred, true) -> float:
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(true)) ** 2)))


def phm_score(pred, true) -> float:
    d = np.asarray(pred, float) - np.asarray(true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def conformal_quantile(scores, alpha: float) -> float:
    """The ceil((n + 1)(1 - alpha))-th smallest score (inf when n is too small)."""
    s = np.sort(np.asarray(scores, float))
    k = math.ceil((len(s) + 1) * (1 - alpha))
    return float(s[k - 1]) if k <= len(s) else float("inf")


def split_conformal(cal_pred, cal_true, alpha: float) -> float:
    return conformal_quantile(np.abs(np.asarray(cal_true) - np.asarray(cal_pred)), alpha)


def cqr(cal_lo, cal_hi, cal_true, alpha: float) -> float:
    """Correction added to both ends of a quantile-regression interval."""
    y = np.asarray(cal_true)
    return conformal_quantile(np.maximum(np.asarray(cal_lo) - y, y - np.asarray(cal_hi)), alpha)


def coverage(lo, hi, true) -> float:
    t = np.asarray(true)
    return float(np.mean((t >= np.asarray(lo)) & (t <= np.asarray(hi))))


def policy(estimate, true, horizon: float) -> dict:
    """Pull every engine whose estimate is <= horizon; compare with the true remaining life."""
    est, t = np.asarray(estimate, float), np.asarray(true, float)
    pull, due = est <= horizon, t <= horizon
    return {
        "engines": int(len(t)), "due": int(due.sum()), "pulled": int(pull.sum()),
        "missed_failures": int((due & ~pull).sum()), "early_pulls": int((~due & pull).sum()),
        "mean_life_left_when_pulled": round(float(t[pull].mean()), 1) if pull.any() else None,
    }  # fmt: skip


def psi(expected, actual, bins: int = 10) -> float:
    """Population stability index of one feature (quantile bins of the expected sample)."""
    e, a = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e) + 1e-4
    pa = np.histogram(a, edges)[0] / len(a) + 1e-4
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def domain_auc(X_ref: np.ndarray, X_new: np.ndarray, seed: int = 0) -> float:
    """Cross-validated AUC of a classifier separating new rows from reference rows."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_score

    rng = np.random.default_rng(seed)
    n = min(len(X_ref), len(X_new), 5000)
    a = X_ref[rng.choice(len(X_ref), n, replace=False)]
    b = X_new[rng.choice(len(X_new), n, replace=False)]
    X, y = np.vstack([a, b]), np.r_[np.zeros(n), np.ones(n)]
    clf = HistGradientBoostingClassifier(max_iter=100, random_state=seed)
    return float(cross_val_score(clf, X, y, cv=3, scoring="roc_auc").mean())
