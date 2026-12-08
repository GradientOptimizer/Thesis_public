"""Paired tests of CV AUC between two versions of the same ML model (feature sets or tuning), written out in numpy.

Input: the per-fold AUC differences d_j = AUC_A,j - AUC_B,j over the J outer folds of repeated K-fold CV, where A and
B are the same ML model trained and scored on the same folds (only the feature set or the tuning differs).

Corrected resampled t-test: the fold differences are not independent (training sets overlap), so the variance of
their mean is inflated by the ratio of test to training patients per fold:
    SE = sqrt((1 / J + n_test / n_train) * s^2),  s^2 = sample variance of d,  t with J - 1 df.
All J fold differences enter directly (not averaged per repeat first).

From the same 95% CI, mean(d) +/- t_{0.975, J-1} * SE:
- difference (two-sided, alpha 0.05): different if the CI excludes 0;
- non-inferiority of A to B with margin delta (one-sided, alpha 0.025): H0 mean <= -delta,
  p = P(T > (mean + delta) / SE); passes if the CI lower bound > -delta;
- equivalence (TOST, alpha 0.025 per side): p = max(p of H0 mean <= -delta, p of H0 mean >= +delta);
  passes if the whole CI lies inside (-delta, +delta).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import t as t_dist


def corrected_t(d, n_train: int, n_test: int, delta: float, level: float = 0.95) -> dict:
    """Corrected resampled t-test on the fold differences d (A - B). Returns the mean, corrected SE, CI and p-values."""
    d = np.asarray(d, dtype=float)
    J = len(d)
    if J < 2:
        raise ValueError("need at least two fold differences")
    mean, var = d.mean(), d.var(ddof=1)
    se = np.sqrt((1.0 / J + n_test / n_train) * var)
    df = J - 1
    q = t_dist.ppf(q=1 - (1 - level) / 2, df=df)
    if se == 0:                                   # identical predictions in every fold
        t_diff = 0.0 if mean == 0 else np.sign(mean) * np.inf
        t_ni, t_eq_up = np.inf, np.inf
    else:
        t_diff, t_ni, t_eq_up = mean / se, (mean + delta) / se, (delta - mean) / se
    p_ni = float(t_dist.sf(x=t_ni, df=df))                 # H0: mean <= -delta
    p_upper = float(t_dist.sf(x=t_eq_up, df=df))           # H0: mean >= +delta
    return {"n_folds": J, "mean_difference": float(mean), "sd_difference": float(np.sqrt(var)), "se": float(se),
            "df": df, "ci_low": float(mean - q * se), "ci_high": float(mean + q * se),
            "t": float(t_diff), "p_two_sided": float(2 * t_dist.sf(x=abs(t_diff), df=df)),
            "p_noninferiority": p_ni, "p_equivalence": max(p_ni, p_upper)}


def holm(p) -> np.ndarray:
    """Holm step-down adjusted p-values (family-wise error), in the input order."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted
