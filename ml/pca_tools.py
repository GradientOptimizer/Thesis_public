"""Suitability tests and component-retention rules for PCA, written out in numpy.

All functions take the correlation matrix R of the standardized indicators (p x p) and, where needed, the number of
patients n. Formulas:

- Bartlett's test of sphericity (as psych::cortest.bartlett): chi2 = -(n - 1 - (2p + 5) / 6) * ln|R|,
  df = p(p - 1) / 2; H0: R is the identity (no correlations to compress).
- KMO and MSA (as psych::KMO): partial correlations from Q = R^-1, a_ij = -Q_ij / sqrt(Q_ii Q_jj);
  MSA_j = sum_i r_ij^2 / (sum_i r_ij^2 + sum_i a_ij^2) over i != j; KMO = the same sums over all i != j.
- Parallel analysis (Horn): eigenvalues of the correlation matrices of `n_iter` random normal data sets of the same
  size (n x p); a component is retained while its eigenvalue exceeds the `percentile` of the random eigenvalues of the
  same rank (counting stops at the first that does not).
- Velicer's MAP test: for m = 0, 1, ..., p - 1, partial out the first m principal components (loadings = eigenvector
  x sqrt(eigenvalue)) and average the squared (or fourth-power) off-diagonal partial correlations; the number of
  components is the m with the smallest average (m = 0: no component).
- Tucker's congruence coefficient between two loading vectors a, b: sum(a b) / sqrt(sum(a^2) sum(b^2)).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_dist


def eigen(R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (descending) and eigenvectors (columns, same order) of a symmetric matrix."""
    values, vectors = np.linalg.eigh(R)
    order = np.argsort(values)[::-1]
    return values[order], vectors[:, order]


def bartlett_sphericity(R: np.ndarray, n: int) -> dict:
    p = R.shape[0]
    sign, logdet = np.linalg.slogdet(R)
    stat = -(n - 1 - (2 * p + 5) / 6) * logdet
    df = p * (p - 1) / 2
    return {"chi2": float(stat), "df": int(df), "p_value": float(chi2_dist.sf(stat, df)), "det_R": float(sign * np.exp(logdet))}


def kmo(R: np.ndarray, names: list[str]) -> tuple[float, pd.Series]:
    """Overall KMO and the MSA of each indicator."""
    Q = np.linalg.inv(R)
    d = np.sqrt(np.diag(Q))
    A = -Q / np.outer(d, d)                        # partial correlations (anti-image correlations, sign flipped)
    off = ~np.eye(R.shape[0], dtype=bool)
    r2, a2 = np.where(off, R ** 2, 0.0), np.where(off, A ** 2, 0.0)
    msa = r2.sum(axis=0) / (r2.sum(axis=0) + a2.sum(axis=0))
    overall = r2.sum() / (r2.sum() + a2.sum())
    return float(overall), pd.Series(msa, index=names, name="MSA")


def kmo_band(value: float) -> str:
    """Verbal labels for KMO / MSA on Kaiser's cut-offs (0.9, 0.8, 0.7, 0.6, 0.5), in plain words."""
    for cut, label in ((0.9, "Excellent"), (0.8, "Very Good"), (0.7, "Good"), (0.6, "Fair"), (0.5, "Poor")):
        if value >= cut:
            return label
    return "Unacceptable"


def parallel_analysis(n: int, p: int, observed: np.ndarray, n_iter: int = 1000, percentile: float = 95,
                      seed: int = 69) -> tuple[int, pd.DataFrame]:
    """Horn's parallel analysis with random normal data. Returns (k, table of observed vs random eigenvalues)."""
    rng = np.random.default_rng(seed)
    random_eigs = np.empty((n_iter, p))
    for i in range(n_iter):
        Z = rng.standard_normal((n, p))
        random_eigs[i] = eigen(np.corrcoef(Z, rowvar=False))[0]
    thresh = np.percentile(random_eigs, percentile, axis=0)
    above = observed > thresh
    k = int(np.argmin(above)) if not above.all() else p
    table = pd.DataFrame({"component": np.arange(1, p + 1), "observed": observed,
                          "random_mean": random_eigs.mean(axis=0), f"random_p{int(percentile)}": thresh,
                          "retained": np.arange(1, p + 1) <= k})
    return k, table


def velicer_map(R: np.ndarray) -> tuple[int, int, pd.DataFrame]:
    """Velicer's MAP test. Returns (k with squared partials, k with fourth-power partials, table by m)."""
    p = R.shape[0]
    values, vectors = eigen(R)
    loadings = vectors * np.sqrt(np.clip(values, 0, None))
    off = ~np.eye(p, dtype=bool)
    rows = []
    for m in range(p):
        if m == 0:
            pr = R
        else:
            A = loadings[:, :m]
            partcov = R - A @ A.T
            d = np.sqrt(np.diag(partcov))
            pr = partcov / np.outer(d, d)
        rows.append({"m": m, "avg_sq_partial": float((pr[off] ** 2).mean()),
                     "avg_4th_partial": float((pr[off] ** 4).mean())})
    t = pd.DataFrame(rows)
    return int(t.avg_sq_partial.idxmin()), int(t.avg_4th_partial.idxmin()), t


def tucker_congruence(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(a * b) / np.sqrt(np.sum(a ** 2) * np.sum(b ** 2)))


def vif(R: np.ndarray, names: list[str]) -> pd.Series:
    """Variance inflation factors: the diagonal of R^-1 (VIF_j = 1 / (1 - R2_j), R2_j from regressing indicator j
    on all the others)."""
    return pd.Series(np.diag(np.linalg.inv(R)), index=names, name="VIF")
