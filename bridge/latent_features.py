"""Factor scores and Latent-class posterior probabilities as scikit-learn transformers.

fit()       standardizes the model's indicators with the training data's own means and SDs
            (standardize=True; the equal-loading constraints assume a common standardized scale),
            writes them to a temporary CSV, calls an R script (fit_cfa.R or fit_fmm.R) through
            Rscript and reads the fitted parameters back from JSON. Only the model's indicators are
            written; the outcome y is never passed to R.
transform() uses only the stored means/SDs and parameters with numpy/scipy, so prediction needs no R
            (save with to_json(), reload with from_json()). With passthrough=True it returns a
            DataFrame: the latent columns followed by the indicators the factor model does not use.

Formulas (verified in FMM_R_M3_M4 / FMM_R_M41_M42, section 8, and ML_bridge_v1):
  CFA:  Sigma = L Psi L' + Theta;  Factor scores = Psi L' Sigma^-1 (x - nu)
  FMM:  mu_k = nu + L alpha_k;  Sigma_k = L Psi_k L' + Theta
        z_ik  = w_k N(x_i; mu_k, Sigma_k) / sum_j w_j N(x_i; mu_j, Sigma_j)
        Factor scores = sum_k z_ik [alpha_k + Psi_k L' Sigma_k^-1 (x_i - mu_k)]
        Output: the Factor scores plus ONE posterior, p_class2 (class 2 = the narrower class);
        with K = 2 the other posterior is 1 - p_class2. If the fit fell back to K = 1, p_class2 = 0.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

BRIDGE_DIR = Path(__file__).resolve().parent
SPEC_PATH = BRIDGE_DIR / "model_specs.json"
DEFAULT_RSCRIPT = r"C:\Program Files\R\R-4.6.1\bin\Rscript.exe"   # the R used for the thesis results


def find_rscript() -> str | None:
    """Rscript to use: $RSCRIPT if set, else DEFAULT_RSCRIPT if it exists, else Rscript on the PATH.

    DEFAULT_RSCRIPT comes before the PATH so that installing another R version never switches the bridge silently.
    """
    for candidate in (os.environ.get("RSCRIPT"),
                      DEFAULT_RSCRIPT if Path(DEFAULT_RSCRIPT).is_file() else None,
                      shutil.which("Rscript")):
        if candidate:
            return candidate
    return None


RSCRIPT = find_rscript()   # None if R is not found; only fit() needs R, transform() does not


def load_specs() -> dict:
    with open(SPEC_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def spec_hash() -> str:
    """SHA-256 of model_specs.json: detects saved parameters fitted under a different specification."""
    return hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest()


def run_r(script: str, model: str, X: pd.DataFrame, extra_args: dict | None = None,
          keep_dir: str | None = None, timeout: float | None = 1800) -> dict:
    """Write X (the model's indicators only) to a temporary CSV, run the R script, return its JSON.

    keep_dir: if given, the CSV and JSON are written there instead of a deleted temporary folder
    (used only to inspect what R received). timeout: seconds before the R call is aborted.
    The result gains `bridge_meta` with the specification hash and a hash of the data R received.
    """
    if RSCRIPT is None:
        raise RuntimeError("Rscript not found: set the RSCRIPT environment variable to the full path of "
                           "Rscript, or add R's bin folder to the PATH.")
    indicators = load_specs()["models"][model]["indicators"]
    data = X[indicators]
    tmp = tempfile.TemporaryDirectory() if keep_dir is None else None
    folder = Path(keep_dir if keep_dir is not None else tmp.name)
    try:
        csv_path, out_path = folder / "fold.csv", folder / "params.json"
        data.to_csv(csv_path, index=False, float_format="%.17g")
        cmd = [RSCRIPT, str(BRIDGE_DIR / script), "--model", model,
               "--data", str(csv_path), "--out", str(out_path)]
        for key, value in (extra_args or {}).items():
            cmd += [f"--{key}", str(value)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as err:
            raise RuntimeError(f"{script} for {model} exceeded the timeout of {timeout} s") from err
        result = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
        if proc.returncode != 0 or result.get("status") != "ok":
            raise RuntimeError(f"{script} failed for {model}: {result.get('message', '')}\n"
                               f"R stderr (last lines):\n{proc.stderr[-2000:]}")
        result["bridge_meta"] = {"spec_sha256": spec_hash(),
                                 "data_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest()}
        return result
    finally:
        if tmp is not None:
            tmp.cleanup()


def _as_frame(X, indicators: list[str]) -> pd.DataFrame:
    """Accept a DataFrame (columns selected by name) or an array already in the model's order."""
    if isinstance(X, pd.DataFrame):
        missing = [c for c in indicators if c not in X.columns]
        if missing:
            raise ValueError(f"input lacks indicators {missing}")
        return X[indicators].astype(float)
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != len(indicators):
        raise ValueError(f"array input must have the model's {len(indicators)} indicators as columns")
    return pd.DataFrame(X, columns=indicators)


class _LatentBase(BaseEstimator, TransformerMixin):
    """Shared fitting, standardization, quality checks, passthrough output and JSON storage.

    standardize: standardize the indicators with the training data's means and SDs (ddof = 1) before
                 the R fit, and apply the same to new data (default; required for equal loadings).
                 False only for data already standardized (the notebook-replication checks).
    passthrough: transform returns a DataFrame of the latent columns followed by the other
                 indicators of `all_indicators` (unchanged), with the input's index.
    strict:      raise if the R fit is not converged/admissible (CFA) or fell back to K = 1 (FMM);
                 otherwise the problem is recorded in `diagnostics_["issues"]` and a warning is shown.
    timeout:     seconds allowed for the R call.
    """
    script = ""
    prefix = ""

    # ------------------------------------------------------------ helpers
    def _indicators(self) -> list[str]:
        return load_specs()["models"][self.model]["indicators"]

    def _passthrough_columns(self) -> list[str]:
        spec = load_specs()
        own = set(spec["models"][self.model]["indicators"])
        return [c for c in spec["all_indicators"] if c not in own]

    def _standardized(self, X) -> pd.DataFrame:
        frame = _as_frame(X, self._indicators())
        return (frame - self.mean_) / self.scale_

    # ------------------------------------------------------------ fit
    def _fit_r(self, X, extra_args: dict | None = None):
        frame = _as_frame(X, self._indicators())
        if frame.isna().any().any():
            raise ValueError("missing values: delete incomplete patients before fitting")
        if self.standardize:
            mean, scale = frame.mean(axis=0), frame.std(axis=0, ddof=1)
            if (scale <= 0).any():
                raise ValueError(f"indicator(s) without variance: {list(scale.index[scale <= 0])}")
        else:
            mean = pd.Series(0.0, index=frame.columns)
            scale = pd.Series(1.0, index=frame.columns)
        self.mean_, self.scale_ = mean.to_numpy(), scale.to_numpy()
        self.params_ = run_r(self.script, self.model, (frame - mean) / scale, extra_args, timeout=self.timeout)
        self.n_features_in_ = frame.shape[1]
        self._check_quality()
        return self

    def _issues(self) -> list[str]:
        return []

    def _check_quality(self):
        issues = self._issues()
        if issues and self.strict:
            raise RuntimeError(f"{type(self).__name__}({self.model}): " + "; ".join(issues))
        if issues:
            warnings.warn(f"{type(self).__name__}({self.model}): " + "; ".join(issues), stacklevel=3)

    # ------------------------------------------------------------ transform
    def _latent(self, Z: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def transform(self, X):
        check_is_fitted(self, "params_")
        Z = self._standardized(X)
        if Z.isna().any().any():
            raise ValueError(f"missing values in {list(Z.columns[Z.isna().any()])}: Factor scores need "
                             "every indicator of the factor model")
        latent = self._latent(Z)
        if not self.passthrough:
            return latent
        if not isinstance(X, pd.DataFrame):
            raise ValueError("passthrough=True needs a DataFrame with the other indicators as columns")
        rest = self._passthrough_columns()
        missing = [c for c in rest if c not in X.columns]
        if missing:
            raise ValueError(f"passthrough=True: input lacks indicators {missing}")
        if X[rest].isna().any().any():
            raise ValueError(f"missing values in {list(X[rest].columns[X[rest].isna().any()])}")
        out = pd.DataFrame(latent, columns=self._latent_names(), index=X.index)
        return pd.concat([out, X[rest].astype(float)], axis=1)

    def _latent_names(self) -> list[str]:
        return [f"{self.prefix}_{f}" for f in self.params_["factors"]]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "params_")
        names = self._latent_names() + (self._passthrough_columns() if self.passthrough else [])
        return np.array(names, dtype=object)

    def _arrays(self):
        p = self.params_
        lam = np.atleast_2d(np.asarray(p["lambda"], dtype=float))
        nu = np.atleast_1d(np.asarray(p["nu"], dtype=float))
        theta = np.atleast_1d(np.asarray(p["theta"], dtype=float))
        return lam, nu, theta

    # ------------------------------------------------------------ storage
    def to_json(self, path) -> None:
        payload = {"class": type(self).__name__, "init": self.get_params(),
                   "mean": list(map(float, self.mean_)), "scale": list(map(float, self.scale_)),
                   "params": self.params_}
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def from_json(cls, path, check_spec: bool = True):
        """Reload a fitted transformer. check_spec: refuse parameters fitted under another model_specs.json."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("class", cls.__name__) != cls.__name__:
            raise ValueError(f"{path} holds a {payload['class']}, not a {cls.__name__}")
        params = payload["params"]
        saved_hash = params.get("bridge_meta", {}).get("spec_sha256")
        if check_spec and saved_hash is not None and saved_hash != spec_hash():
            raise ValueError(f"{path} was fitted under a different model_specs.json")
        init = payload.get("init", {"model": payload.get("model"), "standardize": False})
        obj = cls(**{k: v for k, v in init.items() if k in cls().get_params()})
        n = len(params["indicators"])
        obj.mean_ = np.asarray(payload.get("mean", [0.0] * n), dtype=float)
        obj.scale_ = np.asarray(payload.get("scale", [1.0] * n), dtype=float)
        obj.params_ = params
        obj.n_features_in_ = n
        return obj


class CFATransformer(_LatentBase):
    """Regression Factor scores from the CFA of M3, M4 or M4.1 (one column per factor)."""
    script = "fit_cfa.R"
    prefix = "FA"

    def __init__(self, model: str = "M3", standardize: bool = True, passthrough: bool = False,
                 strict: bool = False, timeout: float | None = 1800):
        self.model = model
        self.standardize = standardize
        self.passthrough = passthrough
        self.strict = strict
        self.timeout = timeout

    def fit(self, X, y=None):           # y is accepted for Pipeline compatibility and ignored
        return self._fit_r(X)

    def _issues(self) -> list[str]:
        out = []
        if not self.params_.get("converged", True):
            out.append("lavaan did not converge")
        if not self.params_.get("admissible", True):
            out.append("inadmissible solution (|std. loading| > 1, theta <= 0 or Psi not positive definite)")
        return out

    @property
    def diagnostics_(self) -> dict:
        check_is_fitted(self, "params_")
        p = self.params_
        return {"loglik": p["loglik"], "converged": p["converged"], "admissible": p["admissible"],
                "issues": self._issues()}

    def _latent(self, Z: pd.DataFrame) -> np.ndarray:
        lam, nu, theta = self._arrays()
        psi = np.atleast_2d(np.asarray(self.params_["psi"], dtype=float))
        sigma = lam @ psi @ lam.T + np.diag(theta)
        return (Z.to_numpy() - nu) @ np.linalg.solve(sigma, lam @ psi)


class FMMTransformer(_LatentBase):
    """FMM-2 (K = 2) Factor scores plus one Latent-class posterior probability, p_class2."""
    script = "fit_fmm.R"
    prefix = "FMM"

    def __init__(self, model: str = "M3", seed: int = 2026, workers: int | None = None,
                 standardize: bool = True, passthrough: bool = False, strict: bool = False,
                 timeout: float | None = 1800):
        self.model = model
        self.seed = seed
        self.workers = workers
        self.standardize = standardize
        self.passthrough = passthrough
        self.strict = strict
        self.timeout = timeout

    def fit(self, X, y=None):           # y is accepted for Pipeline compatibility and ignored
        extra = {"seed": self.seed}
        if self.workers is not None:
            extra["workers"] = self.workers
        return self._fit_r(X, extra)

    def _issues(self) -> list[str]:
        return ["no admissible 2-class solution; fell back to K = 1 (p_class2 = 0)"] \
            if self.params_["diagnostics"].get("fallback_to_K1") else []

    def _classes(self):
        p = self.params_
        K = int(p["K_used"])
        alpha = np.asarray(p["alpha"], dtype=float).reshape(K, -1)
        f = alpha.shape[1]
        psi = np.asarray(p["psi"], dtype=float).reshape(K, f, f)
        w = np.atleast_1d(np.asarray(p["w"], dtype=float))
        return K, w, alpha, psi

    def _log_dens_and_eta(self, x: np.ndarray):
        lam, nu, theta = self._arrays()
        K, w, alpha, psi = self._classes()
        logd = np.empty((x.shape[0], K))
        eta = np.empty((K, x.shape[0], alpha.shape[1]))
        for k in range(K):
            mu = nu + lam @ alpha[k]
            sigma = lam @ psi[k] @ lam.T + np.diag(theta)
            logd[:, k] = np.log(w[k]) + multivariate_normal(mean=mu, cov=sigma).logpdf(x)
            eta[k] = alpha[k] + (x - mu) @ np.linalg.solve(sigma, lam @ psi[k])
        return logd, eta

    def posteriors_and_scores(self, X):
        """All K posteriors (n x K) and the posterior-weighted Factor scores (n x f)."""
        check_is_fitted(self, "params_")
        logd, eta = self._log_dens_and_eta(self._standardized(X).to_numpy())
        z = np.exp(logd - logsumexp(logd, axis=1, keepdims=True))
        return z, np.einsum("nk,knf->nf", z, eta)

    def loglik(self, X) -> float:
        """Log-likelihood of X (standardized with the stored means/SDs) under the stored parameters."""
        check_is_fitted(self, "params_")
        logd, _ = self._log_dens_and_eta(self._standardized(X).to_numpy())
        return float(logsumexp(logd, axis=1).sum())

    def _latent(self, Z: pd.DataFrame) -> np.ndarray:
        logd, eta = self._log_dens_and_eta(Z.to_numpy())
        z = np.exp(logd - logsumexp(logd, axis=1, keepdims=True))
        scores = np.einsum("nk,knf->nf", z, eta)
        p_class2 = z[:, 1] if z.shape[1] >= 2 else np.zeros(z.shape[0])
        return np.column_stack([scores, p_class2])

    def _latent_names(self) -> list[str]:
        return super()._latent_names() + [f"{self.prefix}_p_class2"]

    @property
    def diagnostics_(self) -> dict:
        check_is_fitted(self, "params_")
        d = dict(self.params_["diagnostics"])
        for key in ("admissible_starts", "failed_starts", "class_pct", "class_width"):
            if key in d:
                d[key] = np.atleast_1d(d[key]).tolist()    # plain Python numbers (readable, JSON-safe)
        d["K_used"] = self.params_["K_used"]
        d["loglik"] = self.params_["loglik"]
        d["issues"] = self._issues()
        return d


class PCATransformer(BaseEstimator, TransformerMixin):
    """Principal component scores of ALL indicators (numpy only, no R), with the interface of CFATransformer /
    FMMTransformer, so ml_cv.latent_fold_features, to_json / from_json and the ML notebooks work unchanged.

    fit:       standardize the 16 indicators of `all_indicators` (training means and SDs, ddof = 1), eigen-decompose
               their correlation matrix, keep the first n_components eigenvectors; the sign of each is fixed so that
               its largest absolute loading is positive (same direction in every fold).
    transform: component scores Z @ V (Z standardized with the stored means and SDs); columns PC1 ... PCk.
               passthrough is accepted for the common interface but adds nothing: every indicator is in the PCA.
    n_components is a fixed argument (decided in PCA_all.ipynb), never tuned on the outcome; y is ignored.
    """
    prefix = "PC"

    def __init__(self, n_components: int = 6, passthrough: bool = False):
        self.n_components = n_components
        self.passthrough = passthrough

    @staticmethod
    def _indicator_names() -> list[str]:
        return load_specs()["all_indicators"]

    def fit(self, X, y=None):
        frame = _as_frame(X, self._indicator_names())
        if frame.isna().any().any():
            raise ValueError("missing values: delete incomplete patients before fitting")
        mean, scale = frame.mean(axis=0), frame.std(axis=0, ddof=1)
        if (scale <= 0).any():
            raise ValueError(f"indicator(s) without variance: {list(scale.index[scale <= 0])}")
        Z = ((frame - mean) / scale).to_numpy()
        R = np.corrcoef(Z, rowvar=False)
        values, vectors = np.linalg.eigh(R)
        order = np.argsort(values)[::-1]
        values, vectors = values[order], vectors[:, order]
        k = int(self.n_components)
        V = vectors[:, :k].copy()
        for j in range(k):                              # sign rule: largest absolute loading positive
            if V[np.argmax(np.abs(V[:, j])), j] < 0:
                V[:, j] = -V[:, j]
        self.mean_, self.scale_ = mean.to_numpy(), scale.to_numpy()
        self.eigenvalues_ = values
        self.components_ = V                            # p x k eigenvectors
        self.loadings_ = V * np.sqrt(values[:k])        # correlations between indicators and components
        self.n_features_in_ = frame.shape[1]
        self.params_ = {"indicators": self._indicator_names(), "n_components": k,
                        "eigenvalues": values.tolist(), "components": V.tolist(),
                        "bridge_meta": {"spec_sha256": spec_hash()}}
        return self

    def transform(self, X):
        check_is_fitted(self, "params_")
        frame = _as_frame(X, self._indicator_names())
        if frame.isna().any().any():
            raise ValueError("missing values: component scores need every indicator")
        scores = ((frame - self.mean_) / self.scale_).to_numpy() @ self.components_
        if not self.passthrough:
            return scores
        if not isinstance(X, pd.DataFrame):
            raise ValueError("passthrough=True needs a DataFrame")
        return pd.DataFrame(scores, columns=self._latent_names(), index=X.index)

    def _latent_names(self) -> list[str]:
        return [f"{self.prefix}{j + 1}" for j in range(self.components_.shape[1])]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "params_")
        return np.array(self._latent_names(), dtype=object)

    @property
    def diagnostics_(self) -> dict:
        check_is_fitted(self, "params_")
        k = self.components_.shape[1]
        return {"n_components": k, "variance_kept": float(self.eigenvalues_[:k].sum() / self.eigenvalues_.sum()),
                "eigenvalue_k": float(self.eigenvalues_[k - 1]),
                "eigenvalue_k_plus_1": float(self.eigenvalues_[k]) if k < len(self.eigenvalues_) else float("nan"),
                "issues": []}

    def to_json(self, path) -> None:
        payload = {"class": type(self).__name__, "init": self.get_params(),
                   "mean": list(map(float, self.mean_)), "scale": list(map(float, self.scale_)),
                   "params": self.params_}
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def from_json(cls, path, check_spec: bool = True):
        """Reload a fitted PCA. check_spec: refuse parameters fitted under another model_specs.json."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("class") != cls.__name__:
            raise ValueError(f"{path} holds a {payload.get('class')}, not a {cls.__name__}")
        params = payload["params"]
        if check_spec and params["bridge_meta"]["spec_sha256"] != spec_hash():
            raise ValueError(f"{path} was fitted under a different model_specs.json")
        obj = cls(**payload["init"])
        obj.mean_ = np.asarray(payload["mean"], dtype=float)
        obj.scale_ = np.asarray(payload["scale"], dtype=float)
        obj.eigenvalues_ = np.asarray(params["eigenvalues"], dtype=float)
        obj.components_ = np.asarray(params["components"], dtype=float)
        obj.loadings_ = obj.components_ * np.sqrt(obj.eigenvalues_[:obj.components_.shape[1]])
        obj.n_features_in_ = len(params["indicators"])
        obj.params_ = params
        return obj


VIF_SET = ("WBC", "PMN", "HGB", "RBC", "fPSA", "LYMPH", "tPSA")   # VIF > 5 on the development set (PCA_vif.ipynb)


class SubsetPCATransformer(PCATransformer):
    """Principal component scores of a SUBSET of the indicators (numpy only, no R); the other indicators of
    `all_indicators` pass through raw. Same interface as PCATransformer / CFATransformer / FMMTransformer.

    indicators: list of the indicators compressed by the PCA; None (default) = VIF_SET, the indicators with VIF > 5.
                Fixed before cross-validation, never chosen on the outcome. Pass a list, not a tuple, so that the
                saved fold manifests (JSON) match and ml_cv.latent_fold_features reloads them.
    fit:        as PCATransformer, on these indicators only (training means and SDs, ddof = 1; sign rule).
    transform:  PC1 ... PCk; with passthrough=True a DataFrame of PC1 ... PCk followed by the other indicators of
                `all_indicators` (unchanged, in that order), with the input's index.
    """

    def __init__(self, indicators: list | None = None, n_components: int = 1, passthrough: bool = False):
        self.indicators = indicators
        self.n_components = n_components
        self.passthrough = passthrough

    def _indicator_names(self) -> list[str]:
        names = list(VIF_SET if self.indicators is None else self.indicators)
        unknown = [c for c in names if c not in load_specs()["all_indicators"]]
        if unknown:
            raise ValueError(f"unknown indicators {unknown}")
        return names

    def _passthrough_columns(self) -> list[str]:
        own = set(self._indicator_names())
        return [c for c in load_specs()["all_indicators"] if c not in own]

    def transform(self, X):
        if not self.passthrough:
            return super().transform(X)
        if not isinstance(X, pd.DataFrame):
            raise ValueError("passthrough=True needs a DataFrame with the other indicators as columns")
        check_is_fitted(self, "params_")
        frame = _as_frame(X, self._indicator_names())
        if frame.isna().any().any():
            raise ValueError("missing values: component scores need every indicator")
        scores = ((frame - self.mean_) / self.scale_).to_numpy() @ self.components_
        rest = self._passthrough_columns()
        missing = [c for c in rest if c not in X.columns]
        if missing:
            raise ValueError(f"passthrough=True: input lacks indicators {missing}")
        if X[rest].isna().any().any():
            raise ValueError(f"missing values in {list(X[rest].columns[X[rest].isna().any()])}")
        out = pd.DataFrame(scores, columns=self._latent_names(), index=X.index)
        return pd.concat([out, X[rest].astype(float)], axis=1)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "params_")
        names = self._latent_names() + (self._passthrough_columns() if self.passthrough else [])
        return np.array(names, dtype=object)
