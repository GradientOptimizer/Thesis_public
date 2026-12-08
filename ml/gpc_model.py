"""Gaussian process classification (GPC) with inner-CV kernel choice and inner-CV predictions for the thresholds.

GPCModel = StandardScaler + GaussianProcessClassifier (binary: Laplace approximation, logistic link).

- tune=False: scikit-learn's default kernel, written out: ConstantKernel(1.0, fixed) * RBF(1.0, fixed). One length
  scale for every column; the kernel settings are fixed (not optimized), so every standardized column counts
  equally. The GP itself is still fitted to the training patients (Laplace approximation of its latent function).
- tune=True: plain GridSearchCV on the mean inner-CV AUC over three candidates (best inner AUC wins; ties go to the
  first): "default" (the untuned kernel above, so the default is part of the search, as for the elastic net,
  XGBoost and KNN) and two ARD kernels (one length scale per column), "RBF-ARD" and "Matern-ARD" (nu = 2.5). For the
  ARD kernels the amplitude and the length scales are fitted in every fit by maximizing the log marginal likelihood
  (L-BFGS-B, 1 start + n_restarts_optimizer random restarts). The default's inner-CV AUC is reported as
  `default_inner_auc` (same name as for the other models).

`inner_proba_` holds the pooled inner-CV predictions of the chosen kernel on the training data (each patient
predicted by a model that did not see them); ml_cv uses them for both thresholds (youden_from=("inner",),
sens_from="inner").

ARD relevance of a column = 1 / its fitted length scale (on standardized columns): a short length scale means the
predicted risk changes quickly along that column (more influence), a long one means it hardly changes (little
influence; a column at the upper bound is not removed, its influence is only very small). When the default kernel
wins there is no ARD (one shared, fixed length scale): ARD relevance is NaN for every column.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

N_INNER = 5
N_RESTARTS = 2                                   # random restarts of the optimizer (besides the first start)
AMPLITUDE_BOUNDS = (1e-2, 1e2)
LENGTH_SCALE_BOUNDS = (1e-2, 1e3)
KERNEL_NAMES = ("RBF-ARD", "Matern-ARD")              # the two ARD kernels
DEFAULT_NAME = "default"                                # the untuned kernel as a tuning candidate
CANDIDATES = (DEFAULT_NAME,) + KERNEL_NAMES             # the tuned model's search, in this order


def default_kernel():
    """scikit-learn's default GPC kernel, written out: 1.0 * RBF(1.0), both fixed (not optimized)."""
    return ConstantKernel(constant_value=1.0, constant_value_bounds="fixed") * \
        RBF(length_scale=1.0, length_scale_bounds="fixed")


def ard_kernels(n_features: int) -> dict:
    """The two tuned kernels: amplitude * RBF or Matern (nu = 2.5), one length scale per column (start 1.0)."""
    return {"RBF-ARD": ConstantKernel(constant_value=1.0, constant_value_bounds=AMPLITUDE_BOUNDS) *
            RBF(length_scale=np.ones(n_features), length_scale_bounds=LENGTH_SCALE_BOUNDS),
            "Matern-ARD": ConstantKernel(constant_value=1.0, constant_value_bounds=AMPLITUDE_BOUNDS) *
            Matern(length_scale=np.ones(n_features), length_scale_bounds=LENGTH_SCALE_BOUNDS, nu=2.5)}


def make_gpc(kernel, random_state: int = 67) -> Pipeline:
    """Standardize every column (fitted on the data the pipeline is fitted to), then GPC; every setting explicit."""
    return Pipeline(steps=[
        ("scale", StandardScaler(with_mean=True, with_std=True)),
        ("gpc", GaussianProcessClassifier(kernel=kernel, optimizer="fmin_l_bfgs_b", n_restarts_optimizer=N_RESTARTS,
                                          max_iter_predict=100, warm_start=False, copy_X_train=True,
                                          random_state=random_state, multi_class="one_vs_rest", n_jobs=1)),
    ])


class GPCModel(BaseEstimator, ClassifierMixin):
    """tune=False: the default kernel (fixed). tune=True: default, RBF-ARD or Matern-ARD, chosen by inner-CV AUC."""

    def __init__(self, tune: bool = False, random_state: int = 67, n_jobs: int = -1):
        self.tune = tune
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        y = np.asarray(y)
        self.feature_names_ = [str(c) for c in X.columns]
        inner = StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=self.random_state)
        # A length scale that reaches a bound (a column judged irrelevant) makes scikit-learn warn
        # (ConvergenceWarning); the fitted length scales are reported instead, so the warning is silenced here.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            if self.tune:
                kernels = {DEFAULT_NAME: default_kernel(), **ard_kernels(n_features=X.shape[1])}
                gs = GridSearchCV(estimator=make_gpc(kernel=kernels["RBF-ARD"], random_state=self.random_state),
                                  param_grid={"gpc__kernel": [kernels[k] for k in CANDIDATES]},
                                  scoring="roc_auc", cv=inner, refit=True, n_jobs=self.n_jobs)
                gs.fit(X, y)
                scores = np.asarray(gs.cv_results_["mean_test_score"])
                self.kernel_name_ = CANDIDATES[int(gs.best_index_)]
                self.kernel_inner_auc_ = {k: float(s) for k, s in zip(CANDIDATES, scores)}
                self.default_inner_auc_ = self.kernel_inner_auc_[DEFAULT_NAME]
                self.winner_is_default_ = self.kernel_name_ == DEFAULT_NAME
                self.inner_cv_auc_ = float(gs.best_score_)
                self.model_ = gs.best_estimator_
                start_kernel = kernels[self.kernel_name_]
            else:
                self.kernel_name_ = "default (RBF, fixed)"
                start_kernel = default_kernel()
                self.model_ = make_gpc(kernel=start_kernel, random_state=self.random_state).fit(X, y)
            # inner-CV predictions of the kernel actually used (refitted from its starting values in each inner fold)
            self.inner_proba_ = cross_val_predict(estimator=make_gpc(kernel=start_kernel, random_state=self.random_state),
                                                  X=X, y=y, cv=inner, method="predict_proba", n_jobs=self.n_jobs)[:, 1]
        gpc = self.model_.named_steps["gpc"]
        self.fitted_kernel_ = gpc.kernel_
        self.log_marginal_likelihood_ = float(gpc.log_marginal_likelihood_value_)
        self.amplitude_ = float(gpc.kernel_.k1.constant_value)
        self.length_scales_ = np.broadcast_to(np.asarray(gpc.kernel_.k2.length_scale, dtype=float),
                                              (len(self.feature_names_),)).copy()
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)

    def ard_relevance(self) -> dict:
        """1 / fitted length scale per column (standardized columns); NaN when no ARD kernel was used."""
        if not self.tune or self.winner_is_default_:
            return {c: float("nan") for c in self.feature_names_}
        return {c: float(1.0 / ls) for c, ls in zip(self.feature_names_, self.length_scales_)}

    def report(self) -> dict:
        if not self.tune:
            return {"log_marginal_likelihood": self.log_marginal_likelihood_}
        out = {"best_kernel": self.kernel_name_, "inner_cv_auc": self.inner_cv_auc_,
               "inner_auc_default": self.kernel_inner_auc_[DEFAULT_NAME],
               "inner_auc_rbf_ard": self.kernel_inner_auc_["RBF-ARD"],
               "inner_auc_matern_ard": self.kernel_inner_auc_["Matern-ARD"],
               "default_inner_auc": self.default_inner_auc_, "winner_is_default": self.winner_is_default_,
               "log_marginal_likelihood": self.log_marginal_likelihood_, "amplitude": self.amplitude_}
        out.update({f"ard_{c}": v for c, v in self.ard_relevance().items()})
        return out
