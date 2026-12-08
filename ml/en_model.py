"""Elastic-net logistic regression with inner-CV tuning and inner-CV predictions for the thresholds.

ENModel wraps Pipeline(StandardScaler, LogisticRegression). With tune=True it picks the setting with the best mean
inner-CV AUC over the grid (standard grid search: Dunias et al., 2024, Stat Med 43:1119-1134, pp. 1119, 1123);
no default rule (unlike the random forests' "default unless clearly beaten"). For every model, `inner_proba_` holds
the pooled inner-CV predictions of the chosen setting on the training data (each patient predicted by a model that
did not see them); ml_cv uses them for both thresholds (youden_from=("inner",), sens_from="inner").

One seed (random_state) drives the inner StratifiedKFold and the saga solver.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

EN_GRID = {"C": np.logspace(start=-4, stop=4, num=17), "l1_ratio": [0.0, 0.1, 0.5, 0.9, 1.0]}
EN_DEFAULT = {"C": 1.0, "l1_ratio": 0.5}
N_INNER = 5


class ENModel(BaseEstimator, ClassifierMixin):
    """C, l1_ratio: the setting (untuned) or ignored (tune=True: chosen from `grid` by inner-CV AUC).
    solver "saga" (elastic net) or "lbfgs" (unpenalized, C = inf)."""

    def __init__(self, C: float = 1.0, l1_ratio: float = 0.5, tune: bool = False, random_state: int = 67,
                 solver: str = "saga", grid: dict | None = None, n_jobs: int = -1):
        self.C = C
        self.l1_ratio = l1_ratio
        self.tune = tune
        self.random_state = random_state
        self.solver = solver
        self.grid = grid
        self.n_jobs = n_jobs

    def _pipeline(self, C, l1_ratio) -> Pipeline:
        if self.solver == "saga":
            logit = LogisticRegression(C=C, l1_ratio=l1_ratio, solver="saga", max_iter=10000,
                                       random_state=self.random_state)
        else:
            logit = LogisticRegression(C=C, solver=self.solver, max_iter=10000)
        return Pipeline(steps=[("scale", StandardScaler()), ("logit", logit)])

    def _inner_cv(self) -> StratifiedKFold:
        return StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=self.random_state)

    def fit(self, X, y):
        y = np.asarray(y)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)   # checked via n_iter_ in ml_cv
            if self.tune:
                grid = EN_GRID if self.grid is None else self.grid
                gs = GridSearchCV(estimator=self._pipeline(**EN_DEFAULT),
                                  param_grid={f"logit__{k}": list(v) for k, v in grid.items()},
                                  scoring="roc_auc", cv=self._inner_cv(), refit=True, n_jobs=self.n_jobs)
                gs.fit(X, y)
                best = gs.best_params_
                self.params_ = {"C": float(best["logit__C"]), "l1_ratio": float(best["logit__l1_ratio"])}
                res = gs.cv_results_
                is_def = [np.isclose(p["logit__C"], EN_DEFAULT["C"]) and np.isclose(p["logit__l1_ratio"], EN_DEFAULT["l1_ratio"])
                          for p in res["params"]]
                if sum(is_def) != 1:
                    raise ValueError("the default setting must be in the grid exactly once")
                self.inner_cv_auc_ = float(gs.best_score_)
                self.default_inner_auc_ = float(np.asarray(res["mean_test_score"])[is_def][0])
                self.winner_is_default_ = bool(np.isclose(self.params_["C"], EN_DEFAULT["C"])
                                               and np.isclose(self.params_["l1_ratio"], EN_DEFAULT["l1_ratio"]))
                self.cv_results_ = res
                self.pipeline_ = gs.best_estimator_
            else:
                self.params_ = {"C": self.C, "l1_ratio": self.l1_ratio if self.solver == "saga" else None}
                self.pipeline_ = self._pipeline(self.C, self.l1_ratio).fit(X, y)
            template = self._pipeline(self.params_["C"], self.params_["l1_ratio"])
            self.inner_proba_ = cross_val_predict(estimator=clone(template), X=X, y=y, cv=self._inner_cv(),
                                                  method="predict_proba")[:, 1]
        self.classes_ = self.pipeline_.classes_
        return self

    def predict_proba(self, X):
        return self.pipeline_.predict_proba(X)

    def predict(self, X):
        return self.pipeline_.predict(X)

    def report(self) -> dict:
        if not self.tune:
            return {}
        return {"best_C": self.params_["C"], "best_l1_ratio": self.params_["l1_ratio"],
                "inner_cv_auc": self.inner_cv_auc_, "default_inner_auc": self.default_inner_auc_,
                "winner_is_default": self.winner_is_default_}
