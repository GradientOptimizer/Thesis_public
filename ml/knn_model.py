"""K-nearest neighbors with inner-CV tuning and inner-CV predictions for the thresholds.

KNNModel = StandardScaler + KNeighborsClassifier. With tune=True it picks the setting with the best mean inner-CV
AUC over the grid (standard grid search, as for the elastic net and XGBoost). The distance is Minkowski with power p:
p = 1 Manhattan, p = 2 Euclidean (scikit-learn's default), p = 3 Minkowski. `inner_proba_` holds the pooled
inner-CV predictions of the chosen setting on the training data (each patient predicted by a model that did not see
them); ml_cv uses them for both thresholds (youden_from=("inner",), sens_from="inner").

KNN has no randomness; random_state only sets the inner StratifiedKFold.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# scikit-learn's defaults, written out
KNN_DEFAULT = {"n_neighbors": 5, "weights": "uniform", "p": 2}
KNN_GRID = {"n_neighbors": [5, 11, 21, 31, 51, 75],
            "weights": ["uniform", "distance"],
            "p": [1, 2, 3]}                       # 6 x 2 x 3 = 36 settings
N_INNER = 5


def make_knn(n_neighbors: int, weights: str, p: int) -> Pipeline:
    """Standardize every column (fitted on the data the pipeline is fitted to), then KNN; every setting explicit."""
    return Pipeline(steps=[
        ("scale", StandardScaler(with_mean=True, with_std=True)),
        ("knn", KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights, algorithm="brute",
                                     metric="minkowski", p=p, metric_params=None, n_jobs=1)),
    ])


class KNNModel(BaseEstimator, ClassifierMixin):
    """tune=False: the setting `params` (default KNN_DEFAULT). tune=True: chosen from `grid` by inner-CV AUC."""

    def __init__(self, tune: bool = False, grid: dict | None = None, params: dict | None = None,
                 random_state: int = 67, n_jobs: int = -1):
        self.tune = tune
        self.grid = grid
        self.params = params
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        y = np.asarray(y)
        inner = StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=self.random_state)
        if self.tune:
            grid = KNN_GRID if self.grid is None else self.grid
            gs = GridSearchCV(estimator=make_knn(**KNN_DEFAULT),
                              param_grid={f"knn__{k}": list(v) for k, v in grid.items()},
                              scoring="roc_auc", cv=inner, refit=True, n_jobs=self.n_jobs)
            gs.fit(X, y)
            self.params_ = {k.removeprefix("knn__"): v for k, v in gs.best_params_.items()}
            self.model_ = gs.best_estimator_
            self.inner_cv_auc_ = float(gs.best_score_)
            res = gs.cv_results_
            scores = np.asarray(res["mean_test_score"])
            is_default = np.array([res["params"][i]["knn__n_neighbors"] == KNN_DEFAULT["n_neighbors"]
                                   and res["params"][i]["knn__weights"] == KNN_DEFAULT["weights"]
                                   and res["params"][i]["knn__p"] == KNN_DEFAULT["p"] for i in range(len(scores))])
            if is_default.sum() != 1:
                raise ValueError("the default setting must be in the grid exactly once")
            self.default_inner_auc_ = float(scores[is_default][0])
            self.winner_is_default_ = self.params_ == KNN_DEFAULT
            p_of = np.array([d["knn__p"] for d in res["params"]])
            self.p_inner_auc_ = {int(p): float(scores[p_of == p].max()) for p in np.unique(p_of)}
            self.cv_results_ = res
        else:
            self.params_ = {**KNN_DEFAULT, **(self.params or {})}
            self.model_ = make_knn(**self.params_).fit(X, y)
        self.inner_proba_ = cross_val_predict(estimator=make_knn(**self.params_), X=X, y=y, cv=inner,
                                              method="predict_proba", n_jobs=self.n_jobs)[:, 1]
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)

    def report(self) -> dict:
        if not self.tune:
            return {}
        out = {"best_n_neighbors": self.params_["n_neighbors"], "best_weights": self.params_["weights"],
               "best_p": self.params_["p"], "inner_cv_auc": self.inner_cv_auc_,
               "default_inner_auc": self.default_inner_auc_, "winner_is_default": self.winner_is_default_}
        for p, auc in self.p_inner_auc_.items():
            out[f"best_inner_auc_p_{p}"] = auc
        return out
