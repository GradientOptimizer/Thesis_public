"""Gradient-boosted trees (XGBoost) with inner-CV tuning and inner-CV predictions for the thresholds.

XGBModel wraps xgboost.XGBClassifier. With tune=True it picks the setting with the best mean inner-CV AUC over the
grid (standard grid search, as for the elastic net; user decision 2026-12-03). Dropout boosting ("dart") is tuned
the xgboost 3.4 way: the normal tree booster with `rate_drop` (0 = standard boosting, > 0 = dropout); the old
`booster="dart"` is deprecated in xgboost 3.4 and gives identical predictions. For every model, `inner_proba_` holds
the pooled inner-CV predictions of the chosen setting on the training data (each patient predicted by a model that
did not see them); ml_cv uses them for both thresholds (youden_from=("inner",), sens_from="inner").

One seed (random_state) drives the inner StratifiedKFold, the trees' row/column subsampling and the dropout.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

# XGBoost's own defaults (xgboost 3.x), written out; rate_drop 0 = no dropout
XGB_DEFAULT = {"rate_drop": 0.0, "n_estimators": 100, "max_depth": 6, "learning_rate": 0.3,
               "subsample": 1.0, "colsample_bytree": 1.0}
XGB_GRID = {"rate_drop": [0.0, 0.1, 0.3],
            "max_depth": [2, 3, 4, 6],
            "learning_rate": [0.01, 0.05, 0.1, 0.3],
            "n_estimators": [100, 300, 500],
            "subsample": [0.7, 1.0],
            "colsample_bytree": [0.7, 1.0]}  # 3 x 4 x 4 x 3 x 2 x 2 = 576 settings
TUNED_KEYS = ("rate_drop", "max_depth", "learning_rate", "n_estimators", "subsample", "colsample_bytree")
N_INNER = 5


def make_xgb(random_state: int, **params) -> XGBClassifier:
    """XGBClassifier with every setting explicit; `params` override XGB_DEFAULT."""
    p = {**XGB_DEFAULT, **params}
    return XGBClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                         learning_rate=p["learning_rate"], subsample=p["subsample"],
                         colsample_bytree=p["colsample_bytree"],
                         rate_drop=p["rate_drop"], skip_drop=0.0, sample_type="uniform", normalize_type="tree",
                         min_child_weight=1, gamma=0.0, reg_lambda=1.0, reg_alpha=0.0, scale_pos_weight=1.0,
                         objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                         importance_type="gain", random_state=random_state, n_jobs=1)


def _is_default(p: dict) -> bool:
    return all(np.isclose(p.get(k, np.nan), v) for k, v in XGB_DEFAULT.items())


class XGBModel(BaseEstimator, ClassifierMixin):
    """tune=False: the setting `params` (default XGB_DEFAULT). tune=True: chosen from `grid` by inner-CV AUC."""

    def __init__(self, tune: bool = False, grid=None, params: dict | None = None, random_state: int = 67,
                 n_jobs: int = -1):
        self.tune = tune
        self.grid = grid
        self.params = params
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _inner_cv(self) -> StratifiedKFold:
        return StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=self.random_state)

    def fit(self, X, y):
        y = np.asarray(y)
        if self.tune:
            grid = XGB_GRID if self.grid is None else self.grid
            gs = GridSearchCV(estimator=make_xgb(random_state=self.random_state),
                              param_grid={k: list(v) for k, v in grid.items()},
                              scoring="roc_auc", cv=self._inner_cv(), refit=False, n_jobs=self.n_jobs)
            gs.fit(X, y)
            res = gs.cv_results_
            scores = np.asarray(res["mean_test_score"])
            is_def = np.array([_is_default(p) for p in res["params"]])
            if is_def.sum() != 1:
                raise ValueError("the default setting must be in the grid exactly once")
            self.params_ = {**XGB_DEFAULT, **gs.best_params_}
            self.inner_cv_auc_ = float(gs.best_score_)
            self.default_inner_auc_ = float(scores[is_def][0])
            self.winner_is_default_ = _is_default(self.params_)
            rd = np.array([p["rate_drop"] for p in res["params"]])
            self.rate_drop_inner_auc_ = {float(r): float(scores[np.isclose(rd, r)].max()) for r in np.unique(rd)}
            self.cv_results_ = res
        else:
            self.params_ = {**XGB_DEFAULT, **(self.params or {})}
        self.model_ = make_xgb(random_state=self.random_state, **self.params_).fit(X, y)
        template = make_xgb(random_state=self.random_state, **self.params_)
        self.inner_proba_ = cross_val_predict(estimator=clone(template), X=X, y=y, cv=self._inner_cv(),
                                              method="predict_proba", n_jobs=self.n_jobs)[:, 1]
        self.classes_ = self.model_.classes_
        return self

    @property
    def forest_(self):
        """The fitted XGBClassifier (name shared with forest_pruning.RFModel, used by ml_cv's importance helpers)."""
        return self.model_

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)

    def report(self) -> dict:
        if not self.tune:
            return {}
        out = {f"best_{k}": self.params_[k] for k in TUNED_KEYS}
        out.update({"inner_cv_auc": self.inner_cv_auc_, "default_inner_auc": self.default_inner_auc_,
                    "winner_is_default": self.winner_is_default_})
        out.update({f"best_inner_auc_rate_drop_{r:g}": v for r, v in self.rate_drop_inner_auc_.items()})
        return out
