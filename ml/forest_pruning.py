"""Random forests for the thesis: untuned, tuned, tuned + cost-complexity pruning (CCP, chosen by OOB or by
inner CV) and tuned + D2TS (pairwise tree-correlation pruning; Ragab Hassen et al. 2023, adapted).

One scikit-learn-compatible estimator, `RFModel(variant=...)`, so every variant runs through
`ml_cv.run_cv` like the elastic net. random_state = 2026 unless RFModel(random_state=...) is given.

Design (user decisions 2026-12-02; plan V1-V10):
- Stage 1 (all tuned variants): GridSearchCV over criterion x max_features x min_samples_leaf x max_depth
  (72 combinations), inner StratifiedKFold(5, shuffle, 2026), ROC AUC. Its result is cached per training
  set (patients' index) so the tuned, CCP and D2TS variants share it (V4).
- `tune_by="oob_default"` (user decision 2026-12-03, rule "default unless clearly beaten"): the 72 settings are
  scored by OOB AUC; the default (DEFAULT_PARAMS) is kept unless the OOB winner beats it by more than one SE of
  the paired winner-minus-default OOB-AUC difference (stratified bootstrap of the training patients, 1,000
  resamples). Guards against overtuning (Schneider, Bischl & Feurer 2025). "oob" (naive best) and "cv" are kept
  so the earlier notebooks' saved models still load.
- `stage1_params` (V4 fallback): when given, stage 1 is skipped and these settings are used; ml_cv uses this
  inside the validation splits (settings fixed from the outer fold, stage 2 re-chosen).
- CCP: ccp_alpha grid = quantiles 0/10/25/50/75/90% of the cost-complexity pruning path of one tree grown
  with the stage-1 settings on the training data (V2: impurity scales differ between gini and entropy).
  "ccp_oob": the alpha with the best OOB AUC; "ccp_cv": the alpha with the best inner-CV AUC.
- D2TS: each tree is described by its out-of-bag predictions; distance = disagreement rate (labels at 0.5)
  on patients out-of-bag for both trees (pairs sharing < 20 such patients count as maximally distant, V6);
  DBSCAN(eps = mean - 2 SD of the distances, minPts = 20, precomputed); trees ranked by their OOB AUC; keep
  (1 - prune) x n_trees trees: a share `outlier` from the DBSCAN outliers, the rest from the clusters in
  proportion to their size. prune in {0, .5, .8, .9, .95} x outlier in {0, .2, .5} chosen by inner-CV AUC
  (OOB would be circular for D2TS).
"""
from __future__ import annotations

import copy
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.cluster import DBSCAN
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble._forest import _generate_unsampled_indices, _get_n_samples_bootstrap
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

SEED = 2026
N_TREES = 300
RF_GRID = {"criterion": ["gini", "entropy"], "max_features": ["sqrt", 0.33, 0.5],
           "min_samples_leaf": [1, 5, 10, 20], "max_depth": [None, 5, 10]}
CCP_QUANTILES = [0.0, 0.10, 0.25, 0.50, 0.75, 0.90]
D2TS_PRUNE = [0.0, 0.50, 0.80, 0.90, 0.95]
D2TS_OUTLIER = [0.0, 0.20, 0.50]
D2TS_MIN_SHARED = 20
D2TS_MIN_PTS = 20
VARIANTS = ("untuned", "tuned", "ccp_oob", "ccp_cv", "d2ts")
# scikit-learn's defaults, written out; one of the 72 grid settings ("oob_default" keeps it unless clearly beaten)
DEFAULT_PARAMS = {"criterion": "gini", "max_depth": None, "max_features": "sqrt", "min_samples_leaf": 1}
N_BOOT_SE = 1000
assert DEFAULT_PARAMS in list(ParameterGrid(RF_GRID))

_STAGE1_CACHE: dict = {}


def inner_cv():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def _oob_of(params: dict, n_estimators: int, X, y, seed: int = SEED) -> np.ndarray:
    """OOB probability of the positive class of one single-threaded forest (stage-1 OOB tuning)."""
    return _forest(params, n_estimators, oob=True, n_jobs=1, seed=seed).fit(X, y).oob_decision_function_[:, 1]


def _auc(y, p) -> float:
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else 0.5


def paired_auc_diff_se(y, p_a, p_b, n_boot: int = N_BOOT_SE, seed: int = SEED) -> float:
    """SE of AUC(p_a) - AUC(p_b) on the same patients: SD over a paired, stratified bootstrap of the patients
    (each class resampled with replacement within itself; both scores use the same resample)."""
    y = np.asarray(y); p_a, p_b = np.asarray(p_a), np.asarray(p_b)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    d = np.empty(n_boot)
    for b in range(n_boot):
        i = np.concatenate([rng.choice(pos, size=len(pos), replace=True), rng.choice(neg, size=len(neg), replace=True)])
        d[b] = _auc(y[i], p_a[i]) - _auc(y[i], p_b[i])
    return float(np.std(d, ddof=1))


def describe_setting(p: dict) -> str:
    """Readable grid setting, e.g. 'entropy, 1/3 of features, leaf 1, depth unlimited'."""
    mf = {"sqrt": "√p features", 0.33: "1/3 of features", 0.5: "1/2 of features"}.get(p["max_features"], str(p["max_features"]))
    depth = "depth unlimited" if p["max_depth"] is None else f"depth {p['max_depth']}"
    return f"{p['criterion']}, {mf}, leaf {p['min_samples_leaf']}, {depth}"


def _forest(params: dict, n_estimators: int, ccp_alpha: float = 0.0, oob: bool = True, n_jobs: int = -1,
            seed: int | None = None):
    """seed None = the module's SEED at call time (2026 unless a notebook changes it)."""
    return RandomForestClassifier(n_estimators=n_estimators, ccp_alpha=ccp_alpha, oob_score=oob, bootstrap=True,
                                  random_state=SEED if seed is None else seed, n_jobs=n_jobs, **params)


# ---------------------------------------------------------------- out-of-bag helpers
def oob_masks(forest: RandomForestClassifier, n_samples: int) -> np.ndarray:
    """(n_trees, n_samples) boolean: True where the patient is out-of-bag for that tree."""
    # scikit-learn 1.9 private API (sample_weight argument added); verified against oob_decision_function_
    nb = _get_n_samples_bootstrap(n_samples, forest.max_samples, None)
    M = np.zeros((len(forest.estimators_), n_samples), dtype=bool)
    for t, est in enumerate(forest.estimators_):
        M[t, _generate_unsampled_indices(est.random_state, n_samples, nb, None)] = True
    return M


def tree_probas(trees, X) -> np.ndarray:
    """(n_trees, n_samples) probability of class 1 from each tree."""
    Xa = np.asarray(X, dtype=np.float32)
    return np.vstack([t.predict_proba(Xa)[:, 1] for t in trees])


def oob_proba_of(P: np.ndarray, M: np.ndarray, keep=None, fallback=None) -> np.ndarray:
    """OOB probability per patient = mean over the kept trees for which the patient is out-of-bag.
    Patients out-of-bag for none of the kept trees take `fallback` (the full forest's OOB value)."""
    if keep is not None:
        P, M = P[keep], M[keep]
    num, den = (P * M).sum(axis=0), M.sum(axis=0)
    out = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    if fallback is not None:
        out = np.where(np.isnan(out), fallback, out)
    return out


# ---------------------------------------------------------------- D2TS
def d2ts_distances(P: np.ndarray, M: np.ndarray, min_shared: int = D2TS_MIN_SHARED):
    """Disagreement rate between every pair of trees on the patients out-of-bag for both."""
    L = (P >= 0.5)
    Mi = M.astype(np.int32)
    shared = Mi @ Mi.T
    Lm = (L & M).astype(np.int32)
    Lc = (~L & M).astype(np.int32)
    agree = Lm @ Lm.T + Lc @ Lc.T          # both OOB and same label
    with np.errstate(invalid="ignore", divide="ignore"):
        D = 1.0 - agree / shared
    D[shared < min_shared] = 1.0
    np.fill_diagonal(D, 0.0)
    return D, int(shared[np.triu_indices(len(P), 1)].min())


def tree_strength(P: np.ndarray, M: np.ndarray, y) -> np.ndarray:
    """Each tree's OOB AUC (its strength), used to rank trees within clusters and outliers."""
    y = np.asarray(y)
    return np.array([_auc(y[M[t]], P[t][M[t]]) for t in range(len(P))])


def d2ts_select(P: np.ndarray, M: np.ndarray, y, prune: float, outlier: float, D=None, clusters=None,
                strength=None) -> np.ndarray:
    """Indices of the trees kept by D2TS for one setting."""
    T = len(P)
    n_keep = max(1, int(round(T * (1.0 - prune))))
    if n_keep >= T:
        return np.arange(T)
    if strength is None:
        strength = tree_strength(P, M, y)
    if clusters is None:
        if D is None:
            D, _ = d2ts_distances(P, M)
        e = D[np.triu_indices(T, 1)]
        eps = max(e.mean() - 2 * e.std(), 1e-6)
        clusters = DBSCAN(eps=eps, min_samples=D2TS_MIN_PTS, metric="precomputed").fit(D).labels_
    order = lambda idx: idx[np.argsort(-strength[idx], kind="stable")]
    outl = np.where(clusters == -1)[0]
    labs = [c for c in np.unique(clusters) if c != -1]
    if not labs:                                   # all trees outliers: keep the strongest
        return np.sort(order(np.arange(T))[:n_keep])
    n_out = min(int(round(n_keep * outlier)), len(outl))
    keep = list(order(outl)[:n_out])
    n_clu = n_keep - n_out
    sizes = np.array([np.sum(clusters == c) for c in labs], dtype=float)
    share = n_clu * sizes / sizes.sum()
    alloc = np.floor(share).astype(int)
    for i in np.argsort(-(share - alloc))[: n_clu - alloc.sum()]:
        alloc[i] += 1
    for c, k in zip(labs, alloc):
        keep += list(order(np.where(clusters == c)[0])[:k])
    if len(keep) < n_keep:                         # clusters too small: fill with the strongest remaining
        rest = [i for i in order(np.arange(T)) if i not in set(keep)]
        keep += rest[: n_keep - len(keep)]
    return np.sort(np.array(keep[:n_keep]))


def subforest(forest: RandomForestClassifier, keep) -> RandomForestClassifier:
    """A RandomForestClassifier holding only the kept trees (for predict_proba, SHAP and MDI; V7)."""
    f = copy.copy(forest)
    f.estimators_ = [forest.estimators_[i] for i in keep]
    f.n_estimators = len(f.estimators_)
    return f


# ---------------------------------------------------------------- the estimator
class RFModel(BaseEstimator, ClassifierMixin):
    """variant in {"untuned", "tuned", "ccp_oob", "ccp_cv", "d2ts"}.

    tune_by: how the stage-1 grid is chosen: "cv" (inner StratifiedKFold AUC; default) or "oob" (one forest per
    grid combination on the whole training data, scored by out-of-bag AUC; no inner refits). The OOB AUC of the
    winner is optimistic (best of 72); performance is judged on the outer test folds only.
    """
    tune_by = "cv"          # class default: models saved before this option existed load as "cv"

    def __init__(self, variant: str = "tuned", n_estimators: int = N_TREES, stage1_params: dict | None = None,
                 stage2_params: dict | None = None, random_state: int | None = None, tune_by: str = "cv"):
        self.variant = variant
        self.n_estimators = n_estimators
        self.stage1_params = stage1_params
        self.stage2_params = stage2_params
        self.random_state = random_state
        self.tune_by = tune_by

    def _seed(self) -> int:
        """random_state if given, else the module's SEED at call time (2026 by default). Used by the forests of
        the untuned and tuned variants and by the tuning rule's bootstrap (pruning variants keep SEED)."""
        return SEED if self.random_state is None else int(self.random_state)

    # --- stage 1 (shared, cached)
    def _stage1(self, X, y) -> dict:
        if self.stage1_params is not None:
            self.stage1_source_ = "given"
            return dict(self.stage1_params)
        if self.tune_by not in ("cv", "oob", "oob_default"):
            raise ValueError("tune_by must be 'cv', 'oob' or 'oob_default'")
        key = (tuple(X.index) if hasattr(X, "index") else None, self.n_estimators)
        if hasattr(X, "columns"):                         # raw and latent training sets share patient ids
            key = key + (tuple(X.columns),)
        if self.tune_by != "cv":
            key = key + (self.tune_by,)
        key = key + (self._seed(),)
        if key[0] is not None and key in _STAGE1_CACHE:
            self.stage1_source_ = "cache"
            res = _STAGE1_CACHE[key]
        elif self.tune_by in ("oob", "oob_default"):
            res = self._stage1_oob(X, y, keep_default=self.tune_by == "oob_default")
            if key[0] is not None:
                _STAGE1_CACHE[key] = res
            self.stage1_source_ = "grid_oob"
        else:
            gs = GridSearchCV(estimator=_forest({}, self.n_estimators, oob=False, n_jobs=1, seed=self._seed()), param_grid=RF_GRID,
                              scoring="roc_auc", cv=inner_cv(), refit=False, n_jobs=-1).fit(X, y)
            r = gs.cv_results_
            crit = np.array([p["criterion"] for p in r["params"]])
            res = {"params": gs.best_params_, "inner_auc": float(gs.best_score_),
                   "best_gini_auc": float(r["mean_test_score"][crit == "gini"].max()),
                   "best_entropy_auc": float(r["mean_test_score"][crit == "entropy"].max())}
            if key[0] is not None:
                _STAGE1_CACHE[key] = res
            self.stage1_source_ = "grid"
        self.stage1_inner_auc_ = res["inner_auc"]
        self.best_gini_auc_, self.best_entropy_auc_ = res["best_gini_auc"], res["best_entropy_auc"]
        if "decision" in res:                               # "oob_default": the default-vs-winner comparison
            self.oob_winner_ = dict(res["winner_params"])
            self.winner_oob_auc_, self.default_oob_auc_ = res["winner_oob_auc"], res["default_oob_auc"]
            self.oob_gap_, self.oob_gap_se_, self.decision_ = res["oob_gap"], res["oob_gap_se"], res["decision"]
        return dict(res["params"])

    def _stage1_oob(self, X, y, keep_default: bool = False) -> dict:
        """Every grid combination (GridSearchCV's order) fitted once on all of (X, y); OOB AUC; first best wins.
        keep_default ("oob_default"): the default setting is kept unless the OOB winner beats it by more than one
        SE of the paired winner-minus-default OOB-AUC difference (stratified patient bootstrap)."""
        y = np.asarray(y)
        combos = list(ParameterGrid(RF_GRID))
        # combinations in parallel, each forest single-threaded (V5); results identical to a serial loop
        oobs = Parallel(n_jobs=-1)(delayed(_oob_of)(p, self.n_estimators, X, y, self._seed()) for p in combos)
        if not all(np.all(np.isfinite(o)) for o in oobs):
            raise ValueError("a patient has no out-of-bag tree; increase n_estimators")
        scores = np.array([_auc(y, o) for o in oobs]); crit = np.array([p["criterion"] for p in combos])
        best = int(np.argmax(scores))                       # ties: first in grid order
        res = {"params": combos[best], "inner_auc": float(scores[best]),
               "best_gini_auc": float(scores[crit == "gini"].max()),
               "best_entropy_auc": float(scores[crit == "entropy"].max())}
        if keep_default:
            d = combos.index(DEFAULT_PARAMS)
            gap = float(scores[best] - scores[d])
            se = paired_auc_diff_se(y, oobs[best], oobs[d], seed=self._seed()) if best != d else 0.0
            adopt = best != d and gap > se
            chosen = best if adopt else d
            res.update({"params": combos[chosen], "inner_auc": float(scores[chosen]),
                        "winner_params": combos[best], "winner_oob_auc": float(scores[best]),
                        "default_oob_auc": float(scores[d]), "oob_gap": gap, "oob_gap_se": se,
                        "decision": "winner adopted" if adopt else "default kept"})
        return res

    def _alpha_grid(self, X, y, params) -> np.ndarray:
        tree = DecisionTreeClassifier(criterion=params["criterion"], max_depth=params["max_depth"],
                                      min_samples_leaf=params["min_samples_leaf"], random_state=SEED)
        path = tree.cost_complexity_pruning_path(X, y).ccp_alphas[:-1]   # last alpha = root only
        a = np.quantile(path, CCP_QUANTILES) if len(path) else np.zeros(len(CCP_QUANTILES))
        a[0] = 0.0
        return a

    def fit(self, X, y):
        if self.variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        y = np.asarray(y)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            if self.variant == "untuned":
                self.params_ = {}
                self.forest_ = _forest({}, self.n_estimators, seed=self._seed()).fit(X, y)
            else:
                self.params_ = self._stage1(X, y)
                if self.variant == "tuned":
                    self.forest_ = _forest(self.params_, self.n_estimators, seed=self._seed()).fit(X, y)
                elif self.variant in ("ccp_oob", "ccp_cv"):
                    self._fit_ccp(X, y)
                else:
                    self._fit_d2ts(X, y)
        self.full_forest_ = getattr(self, "full_forest_", self.forest_)
        self.classes_ = self.forest_.classes_
        self.n_features_in_ = self.forest_.n_features_in_
        if not hasattr(self, "oob_proba_"):
            self.oob_proba_ = self.forest_.oob_decision_function_[:, 1]
        return self

    def _fit_ccp(self, X, y):
        if self.stage2_params is not None:                        # V4 fallback: alpha fixed
            a = float(self.stage2_params["ccp_alpha"])
            self.forest_ = _forest(self.params_, self.n_estimators, ccp_alpha=a).fit(X, y)
            self.ccp_alpha_, self.ccp_quantile_ = a, float(self.stage2_params["ccp_quantile"])
            return
        alphas = self._alpha_grid(X, y, self.params_)
        self.alpha_grid_ = alphas
        if self.variant == "ccp_oob":
            scores, forests = [], []
            for a in alphas:
                f = _forest(self.params_, self.n_estimators, ccp_alpha=a).fit(X, y)
                scores.append(_auc(y, f.oob_decision_function_[:, 1])); forests.append(f)
            best = int(np.argmax(scores))                       # first maximum = smallest alpha on ties
            self.forest_, self.alpha_scores_ = forests[best], scores
        else:
            gs = GridSearchCV(estimator=_forest(self.params_, self.n_estimators, oob=False, n_jobs=1),
                              param_grid={"ccp_alpha": list(alphas)}, scoring="roc_auc", cv=inner_cv(),
                              refit=False, n_jobs=-1).fit(X, y)
            best = int(np.argmax(gs.cv_results_["mean_test_score"]))
            self.alpha_scores_ = list(gs.cv_results_["mean_test_score"])
            self.forest_ = _forest(self.params_, self.n_estimators, ccp_alpha=alphas[best]).fit(X, y)
        self.ccp_alpha_, self.ccp_quantile_ = float(alphas[best]), CCP_QUANTILES[best]

    def _fit_d2ts(self, X, y):
        Xa = np.asarray(X)
        if self.stage2_params is not None:                        # V4 fallback: setting fixed
            self.d2ts_prune_, self.d2ts_outlier_ = self.stage2_params["d2ts"]
            self.d2ts_scores_ = {}
            self._d2ts_final(X, Xa, y)
            return
        settings = [(p, o) for p in D2TS_PRUNE for o in D2TS_OUTLIER if not (p == 0.0 and o > 0.0)]
        scores = np.zeros(len(settings))
        for a, b in inner_cv().split(Xa, y):                      # inner CV: choose the setting
            f = _forest(self.params_, self.n_estimators).fit(Xa[a], y[a])
            P, M = tree_probas(f.estimators_, Xa[a]), oob_masks(f, len(a))
            V = tree_probas(f.estimators_, Xa[b])
            D, _ = d2ts_distances(P, M)
            e = D[np.triu_indices(len(P), 1)]
            cl = DBSCAN(eps=max(e.mean() - 2 * e.std(), 1e-6), min_samples=D2TS_MIN_PTS,
                        metric="precomputed").fit(D).labels_
            st = tree_strength(P, M, y[a])
            for k, (p, o) in enumerate(settings):
                keep = d2ts_select(P, M, y[a], p, o, clusters=cl, strength=st)
                scores[k] += _auc(y[b], V[keep].mean(axis=0)) / 5
        best = int(np.argmax(scores))                            # first maximum = least pruning on ties
        self.d2ts_scores_ = dict(zip([f"prune {p:.2f}, outlier {o:.2f}" for p, o in settings], scores))
        self.d2ts_prune_, self.d2ts_outlier_ = settings[best]
        self._d2ts_final(X, Xa, y)

    def _d2ts_final(self, X, Xa, y):
        full = _forest(self.params_, self.n_estimators).fit(X, y)  # final forest on all training data
        P, M = tree_probas(full.estimators_, Xa), oob_masks(full, len(Xa))
        D, self.d2ts_min_shared_ = d2ts_distances(P, M)
        e = D[np.triu_indices(len(P), 1)]
        cl = DBSCAN(eps=max(e.mean() - 2 * e.std(), 1e-6), min_samples=D2TS_MIN_PTS,
                    metric="precomputed").fit(D).labels_
        self.d2ts_n_clusters_, self.d2ts_n_outlier_trees_ = int(len(set(cl) - {-1})), int(np.sum(cl == -1))
        self.kept_ = d2ts_select(P, M, y, self.d2ts_prune_, self.d2ts_outlier_, clusters=cl)
        self.full_forest_ = full
        self.forest_ = subforest(full, self.kept_)
        # OOB of the kept trees only; optimistic after selection (V3), reported as such
        self.oob_proba_ = oob_proba_of(P, M, keep=self.kept_, fallback=full.oob_decision_function_[:, 1])

    def predict_proba(self, X):
        return self.forest_.predict_proba(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    # --- for ml_cv
    def validation_template(self):
        """The model used for validation-fold predictions inside the training data (V4 fallback, user-accepted
        for run time): stage-1 settings AND the stage-2 choice (CCP alpha / D2TS prune+outlier) fixed from this
        fit; the forest, and D2TS's tree selection on its own OOB predictions, are refitted in each split."""
        if self.variant == "untuned":
            return clone(self)
        s2 = None
        if self.variant.startswith("ccp"):
            s2 = {"ccp_alpha": self.ccp_alpha_, "ccp_quantile": self.ccp_quantile_}
        elif self.variant == "d2ts":
            s2 = {"d2ts": (self.d2ts_prune_, self.d2ts_outlier_)}
        return clone(self).set_params(stage1_params=self.params_, stage2_params=s2)

    def report(self) -> dict:
        out = {"n_trees": len(self.forest_.estimators_),
               "mean_leaves": float(np.mean([t.get_n_leaves() for t in self.forest_.estimators_]))}
        for k, v in self.params_.items():
            out[f"best_{k}"] = "None" if v is None else v
        if self.variant != "untuned":
            out.update({"stage1_inner_auc": self.stage1_inner_auc_, "best_gini_auc": self.best_gini_auc_,
                        "best_entropy_auc": self.best_entropy_auc_})
            if self.tune_by != "cv":          # stage1_inner_auc etc. are OOB AUCs then
                out["stage1_tuned_by"] = self.tune_by
            if self.tune_by == "oob_default":
                out.update({"oob_winner": describe_setting(self.oob_winner_), "winner_oob_auc": self.winner_oob_auc_,
                            "default_oob_auc": self.default_oob_auc_, "oob_gap": self.oob_gap_,
                            "oob_gap_se": self.oob_gap_se_, "decision": self.decision_})
        if self.variant.startswith("ccp"):
            out.update({"ccp_alpha": self.ccp_alpha_, "ccp_quantile": self.ccp_quantile_})
        if self.variant == "d2ts":
            out.update({"d2ts_prune": self.d2ts_prune_, "d2ts_outlier": self.d2ts_outlier_,
                        "d2ts_clusters": self.d2ts_n_clusters_, "d2ts_outlier_trees": self.d2ts_n_outlier_trees_,
                        "d2ts_min_shared_oob": self.d2ts_min_shared_})
        return out

    def diagnostics(self, X_eval, y_eval) -> dict:
        """Forest diagnostics on unseen patients (the outer test fold), plus the unpruned forest for comparison:
        strength = mean per-tree AUC; rho = mean pairwise correlation of the trees' probability outputs (V8)."""
        def stats(trees, prefix):
            V = tree_probas(trees, X_eval)
            with np.errstate(invalid="ignore", divide="ignore"):
                C = np.corrcoef(V)
            iu = np.triu_indices(len(V), 1)
            return {f"{prefix}strength": float(np.mean([_auc(y_eval, v) for v in V])),
                    f"{prefix}rho": float(np.nanmean(C[iu])) if len(V) > 1 else np.nan}
        out = stats(self.forest_.estimators_, "test_")
        if self.full_forest_ is not self.forest_:
            out.update(stats(self.full_forest_.estimators_, "unpruned_test_"))
            out["unpruned_n_trees"] = len(self.full_forest_.estimators_)
        return out
