"""Shared cross-validation tools for every feature set (raw, PCA, FA, FMM).

All feature-set notebooks import this module, so the patients, the outer splits, the classification
threshold and the metrics are identical across feature sets.

Design (agreed 2026-11-30):
- Development data: data/train.csv; the 12 frozen features are log-transformed and patients incomplete
  on any of the 16 indicators are deleted, both before cross-validation (475 patients; split seed 0).
- Outer CV: RepeatedStratifiedKFold, 5 folds x 3 repeats, random_state 2026 (15 outer folds).
- Tuning (if any) happens inside the model object (e.g. GridSearchCV with an inner 5-fold CV).
- Threshold for class labels: Youden's index on the outer training fold's predictions
  (Rainio et al. 2024, p. 2); AUC is threshold-free.
- Metrics are computed per outer test fold and then summarised; a patient's predictions are never
  averaged across repeats (Sasse et al. 2025, pp. 12-13).
- Test set (data/test.csv, same preprocessing): each final model is fitted on all development
  patients and scored once; its threshold comes from the development-set predictions.
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import classification_report, confusion_matrix, matthews_corrcoef, roc_auc_score, roc_curve
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict,
                                     train_test_split)

ROOT = Path(__file__).resolve().parents[1]
N_SPLITS, N_REPEATS, SEED = 5, 3, 2026
CLASS_NAMES = {0: "benign", 1: "malignant"}


# ---------------------------------------------------------------- data and splits
def _prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """The 16 indicators with the 12 frozen features logged; patients incomplete on any indicator deleted."""
    spec = json.loads((ROOT / "bridge" / "model_specs.json").read_text(encoding="utf-8"))
    X = df[spec["all_indicators"]].copy()
    if not (X[spec["log_features"]].dropna() > 0).all().all():
        raise ValueError("a feature to be logged has a value <= 0")
    X[spec["log_features"]] = np.log(X[spec["log_features"]])
    complete = X.notna().all(axis=1)
    return X[complete], df.loc[complete, "y"].astype(int)


def load_development_data() -> tuple[pd.DataFrame, pd.Series]:
    """The 475 development patients: 16 indicators (12 logged), outcome y. Reads train.csv only."""
    return _prepare(pd.read_csv(ROOT / "data" / "train.csv").set_index("patient_id"))


def load_test_data() -> tuple[pd.DataFrame, pd.Series, int]:
    """The test set with the same preprocessing; also returns the number of patients deleted.

    Asserts that no test patient is also a development patient.
    """
    test = pd.read_csv(ROOT / "data" / "test.csv").set_index("patient_id")
    train_ids = pd.read_csv(ROOT / "data" / "train.csv", usecols=["patient_id"])["patient_id"]
    if test.index.isin(train_ids).any():
        raise ValueError("a test patient also appears in train.csv")
    X, y = _prepare(test)
    return X, y, len(test) - len(X)


def split_pool(seed: int):
    """EDA_Python's train/test split procedure (cell eda-13) with any seed: the pooled cleaned patients
    (data/train.csv + data/test.csv), 20% test, stratified by cohort x outcome. Returns (development, test) rows."""
    pool = pd.concat([pd.read_csv(ROOT / "data" / "train.csv"), pd.read_csv(ROOT / "data" / "test.csv")])
    pool = pool.sort_values("patient_id").reset_index(drop=True)
    strata = pool["cohort"] + "_" + pool["y"].astype(str)
    return train_test_split(pool, test_size=0.20, stratify=strata, random_state=seed)


def load_split_data(seed: int):
    """Development and test sets from `split_pool(seed)`, prepared like load_development_data/load_test_data.
    Asserts that `seed` reproduces the split exported by EDA_Python (data/train.csv, data/test.csv) exactly,
    so the machine-learning notebooks always use the same patients as the EDA, CFA, LPA and FMM notebooks.
    Returns X, y, X_test, y_test, n_deleted (incomplete test patients)."""
    dev, test = split_pool(seed)
    tr0 = pd.read_csv(ROOT / "data" / "train.csv", usecols=["patient_id"]).patient_id
    te0 = pd.read_csv(ROOT / "data" / "test.csv", usecols=["patient_id"]).patient_id
    if set(dev.patient_id) != set(tr0) or set(test.patient_id) != set(te0):
        raise ValueError(f"split_pool({seed}) does not reproduce data/train.csv and data/test.csv")
    if set(dev.patient_id) & set(test.patient_id):
        raise ValueError("a patient is in both sets")
    X, y = _prepare(dev.set_index("patient_id"))
    X_test, y_test = _prepare(test.set_index("patient_id"))
    return X, y, X_test, y_test, len(test) - len(X_test)


def load_exported_data():
    """Development and test sets read directly from data/train.csv and data/test.csv (no re-splitting), prepared
    like load_development_data/load_test_data. Asserts that their patients are exactly the saved split
    (results/split_seeds.csv, written by ML_raw_RandomForest_OOB) and puts the rows in its order, so the data equal
    those of load_split_data(seed=0) used by the other machine-learning notebooks.
    Returns X, y, X_test, y_test, n_deleted (incomplete test patients)."""
    X, y = load_development_data()
    X_test, y_test, n_deleted = load_test_data()
    saved = pd.read_csv(ROOT / "results" / "split_seeds.csv")
    dev_ids = saved.loc[saved["set"] == "development", "patient_id"].tolist()
    test_ids = saved.loc[saved["set"] == "test", "patient_id"].tolist()
    if set(X.index) != set(dev_ids) or len(X) != len(dev_ids):
        raise ValueError("data/train.csv does not hold the saved development patients (results/split_seeds.csv)")
    if set(X_test.index) != set(test_ids) or len(X_test) != len(test_ids):
        raise ValueError("data/test.csv does not hold the saved test patients (results/split_seeds.csv)")
    return X.loc[dev_ids], y.loc[dev_ids], X_test.loc[test_ids], y_test.loc[test_ids], n_deleted


def saved_outer_splits(X: pd.DataFrame):
    """The outer splits (list of (repeat, fold, train_idx, test_idx)) read from results/cv_splits_seeds.csv (the
    folds of every other feature set), as positions in X. Asserts that every patient of X is in exactly one test
    fold per repeat and that the file holds no other patients."""
    table = pd.read_csv(ROOT / "results" / "cv_splits_seeds.csv")
    if set(table["patient_id"]) != set(X.index):
        raise ValueError("results/cv_splits_seeds.csv does not hold exactly the development patients")
    position = pd.Series(np.arange(len(X)), index=X.index)
    splits = []
    for (repeat, fold), part in table.groupby(["repeat", "fold"], sort=True):
        te = np.sort(position.loc[part["patient_id"]].to_numpy())
        tr = np.setdiff1d(np.arange(len(X)), te)
        splits.append((int(repeat), int(fold), tr, te))
    for repeat in table["repeat"].unique():
        tests = np.concatenate([te for r, _, _, te in splits if r == repeat])
        if len(tests) != len(X) or len(np.unique(tests)) != len(X):
            raise ValueError(f"repeat {repeat}: the test folds do not partition the development patients")
    return splits


def outer_splits(X: pd.DataFrame, y: pd.Series, seed: int | None = None):
    """The outer splits (list of (repeat, fold, train_idx, test_idx)) and a table of test-fold membership.
    seed: RepeatedStratifiedKFold's random_state (default: the module's SEED, 2026)."""
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED if seed is None else seed)
    splits, rows = [], []
    for i, (tr, te) in enumerate(cv.split(X=X, y=y)):
        repeat, fold = i // N_SPLITS + 1, i % N_SPLITS + 1
        splits.append((repeat, fold, tr, te))
        rows += [{"patient_id": pid, "repeat": repeat, "fold": fold} for pid in X.index[te]]
    return splits, pd.DataFrame(rows)


# ---------------------------------------------------------------- threshold and metrics
def youden_threshold(y_true, p) -> float:
    """Threshold maximising sensitivity + specificity - 1 (Youden's index)."""
    fpr, tpr, thr = roc_curve(y_true=y_true, y_score=p)
    best = np.argmax(tpr - fpr)
    return float(min(thr[best], 1.0))


def sensitivity_threshold(y_true, p, target: float = 0.95) -> float:
    """The highest threshold whose sensitivity on (y_true, p) is at least `target`.

    drop_intermediate=False keeps every ROC point; the default drops points on straight segments and
    can skip the exact cut-off, returning a slightly lower threshold.
    """
    fpr, tpr, thr = roc_curve(y_true=y_true, y_score=p, drop_intermediate=False)
    first = int(np.argmax(tpr >= target))
    return float(min(thr[first], 1.0))


def validation_predictions(model, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """Validation-fold probabilities inside the training data: 5-fold stratified cross_val_predict,
    so each training patient is predicted by a model that did not see them."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        return cross_val_predict(estimator=clone(model), X=X, y=y,
                                 cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
                                 method="predict_proba")[:, 1]


def _sens_target_metrics(model, X_train, y_train, y_eval, p_eval, target: float, p_val=None) -> dict:
    """`sens95_`-prefixed metrics at the threshold reaching `target` sensitivity on the validation-fold
    predictions of the training data (no AUC: it does not depend on the threshold)."""
    if p_val is None:
        p_val = validation_predictions(model=model, X=X_train, y=y_train)
    t = sensitivity_threshold(y_true=y_train, p=p_val, target=target)
    m = fold_metrics(y_true=y_eval, p=p_eval, threshold=t)
    m.pop("auc")
    out = {f"sens95_{k}": v for k, v in m.items()}
    out["sens95_val_sensitivity"] = float(np.mean(p_val[np.asarray(y_train) == 1] >= t))
    out["sens95_not_biopsied_pct"] = 100 * (m["tn"] + m["fn"]) / len(y_eval)
    out["sens95_cancers_missed"] = m["fn"]
    return out


def fold_metrics(y_true, p, threshold: float) -> dict:
    """AUC, the flattened classification report and the confusion-matrix counts of one test fold."""
    labels = (p >= threshold).astype(int)
    rep = classification_report(y_true=y_true, y_pred=labels, labels=[0, 1],
                                target_names=[CLASS_NAMES[0], CLASS_NAMES[1]],
                                output_dict=True, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true=y_true, y_pred=labels, labels=[0, 1]).ravel()
    out = {"auc": roc_auc_score(y_true=y_true, y_score=p), "threshold": threshold,
           "accuracy": rep["accuracy"],
           "sensitivity": rep["malignant"]["recall"], "specificity": rep["benign"]["recall"],
           "mcc": float(matthews_corrcoef(y_true=y_true, y_pred=labels)),
           "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    for cls in ("benign", "malignant", "macro avg", "weighted avg"):
        key = cls.replace(" avg", "_avg")
        for m in ("precision", "recall", "f1-score"):
            out[f"{key}_{m.replace('-score', '')}"] = rep[cls][m]
    return out


# ---------------------------------------------------------------- cross-validation
def _final_estimator(model):
    """The fitted pipeline inside a GridSearchCV or an en_model.ENModel (pipeline_), or the model itself."""
    if isinstance(model, GridSearchCV):
        return model.best_estimator_
    return model.pipeline_ if hasattr(model, "pipeline_") else model


def _classifier(model):
    """The final classifier: the last pipeline step, or the estimator itself (e.g. forest_pruning.RFModel).
    Never index a bare RandomForestClassifier: forest[-1] would silently return its last tree."""
    from sklearn.pipeline import Pipeline
    est = _final_estimator(model)
    return est[-1] if isinstance(est, Pipeline) else est


def _coefficients(model, X: pd.DataFrame) -> dict:
    """coef_<variable> for every coefficient of the final step, plus n_nonzero (empty if no coef_)."""
    from sklearn.pipeline import Pipeline
    pipe = _final_estimator(model)
    clf = _classifier(model)
    if not hasattr(clf, "coef_"):
        return {}
    coef = clf.coef_.ravel()
    names = pipe[:-1].get_feature_names_out() if isinstance(pipe, Pipeline) and len(pipe) > 1 else X.columns
    out = {f"coef_{n}": c for n, c in zip(names, coef)}
    out["n_nonzero"] = int(np.sum(coef != 0))
    return out


def _score(m, model, X_tr, y_tr, X_te, y_te, youden_from=("train",), sens_target=None,
           sens_from: str = "cv") -> tuple[dict, np.ndarray]:
    """Metrics of a fitted model `m` on (X_te, y_te), with thresholds from training data only.

    youden_from: the first source gives the unprefixed Youden metrics, any further source gives
    `youden<source>_`-prefixed metrics. Sources: "train" (the model's own training-fold predictions; seed-2026 EN),
    "oob" (out-of-bag, m.oob_proba_; random forests), "cv" (validation-fold predictions inside the
    training data). The validation predictions are computed once and reused for "cv" and the 95% rule.
    sens_from: where the 95%-sensitivity threshold comes from: "cv" (validation-fold predictions; default),
    "oob" (out-of-bag predictions, m.oob_proba_; random forests, no validation refits) or "inner" (the inner-CV
    predictions the model computed while fitting, m.inner_proba_; en_model.ENModel).
    Source "inner" is also available for youden_from.
    """
    row = {}
    clf = _classifier(m)
    if hasattr(clf, "n_iter_") and hasattr(clf, "max_iter"):
        row["converged"] = bool(np.max(clf.n_iter_) < clf.max_iter)
    p_test = m.predict_proba(X_te)[:, 1]
    p_val = None
    if sens_from not in ("cv", "oob", "inner"):
        raise ValueError("sens_from must be 'cv', 'oob' or 'inner'")
    if (sens_target is not None and sens_from == "cv") or "cv" in youden_from:
        template = m.validation_template() if hasattr(m, "validation_template") else model
        p_val = validation_predictions(model=template, X=X_tr, y=y_tr)
    source = {"train": lambda: m.predict_proba(X_tr)[:, 1], "oob": lambda: np.asarray(m.oob_proba_),
              "cv": lambda: p_val, "inner": lambda: np.asarray(m.inner_proba_)}
    for i, src in enumerate(youden_from):
        met = fold_metrics(y_true=y_te, p=p_test, threshold=youden_threshold(y_true=y_tr, p=source[src]()))
        if i == 0:
            row.update(met)
        else:
            met.pop("auc")
            row.update({f"youden{src}_{k}": v for k, v in met.items()})
    if isinstance(m, GridSearchCV):
        row.update({f"best_{k.split('__')[-1]}": v for k, v in m.best_params_.items()})
        row["inner_cv_auc"] = m.best_score_
    row.update(_coefficients(model=m, X=X_tr))
    if hasattr(m, "report"):
        row.update(m.report())
    if hasattr(m, "diagnostics"):
        row.update(m.diagnostics(X_te, np.asarray(y_te)))
    if sens_target is not None:
        row.update(_sens_target_metrics(model=model, X_train=X_tr, y_train=y_tr, y_eval=y_te, p_eval=p_test,
                                        target=sens_target,
                                        p_val={"oob": lambda: np.asarray(m.oob_proba_),
                                               "inner": lambda: np.asarray(m.inner_proba_),
                                               "cv": lambda: p_val}[sens_from]()))
    return row, p_test


def run_cv(model, X: pd.DataFrame, y: pd.Series, splits, feature_set: str, model_name: str,
           keep_predictions: bool = False, sens_target: float | None = None, features: dict | None = None,
           youden_from=("train",), save_models=None, sens_from: str = "cv"):
    """Fit `model` (a pipeline, GridSearchCV or forest_pruning.RFModel) on each outer training fold and score
    its test fold.

    Returns one row per outer fold: metrics, threshold, chosen hyperparameters, and, for a final step with
    `coef_`, the coefficients (on the scale the classifier saw).
    With keep_predictions=True it also returns a long table of the outer-test-fold probabilities
    (one row per patient per fold; never averaged across repeats).
    features: {(repeat, fold): (F_train, F_test)} precomputed per outer fold (latent feature sets,
    option C); the classifier then sees these instead of X's columns.
    youden_from: see `_score` ("train" for the seed-2026 EN; ("inner",) for en_model.ENModel; ("oob", "cv") for random forests).
    save_models: a folder; each fitted fold model is saved there as r{repeat}_f{fold}.joblib.
    sens_from: source of the 95%-sensitivity threshold, see `_score`.
    """
    rows, preds = [], []
    if save_models is not None:
        import joblib
        save_models = Path(save_models); save_models.mkdir(parents=True, exist_ok=True)
    for repeat, fold, tr, te in splits:
        if features is None:
            X_tr, X_te = X.iloc[tr], X.iloc[te]
        else:
            X_tr, X_te = features[(repeat, fold)]
            if not (X_tr.index.equals(X.index[tr]) and X_te.index.equals(X.index[te])):
                raise ValueError(f"features of repeat {repeat} fold {fold} do not match the split's patients")
        m = clone(model)
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)   # checked below via n_iter_
            m.fit(X_tr, y.iloc[tr])
        row = {"feature_set": feature_set, "model": model_name, "repeat": repeat, "fold": fold,
               "n_train": len(tr), "n_test": len(te)}
        scored, p_test = _score(m, model, X_tr, y.iloc[tr], X_te, y.iloc[te], youden_from, sens_target, sens_from)
        row["seconds"] = time.time() - t0
        row.update(scored)
        rows.append(row)
        if save_models is not None:
            joblib.dump(m, save_models / f"r{repeat}_f{fold}.joblib")
        if keep_predictions:
            preds.append(pd.DataFrame({"feature_set": feature_set, "model": model_name, "repeat": repeat,
                                       "fold": fold, "patient_id": X.index[te],
                                       "y": y.iloc[te].to_numpy(), "p": p_test}))
    if keep_predictions:
        return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- classifiers and latent features
def make_models() -> dict:
    """The four classifiers of ML_raw_ElasticNet, with exactly its settings (random_state 2026)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    def elastic_net_pipeline(C=1.0, l1_ratio=0.5):
        return Pipeline(steps=[("scale", StandardScaler()),
                               ("logit", LogisticRegression(C=C, l1_ratio=l1_ratio, solver="saga",
                                                            max_iter=10000, random_state=SEED))])
    grid = {"logit__C": np.logspace(start=-4, stop=4, num=17), "logit__l1_ratio": [0.0, 0.1, 0.5, 0.9, 1.0]}
    return {"elastic net, untuned": elastic_net_pipeline(C=1.0, l1_ratio=0.5),
            "elastic net, tuned": GridSearchCV(estimator=elastic_net_pipeline(), param_grid=grid, scoring="roc_auc",
                                               cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
                                               refit=True, n_jobs=-1),
            "untuned ridge": elastic_net_pipeline(C=1.0, l1_ratio=0.0),
            "unpenalized": Pipeline(steps=[("scale", StandardScaler()),
                                           ("logit", LogisticRegression(C=np.inf, solver="lbfgs", max_iter=10000))])}


def passthrough_indicators(model: str) -> list[str]:
    """The indicators of all_indicators that the factor model does not use (they enter raw)."""
    spec = json.loads((ROOT / "bridge" / "model_specs.json").read_text(encoding="utf-8"))
    own = set(spec["models"][model]["indicators"])
    return [c for c in spec["all_indicators"] if c not in own]


def _patients_hash(index) -> str:
    import hashlib
    return hashlib.sha256("|".join(map(str, index)).encode("utf-8")).hexdigest()


def latent_fold_features(transformer, X: pd.DataFrame, splits, save_dir, reuse: bool = True):
    """Option C: fit the latent transformer once per outer training fold (R), score both folds (numpy).

    Returns (features, fitted, diagnostics):
      features    {(repeat, fold): (F_train, F_test)} - latent columns + passthrough indicators;
      fitted      {(repeat, fold): fitted transformer};
      diagnostics one row per fold (the transformer's diagnostics_, seconds, reused).
    Each fold's parameters are saved to save_dir/r{repeat}_f{fold}.json with a manifest of the fold's
    patients; with reuse=True a saved fold is reloaded instead of refitted when the specification
    and the patients match.
    """
    import sys
    sys.path.insert(0, str(ROOT / "bridge"))
    from latent_features import spec_hash

    save_dir = Path(save_dir); save_dir.mkdir(parents=True, exist_ok=True)
    tr_cls = type(transformer)
    features, fitted, rows = {}, {}, []
    for repeat, fold, tr, te in splits:
        X_tr, X_te = X.iloc[tr], X.iloc[te]
        path = save_dir / f"r{repeat}_f{fold}.json"
        manifest = save_dir / f"r{repeat}_f{fold}.manifest.json"
        want = {"spec_sha256": spec_hash(), "patients_sha256": _patients_hash(X_tr.index),
                "init": {k: v for k, v in transformer.get_params().items() if k != "passthrough"}}
        t0 = time.time()
        reused = (reuse and path.exists() and manifest.exists()
                  and json.loads(manifest.read_text(encoding="utf-8")) == want)
        if reused:
            t = tr_cls.from_json(path)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UserWarning)   # problems are in diagnostics_
                t = clone(transformer).fit(X_tr)
            t.to_json(path)
            manifest.write_text(json.dumps(want), encoding="utf-8")
        t.set_params(passthrough=True)
        features[(repeat, fold)] = (t.transform(X_tr), t.transform(X_te))
        fitted[(repeat, fold)] = t
        rows.append({"repeat": repeat, "fold": fold, "n_train": len(tr), **t.diagnostics_,
                     "seconds": round(time.time() - t0, 1), "reused": reused})
    return features, fitted, pd.DataFrame(rows)


def repeat_means(results: pd.DataFrame, metric: str = "auc", reference: pd.DataFrame | None = None) -> pd.DataFrame:
    """Mean of `metric` over the 5 test folds of each repeat, per model, and the spread (max - min).

    With `reference` (e.g. the raw feature set's results on the same folds), the table holds the
    per-repeat means of the fold-by-fold difference results - reference instead. A small spread shows
    that more repeats would hardly change the estimate.
    """
    keys = ["model", "repeat", "fold"]
    d = results[keys + [metric]].copy()
    if reference is not None:
        d = d.merge(reference[keys + [metric]], on=keys, suffixes=("", "_ref"))
        if len(d) != len(results):
            raise ValueError("results and reference do not cover the same models and folds")
        d[metric] = d[metric] - d[f"{metric}_ref"]
    t = d.pivot_table(index="model", columns="repeat", values=metric, aggfunc="mean", sort=False)
    t.columns = [f"repeat_{c}" for c in t.columns]
    t["mean"] = t.mean(axis=1)
    t["spread"] = t[[c for c in t.columns if c.startswith("repeat_")]].max(axis=1) - \
        t[[c for c in t.columns if c.startswith("repeat_")]].min(axis=1)
    return t.round(4).reset_index()


def paired_vs_reference(results: pd.DataFrame, reference: pd.DataFrame,
                        metrics=("auc", "sensitivity", "specificity", "accuracy"),
                        model_map: dict | None = None) -> pd.DataFrame:
    """Fold-by-fold differences (results − reference) for each model on the same outer folds.
    model_map: {model in results: model in reference} to compare different models (e.g. RF vs EN, or a
    pruned forest vs the unpruned one); only the mapped models are compared."""
    keys = ["model", "repeat", "fold"]
    if model_map is not None:
        results = results[results["model"].isin(model_map)]
        reference = pd.concat([reference[reference["model"] == v].assign(model=k) for k, v in model_map.items()])
    m = results[keys + list(metrics)].merge(reference[keys + list(metrics)], on=keys, suffixes=("", "_ref"))
    if len(m) != len(results):
        raise ValueError("results and reference do not cover the same models and folds")
    lower_is_better = {"brier"}
    tol = 1e-9            # differences below this are equal (CSV round-trip noise, not a real difference)
    rows = []
    for name, g in m.groupby("model", sort=False):
        for k in metrics:
            d = g[k] - g[f"{k}_ref"]
            better = (d < -tol) if k in lower_is_better else (d > tol)
            rows.append({"model": name, "metric": k, "mean_difference": round(d.mean(), 3),
                         "sd_difference": round(d.std(ddof=1), 3), "min": round(d.min(), 3),
                         "max": round(d.max(), 3), "folds_better": int(better.sum()),
                         "folds_equal": int((d.abs() <= tol).sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- test set
def evaluate_test(model, X_dev: pd.DataFrame, y_dev: pd.Series, X_test: pd.DataFrame, y_test: pd.Series,
                  feature_set: str, model_name: str, sens_target: float | None = None, youden_from=("train",),
                  sens_from: str = "cv"):
    """Fit `model` on all development patients and score the test set once.

    The thresholds come from development-set predictions (training-fit, OOB or validation-fold), never
    from the test set (Rainio et al. 2024, p. 2). Returns (metrics row, test-prediction table, fitted model).
    """
    m = clone(model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)   # checked below via n_iter_
        m.fit(X_dev, y_dev)
    row = {"feature_set": feature_set, "model": model_name, "n_dev": len(X_dev), "n_test": len(X_test)}
    scored, p_test = _score(m, model, X_dev, y_dev, X_test, y_test, youden_from, sens_target, sens_from)
    row.update(scored)
    preds = pd.DataFrame({"feature_set": feature_set, "model": model_name, "patient_id": X_test.index,
                          "y": y_test.to_numpy(), "p": p_test})
    return row, preds, m


def coefficient_counts(final_models: dict) -> pd.DataFrame:
    """Three columns: model, nonzero_coef, zero_coef (coefficients of each fitted final model)."""
    rows = []
    for name, m in final_models.items():
        coef = _classifier(m).coef_.ravel()
        rows.append({"model": name, "nonzero_coef": int(np.sum(coef != 0)),
                     "zero_coef": int(np.sum(coef == 0))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- summaries and plots
SUMMARY_METRICS = ["auc", "sensitivity", "specificity", "accuracy", "mcc", "malignant_precision",
                   "benign_precision", "malignant_f1", "benign_f1", "macro_avg_f1", "threshold"]


SENS95_METRICS = ["sens95_threshold", "sens95_val_sensitivity", "sens95_sensitivity", "sens95_specificity",
                  "sens95_accuracy", "sens95_mcc", "sens95_not_biopsied_pct", "sens95_cancers_missed"]


def test_bootstrap_ci(y, p, threshold: float, sens95_threshold: float | None = None, n_boot: int = 1000,
                      seed: int = SEED, level: float = 0.95) -> pd.DataFrame:
    """95% percentile bootstrap CIs of the test-set metrics (as Saeheaw 2026, p. 11: stratified resamples with
    replacement). Thresholds stay fixed (chosen on development data); only the test patients are resampled,
    each class within itself. Rows: metric, estimate (on the full test set), ci_low, ci_high."""
    y, p = np.asarray(y), np.asarray(p)
    def metrics(yy, pp):
        lab = (pp >= threshold).astype(int)
        tp, tn = int(((lab == 1) & (yy == 1)).sum()), int(((lab == 0) & (yy == 0)).sum())
        fp, fn = int(((lab == 1) & (yy == 0)).sum()), int(((lab == 0) & (yy == 1)).sum())
        out = {"auc": roc_auc_score(y_true=yy, y_score=pp), "accuracy": (tp + tn) / len(yy),
               "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
               "malignant_f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
               "mcc": matthews_corrcoef(y_true=yy, y_pred=lab)}
        if sens95_threshold is not None:
            lab95 = (pp >= sens95_threshold).astype(int)
            out.update({"sens95_sensitivity": float(np.mean(lab95[yy == 1] == 1)),
                        "sens95_specificity": float(np.mean(lab95[yy == 0] == 0)),
                        "sens95_mcc": matthews_corrcoef(y_true=yy, y_pred=lab95)})
        return out
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    boot = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(pos, size=len(pos), replace=True), rng.choice(neg, size=len(neg), replace=True)])
        boot.append(metrics(y[i], p[i]))
    boot, est, a = pd.DataFrame(boot), metrics(y, p), (1 - level) / 2
    return pd.DataFrame({"metric": list(est), "estimate": [float(est[k]) for k in est],
                         "ci_low": [float(boot[k].quantile(a)) for k in est],
                         "ci_high": [float(boot[k].quantile(1 - a)) for k in est]})


def summarise(results: pd.DataFrame, metrics=SUMMARY_METRICS) -> pd.DataFrame:
    """Mean and SD over the outer folds, per feature set and model."""
    g = results.groupby(["feature_set", "model"], sort=False)[metrics]
    out = g.mean().round(3).astype(str) + " ± " + g.std(ddof=1).round(3).astype(str)
    return out.reset_index()


def report_table(results: pd.DataFrame, model_name: str, prefix: str = "") -> pd.DataFrame:
    """The classification report averaged over the outer folds (mean ± SD), one model.
    prefix="sens95_" gives the report at the 95%-sensitivity threshold."""
    r = results[results["model"] == model_name]
    rows = []
    for cls in ("benign", "malignant", "macro_avg", "weighted_avg"):
        row = {"class": cls.replace("_avg", " avg")}
        for m in ("precision", "recall", "f1"):
            v = r[f"{prefix}{cls}_{m}"]
            row[m] = f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"
        rows.append(row)
    acc = r[f"{prefix}accuracy"]
    rows.append({"class": "accuracy", "precision": "", "recall": "",
                 "f1": f"{acc.mean():.3f} ± {acc.std(ddof=1):.3f}"})
    return pd.DataFrame(rows)


def plot_confusion(results: pd.DataFrame, model_name: str, title: str = "", prefix: str = ""):
    """Seaborn heatmaps: counts summed over the 5 test folds of each repeat (each patient once),
    one panel per repeat plus the mean over repeats. prefix="sens95_" for the 95%-sensitivity threshold."""
    r = results[results["model"] == model_name]
    per_repeat = (r.groupby("repeat")[[f"{prefix}{k}" for k in ("tn", "fp", "fn", "tp")]].sum()
                  .rename(columns=lambda c: c[len(prefix):]))
    mats = [np.array([[row.tn, row.fp], [row.fn, row.tp]]) for row in per_repeat.itertuples()]
    panels = [(f"Repeat {rep}", m, "d") for rep, m in zip(per_repeat.index, mats)]
    panels.append(("Mean over repeats", np.mean(mats, axis=0), ".1f"))
    ncols = 2
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5.8 * ncols, 5.2 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    labels = [CLASS_NAMES[0], CLASS_NAMES[1]]
    for ax, (name, mat, fmt) in zip(axes, panels):
        sns.heatmap(data=mat, annot=True, fmt=fmt, cmap="Blues", cbar=False, ax=ax,
                    xticklabels=labels, yticklabels=labels, annot_kws={"size": 16})
        ax.set_title(name, fontsize=13); ax.set_xlabel("Predicted", fontsize=12); ax.set_ylabel("True", fontsize=12)
    fig.suptitle(title or f"Confusion matrices — {model_name}", fontsize=14)
    fig.tight_layout()
    return fig


def plot_confusion_counts(tn: int, fp: int, fn: int, tp: int, title: str, ax=None):
    """One seaborn heatmap of a single confusion matrix (e.g. the test set)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.8, 5.2))
    labels = [CLASS_NAMES[0], CLASS_NAMES[1]]
    sns.heatmap(data=np.array([[tn, fp], [fn, tp]]), annot=True, fmt="d", cmap="Blues", cbar=False,
                ax=ax, xticklabels=labels, yticklabels=labels, annot_kws={"size": 16})
    ax.set_title(title, fontsize=13); ax.set_xlabel("Predicted", fontsize=12); ax.set_ylabel("True", fontsize=12)
    return ax


FPR_GRID = np.linspace(start=0.0, stop=1.0, num=101)


def plot_cv_roc(predictions: pd.DataFrame, model_name: str, ax=None):
    """The ROC curve of every outer test fold (faint) and their mean curve (TPR interpolated on a
    common FPR grid); the legend gives the mean ± SD of the fold AUCs."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    p = predictions[predictions["model"] == model_name]
    tprs, aucs = [], []
    for _, g in p.groupby(["repeat", "fold"]):
        fpr, tpr, _ = roc_curve(y_true=g["y"], y_score=g["p"])
        ax.plot(fpr, tpr, color="tab:blue", alpha=0.15, linewidth=1)
        t = np.interp(FPR_GRID, fpr, tpr); t[0] = 0.0
        tprs.append(t); aucs.append(roc_auc_score(y_true=g["y"], y_score=g["p"]))
    mean_tpr = np.mean(tprs, axis=0); mean_tpr[-1] = 1.0
    ax.plot(FPR_GRID, mean_tpr, color="tab:blue", linewidth=2.5,
            label=f"mean of {len(aucs)} folds (AUC {np.mean(aucs):.3f} ± {np.std(aucs, ddof=1):.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1, label="chance")
    ax.set_xlabel("False positive rate (1 − specificity)"); ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title(model_name); ax.legend(loc="lower right", fontsize=8); ax.set_aspect("equal")
    return ax


def plot_test_roc(predictions: pd.DataFrame, title: str = "Test set", ax=None, colors: dict | None = None):
    """One ROC curve per model on the test set (`colors`: optional {model: color})."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 5.5))
    for name, g in predictions.groupby("model", sort=False):
        fpr, tpr, _ = roc_curve(y_true=g["y"], y_score=g["p"])
        ax.plot(fpr, tpr, linewidth=2, color=(colors or {}).get(name), label=f"{name} (AUC {roc_auc_score(y_true=g['y'], y_score=g['p']):.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1, label="chance")
    ax.set_xlabel("False positive rate (1 − specificity)"); ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title(title); ax.legend(loc="lower right", fontsize=8); ax.set_aspect("equal")
    return ax


def selection_frequency(results: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Per variable: % of outer folds with a non-zero coefficient, and mean ± SD of the coefficient."""
    r = results[results["model"] == model_name]
    cols = [c for c in r.columns if c.startswith("coef_")]
    out = pd.DataFrame({"variable": [c[5:] for c in cols],
                        "selected_pct": [round(100 * (r[c] != 0).mean(), 1) for c in cols],
                        "coef_mean": [round(r[c].mean(), 3) for c in cols],
                        "coef_sd": [round(r[c].std(ddof=1), 3) for c in cols]})
    return out.sort_values(by=["selected_pct", "coef_mean"], key=lambda s: s.abs() if s.name == "coef_mean" else s,
                           ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- random forests: importance and bias-variance
DOUBLETS = {"RBC + HGB": ["RBC", "HGB"], "tPSA + fPSA": ["tPSA", "fPSA"],
            "ALT + AST": ["ALT", "AST"], "PMN + MONOC": ["PMN", "MONOC"]}


def _permuted_auc_drop(model, X_te: pd.DataFrame, y_te, columns: list[str], n_repeats: int, rng) -> np.ndarray:
    """AUC drops when `columns` are shuffled together (one row permutation per repeat)."""
    base = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])
    drops = []
    for _ in range(n_repeats):
        Xp = X_te.copy()
        perm = rng.permutation(len(Xp))
        Xp[columns] = X_te[columns].to_numpy()[perm]
        drops.append(base - roc_auc_score(y_te, model.predict_proba(Xp)[:, 1]))
    return np.array(drops)


def importance_fold(model, X_te: pd.DataFrame, y_te, groups: dict | None = None, n_repeats: int = 10,
                    seed: int = SEED, shap_values: pd.DataFrame | None = None,
                    impurity_name: str | None = "MDI", with_shap: bool = True) -> pd.DataFrame:
    """One outer test fold: impurity importance (MDI for forests, "gain" for XGBoost; from the training splits;
    impurity_name=None skips it, e.g. KNN and GPC, which have no impurity importance),
    permutation importance (AUC drop on the test fold, n_repeats shuffles), grouped permutation (`groups`
    shuffled jointly) and mean |SHAP| (probability of malignant). SHAP: TreeSHAP unless precomputed
    `shap_values` are given (XGBoost, KNN: shap_permutation_fold); with_shap=False skips it (GPC).
    Long table: unit, kind ('single'/'group'), method, value."""
    import shap
    forest = model.forest_ if hasattr(model, "forest_") else model
    rng = np.random.default_rng(seed)
    rows = [] if impurity_name is None else \
        [{"unit": c, "kind": "single", "method": impurity_name, "value": float(v)}
         for c, v in zip(X_te.columns, forest.feature_importances_)]
    for c in X_te.columns:
        d = _permuted_auc_drop(model, X_te, y_te, [c], n_repeats, rng)
        rows.append({"unit": c, "kind": "single", "method": "permutation", "value": float(d.mean()),
                     "sd": float(d.std(ddof=1))})
    for g, cols in (groups or {}).items():
        d = _permuted_auc_drop(model, X_te, y_te, cols, n_repeats, rng)
        rows.append({"unit": g, "kind": "group", "method": "grouped permutation", "value": float(d.mean()),
                     "sd": float(d.std(ddof=1))})
    if not with_shap:
        return pd.DataFrame(rows)
    if shap_values is None:
        sv = shap.TreeExplainer(forest).shap_values(X_te)
        sv = sv[..., 1] if np.ndim(sv) == 3 else (sv[1] if isinstance(sv, list) else sv)
    else:
        sv = shap_values.loc[X_te.index, list(X_te.columns)].to_numpy()
    rows += [{"unit": c, "kind": "single", "method": "SHAP", "value": float(v)}
             for c, v in zip(X_te.columns, np.abs(sv).mean(axis=0))]
    return pd.DataFrame(rows)


def shap_permutation_fold(model, X_tr: pd.DataFrame, X_te: pd.DataFrame, n_background: int = 100,
                          max_evals: int = 500, seed: int = SEED):
    """Permutation SHAP on the predicted probability of malignant (any model, e.g. XGBoost dart, where TreeSHAP
    is not exact). Background: `n_background` training patients drawn with `seed`; E[f(X)] = the model's mean
    predicted probability over them, and E[f(X)] + the row sum of SHAP values = the predicted probability.
    Returns (SHAP values as a DataFrame, E[f(X)])."""
    import shap
    bg = X_tr.sample(n=min(n_background, len(X_tr)), random_state=seed)
    cols = list(X_te.columns)
    f = lambda d: model.predict_proba(pd.DataFrame(np.asarray(d), columns=cols))[:, 1]
    ex = shap.PermutationExplainer(model=f, masker=shap.maskers.Independent(data=bg, max_samples=len(bg)), seed=seed)
    e = ex(X_te, max_evals=max_evals, silent=True)
    return pd.DataFrame(e.values, index=X_te.index, columns=cols), float(np.mean(e.base_values))


def shap_values_fold(model, X_te: pd.DataFrame):
    """Per-patient SHAP values (probability of malignant) and the explainer's expected value."""
    import shap
    forest = model.forest_ if hasattr(model, "forest_") else model
    ex = shap.TreeExplainer(forest)
    sv = ex.shap_values(X_te)
    sv = sv[..., 1] if np.ndim(sv) == 3 else (sv[1] if isinstance(sv, list) else sv)
    ev = np.atleast_1d(ex.expected_value)
    return pd.DataFrame(sv, index=X_te.index, columns=X_te.columns), float(ev[-1])


def importance_agreement(imp: pd.DataFrame, methods=("MDI", "permutation", "SHAP"), top: int = 5):
    """Agreement between importance methods (single indicators) over the folds.

    Returns (pairs, stability): pairs = per method pair, mean ± SD over folds of the Spearman correlation of
    the rankings and the mean top-`top` overlap; stability = per method, the mean pairwise Spearman
    correlation of its rankings between folds (how reproducible the method's ranking is)."""
    from itertools import combinations
    from scipy.stats import spearmanr
    s = imp[(imp["kind"] == "single") & imp["method"].isin(methods)]
    W = s.pivot_table(index=["model", "repeat", "fold", "unit"], columns="method", values="value").reset_index()
    pairs = []
    for a, b in combinations(methods, 2):
        rho, ov = [], []
        for _, g in W.groupby(["model", "repeat", "fold"]):
            rho.append(spearmanr(g[a], g[b]).statistic)
            ov.append(len(set(g.nlargest(top, a)["unit"]) & set(g.nlargest(top, b)["unit"])))
        pairs.append({"methods": f"{a} vs {b}", "spearman_mean": np.mean(rho), "spearman_sd": np.std(rho, ddof=1),
                      f"top{top}_overlap_mean": np.mean(ov)})
    stab = []
    for meth in methods:
        for mod, g in W.groupby("model"):
            R = g.pivot_table(index=["repeat", "fold"], columns="unit", values=meth)
            c = [spearmanr(R.iloc[i], R.iloc[j]).statistic for i, j in combinations(range(len(R)), 2)]
            stab.append({"model": mod, "method": meth, "fold_to_fold_spearman": np.mean(c)})
    return pd.DataFrame(pairs).round(3), pd.DataFrame(stab).round(3)


def bias_variance(make_forest, X: pd.DataFrame, y: pd.Series, splits, settings: list, n_boot: int = 15,
                  seed: int = SEED) -> pd.DataFrame:
    """Bias-variance decomposition of the squared error of the predicted probability (Brier score).

    For each outer fold in `splits` and each setting s, `make_forest(fold_key, s, X_boot, y_boot)` returns a
    fitted model trained on a bootstrap resample of that fold's training data; it predicts the fold's test
    patients. Per patient: bias^2 = (mean p - y)^2 (includes irreducible noise), variance = mean (p - mean p)^2,
    expected Brier = mean (p - y)^2 = bias^2 + variance. Averaged over the test patients of all folds."""
    rows = []
    for repeat, fold, tr, te in splits:
        rng = np.random.default_rng(seed + 100 * repeat + fold)
        boots = [rng.integers(0, len(tr), len(tr)) for _ in range(n_boot)]
        yt = y.iloc[te].to_numpy()
        for s in settings:
            Pm = np.vstack([make_forest((repeat, fold), s, X.iloc[tr].iloc[b], y.iloc[tr].iloc[b])
                            .predict_proba(X.iloc[te])[:, 1] for b in boots])
            pbar = Pm.mean(axis=0)
            rows.append({"repeat": repeat, "fold": fold, "setting": s,
                         "bias2": float(np.mean((pbar - yt) ** 2)),
                         "variance": float(np.mean(Pm.var(axis=0))),
                         "brier": float(np.mean((Pm - yt) ** 2))})
    return pd.DataFrame(rows)
