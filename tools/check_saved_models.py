"""Do the saved final models reproduce the saved test-set predictions?

Usage (from the project root, after tools/results_map.py):  python tools/check_saved_models.py
For every notebook that saves final models (results/*_models/<dir>/final_{untuned,tuned}.joblib): rebuild the test
features as the notebook did (raw features, or the saved latent / PCA transformer from results/params_<TAG>_seeds.json),
predict with the saved model, and compare with test_<stem>_predictions.csv (same patients, same order).
This is the check the Streamlit app depends on. Output: results_manifests/check_saved_models.tsv.
"""
from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ml"), str(ROOT / "bridge")]
import ml_cv                                                    # noqa: E402
from latent_features import CFATransformer, FMMTransformer, PCATransformer, SubsetPCATransformer   # noqa: E402

warnings.filterwarnings("ignore", category=DeprecationWarning)


def transformer_for(notebook: str):
    """Test-feature builder used by the notebook (None = raw features)."""
    tag = re.match(r"ML_(raw|FA_M3|FA_M4|FMM_M3|FMM_M4|PCA_all|PCA_vif)_", notebook).group(1)
    params = ROOT / "results" / f"params_{'PCA' if tag == 'PCA_all' else tag}_seeds.json"
    if tag == "raw":
        return None
    if tag.startswith("FA"):
        return CFATransformer.from_json(params)
    if tag.startswith("FMM"):
        return FMMTransformer.from_json(params)
    if tag == "PCA_all":
        return PCATransformer.from_json(params).set_params(passthrough=True)
    return SubsetPCATransformer.from_json(params).set_params(passthrough=True)


def main() -> None:
    writer_map = json.loads((ROOT / "results_manifests" / "writer_map.json").read_text(encoding="utf-8"))
    X, y, X_test, y_test, _ = ml_cv.load_split_data(seed=0)
    full = pd.concat([X, X_test])
    rows = []
    for nb, written in sorted(writer_map.items()):
        finals = [w for w in written if re.search(r"_models/[^/]+/final_(untuned|tuned)\.joblib$", w)
                  and not w.startswith("results/en_models/")]          # elastic nets: checked below, all 4 models
        preds = [w for w in written if re.match(r"results/test_.+_predictions\.csv$", w)]
        if not finals or not preds:
            continue
        P = pd.read_csv(ROOT / preds[0])
        T = transformer_for(notebook=nb)
        for f in finals:
            variant = re.search(r"final_(untuned|tuned)", f).group(1)
            g = P[P["model"].str.endswith(f", {variant}")]
            Xt = full.loc[g["patient_id"]]
            F = Xt if T is None else T.transform(Xt)
            try:
                model = joblib.load(ROOT / f)
                p = model.predict_proba(F)[:, 1]
                diff = float(np.max(np.abs(p - g["p"].to_numpy())))
                status = "ok" if diff < 1e-9 else ("ok (float noise)" if diff < 1e-6 else "MISMATCH")
            except Exception as e:                                  # e.g. a package-version change
                diff, status = np.nan, f"ERROR: {type(e).__name__}: {str(e)[:120]}"
            rows.append({"notebook": nb, "model_file": f, "n_test": len(g), "max_abs_diff": diff, "status": status})
    # Elastic nets (saved since 2026-12-06): results/en_models/<TAG>_seeds/final_<variant>.joblib, four models each
    en_name = {"untuned": "elastic net, untuned", "tuned": "elastic net, tuned", "ridge": "untuned ridge",
               "unpenalized": "unpenalized"}
    en_nb = {"raw": "ML_raw_ElasticNet", "FA_M4": "ML_FA_M4_ElasticNet", "FMM_M4": "ML_FMM_M4_ElasticNet",
             "PCA": "ML_PCA_all_ElasticNet", "PCA_vif": "ML_PCA_vif_ElasticNet"}
    for tag, nb in en_nb.items():
        P = pd.read_csv(ROOT / "results" / f"test_{tag}_elasticnet_seeds_predictions.csv")
        T = transformer_for(notebook=f"{nb}.ipynb")
        files = sorted((ROOT / "results" / "en_models" / f"{tag}_seeds").glob("final_*.joblib"))
        if not files:
            rows.append({"notebook": f"{nb}.ipynb", "model_file": f"results/en_models/{tag}_seeds/ (none)", "n_test": 0,
                         "max_abs_diff": np.nan, "status": "MISSING"})
        for path in files:
            g = P[P["model"] == en_name[path.stem.removeprefix("final_")]]
            Xt = full.loc[g["patient_id"]]
            F = Xt if T is None else T.transform(Xt)
            try:
                p = joblib.load(path).predict_proba(F)[:, 1]
                diff = float(np.max(np.abs(p - g["p"].to_numpy())))
                status = "ok" if diff < 1e-9 else ("ok (float noise)" if diff < 1e-6 else "MISMATCH")
            except Exception as e:
                diff, status = np.nan, f"ERROR: {type(e).__name__}: {str(e)[:120]}"
            rows.append({"notebook": f"{nb}.ipynb", "model_file": path.relative_to(ROOT).as_posix(), "n_test": len(g),
                         "max_abs_diff": diff, "status": status})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results_manifests" / "check_saved_models.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
