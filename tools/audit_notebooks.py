"""Audit: do the main-folder notebooks' saved outputs agree with the files in results/?

Usage (from the project root, after tools/results_map.py):  python tools/audit_notebooks.py
For every notebook: execution order (code cells numbered 1, 2, 3, ... without gaps), error outputs, stderr outputs.
For every notebook that writes cv_<stem>.csv / test_<stem>.csv: per model, the mean and SD of CV AUC, the test AUC and
its bootstrap CI (test_<stem>_ci.csv) are looked up in the notebook's saved outputs (text, as 3 or 4 decimals).
A value not found is listed. Output: results_manifests/audit_notebooks.tsv and a printed summary.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_manifests" / "audit_notebooks.tsv"


def output_text(nb: dict) -> str:
    parts = []
    for c in nb["cells"]:
        for o in c.get("outputs", []):
            if "text" in o:
                parts.append("".join(o["text"]))
            for key in ("text/plain", "text/html", "text/markdown"):
                if key in o.get("data", {}):
                    parts.append("".join(o["data"][key]))
    return "\n".join(parts)


def found(x: float, text: str) -> bool:
    candidates = {f"{x:.3f}", f"{x:.4f}", f"{round(x, 3)}", f"{round(x, 4)}"}
    return any(c in text for c in candidates)


def execution_check(nb: dict) -> tuple[str, int, int]:
    counts = [c.get("execution_count") for c in nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).strip()]
    order = "ok" if counts == list(range(1, len(counts) + 1)) else f"not in order: {counts[:6]}..."
    errors = sum(o.get("output_type") == "error" for c in nb["cells"] for o in c.get("outputs", []))
    stderr = sum(o.get("name") == "stderr" for c in nb["cells"] for o in c.get("outputs", []))
    return order, errors, stderr


def main() -> None:
    writer_map = json.loads((ROOT / "results_manifests" / "writer_map.json").read_text(encoding="utf-8"))
    rows = []
    for nb_path in sorted(ROOT.glob("*.ipynb")):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        order, errors, stderr = execution_check(nb=nb)
        text = output_text(nb=nb)
        written = writer_map.get(nb_path.name, [])
        stems = sorted({re.sub(r"^results/cv_|\.csv$", "", w) for w in written
                        if re.match(r"results/cv_[^/]+\.csv$", w) and not w.endswith("_predictions.csv")})
        missing, checked = [], 0
        for stem in stems:
            cv = pd.read_csv(ROOT / "results" / f"cv_{stem}.csv")
            if not {"model", "auc"} <= set(cv.columns):          # e.g. cv_splits_seeds.csv
                continue
            test_path = ROOT / "results" / f"test_{stem}.csv"
            ci_path = ROOT / "results" / f"test_{stem}_ci.csv"
            test = pd.read_csv(test_path) if test_path.exists() else None
            ci = pd.read_csv(ci_path) if ci_path.exists() else None
            for model, g in cv.groupby("model"):
                vals = {"cv_auc_mean": g["auc"].mean(), "cv_auc_sd": g["auc"].std(ddof=1)}
                if test is not None and model in set(test["model"]):
                    vals["test_auc"] = float(test.loc[test["model"] == model, "auc"].iloc[0])
                if ci is not None:
                    r = ci[(ci["model"] == model) & (ci["metric"] == "auc")]
                    if len(r):
                        vals["test_auc_ci_low"], vals["test_auc_ci_high"] = float(r["ci_low"].iloc[0]), float(r["ci_high"].iloc[0])
                for k, v in vals.items():
                    checked += 1
                    if not found(x=v, text=text):
                        missing.append(f"{stem} | {model} | {k}={v:.4f}")
        rows.append({"notebook": nb_path.name, "execution_order": order, "errors": errors, "stderr_outputs": stderr,
                     "result_stems": len(stems), "values_checked": checked, "values_not_found": len(missing),
                     "not_found": "; ".join(missing)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT, sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(df.drop(columns="not_found").to_string(index=False))
    for r in rows:
        if r["not_found"]:
            print(f"\n{r['notebook']}:\n  " + "\n  ".join(r["not_found"].split("; ")))


if __name__ == "__main__":
    main()
