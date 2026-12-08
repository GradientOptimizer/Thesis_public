"""Write Estimates_Results.md: the estimates of every latent model the ML models use, and their check against the
notebooks that justify them.

Usage (from the project root):  python tools/make_estimates_results.py
Sources:
- bridge estimates: results/params_<TAG>_seeds.json (FA/FMM M3 and M4: fitted through bridge/fit_cfa.R / fit_fmm.R
  on the 475 ML development patients; PCA_all / PCA_vif: written by PCA_all.ipynb / PCA_vif.ipynb). If a file has been
  archived to "old versions/results/", that copy is read.
- notebook check: the saved outputs of CFA_R_M3_M4, FMM_R_M3_M4, PCA_all and PCA_vif. The notebooks print estimates
  rounded to 3 decimals, so a value "matches" when its 3-decimal rounding appears in the notebook's output
  (|difference| <= 0.001). The FMM notebook prints only K and class sizes (class sizes as percentages, 1 decimal).
The short readings between the tables are written in the template below.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Estimates_Results.md"


def params_file(tag: str) -> Path:
    for base in (ROOT / "results", ROOT / "old versions" / "results"):
        p = base / f"params_{tag}_seeds.json"
        if p.exists():
            return p
    raise FileNotFoundError(tag)


def output_blocks(name: str) -> list[str]:
    """Text of every output of the notebook (one string per output)."""
    nb = json.loads((ROOT / name).read_text(encoding="utf-8"))
    return ["".join(o.get("text", "")) or "".join(o.get("data", {}).get("text/plain", ""))
            for c in nb["cells"] for o in c.get("outputs", [])]


def table(blocks: list[str], header: list[str]) -> list[dict]:
    """Rows of every printed table (R data.frame or pandas) whose header line contains all of `header`."""
    rows = []
    for b in blocks:
        hdr = None
        for line in b.split("\n"):
            tok = line.replace("variance kept", "variance_kept").split()
            if all(h in tok for h in header):
                hdr = tok
                continue
            if hdr and tok and len(tok) == len(hdr) + 1:
                rows.append({"_index": tok[0], **dict(zip(hdr, tok[1:]))})
            elif hdr and tok:
                hdr = None
    return rows


def phi(blocks: list[str], model: str) -> dict:
    """Lower triangle of 'Factor correlations (Phi), <model>' printed by CFA_R_M3_M4."""
    for b in blocks:
        if f"Factor correlations (Phi), {model}" in b:
            part = b.split(f"Factor correlations (Phi), {model}")[1].strip().split("\n\n")[0].split("\n")[1:]
            names = [line.split()[0] for line in part]
            return {(names[j], names[i]): float(line.split()[1 + j])
                    for i, line in enumerate(part) for j in range(i)}
    raise ValueError(model)


def f3(x: float) -> str:
    return f"{x:.3f}".replace("-", "−")


def verdict(d: float, tol: float) -> str:
    return "match" if d <= tol + 1e-9 else f"differs by {d:.3f}"


def cfa_section(tag: str, model: str, blocks: list[str]) -> tuple[str, float]:
    d = json.loads(params_file(tag).read_text(encoding="utf-8"))["params"]
    ind, fac = d["indicators"], d["factors"]
    nbrow = {r["indicator"]: r for r in table(blocks=blocks, header=["std_loading", "residual_variance"])
             if r["model"] == model}
    worst = 0.0
    rows = ["| Indicator | Factor | Loading (bridge, z scale) | Residual variance (bridge, z scale) | "
            "Std. loading: bridge / notebook | Std. residual variance: bridge / notebook | Check |",
            "|---|---|---|---|---|---|---|"]
    for i, name in enumerate(ind):
        f = fac[[j for j, v in enumerate(d["lambda"][i]) if v != 0][0]]
        lam = max(abs(v) for v in d["lambda"][i])
        sl, rv = float(nbrow[name]["std_loading"]), float(nbrow[name]["residual_variance"])
        # each indicator loads on one factor, so its standardized residual variance is 1 - (std. loading)^2;
        # the bridge's theta is the residual variance on the z scale, a different quantity
        bsl, brv = d["std_loadings"][i], 1 - d["std_loadings"][i] ** 2
        diff = max(abs(round(bsl, 3) - sl), abs(round(brv, 3) - rv))
        worst = max(worst, diff)
        rows.append(f"| {name} | {f} | {f3(lam)} | {f3(d['theta'][i])} | {f3(bsl)} / {f3(sl)} | "
                    f"{f3(brv)} / {f3(rv)} | {verdict(diff, 0.001)} |")
    ph = phi(blocks=blocks, model=model)
    rows += ["", "| Factor pair | Correlation: bridge / notebook | Check |", "|---|---|---|"]
    for i in range(len(fac)):
        for j in range(i):
            key = (fac[j].lower(), fac[i].lower())
            r, rn = d["psi"][i][j], ph[key]
            worst = max(worst, abs(round(r, 3) - rn))
            rows.append(f"| {fac[j]} – {fac[i]} | {f3(r)} / {f3(rn)} | {verdict(abs(round(r, 3) - rn), 0.001)} |")
    head = (f"Bridge: n = {d['n']} patients; log-likelihood {d['loglik']:.3f}; converged {d['converged']}, "
            f"admissible {d['admissible']}; R {d['versions']['R']}, lavaan {d['versions']['lavaan']}.")
    return head + "\n\n" + "\n".join(rows), worst


def fmm_section(tag: str, model: str, blocks: list[str]) -> tuple[str, float, str]:
    d = json.loads(params_file(tag).read_text(encoding="utf-8"))["params"]
    ind, fac, K = d["indicators"], d["factors"], d["K_used"]
    nb = [r for r in table(blocks=blocks, header=["class", "erythroid_mean"]) if r["model"] == model and r["K"] == str(K)]
    sizes = [r for r in table(blocks=blocks, header=["class1_pct", "class2_pct"]) if r["model"] == model and r["K"] == str(K)][0]
    nb_pct = [float(sizes["class1_pct"]), float(sizes["class2_pct"])]
    pct = [100 * w for w in d["w"]]
    swapped = abs(pct[0] - nb_pct[1]) < abs(pct[0] - nb_pct[0])
    # the notebook's non-reference class, from the bridge's estimates: if the classes are swapped, the reference
    # changes: mean -alpha / sqrt(psi), variance 1 / psi (factors rescaled so the new reference class has variance 1)
    a, v = d["alpha"][1], [d["psi"][1][j][j] for j in range(len(fac))]
    conv = ([(-a[j] / v[j] ** 0.5, 1 / v[j]) for j in range(len(fac))] if swapped else list(zip(a, v)))
    r2 = [r for r in nb if r["class"] == "2"][0]
    worst = max(abs(pct[1 if swapped else 0] - nb_pct[0]), abs(pct[0 if swapped else 1] - nb_pct[1])) / 100
    rows = [f"Bridge: n = {d['n']} patients; K = {K}; log-likelihood {d['loglik']:.3f}; "
            f"{d['diagnostics']['starts_per_round']} random starts (seed {d['diagnostics']['seed']}), best solution "
            f"replicated {d['diagnostics']['replications']} times.", "",
            "| Class (bridge) | Share | Factor means (bridge class 1 = reference) | Factor variances |", "|---|---|---|---|"]
    for k in range(K):
        means = ", ".join(f"{fac[j]} {f3(x)}" for j, x in enumerate(d["alpha"][k]))
        var = ", ".join(f"{fac[j]} {f3(d['psi'][k][j][j])}" for j in range(len(fac)))
        rows.append(f"| {k + 1} | {pct[k]:.1f}% | {means} | {var} |")
    rows += ["", f"Against the notebook (its non-reference class, printed at 2 decimals; bridge "
             f"{'classes swapped and re-referenced' if swapped else 'same class order'}):", "",
             "| Factor | Mean: bridge / notebook | Variance: bridge / notebook | Check |", "|---|---|---|---|"]
    for j, f in enumerate(fac):
        m_nb, v_nb = float(r2[f"{f.lower()}_mean"]), float(r2[f"{f.lower()}_var"])
        diff = max(abs(conv[j][0] - m_nb), abs(conv[j][1] - v_nb))
        worst_j = diff
        rows.append(f"| {f} | {conv[j][0]:.2f} / {m_nb:.2f} | {conv[j][1]:.2f} / {v_nb:.2f} | {verdict(worst_j, 0.01)} |")
        worst = max(worst, diff)
    rows += ["", f"Class sizes: bridge {', '.join(f'{x:.1f}%' for x in pct)}; notebook "
             f"{', '.join(f'{x:.1f}%' for x in nb_pct)}.", "",
             "| Indicator | Loading (shared by the classes) | Intercept | Residual variance |", "|---|---|---|---|"]
    for i, name in enumerate(ind):
        lam = max(abs(x) for x in d["lambda"][i])
        rows.append(f"| {name} | {f3(lam)} | {f3(d['nu'][i])} | {f3(d['theta'][i])} |")
    return "\n".join(rows), worst, "swapped" if swapped else "same order"


def pca_section(tag: str, blocks: list[str]) -> tuple[str, float]:
    d = json.loads(params_file(tag).read_text(encoding="utf-8"))
    p = d["params"]
    ind, k = p["indicators"], p["n_components"]
    nb = {r["_index"]: r for r in table(blocks=blocks, header=["PC1", "variance_kept"])}
    rows = ["| Indicator | Mean | SD | " + " | ".join(f"PC{j + 1}" for j in range(k)) + " |",
            "|---|---|---|" + "---|" * k]
    worst = 0.0
    for i, name in enumerate(ind):
        # the notebook prints loadings = eigenvector coefficient x sqrt(eigenvalue) (correlations with the component)
        load = [p["components"][i][j] * p["eigenvalues"][j] ** 0.5 for j in range(k)]
        for j in range(k):
            worst = max(worst, abs(abs(load[j]) - abs(float(nb[name][f"PC{j + 1}"]))))
        rows.append(f"| {name} | {d['mean'][i]:.3f} | {d['scale'][i]:.3f} | " + " | ".join(f3(x) for x in load) + " |")
    ev = ", ".join(f"{e:.3f}" for e in p["eigenvalues"][:k])
    return (f"{len(ind)} indicators, {k} components kept; eigenvalues of the kept components: {ev}. Loadings below are "
            f"eigenvector coefficients × √eigenvalue (correlation of the standardized indicator with the component), "
            f"as the notebook prints them.\n\n" + "\n".join(rows)), worst


def main() -> None:
    cfa_b, fmm_b = output_blocks("CFA_R_M3_M4.ipynb"), output_blocks("FMM_R_M3_M4.ipynb")
    sec, summary = [], []
    for tag, model in [("FA_M4", "M4"), ("FA_M3", "M3")]:
        body, w = cfa_section(tag=tag, model=model, blocks=cfa_b)
        sec.append(f"### CFA {model} (`params_{tag}_seeds.json`)\n\n{body}")
        summary.append(f"| CFA {model} | `CFA_R_M3_M4` (3 dp) | {w:.3f} | {'match' if w <= 0.001 + 1e-9 else 'small differences'} |")
    for tag, model in [("FMM_M4", "M4"), ("FMM_M3", "M3")]:
        body, w, order = fmm_section(tag=tag, model=model, blocks=fmm_b)
        sec.append(f"### FMM {model} (`params_{tag}_seeds.json`)\n\n{body}")
        summary.append(f"| FMM {model} | `FMM_R_M3_M4` (2 dp; classes {order}) | {w:.3f} | "
                       f"{'match' if w <= 0.01 + 1e-9 else 'small differences'} |")
    for tag, nb, label in [("PCA", "PCA_all.ipynb", "PCA-all"), ("PCA_vif", "PCA_vif.ipynb", "PCA-vif")]:
        body, w = pca_section(tag=tag, blocks=output_blocks(nb))
        sec.append(f"### {label} (`params_{tag}_seeds.json`)\n\n{body}")
        summary.append(f"| {label} | `{nb[:-6]}` (3 dp, sign ignored) | {w:.3f} | {'match' if w <= 0.001 + 1e-9 else 'small differences'} |")
    md = TEMPLATE.format(today=date.today().isoformat(), summary="\n".join(summary),
                         cfa_m4=sec[0], cfa_m3=sec[1], fmm_m4=sec[2], fmm_m3=sec[3], pca_all=sec[4], pca_vif=sec[5])
    OUT.write_text(md, encoding="utf-8", newline="\n")
    print("\n".join(summary))


TEMPLATE = """# Estimates of the latent models used by the ML models

Generated by `tools/make_estimates_results.py` on {today}; rerun it after any rerun of the notebooks below.

**What this file is.** The ML models do not use the estimates printed in the R notebooks directly. The factor
scores (FA) and latent-class posterior probabilities (FMM) come from the bridge (`bridge/latent_features.py`, which
runs `bridge/fit_cfa.R` / `bridge/fit_fmm.R`), refitted on the 475 development patients by the random forest notebooks
and saved as `results/params_<set>_seeds.json`; every other ML notebook reloads them. The PCA estimates are saved by
`PCA_all` and `PCA_vif` themselves. This file lists those saved estimates and checks them against the notebooks that
justify the models. Indicators are log-transformed where specified (`bridge/model_specs.json`) and standardized
before fitting.

**What "match" means.** The notebooks print estimates rounded to 3 decimals, so a value matches when its 3-decimal
rounding appears in the notebook's saved output (|difference| ≤ 0.001).

**Patient sets.** The development set has 478 patients; the ML models and the bridge use the 475 with no missing
indicator (3 patients lack PMN/MONOC). `CFA_R_M3_M4` and `FMM_R_M3_M4` fit M4 on the same 475 patients, but M3 on
478 (complete on M3's six indicators). So M4 should match exactly, and M3 may differ slightly.

## Summary

| Model | Compared with | Largest difference | Result |
|---|---|---|---|
{summary}

- **CFA M4:** matches (|difference| ≤ 0.001 at 3 decimals). Both the bridge and the notebook fit the same model:
  the two loadings of each factor constrained equal, MLR estimation, standardized indicators. The only difference is
  where the standardization happens: the notebook standardizes each indicator on every patient with that value, then
  drops the incomplete ones; the bridge standardizes the 475 complete patients. This moves estimates by at most 0.001.
- **CFA M3:** differences up to 0.005, because the notebook fits M3 on 478 patients and the bridge on 475.
- **FMM M4:** the bridge's classes are in the opposite order from the notebook's (label switching). After
  re-referencing (notebook class 2 = bridge mean −α/√ψ, variance 1/ψ), means and variances match the notebook's
  2-decimal values.
- **FMM M3:** class variances differ by up to about 0.16 (475 vs 478 patients; mixture
  variances are sensitive to small changes in the data). M3 is not used by the ML models.
- **PCA:** the saved estimates reproduce the loadings the PCA notebooks print.

## Factor analysis (CFA): Factor scores

{cfa_m4}

{cfa_m3}

## Factor mixture models (FMM): Latent-class posterior probabilities

Loadings, intercepts and residual variances are shared by both classes; the reference class (bridge class 1) has factor means 0 and variances 1.

{fmm_m4}

{fmm_m3}

## PCA

The indicators are standardized with the mean and SD shown; a component's sign is arbitrary.

{pca_all}

{pca_vif}
"""

if __name__ == "__main__":
    main()
