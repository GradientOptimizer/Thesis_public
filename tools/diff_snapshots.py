"""Compare two results/ manifests (from tools/snapshot_results.py).

Usage (from the project root):
    python tools/diff_snapshots.py results_manifests/<before>.tsv results_manifests/<after>.tsv \
        [--old-copy "C:/Jan Bush Files/Thesis_results_backups/<before name>"]

Lists unchanged, changed, new and missing files. For a changed CSV whose old copy is available (--old-copy, the backup
folder of the 'before' snapshot), reports the largest absolute difference over the numeric columns and whether the
other columns are identical.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def read_manifest(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", comment="#").set_index("path")


def csv_difference(old: Path, new: Path) -> str:
    a, b = pd.read_csv(old), pd.read_csv(new)
    if list(a.columns) != list(b.columns) or a.shape != b.shape:
        return f"shape/columns differ: {a.shape} vs {b.shape}"
    num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])]
    other = [c for c in a.columns if c not in num]
    per_col = {c: float(np.nanmax(np.abs(a[c].to_numpy(dtype=float) - b[c].to_numpy(dtype=float))))
               if a[c].notna().any() else 0.0 for c in num}
    differing = {c: v for c, v in per_col.items() if v > 0}
    timing = {c for c in differing if c in ("seconds", "secs", "time", "run_time")}
    same_other = all(a[c].astype(str).equals(b[c].astype(str)) for c in other)
    cols = ", ".join(f"{c} ({v:.3g})" for c, v in differing.items()) or "none"
    verdict = "only run time differs" if differing and set(differing) <= timing and same_other else ""
    return f"numeric columns differing: {cols}; other columns {'identical' if same_other else 'DIFFER'} {verdict}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--old-copy", default=None)
    a = ap.parse_args()
    m0, m1 = read_manifest(path=Path(a.before)), read_manifest(path=Path(a.after))
    common = m0.index.intersection(m1.index)
    changed = [p for p in common if m0.at[p, "md5"] != m1.at[p, "md5"]]
    new = sorted(set(m1.index) - set(m0.index))
    missing = sorted(set(m0.index) - set(m1.index))
    print(f"unchanged: {len(common) - len(changed)}, changed: {len(changed)}, new: {len(new)}, missing: {len(missing)}")
    for p in changed:
        note = ""
        if a.old_copy and p.endswith(".csv"):
            old = Path(a.old_copy) / p
            note = csv_difference(old=old, new=ROOT / p) if old.exists() else "(no old copy)"
        print(f"  changed: {p}  {note}")
    for p in new:
        print(f"  new:     {p}")
    for p in missing:
        print(f"  missing: {p}")


if __name__ == "__main__":
    main()
