"""Snapshot of results/: a manifest of every file (path, size, mtime, md5) and, optionally, a backup copy.

Usage (from the project root):
    python tools/snapshot_results.py --phase before --action rerun --notebook ML_FA_M4_ElasticNet.ipynb \
        --reason "spot rerun, reproducibility check"
    python tools/snapshot_results.py --phase before --action audit --reason "baseline before the results audit"

- The manifest goes to results_manifests/<YYYY-MM-DD_HHMM>_<phase>_<action>[_<notebook>].tsv; '#' header lines
  record the time, reason, notebook and git commit.
- With --notebook (phase 'before'), the files that notebook writes (results_manifests/writer_map.json, made by the
  audit) and the notebook itself are copied to BACKUP_ROOT/<same name>/, keeping the project's folder layout.
  --include adds further files or folders (relative to the project root) to the backup.
- One row is added to the "Snapshots" table of results_manifests/INDEX.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MANIFESTS = ROOT / "results_manifests"
INDEX = MANIFESTS / "INDEX.md"
WRITER_MAP = MANIFESTS / "writer_map.json"
BACKUP_ROOT = Path("C:/Jan Bush Files/Thesis_results_backups")
MARKER = "<!-- snapshots end -->"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def manifest_rows(folder: Path) -> list[tuple[str, int, str, str]]:
    rows = []
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            st = p.stat()
            rows.append((p.relative_to(ROOT).as_posix(), st.st_size,
                         datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"), md5(path=p)))
    return rows


def files_to_back_up(notebook: str | None, include: list[str]) -> list[Path]:
    paths: list[Path] = []
    if notebook:
        if not WRITER_MAP.exists():
            raise SystemExit(f"{WRITER_MAP} not found: run the audit's writer map first, or use --include")
        written = json.loads(WRITER_MAP.read_text(encoding="utf-8")).get(notebook)
        if written is None:
            raise SystemExit(f"{notebook} is not in {WRITER_MAP.name}")
        paths += [ROOT / w for w in written]
        paths.append(ROOT / notebook)
    paths += [ROOT / i for i in include]
    out = []
    for p in paths:
        if p.is_dir():
            out += [q for q in sorted(p.rglob("*")) if q.is_file()]
        elif p.is_file():
            out.append(p)
    return out


def add_index_row(row: str) -> None:
    text = INDEX.read_text(encoding="utf-8")
    if MARKER not in text:
        raise SystemExit(f"{INDEX} has no '{MARKER}' line")
    INDEX.write_text(text.replace(MARKER, row + "\n" + MARKER), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["before", "after"], required=True)
    ap.add_argument("--action", required=True, help="short word: audit, rerun, archive, ...")
    ap.add_argument("--reason", required=True)
    ap.add_argument("--notebook", default=None)
    ap.add_argument("--include", nargs="*", default=[])
    ap.add_argument("--no-backup", action="store_true")
    a = ap.parse_args()

    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    name = f"{stamp}_{a.phase}_{a.action}" + (f"_{Path(a.notebook).stem}" if a.notebook else "")
    MANIFESTS.mkdir(exist_ok=True)
    out = MANIFESTS / f"{name}.tsv"
    if out.exists():
        raise SystemExit(f"{out} exists already")
    rows = manifest_rows(folder=RESULTS)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# time\t{datetime.now().isoformat(timespec='seconds')}\n# phase\t{a.phase}\n# action\t{a.action}\n"
                f"# notebook\t{a.notebook or '-'}\n# reason\t{a.reason}\n# git_commit\t{git_commit()}\n"
                f"# files\t{len(rows)}\npath\tsize\tmtime\tmd5\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")

    backup = "-"
    if a.phase == "before" and (a.notebook or a.include) and not a.no_backup:
        dest = BACKUP_ROOT / name
        if dest.exists():
            raise SystemExit(f"{dest} exists already")
        files = files_to_back_up(notebook=a.notebook, include=a.include)
        for p in files:
            target = dest / p.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src=p, dst=target)
        backup = f"`{dest.as_posix()}` ({len(files)} files)"
    add_index_row(row=f"| {stamp} | {a.phase} | {a.action} | {a.notebook or '-'} | {a.reason} | `{out.name}` | "
                      f"{backup} | (pending) |")
    print(f"manifest: {out.relative_to(ROOT).as_posix()} ({len(rows)} files); backup: {backup}")


if __name__ == "__main__":
    main()
