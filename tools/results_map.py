"""Map every file in results/ to the main-folder notebooks that write and read it (static parse of the code cells).

Usage (from the project root):  python tools/results_map.py
Outputs:
- results_manifests/results_map.tsv: one row per results file: writers, readers.
- results_manifests/writer_map.json: notebook -> files it writes (used by snapshot_results.py --notebook).
Method: in each notebook, simple assignments (FS, TAG, OUT, MODEL_DIR, ...) are executed in a small namespace; every
`RESULTS / ...` path in a line that writes (to_csv, to_json, joblib.dump, save_models=, save_dir=) or reads
(read_csv, from_json, joblib.load, save_dir=) is evaluated, or, if it uses loop variables, turned into a glob pattern.
A path that is a folder covers every file in it.
"""
from __future__ import annotations

import fnmatch
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT_DIR = ROOT / "results_manifests"

WRITE = re.compile(r"\.to_csv\(|\.to_json\(|joblib\.dump\(|save_models\s*=|\.savefig\(")
READ = re.compile(r"read_csv\(|from_json\(|joblib\.load\(|read_text\(")
CACHE = re.compile(r"save_dir\s*=")                     # latent fold cache: read if present, written otherwise
ASSIGN = re.compile(r"^\s*([A-Z_][A-Z0-9_]*(?:\s*,\s*[A-Z_][A-Z0-9_]*)*)\s*=\s*(.+)$")
PATH_EXPR = re.compile(r"(?:RESULTS|MODEL_DIR|FOLD_DIR|OUT_FINAL)\b(?:\s*/\s*(?:f?\"[^\"]*\"|[A-Za-z_][\w\[\]\"']*))*")


def namespace(src: str) -> dict:
    ns = {"Path": Path, "RESULTS": Path("results")}
    for line in src.split("\n"):
        m = ASSIGN.match(line)
        if not m or "(" in m.group(2).split("#")[0] and "Path(" not in m.group(2) and "f\"" not in m.group(2):
            continue
        try:
            exec(line.strip().split("  #")[0], {}, ns)
        except Exception:
            pass
    return ns


def resolve(expr: str, ns: dict) -> str:
    try:
        return Path(eval(expr, {}, dict(ns))).as_posix()
    except Exception:
        # unresolved names / loop variables -> glob; the stem() helper (Calibration_Curves, NonInferiority_Tests)
        # always returns a "..._seeds" stem
        g = re.sub(r"\{stem\([^}]*\)\}", "*_seeds", expr)
        g = re.sub(r"\{[^}]*\}", "*", g)
        for name in ("MODEL_DIR", "FOLD_DIR", "OUT_FINAL"):
            if name in ns:
                g = g.replace(name, f"\"{Path(ns[name]).as_posix()}\"")
        g = g.replace("RESULTS", "\"results\"")
        parts = re.findall(r"f?\"([^\"]*)\"", g)
        return "/".join(parts) if parts else "?"


def matches(pattern: str, files: list[str]) -> list[str]:
    if "*" in pattern:
        return [f for f in files if fnmatch.fnmatch(f, pattern) or fnmatch.fnmatch(f, pattern + "/*")]
    return [f for f in files if f == pattern or f.startswith(pattern.rstrip("/") + "/")]


def main() -> None:
    files = sorted(p.relative_to(ROOT).as_posix() for p in RESULTS.rglob("*") if p.is_file())
    writers = {f: set() for f in files}
    readers = {f: set() for f in files}
    writer_map: dict[str, list[str]] = {}
    unmatched = []
    for nb_path in sorted(ROOT.glob("*.ipynb")):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        ns = namespace(src=src)
        written = set()
        for line in src.split("\n"):
            code = line.split("#")[0]
            kinds = (["w"] if WRITE.search(code) else []) + (["r"] if READ.search(code) else []) \
                + (["w", "r"] if CACHE.search(code) else [])
            if not kinds:
                continue
            for expr in PATH_EXPR.findall(code):
                if expr in ("RESULTS",):
                    continue
                pat = resolve(expr=expr, ns=ns)
                hit = matches(pattern=pat, files=files)
                if not hit:
                    unmatched.append((nb_path.name, "".join(kinds), pat))
                for f in hit:
                    if "w" in kinds:
                        writers[f].add(nb_path.name)
                        written.add(f)
                    if "r" in kinds:
                        readers[f].add(nb_path.name)
        if written:
            writer_map[nb_path.name] = sorted(written)
    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / "results_map.tsv", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("file\twriters\treaders\n")
        for f in files:
            fh.write(f"{f}\t{', '.join(sorted(writers[f])) or '-'}\t{', '.join(sorted(readers[f])) or '-'}\n")
    (OUT_DIR / "writer_map.json").write_text(json.dumps(writer_map, indent=1) + "\n", encoding="utf-8")
    no_writer = [f for f in files if not writers[f]]
    orphans = [f for f in no_writer if not readers[f]]
    print(f"{len(files)} files; without writer: {len(no_writer)}; orphans (no writer, no reader): {len(orphans)}")
    print("unmatched path patterns:", len(unmatched))
    for u in sorted(set(unmatched)):
        print("  ", *u)


if __name__ == "__main__":
    main()
