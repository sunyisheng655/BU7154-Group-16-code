"""Run the group's two-category Colab notebook locally, unchanged except for Colab-only lines.

    python two_category/run_notebook_local.py            # Appliances + Musical_Instruments, all cells

What is changed (and nothing else):
  - Google Drive mount, `from google.colab import ...`, `!wget`, `!ls`, `!pip` lines are removed;
  - OUT points to data/two_category/ (not on GitHub) instead of MyDrive/reviews_project;
  - category files are read from data/raw/ as <Category>.jsonl.gz or <Category>.jsonl (same content);
  - figures are saved but not shown (matplotlib Agg).
Cells 1-8 run once per category (as in Colab, where the Settings cell is edited), then Cells 8b-12 and
10c-10e run once, in notebook order. Every cell's printed output goes to two_category/run_log.txt, and the
result tables (step6_*.csv, step7_*.csv) and figures are copied to two_category/results/.
"""
import contextlib, gzip, io, json, os, re, shutil, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NB = HERE / "BU7154 Group 16 code notebook.ipynb"
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "two_category"
RES = HERE / "results"
CATEGORIES = ["Musical_Instruments", "Appliances"]  # Appliances last, as in the saved Colab run
OUT.mkdir(parents=True, exist_ok=True); RES.mkdir(exist_ok=True)
shutil.copy(RAW / "Warriner_VAD_Lexicon.xlsx", OUT / "Warriner_VAD_Lexicon.xlsx")


def category_file(cat):
    for name in (f"{cat}.jsonl.gz", f"{cat}.jsonl"):
        if (RAW / name).exists():
            return str(RAW / name)
    raise FileNotFoundError(f"Put {cat}.jsonl.gz (or .jsonl) in {RAW}")


_real_gzip_open = gzip.open


def local_gzip_open(path, mode="rb", *a, **k):
    """The notebook opens <cat>.jsonl.gz; accept an uncompressed .jsonl with the same content."""
    p = str(path)
    if p.endswith(".jsonl") or not _is_gz(p):
        return open(p, mode.replace("b", "") if "t" in mode else mode, encoding=k.get("encoding", "utf-8"))
    return _real_gzip_open(p, mode, *a, **k)


def _is_gz(p):
    with open(p, "rb") as f:
        return f.read(2) == b"\x1f\x8b"


def clean(src, cat=None):
    lines = []
    for l in src.splitlines():
        s = l.strip()
        if s.startswith(("!", "%")) or "google.colab" in s or s.startswith("drive.mount"):
            continue
        lines.append(l)
    code = "\n".join(lines)
    code = code.replace('OUT = "/content/drive/MyDrive/reviews_project"', f'OUT = {str(OUT)!r}')
    if cat:
        code = re.sub(r'CATEGORY\s*=\s*"[^"]*"', f'CATEGORY    = {cat!r}', code, count=1)
    code = code.replace('FILE = f"{CATEGORY}.jsonl.gz"', "FILE = _category_file(CATEGORY)")
    code = code.replace("plt.show()", "plt.close('all')")
    return code


def main():
    nb = json.load(open(NB, encoding="utf-8"))
    cells = [(i, "".join(c["source"])) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
    per_cat = [(i, s) for i, s in cells if i <= 17]   # Settings .. Cell 8
    rest = [(i, s) for i, s in cells if i > 17]       # Cell 8b .. 10e
    import pandas as pd
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)  # print full tables in the log
    ns = {"_category_file": category_file, "__name__": "__notebook__"}
    gzip.open = local_gzip_open
    log = open(HERE / "run_log.txt", "w", encoding="utf-8")
    os.chdir(OUT)

    def run(i, src, cat=None):
        code = clean(src, cat)
        title = src.splitlines()[0][:90] if src else ""
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(code, f"cell_{i}", "exec"), ns)
        out = buf.getvalue()
        log.write(f"\n##### CELL {i} [{cat or 'both'}]: {title}\n{out}"); log.flush()
        print(f"cell {i} ({cat or 'both'}) done", file=sys.__stdout__, flush=True)

    for cat in CATEGORIES:
        for i, s in per_cat:
            if i == 12 and cat != CATEGORIES[-1]:
                continue  # Cell 6 compares categories that exist; run it once after both samples
            run(i, s, cat)
    # Cell 6 with both categories, as reported (Table in Section 4.2)
    cell6 = dict(cells)[12].replace("CATS = [CATEGORY]", 'CATS = ["Appliances", "Musical_Instruments"]')
    run(12, cell6, "both")
    for i, s in rest:
        run(i, s)
    log.close()
    for f in OUT.glob("step*.csv"):
        shutil.copy(f, RES / f.name)
    for f in OUT.glob("*.png"):
        shutil.copy(f, RES / f.name)
    print("done; outputs in", RES, file=sys.__stdout__)


if __name__ == "__main__":
    main()
