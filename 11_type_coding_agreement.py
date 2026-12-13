"""Product-type evidence: agreement between two independent coders (owner: Ma + Amanda).

    python 11_type_coding_agreement.py

First run (no coded file yet): writes data/type_coding_template.csv with the 30 pilot reviews
(first 15 Water Filters + first 15 Ice Makers by review_row) and empty columns `Ma`, `Amanda`.
Each coder fills S / E / N independently (see the team plan). Save the filled file as
data/type_coding.csv and run again: prints % agreement, Cohen's kappa and label counts, and writes
results/type_coding_agreement.csv. Review text stays in data/ (not on GitHub).
"""
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from common import DATA, RESULTS, SAMPLES

# The independent S/E/N coding was planned on 10 Dec for the original pair; kept unchanged so finished coding stays valid.
LABELS = ["WaterFilters", "IceMakers"]


def main():
    coded = DATA / "type_coding.csv"
    if not coded.exists():
        rows = []
        for lab in LABELS:
            p = pd.read_csv(SAMPLES / f"{lab}_pilot_200.csv", keep_default_na=False).sort_values("review_row").head(15)
            rows.append(p[["review_row", "sub_category", "rating", "title", "text"]])
        t = pd.concat(rows).assign(Ma="", Ma_reason="", Amanda="", Amanda_reason="")
        t.to_csv(DATA / "type_coding_template.csv", index=False, encoding="utf-8-sig")
        print(f"Template written: {DATA / 'type_coding_template.csv'} ({len(t)} reviews). Fill it, save as type_coding.csv, rerun.")
        return
    t = pd.read_csv(coded, keep_default_na=False)
    t["Ma"] = t.Ma.str.strip().str.upper(); t["Amanda"] = t.Amanda.str.strip().str.upper()
    out = []
    for lab in LABELS + ["All"]:
        s = t if lab == "All" else t[t.sub_category == lab]
        out.append({"sub_category": lab, "n": len(s), "agreement": (s.Ma == s.Amanda).mean(),
                    "cohen_kappa": cohen_kappa_score(s.Ma, s.Amanda),
                    **{f"Ma_{k}": (s.Ma == k).sum() for k in "SEN"},
                    **{f"Amanda_{k}": (s.Amanda == k).sum() for k in "SEN"}})
    out = pd.DataFrame(out)
    out.to_csv(RESULTS / "type_coding_agreement.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
