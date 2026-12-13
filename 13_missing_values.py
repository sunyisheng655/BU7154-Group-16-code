"""Missing values: does the way we handle missing arousal change the count-model results? (Table 11)

    python 13_missing_values.py

Only one model variable has missing values: arousal (Warriner lexicon), missing when a review contains
no lexicon word (mostly very short reviews). We check whether missingness is related to the outcome and
length (Table 11a) and fit the main NB model three ways (Table 11b):
  A  mean imputation within sub-category + arousal_missing dummy (main specification)
  B  complete cases only (reviews with missing arousal dropped)
  C  arousal left out of the model
If the IRRs of the other predictors barely move, the results do not depend on the missing-data choice.
Outputs: results/table11a_missingness.csv, results/table11b_missing_value_models.csv
"""
import numpy as np
import pandas as pd

from common import LABELS, PREDICTORS, RESULTS, fit_nb, load_features, prepare

KEY = ["log_length_z", "extremity", "negative", "verified", "has_image", "age_years_z", "sentiment_z", "arousal_z"]


def main():
    raw = load_features()
    rows = []
    for lab in LABELS:
        s = raw[raw.sub_category == lab]
        m = s.arousal.isna()
        rows.append({"sub_category": lab, "n": len(s), "arousal_missing_n": int(m.sum()), "arousal_missing_share": m.mean(),
                     "median_words_missing": s.loc[m, "word_count"].median(), "median_words_observed": s.loc[~m, "word_count"].median(),
                     "mean_votes_missing": s.loc[m, "helpful_vote"].mean(), "mean_votes_observed": s.loc[~m, "helpful_vote"].mean(),
                     "zero_share_missing": (s.loc[m, "helpful_vote"] == 0).mean(), "zero_share_observed": (s.loc[~m, "helpful_vote"] == 0).mean()})
    miss = pd.DataFrame(rows)
    miss.to_csv(RESULTS / "table11a_missingness.csv", index=False)
    print(miss.round(3).to_string(index=False))

    df = prepare(raw)
    specs = {
        "A mean-imputed + dummy (main)": (PREDICTORS, lambda s: s),
        "B complete cases": ([p for p in PREDICTORS if p != "arousal_missing"], lambda s: s[s.arousal_missing == 0]),
        "C arousal omitted": ([p for p in PREDICTORS if p not in ("arousal_z", "arousal_missing")], lambda s: s),
    }
    out = []
    for lab in LABELS:
        base = df[df.sub_category == lab]
        for name, (xs, sel) in specs.items():
            s = sel(base).reset_index(drop=True)
            r = fit_nb("helpful_vote ~ " + " + ".join(xs), s)
            ci = r.conf_int()
            for t in KEY:
                if t in r.params:
                    out.append({"sub_category": lab, "specification": name, "n": int(r.nobs), "term": t,
                                "IRR": np.exp(r.params[t]), "ci_low": np.exp(ci.loc[t, 0]), "ci_high": np.exp(ci.loc[t, 1]),
                                "p_value": r.pvalues[t]})
    out = pd.DataFrame(out)
    out.to_csv(RESULTS / "table11b_missing_value_models.csv", index=False)
    wide = out.pivot_table(index=["sub_category", "term"], columns="specification", values="IRR").round(3)
    print(wide.to_string())
    a = out[out.specification.str.startswith("A")].set_index(["sub_category", "term"]).IRR
    for spec in ["B complete cases", "C arousal omitted"]:
        b = out[out.specification == spec].set_index(["sub_category", "term"]).IRR
        print(f"max |IRR change| A vs {spec}: {(b - a.reindex(b.index)).abs().max():.3f}")


if __name__ == "__main__":
    main()
