"""Model preparation checks: correlation matrix and VIF per sub-category (Table 2; owner: Li).

    python 06_model_prep.py

Decisions implemented in common.prepare():
- arousal missing (no lexicon word matched) -> sub-category mean + `arousal_missing` dummy, so no rows are lost;
- continuous predictors z-scored within sub-category (pooled models: on the pooled data);
- `rating` is not a predictor: it is almost a linear function of `negative` (r = -0.94).
Outputs: results/table2_correlations.csv, results/table2_vif.csv
"""
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from common import LABELS, PREDICTORS, RESULTS, load_features, prepare

CHECK = PREDICTORS + ["rating"]


def main():
    df = prepare(load_features())
    corr_rows, vif_rows = [], []
    for lab in LABELS:
        s = df[df.sub_category == lab]
        c = s[CHECK].corr()
        c.insert(0, "sub_category", lab)
        corr_rows.append(c)
        X = sm.add_constant(s[PREDICTORS].astype(float))
        for i, col in enumerate(X.columns):
            if col == "const":
                continue
            vif_rows.append({"sub_category": lab, "variable": col, "VIF": variance_inflation_factor(X.values, i)})
        flagged = [(a, b, round(c.loc[a, b], 2)) for i, a in enumerate(CHECK) for b in CHECK[i + 1:] if abs(c.loc[a, b]) > 0.5]
        print(f"{lab}: |r| > 0.5 -> {flagged}")
    pd.concat(corr_rows).round(3).to_csv(RESULTS / "table2_correlations.csv")
    vif = pd.DataFrame(vif_rows)
    vif.round(3).to_csv(RESULTS / "table2_vif.csv", index=False)
    print(vif.pivot(index="variable", columns="sub_category", values="VIF").round(2).to_string())
    print("Max VIF:", round(vif.VIF.max(), 2), "(investigate if > 5)")


if __name__ == "__main__":
    main()
