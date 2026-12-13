"""RQ3: does specific content add explanatory power beyond length, and differently by product type?
(Table 8, Fig 6; owner: Ma)

    python 10_text_variables.py

Text variables (counts per 100 words, defined in 04_clean_features.py before modelling):
  compat_info [H]  - fit / compatible / model or part number / OEM / NSF / dimensions
  usage_time  [H]  - time in use, durability, failure ("after 3 months", "stopped working")
  comparison  [E]  - comparison with the original, another brand or an earlier unit
Step A: per sub-category, RQ1 NB model vs the same model + the three z-scored text variables
        (log_length kept): AIC change and likelihood-ratio test.
Step B: pooled NB with experience x text-variable interactions.
Outputs: results/table8_text_vars.csv, results/table8b_text_vars_fit.csv, results/table8c_text_vars_pooled.csv,
         figures/fig6_text_var_irr.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from common import fit_nb, COLORS, FIGURES, LABELS, NICE, PREDICTORS, RESULTS, cluster_groups, load_features, prepare, ratio_table, stars

TXT = ["compat_info_per100_z", "usage_time_per100_z", "comparison_per100_z"]
BASE = "helpful_vote ~ " + " + ".join(PREDICTORS)


def nb(formula, d):
    return fit_nb(formula, d)


def main():
    df = prepare(load_features())
    fit_rows, irr = [], []
    for lab in LABELS:
        s = df[df.sub_category == lab].reset_index(drop=True)
        m0 = nb(BASE, s)
        m1 = nb(BASE + " + " + " + ".join(TXT), s)
        lr = 2 * (m1.llf - m0.llf)
        fit_rows.append({"sub_category": lab, "AIC_base": m0.aic, "AIC_with_text": m1.aic, "delta_AIC": m1.aic - m0.aic,
                         "LR_stat": lr, "LR_df": len(TXT), "LR_p": stats.chi2.sf(lr, len(TXT))})
        t = ratio_table(m1, f"NB {lab} + text")
        t.insert(1, "sub_category", lab)
        irr.append(t[t.term != "alpha"])
    fit = pd.DataFrame(fit_rows); irr = pd.concat(irr)
    fit.to_csv(RESULTS / "table8b_text_vars_fit.csv", index=False)
    irr.to_csv(RESULTS / "table8_text_vars.csv", index=False)
    print(fit.round(4).to_string(index=False))
    sub = irr[irr.term.isin(TXT)]
    print(sub.assign(sig=sub.p_value.map(stars)).round(4).to_string(index=False))

    pooled = prepare(load_features(), pooled=True).reset_index(drop=True)
    f = (BASE + " + " + " + ".join(TXT) + " + C(sub_category) + "
         + " + ".join(f"experience:{v}" for v in TXT) + " + experience:log_length_z")
    mp = nb(f, pooled)
    tp = ratio_table(mp, "NB pooled + text interactions")
    tp = tp[tp.term != "alpha"]
    tp.to_csv(RESULTS / "table8c_text_vars_pooled.csv", index=False)
    print(tp[tp.term.str.contains("experience")].assign(sig=lambda d: d.p_value.map(stars)).round(4).to_string(index=False))

    # Fig 6: IRR (95% CI) of each text variable by sub-category
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7, 4.6))
    names = {"compat_info_per100_z": "Compatibility info", "usage_time_per100_z": "Time-in-use info",
             "comparison_per100_z": "Comparison"}
    y = np.arange(len(TXT))
    for i, lab in enumerate(LABELS):
        d = sub[sub.sub_category == lab].set_index("term").loc[TXT]
        yy = y + (i - (len(LABELS) - 1) / 2) * 0.18
        ax.errorbar(d.IRR, yy, xerr=[d.IRR - d.ci_low, d.ci_high - d.IRR], fmt="o", color=COLORS[lab],
                    markersize=7, capsize=3, linewidth=1.5, label=NICE[lab])
    ax.axvline(1, color="#999999", linewidth=1, linestyle="--")
    ax.set_yticks(y, [names[t] for t in TXT]); ax.invert_yaxis()
    ax.set_xlabel("IRR per 1 SD (95% CI); 1 = no association")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
    ax.set_title("Fig 6. Text variables and helpful votes, controlling for length", loc="left", fontsize=10)
    fig.text(0.01, 0.01, "NB models per sub-category; SEs clustered by product.", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(FIGURES / "fig6_text_var_irr.png", dpi=200)


if __name__ == "__main__":
    main()
