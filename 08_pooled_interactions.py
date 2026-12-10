"""RQ2: does the role of extremity, negativity and length differ between search and experience goods?
(Table 5, Fig 5; owner: Li)

    python 08_pooled_interactions.py

Pooled NB2 with experience (Ice Makers = 1) and interactions experience x {extremity, negative,
log_length_z}; continuous predictors z-scored on the pooled data; SEs clustered by product.
An interaction IRR is a ratio of IRRs: e.g. 1.30 on experience:negative means the negative-review
association is about 30% larger for ice makers than for water filters.
Outputs: results/table5_pooled_interactions.csv, figures/fig5_predicted_votes_by_rating.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.formula.api as smf

from common import fit_nb, COLORS, FIGURES, LABELS, NICE, PREDICTORS, RESULTS, cluster_groups, load_features, prepare, ratio_table, stars

FORMULA = ("helpful_vote ~ " + " + ".join(PREDICTORS)
           + " + experience + experience:extremity + experience:negative + experience:log_length_z")


def main():
    df = prepare(load_features(), pooled=True).reset_index(drop=True)
    res = fit_nb(FORMULA, df)
    t = ratio_table(res, "NB pooled")
    t = t[t.term != "alpha"]
    t.to_csv(RESULTS / "table5_pooled_interactions.csv", index=False)
    print(f"n = {int(res.nobs)}, AIC = {res.aic:.1f}, alpha = {res.params['alpha']:.3f}")
    print(t.assign(sig=t.p_value.map(stars)).round(4).to_string(index=False))

    # Fig 5: predicted votes by star rating, other predictors at their pooled means
    base = {c: df[c].mean() for c in PREDICTORS}
    rows = []
    for lab, exp_ in [("WaterFilters", 0), ("IceMakers", 1)]:
        for r in [1, 2, 3, 4, 5]:
            d = dict(base, extremity=abs(r - 3), negative=int(r <= 2), experience=exp_)
            rows.append({"sub_category": lab, "rating": r, **d})
    grid = pd.DataFrame(rows)
    grid["predicted_votes"] = res.predict(grid)
    grid[["sub_category", "rating", "predicted_votes"]].to_csv(RESULTS / "table5b_predicted_by_rating.csv", index=False)

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for lab in LABELS:
        g = grid[grid.sub_category == lab]
        ax.plot(g.rating, g.predicted_votes, color=COLORS[lab], linewidth=2, marker="o", markersize=6)
        ax.annotate(NICE[lab], (5, g.predicted_votes.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color="#333333")
    ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xlabel("Star rating"); ax.set_ylabel("Predicted helpful votes")
    ax.set_xlim(0.8, 6.6)
    ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True)
    ax.set_title("Fig 5. Predicted helpful votes by star rating (pooled NB model)", loc="left", fontsize=10)
    fig.text(0.01, 0.01, "Other predictors held at pooled means. Associations, not causal effects.", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(FIGURES / "fig5_predicted_votes_by_rating.png", dpi=200)
    print(grid[["sub_category", "rating", "predicted_votes"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
