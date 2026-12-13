"""RQ2: does the role of extremity, negativity and length differ between search and experience goods?
(Table 5, Fig 5; owner: Li)

    python 08_pooled_interactions.py

Pooled NB2 over the four sub-categories with sub-category fixed effects (C(sub_category)) and
interactions experience x {extremity, negative, log_length_z}, where experience = 1 for Ice Makers and
Portable Washers. The fixed effects absorb level differences (price, traffic) between sub-categories, so the
interactions compare the *slopes* of two search goods with those of two experience goods.
Continuous predictors z-scored on the pooled data; SEs clustered by product.
An interaction IRR is a ratio of IRRs: e.g. 1.30 on experience:negative means the negative-review
association is about 30% larger for experience goods than for search goods.
Outputs: results/table5_pooled_interactions.csv, figures/fig5_predicted_votes_by_rating.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.formula.api as smf

from common import fit_nb, COLORS, FIGURES, LABELS, NICE, PREDICTORS, RESULTS, cluster_groups, load_features, prepare, ratio_table, stars

FORMULA = ("helpful_vote ~ " + " + ".join(PREDICTORS)
           + " + C(sub_category) + experience:extremity + experience:negative + experience:log_length_z")


def main():
    raw = load_features()
    df = prepare(raw, pooled=True).reset_index(drop=True)
    res = fit_nb(FORMULA, df)
    tabs = []
    # main model: all four sub-categories; replication: each search/experience pair on its own
    for name, labs in [("All four", LABELS), ("Pair 1: Water Filters vs Ice Makers", ["WaterFilters", "IceMakers"]),
                       ("Pair 2: Dryer Parts vs Portable Washers", ["DryerParts", "PortableWashers"])]:
        d = prepare(raw[raw.sub_category.isin(labs)], pooled=True).reset_index(drop=True)
        r = res if name == "All four" else fit_nb(FORMULA, d)
        t = ratio_table(r, name)
        tabs.append(t[t.term != "alpha"].assign(n=int(r.nobs), AIC=r.aic))
        print(f"{name}: n = {int(r.nobs)}, AIC = {r.aic:.1f}, alpha = {r.params['alpha']:.3f}")
    t = pd.concat(tabs)
    t.to_csv(RESULTS / "table5_pooled_interactions.csv", index=False)
    show = t[~t.term.str.startswith(("C(", "Intercept"))]
    show = show.assign(IRR_ci=show.apply(lambda r: f"{r.IRR:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]{stars(r.p_value)}", axis=1))
    print(show.pivot(index="term", columns="model", values="IRR_ci").to_string())

    # Fig 5: predicted votes by star rating, other predictors at their pooled means
    base = {c: df[c].mean() for c in PREDICTORS}
    rows = []
    for lab in LABELS:
        exp_ = int(df.loc[df.sub_category == lab, "experience"].iloc[0])
        for r in [1, 2, 3, 4, 5]:
            d = dict(base, extremity=abs(r - 3), negative=int(r <= 2), experience=exp_, sub_category=lab)
            rows.append({"rating": r, **d})
    grid = pd.DataFrame(rows)
    grid["predicted_votes"] = res.predict(grid)
    grid[["sub_category", "rating", "predicted_votes"]].to_csv(RESULTS / "table5b_predicted_by_rating.csv", index=False)

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for lab in LABELS:
        g = grid[grid.sub_category == lab]
        ls = "-" if lab in ("WaterFilters", "IceMakers") else "--"
        ax.plot(g.rating, g.predicted_votes, color=COLORS[lab], linewidth=2, marker="o", markersize=6, linestyle=ls,
                label=NICE[lab])
    ax.set_yscale("log")
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2]); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xlabel("Star rating"); ax.set_ylabel("Predicted helpful votes (log scale)")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True)
    ax.set_title("Fig 5. Predicted helpful votes by star rating (pooled NB model)", loc="left", fontsize=10)
    fig.text(0.01, 0.01, "Pooled NB with sub-category fixed effects; other predictors at pooled means. Associations, not causal effects.", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(FIGURES / "fig5_predicted_votes_by_rating.png", dpi=200)
    print(grid[["sub_category", "rating", "predicted_votes"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
