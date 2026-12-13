"""RQ4: are highly emotional reviews, and reviews whose text contradicts their star rating, voted differently?
(Tables 12-12c, Fig 8)

    python 14_emotion_contradiction.py

Variables (built in 04_clean_features.py, thresholds fixed before modelling):
  emotion_intensity  = |VADER compound| (0 = neutral wording, 1 = extremely emotional wording), z-scored
  arousal            = Warriner arousal (already in the main model)
  pos_star_neg_text  = 4-5 stars but clearly negative text (VADER compound <= -0.5)
  neg_star_pos_text  = 1-2 stars but clearly positive text (VADER compound >= +0.5)
A contradiction can mean a wrong star click, sarcasm, a complaint about delivery/seller, or a mixed review;
it is NOT proof of dishonesty. 15_ai_rating_check.py checks a sample of 200 with an independent AI rater.
Models: main NB + emotion_intensity_z + the two contradiction dummies, per sub-category; pooled NB with
sub-category fixed effects and experience x {emotion_intensity_z, contradiction}. SEs clustered by product.
Outputs: results/table12_contradiction_descriptives.csv, table12b_emotion_contradiction_irr.csv,
         table12c_emotion_contradiction_pooled.csv, figures/fig8_rating_text_contradiction.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import COLORS, FIGURES, LABELS, NICE, PREDICTORS, RESULTS, fit_nb, load_features, prepare, ratio_table, stars

NEW = ["emotion_intensity_z", "pos_star_neg_text", "neg_star_pos_text"]


def main():
    raw = load_features()
    rows = []
    for lab in LABELS:
        s = raw[raw.sub_category == lab]
        hi, lo = s[s.rating >= 4], s[s.rating <= 2]
        five = s[s.rating == 5]
        rows.append({"sub_category": lab,
                     "share_4_5_star_with_negative_text": hi.pos_star_neg_text.mean(),
                     "share_1_2_star_with_positive_text": lo.neg_star_pos_text.mean(),
                     "share_5_star_with_any_negative_text (<= -0.05)": (five.sentiment <= -0.05).mean(),
                     "contradiction_share_all": s.contradiction.mean(),
                     "mean_votes_contradiction": s.loc[s.contradiction == 1, "helpful_vote"].mean(),
                     "mean_votes_consistent": s.loc[s.contradiction == 0, "helpful_vote"].mean(),
                     "corr_rating_sentiment": s.rating.corr(s.sentiment),
                     "mean_emotion_intensity": s.emotion_intensity.mean(),
                     "mean_votes_top_quartile_emotion": s.loc[s.emotion_intensity >= s.emotion_intensity.quantile(0.75), "helpful_vote"].mean(),
                     "mean_votes_bottom_quartile_emotion": s.loc[s.emotion_intensity <= s.emotion_intensity.quantile(0.25), "helpful_vote"].mean()})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "table12_contradiction_descriptives.csv", index=False)
    print(d.round(3).T.to_string())

    df = prepare(raw)
    irr = []
    for lab in LABELS:
        s = df[df.sub_category == lab].reset_index(drop=True)
        r = fit_nb("helpful_vote ~ " + " + ".join(PREDICTORS + NEW), s)
        t = ratio_table(r, f"NB {lab} + emotion/contradiction"); t.insert(1, "sub_category", lab)
        irr.append(t[t.term != "alpha"])
    irr = pd.concat(irr)
    irr.to_csv(RESULTS / "table12b_emotion_contradiction_irr.csv", index=False)
    show = irr[irr.term.isin(NEW + ["sentiment_z", "arousal_z"])]
    show = show.assign(IRR_ci=show.apply(lambda r: f"{r.IRR:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]{stars(r.p_value)}", axis=1))
    print(show.pivot(index="term", columns="sub_category", values="IRR_ci").to_string())

    pooled = prepare(raw, pooled=True).reset_index(drop=True)
    f = ("helpful_vote ~ " + " + ".join(PREDICTORS + NEW) + " + C(sub_category)"
         " + experience:emotion_intensity_z + experience:pos_star_neg_text + experience:neg_star_pos_text")
    rp = fit_nb(f, pooled)
    tp = ratio_table(rp, "NB pooled + emotion/contradiction"); tp = tp[tp.term != "alpha"]
    tp.to_csv(RESULTS / "table12c_emotion_contradiction_pooled.csv", index=False)
    sel = tp[tp.term.isin(NEW) | tp.term.str.startswith("experience:")]
    print(sel.assign(sig=sel.p_value.map(stars)).round(4).to_string(index=False))

    # Fig 8: how often text contradicts the stars
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    fig, ax = plt.subplots(figsize=(7, 4))
    cats = ["4-5 stars, clearly\nnegative text", "1-2 stars, clearly\npositive text"]
    x = np.arange(2); k = len(LABELS); w = 0.84 / k
    for i, lab in enumerate(LABELS):
        r = d[d.sub_category == lab].iloc[0]
        v = [r["share_4_5_star_with_negative_text"], r["share_1_2_star_with_positive_text"]]
        bars = ax.bar(x + (i - (k - 1) / 2) * w, v, w * 0.92, color=COLORS[lab], label=NICE[lab])
        ax.bar_label(bars, labels=[f"{y:.1%}" for y in v], fontsize=7, padding=2, color="#333333")
    ax.set_xticks(x, cats)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Share of reviews in that star group")
    ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Fig 8. Reviews whose text contradicts their star rating (VADER)", loc="left", fontsize=10)
    fig.text(0.01, 0.01, "Clearly negative = VADER compound <= -0.5; clearly positive = >= +0.5. Not proof of dishonesty.",
             fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(FIGURES / "fig8_rating_text_contradiction.png", dpi=200)


if __name__ == "__main__":
    main()
