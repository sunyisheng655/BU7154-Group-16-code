"""AI check of rating-text consistency on 200 reviews (Table 13, Fig 9).

    python 15_ai_rating_check.py

An independent AI rater (Claude) labelled 200 pilot reviews from the text only, blind to the star rating
(prompt and procedure: ai_check/ai_rating_check_prompt.md; labels: ai_check/ai_labels.csv).
We compare
  1. AI-predicted stars with the real stars (exact match, within 1 star, quadratic-weighted kappa);
  2. VADER sentiment class with the AI sentiment class (is VADER a fair measure for the full sample?);
  3. contradictions: real 4-5 stars but AI reads the text as negative, or real 1-2 stars but AI reads it as
     positive; and how many of VADER's flagged contradictions the AI confirms.
Reviews where |AI star - real star| >= 3 are listed in ai_check/mismatch_for_review.csv (review_row and
labels only) for a team member to read with the rating revealed (stage 2).
Outputs: results/table13_ai_check_summary.csv, results/table13b_ai_vs_real_stars.csv,
         results/table13c_vader_vs_ai.csv, figures/fig9_ai_vs_real_stars.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from common import FIGURES, LABELS, NICE, RESULTS, ROOT, load_features

AI = ROOT / "ai_check"


def vader_class(c):
    return "positive" if c >= 0.05 else "negative" if c <= -0.05 else "neutral"


def main():
    lab = pd.read_csv(AI / "ai_labels.csv")
    smp = pd.read_csv(AI / "ai_check_sample.csv")
    f = load_features().set_index("review_row")
    d = lab.merge(smp, on="review_row").join(f[["rating", "sentiment", "helpful_vote", "pos_star_neg_text",
                                                 "neg_star_pos_text", "word_count"]], on="review_row")
    assert len(d) == 200 and d.rating.notna().all()
    d["rating"] = d.rating.astype(int)
    d["vader_class"] = d.sentiment.map(vader_class)
    d["star_gap"] = d.ai_star - d.rating
    d["ai_contradiction"] = (((d.rating >= 4) & (d.ai_sentiment == "negative")) |
                             ((d.rating <= 2) & (d.ai_sentiment == "positive"))).astype(int)
    d["vader_contradiction"] = (d.pos_star_neg_text | d.neg_star_pos_text).astype(int)

    def summ(g, name):
        vc = g.vader_contradiction == 1
        return {"group": name, "n": len(g),
                "AI_star_exact_match": (g.star_gap == 0).mean(),
                "AI_star_within_1": (g.star_gap.abs() <= 1).mean(),
                "AI_star_off_by_3plus": (g.star_gap.abs() >= 3).mean(),
                "weighted_kappa_AI_vs_real_stars": cohen_kappa_score(g.rating, g.ai_star, weights="quadratic"),
                "spearman_AI_vs_real_stars": g.rating.corr(g.ai_star, method="spearman"),
                "AI_contradiction_share": g.ai_contradiction.mean(),
                "VADER_contradiction_share": g.vader_contradiction.mean(),
                "VADER_contradictions_confirmed_by_AI": (g.loc[vc, "ai_contradiction"].mean() if vc.any() else np.nan),
                "VADER_vs_AI_sentiment_agreement (pos/neg only)": (
                    (g.vader_class == g.ai_sentiment)[g.ai_sentiment.isin(["positive", "negative"])].mean()),
                "mean_votes_AI_contradiction": g.loc[g.ai_contradiction == 1, "helpful_vote"].mean(),
                "mean_votes_AI_consistent": g.loc[g.ai_contradiction == 0, "helpful_vote"].mean()}

    t = pd.DataFrame([summ(d, "All")] + [summ(d[d.sub_category == l], l) for l in LABELS])
    t.to_csv(RESULTS / "table13_ai_check_summary.csv", index=False)
    print(t.round(3).T.to_string())
    ct = pd.crosstab(d.rating, d.ai_star, rownames=["real_star"], colnames=["AI_star"])
    ct.to_csv(RESULTS / "table13b_ai_vs_real_stars.csv")
    print(ct.to_string())
    cv = pd.crosstab(d.vader_class, d.ai_sentiment)
    cv.to_csv(RESULTS / "table13c_vader_vs_ai.csv")
    print(cv.to_string())
    mm = d[d.star_gap.abs() >= 3][["review_row", "sub_category", "pilot_row", "rating", "ai_star", "ai_sentiment",
                                    "ai_confidence", "ai_note", "sentiment", "helpful_vote"]]
    mm.to_csv(AI / "mismatch_for_review.csv", index=False)
    print(f"{len(mm)} reviews with |AI star - real star| >= 3 -> ai_check/mismatch_for_review.csv")

    # Fig 9: heat table real stars x AI stars
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    m = ct.reindex(index=range(1, 6), columns=range(1, 6), fill_value=0).values
    ax.imshow(m, cmap="Blues", vmin=0, vmax=m.max())
    for i in range(5):
        for j in range(5):
            if m[i, j]:
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=9,
                        color="white" if m[i, j] > m.max() * 0.55 else "#222222")
    ax.set_xticks(range(5), range(1, 6)); ax.set_yticks(range(5), range(1, 6))
    ax.set_xlabel("Star rating the AI inferred from the text only"); ax.set_ylabel("Real star rating")
    ax.set_title("Fig 9. Real stars vs stars inferred from text by AI", loc="left", fontsize=10)
    fig.text(0.01, 0.01, "200 pilot reviews (50 per sub-category); AI rater blind to the rating. Diagonal = agreement.",
             fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(FIGURES / "fig9_ai_vs_real_stars.png", dpi=200)


if __name__ == "__main__":
    main()
