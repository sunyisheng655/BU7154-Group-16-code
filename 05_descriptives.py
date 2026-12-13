"""Descriptive statistics and Figures 1-4 (report section 5.1, owner: Sun).

    python 05_descriptives.py

Outputs: results/table1_descriptives.csv, figures/fig1_votes.png ... fig4_length.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import COLORS, FIGURES, LABELS, NICE, RESULTS, load_features

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.labelcolor": "#333333",
                     "xtick.color": "#555555", "ytick.color": "#555555"})


def table1(df):
    rows = []
    for lab in LABELS:
        s = df[df.sub_category == lab]
        rows.append({
            "sub_category": lab, "reviews": len(s), "products": s.parent_asin.nunique(),
            "helpful_vote_mean": s.helpful_vote.mean(), "helpful_vote_var": s.helpful_vote.var(),
            "helpful_vote_median": s.helpful_vote.median(), "helpful_vote_max": s.helpful_vote.max(),
            "zero_vote_share": (s.helpful_vote == 0).mean(),
            "any_vote_share": (s.helpful_vote > 0).mean(),
            "p90_threshold": s.p90_threshold.iloc[0], "highly_helpful_share": s.highly_helpful.mean(),
            "word_count_median": s.word_count.median(), "word_count_mean": s.word_count.mean(),
            "rating_mean": s.rating.mean(), "share_1_2_star": s.negative.mean(),
            "share_5_star": (s.rating == 5).mean(), "extremity_mean": s.extremity.mean(),
            "verified_share": s.verified.mean(), "has_image_share": s.has_image.mean(),
            "age_years_mean": s.age_years.mean(), "sentiment_mean": s.sentiment.mean(),
            "arousal_mean": s.arousal.mean(), "arousal_missing": s.arousal.isna().sum(),
            "compat_info_any": s.compat_info_any.mean(), "usage_time_any": s.usage_time_any.mean(),
            "comparison_any": s.comparison_any.mean(),
            "emotion_intensity_mean": s.emotion_intensity.mean(), "contradiction_share": s.contradiction.mean(),
            "pos_star_neg_text_share": s.pos_star_neg_text.mean(), "neg_star_pos_text_share": s.neg_star_pos_text.mean(),
        })
    t = pd.DataFrame(rows).set_index("sub_category").T
    t.to_csv(RESULTS / "table1_descriptives.csv")
    return t


def bars(ax, cats, series, ylabel, pct=True):
    x = np.arange(len(cats)); k = len(LABELS); w = 0.84 / k
    for i, lab in enumerate(LABELS):
        v = series[lab]
        ax.bar(x + (i - (k - 1) / 2) * w, v, w * 0.92, color=COLORS[lab], label=NICE[lab])
    ax.set_xticks(x, cats)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8); ax.set_axisbelow(True)
    if pct:
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend(frameon=False, fontsize=8)


def save(fig, name, caption):
    import textwrap
    fig.text(0.01, 0.01, "\n".join(textwrap.wrap(caption, 115)), fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIGURES / name, dpi=200)
    plt.close(fig)


def main():
    df = load_features()
    n = {lab: (df.sub_category == lab).sum() for lab in LABELS}
    note = "Random samples after cleaning, seed BU7154G16: " + ", ".join(f"{NICE[l].split(' (')[0]} n={n[l]:,}" for l in LABELS) + "."
    print(table1(df).round(3).to_string())

    # Fig 1: helpful-vote distribution (share of reviews), 10+ grouped
    cats = [str(i) for i in range(10)] + ["10+"]
    ser = {}
    for lab in LABELS:
        v = df.loc[df.sub_category == lab, "helpful_vote"].clip(upper=10)
        ser[lab] = v.value_counts(normalize=True).reindex(range(11), fill_value=0).values
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars(ax, cats, ser, "Share of reviews")
    ax.set_xlabel("Helpful votes per review")
    ax.set_title("Fig 1. Distribution of helpful votes", loc="left")
    save(fig, "fig1_votes.png", note)

    # Fig 2: star ratings
    cats = ["1", "2", "3", "4", "5"]
    ser = {lab: df[df.sub_category == lab].rating.value_counts(normalize=True).reindex([1., 2., 3., 4., 5.], fill_value=0).values
           for lab in LABELS}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars(ax, cats, ser, "Share of reviews")
    ax.set_xlabel("Star rating")
    ax.set_title("Fig 2. Star-rating distribution", loc="left")
    save(fig, "fig2_ratings.png", note)

    # Fig 3: share with at least one vote, by star rating
    ser = {lab: df[df.sub_category == lab].groupby("rating").helpful_vote.apply(lambda v: (v > 0).mean())
           .reindex([1., 2., 3., 4., 5.]).values for lab in LABELS}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars(ax, cats, ser, "Reviews with at least one helpful vote")
    ax.set_xlabel("Star rating")
    ax.set_title("Fig 3. Share of reviews with at least one helpful vote, by star rating", loc="left", fontsize=10)
    save(fig, "fig3_any_vote_by_rating.png", note)

    # Fig 4: share with at least one vote, by length band
    bins, cats = [0, 10, 25, 50, 100, np.inf], ["1-10", "11-25", "26-50", "51-100", "100+"]
    df["length_band"] = pd.cut(df.word_count, bins, labels=cats)
    ser = {lab: df[df.sub_category == lab].groupby("length_band", observed=False).helpful_vote.apply(lambda v: (v > 0).mean())
           .reindex(cats).values for lab in LABELS}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars(ax, cats, ser, "Reviews with at least one helpful vote")
    ax.set_xlabel("Review length (words)")
    ax.set_title("Fig 4. Share of reviews with at least one helpful vote, by review length", loc="left", fontsize=10)
    save(fig, "fig4_any_vote_by_length.png", note)
    print("Saved table1 and fig1-fig4")


if __name__ == "__main__":
    main()
