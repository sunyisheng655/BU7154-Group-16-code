"""Recompute the descriptive numbers quoted in the two-category report that the notebook does not print.

    python two_category/verify_report_numbers.py      # after run_notebook_local.py

Reads the files the notebook saved (data/two_category/<Category>_features.csv, _pilot_200.csv,
two_category_model_data.csv) and writes two_category/results/report_number_check.csv:
one row per quoted number, with the value in the report draft (16 Dec) and the recomputed value.
Also refits the "earlier run" comparison in Section 5.5 (Step 4b text variables without the video flag).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data" / "two_category"
RES = HERE / "results"
A, M = "Appliances", "Musical_Instruments"
rows = []


def add(section, item, cat, report, value, fmt="{:.1f}"):
    v = fmt.format(value) if isinstance(value, (int, float, np.floating, np.integer)) else str(value)
    rows.append({"section": section, "item": item, "category": cat, "report_value": report, "recomputed": v,
                 "match": str(report).replace(",", "").rstrip("%") == v.replace(",", "").rstrip("%")})


f = {c: pd.read_csv(OUT / f"{c}_features.csv", keep_default_na=False, low_memory=False) for c in (A, M)}
for c, d in f.items():
    for col in ["helpful_vote", "rating", "word_count", "verified", "has_image", "age_years", "sentiment",
                "arousal", "extremity"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d["year"] = pd.to_datetime(d["timestamp"].astype("int64"), unit="ms").dt.year
    d["any"] = d.helpful_vote > 0

rep = {  # numbers as written in the report draft
    A: dict(one=9.9, ten=1.8, top1=48.5, five=70.5, onestar=11.7, y0=2005, peak=2021, mx=519, med=16, mean=31.4,
            ver=95.9, img=3.7, age=4.19, sent=0.42, aro=3.94, l1=6.9, l5=62.7, unv=36.4, ver_any=18.4,
            unv_med=54, ver_med=16, vneg=39.9, vneg_med=44, img_any=48.8, noimg_any=18.0, img_med=47, noimg_med=16,
            s1=37.0, s5=14.6, y2018=72.0, ext=1.78, mxw="1257", rq4a=1.1, rq4b=2.1),
    M: dict(top1=37.4, five=67.0, onestar=8.8, y0=2002, peak=2020, mx=443, med=23, mean=44.0, ver=92.1, img=5.4,
            age=5.05, sent=0.52, aro=4.02, l1=10.5, l5=65.9, vneg=40.3, vneg_med=41, img_any=47.3, noimg_any=26.6,
            s1=39.5, s5=24.7, y2018=60.7, ext=1.69, mxw="2927", rq4a=1.0, rq4b=2.4),
}
for c, d in f.items():
    r = rep[c]; hv = d.helpful_vote.sort_values(ascending=False)
    pct = lambda x: 100 * x
    if "one" in r:
        add("5.1", "share with exactly 1 vote %", c, r["one"], pct((d.helpful_vote == 1).mean()))
        add("5.1", "share with 10+ votes %", c, r["ten"], pct((d.helpful_vote >= 10).mean()))
    add("5.1", "top 1% of reviews: share of all votes %", c, r["top1"], pct(hv.iloc[:len(hv) // 100].sum() / hv.sum()))
    add("5.1", "five-star share %", c, r["five"], pct((d.rating == 5).mean()))
    add("5.1", "one-star share %", c, r["onestar"], pct((d.rating == 1).mean()))
    add("5.1", "first year", c, r["y0"], d.year.min(), "{:d}")
    add("5.1", "peak year", c, r["peak"], d.year.value_counts().idxmax(), "{:d}")
    add("Table 5.1", "max votes", c, r["mx"], d.helpful_vote.max(), "{:d}")
    add("Table 5.1", "median words", c, r["med"], d.word_count.median(), "{:.0f}")
    add("Table 5.1", "mean words", c, r["mean"], d.word_count.mean())
    add("Table 5.1", "verified %", c, r["ver"], pct(d.verified.mean()))
    add("Table 5.1", "image %", c, r["img"], pct(d.has_image.mean()))
    add("Table 5.1", "mean age (years)", c, r["age"], d.age_years.mean(), "{:.2f}")
    add("Table 5.1", "mean sentiment", c, r["sent"], d.sentiment.mean(), "{:.2f}")
    add("Table 5.1", "mean arousal", c, r["aro"], d.arousal.mean(), "{:.2f}")
    band = pd.cut(d.word_count, [0, 10, 25, 50, 100, np.inf])
    sh = d.groupby(band, observed=False)["any"].mean()
    add("5.1", "any vote, 1-10 words %", c, r["l1"], pct(sh.iloc[0]))
    add("5.1", "any vote, 100+ words %", c, r["l5"], pct(sh.iloc[-1]))
    if "unv" in r:
        add("5.1", "any vote, unverified %", c, r["unv"], pct(d.loc[d.verified == 0, "any"].mean()))
        add("5.1", "any vote, verified %", c, r["ver_any"], pct(d.loc[d.verified == 1, "any"].mean()))
        add("5.1", "median words, unverified", c, r["unv_med"], d.loc[d.verified == 0, "word_count"].median(), "{:.0f}")
        add("5.1", "median words, verified", c, r["ver_med"], d.loc[d.verified == 1, "word_count"].median(), "{:.0f}")
        add("App A", "median words, with image", c, r["img_med"], d.loc[d.has_image == 1, "word_count"].median(), "{:.0f}")
        add("App A", "median words, no image", c, r["noimg_med"], d.loc[d.has_image == 0, "word_count"].median(), "{:.0f}")
    vn = d.sentiment < -0.5
    add("5.1", "any vote, VADER < -0.5 %", c, r["vneg"], pct(d.loc[vn, "any"].mean()))
    add("5.1", "median words, VADER < -0.5", c, r["vneg_med"], d.loc[vn, "word_count"].median(), "{:.0f}")
    add("App A", "any vote, with image %", c, r["img_any"], pct(d.loc[d.has_image == 1, "any"].mean()))
    add("App A", "any vote, no image %", c, r["noimg_any"], pct(d.loc[d.has_image == 0, "any"].mean()))
    add("App A", "any vote, 1-star %", c, r["s1"], pct(d.loc[d.rating == 1, "any"].mean()))
    add("App A", "any vote, 5-star %", c, r["s5"], pct(d.loc[d.rating == 5, "any"].mean()))
    add("App A", "reviews from 2018 or later %", c, r["y2018"], pct((d.year >= 2018).mean()))
    add("App A", "mean extremity", c, r["ext"], d.extremity.mean(), "{:.2f}")
    add("App A", "max words", c, r["mxw"], d.word_count.max(), "{:d}")
    rat = pd.to_numeric(d.rating); s = d.sentiment
    add("5.6", "4-5 stars with VADER <= -0.5 %", c, r["rq4a"], pct(((rat >= 4) & (s <= -0.5)).mean()))
    add("5.6", "1-2 stars with VADER >= 0.5 %", c, r["rq4b"], pct(((rat <= 2) & (s >= 0.5)).mean()))

# Section 4.2 / App A: any Voss scale word, and "fun" count in MI
HED = r"\b(?:fun|exciting|excited|excite|delightful|delight|delighted|thrilling|thrilled|enjoyable|enjoy|enjoyed|enjoys)\b"
UT = r"\b(?:effective|effectively|functional|function|functions|necessary|practical)\b"
for c, r in [(A, 2.5), (M, 6.0)]:
    t = (f[c]["title"] + " " + f[c]["text"]).str.lower()
    add("4.2", "any Voss scale word %", c, r, 100 * (t.str.contains(HED) | t.str.contains(UT)).mean())
tm = (f[M]["title"] + " " + f[M]["text"]).str.lower()
add("App A", "'fun' occurrences in MI", M, 653, int(tm.str.count(r"\bfun\b").sum()), "{:d}")
add("App A", "MI reviews containing 'fun' (for reference, not quoted)", M, int(tm.str.contains(r"\bfun\b").sum()), int(tm.str.contains(r"\bfun\b").sum()), "{:d}")

# Appendix A pilot notes
for c, r in [(A, dict(short=19, vid=3, html=17)), (M, dict(short=24, vid=2, html=23))]:
    p = pd.read_csv(OUT / f"{c}_pilot_200.csv", keep_default_na=False)
    txt = p["text"].astype(str)
    add("App A", "pilot reviews with <= 3 words", c, r["short"], int((txt.str.split().str.len() <= 3).sum()), "{:d}")
    add("App A", "pilot reviews with a video", c, r["vid"], int(txt.str.contains("VIDEOID").sum()), "{:d}")
    add("App A", "pilot reviews with HTML (<br> or character codes)", c, r["html"], int(txt.str.contains(r"<br|&#\d+;|&[a-z]+;").sum()), "{:d}")
    add("App A", "  of which character codes such as &#34;", c, 2, int(txt.str.contains(r"&#\d+;|&[a-z]+;").sum()), "{:d}")

# Section 5.5 "earlier run": Step 4b text variables + arousal^2 + Choi terms WITHOUT the video flag, vs brief variables
df = pd.read_csv(OUT / "two_category_model_data.csv", low_memory=False)
BRIEF = ("helpful_vote ~ log_length_z + extremity + negative + verified + has_image"
         " + age_years_z + sentiment_z + arousal_z + arousal_missing")
NOVID = (BRIEF + " + I(arousal_z**2) + rec_per100_z + two_sided + pos_star_neg_text + neg_star_pos_text"
         " + verified:extremity + has_image:extremity")


def nb(formula, d):
    p = smf.poisson(formula, d).fit(disp=0, maxiter=300)
    m = smf.negativebinomial(formula, d).fit(start_params=np.append(p.params.values, 1.0), method="bfgs",
                                             maxiter=3000, disp=0)
    return smf.negativebinomial(formula, d).fit(start_params=m.params.values, method="newton", maxiter=200, disp=0)


for c, (ra, rb) in [(A, (-0.5, None)), (M, (-8.8, None))]:
    d = df[df.category == c].reset_index(drop=True)
    m0, m1 = nb(BRIEF, d), nb(NOVID, d)
    add("5.5", "AIC change, text vars without video", c, ra, m1.aic - m0.aic)
    add("5.5", "BIC raised by text vars without video (report: yes)", c, "yes", "yes" if m1.bic - m0.bic > 0 else "no")
    add("5.5", "  BIC change (for reference)", c, f"{m1.bic - m0.bic:.1f}", m1.bic - m0.bic)

out = pd.DataFrame(rows)
out.to_csv(RES / "report_number_check.csv", index=False)
pd.set_option("display.width", 220)
print(out.to_string(index=False))
print(f"\n{(~out.match).sum()} of {len(out)} quoted numbers differ (see 'match')")
