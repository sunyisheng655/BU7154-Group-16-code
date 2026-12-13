"""Clean the four 20,000-review samples and build the model features (BU7154 Group 16).

    python 04_clean_features.py                  # defaults: data/samples, data/raw, data/cleaned

Needs: pandas, numpy, openpyxl, vaderSentiment.
Variables follow Notebook Cell 7 (word_count, log_length, extremity, negative, verified, has_image,
age_years, sentiment, arousal) plus three pattern-based text variables for RQ3 (rates per 100 words).

Outputs in OUT_DIR:
  Group16_features.csv       one row per kept review, both sub-categories (experience = 1 for IceMakers)
  excluded_reviews.csv       review_row, sub_category, reason, product_title
  cleaning_log.json          counts for the data log
  text_var_examples.csv      up to 20 flagged reviews per text variable and sub-category, for reading
"""
import html, json, re, sys, os
import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SAMPLES, META_FILE, LEXICON as LEX, CLEANED, LOGS, LABELS, EXPERIENCE

SAMPLE_DIR, META, LEXICON, OUT = (sys.argv[1:5] if len(sys.argv) > 4 else (str(SAMPLES), str(META_FILE), str(LEX), str(CLEANED)))
SEED = "BU7154G16"

# ---- off-type product rules (decided 2026-12-10 after reading product titles in the sample) ----
# Water Filters frame = refrigerator water filters (incl. in-line fridge / ice-maker filters).
WF_NON_WATER = r"air filter|pure ?air|fresh ?flow|produce preserver|humidifier|backplate|pillow|leash|sleeves?\b|dumbbell"
WF_NON_FRIDGE = r"pitcher|reverse osmosis|\bro\b|under ?sink|whole house|faucet|shower"
WF_PARTS = r"housing|bypass (cap|plug|plu)"
# Ice Makers frame = ice-making appliances; drop items that are not ice makers at all.
IM_OFF = r"scoop holder"
# Dryer Parts frame (added 2026-12-13) = model-specific replacement parts for laundry / dish appliances.
# Drop generic accessories (covers, anti-vibration pads, cleaning brushes, ducting) and titles with no part signal.
DP_ACCESSORY = (r"stove ?(cover|protector|guard)|stoveguard|\bcovers?\b|anti[- ]?vibration|foot pads|vibration pads"
                r"|clean(ing|er) kit|vent (cleaner|brush)|lint (remover|brush)|\bbrush\b|flexible (vinyl|foil) duct|wrench")
DP_PART = (r"replac|\bparts?\b|\bfits?\b|compatible|\boem\b|genuine|\b[a-z]*\d{4,}[a-z]*\b|element|fuse|thermostat|belt|pulley"
           r"|roller|switch|valve|igniter|motor|timer|seal|gasket|bearing|hinge|knob|assembly|sensor|\bcord\b")
# Portable Washers frame (added 2026-12-13) = portable / compact washing machines (incl. manual and twin-tub).
PW_WASHER = r"wash|laundry|spin extractor|twin tub|equator"
PW_ACCESSORY = r"\bcovers?\b|vent cleaner|lint brush"


def off_type(label, title):
    t = title.lower()
    if not t:
        return ""  # no title in metadata: keep (cannot judge)
    if label == "WaterFilters":
        if re.search(WF_NON_WATER, t) and "water" not in t:
            return "off_type: not a water filter"
        if re.search(WF_NON_FRIDGE, t) and not re.search(r"refrigerator|fridge|ice maker", t):
            return "off_type: non-refrigerator water filtration"
        if re.search(WF_PARTS, t):
            return "off_type: filter housing / bypass part"
        return ""
    if label == "IceMakers":
        if "ice" not in t or re.search(IM_OFF, t):
            return "off_type: not an ice maker"
        return ""
    if label == "DryerParts":
        if re.search(DP_ACCESSORY, t):
            return "off_type: accessory, not a replacement part"
        if not re.search(DP_PART, t):
            return "off_type: no replacement-part signal in title"
        return ""
    if label == "PortableWashers":
        if not re.search(PW_WASHER, t):
            return "off_type: not a portable washer"
        if re.search(PW_ACCESSORY, t):
            return "off_type: washer accessory"
        return ""
    return ""


# ---- RQ3 text variables: fixed definitions, counted in title + text, rate per 100 words of text ----
TEXT_VARS = {
    # [H] information a shopper could check before purchase (fit, model, certification)
    "compat_info": r"\b(?:fits?|fitted|fitting|compatible|compatibility|model (?:number|no\.?|#)|part (?:number|no\.?|#)"
                   r"|exact (?:match|fit|replacement)|same as (?:the )?(?:original|oem)|oem|genuine|nsf|certified|dimensions?)\b",
    # [H] information only available after use over time (duration, durability, failure)
    "usage_time": r"\b(?:after|for|within|in|over) (?:about |almost |only |just |a few |a |one |two |three |four |five |six |\d+ )"
                  r"(?:days?|weeks?|months?|years?)\b|\b(?:stopped working|quit working|died|broke|broken|lasted|still (?:works|working|going)"
                  r"|so far|long[- ]term|durab\w*|reliab\w*)\b",
    # [E] comparison with another product, brand or the original
    "comparison": r"\b(?:compared? (?:to|with)|better than|worse than|cheaper than|than (?:the |my )?(?:original|oem|brand|name brand|previous|old|other)"
                  r"|previous (?:one|model|unit|filter|machine)|my old|other brands?|name brand|versus|vs\.?)\b",
}


def clean_text(s):
    s = html.unescape(re.sub(r"<br\s*/?>", " ", s or ""))
    return re.sub(r"\s+", " ", s).strip()


def mostly_non_latin(s):
    letters = [c for c in s if c.isalpha()]
    return len(letters) >= 10 and sum(c.isascii() for c in letters) / len(letters) < 0.5


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.concat([pd.read_csv(f"{SAMPLE_DIR}/{l}_sample_20000.csv", keep_default_na=False) for l in LABELS],
                   ignore_index=True)
    need = set(df["parent_asin"])
    titles = {}
    with open(META, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["parent_asin"] in need:
                titles[d["parent_asin"]] = d.get("title") or ""
    df["product_title"] = df["parent_asin"].map(titles).fillna("")

    log = {"seed": SEED, "input_rows": {l: int((df.sub_category == l).sum()) for l in LABELS}, "steps": []}
    excluded = []

    def drop(mask, reason):
        sub = df[mask]
        for l in LABELS:
            log["steps"].append({"step": reason, "sub_category": l, "dropped": int((sub.sub_category == l).sum())})
        excluded.append(sub[["review_row", "sub_category", "product_title"]].assign(reason=reason))
        return df[~mask].copy()

    # 1. exact duplicates: same user, product and text (keep the first)
    df = drop(df.duplicated(["user_id", "parent_asin", "text"], keep="first"), "duplicate: same user, product and text")
    # 2. text cleaning; drop reviews with no words left
    df["text"] = df["text"].map(clean_text)
    df["title"] = df["title"].map(clean_text)
    df = drop(df["text"].str.split().str.len().fillna(0) == 0, "empty text after removing HTML")
    # 3. mostly non-English (non-Latin script)
    df = drop(df["text"].map(mostly_non_latin), "mostly non-Latin script (non-English)")
    # 4. off-type products
    reason = [off_type(l, t) for l, t in zip(df.sub_category, df.product_title)]
    df["_off"] = reason
    for r in sorted({x for x in reason if x}):
        df = drop(df["_off"] == r, r)
    df = df.drop(columns="_off")

    # ---- features (Notebook Cell 7) ----
    df["helpful_vote"] = df["helpful_vote"].astype(int)
    df["word_count"] = df["text"].str.split().str.len()
    df["log_length"] = np.log1p(df["word_count"])
    df["rating"] = df["rating"].astype(float)
    df["extremity"] = (df["rating"] - 3).abs()
    df["negative"] = (df["rating"] <= 2).astype(int)
    df["verified"] = df["verified_purchase"].astype(int)
    df["has_image"] = (df["n_images"].astype(int) > 0).astype(int)
    ts = pd.to_datetime(df["timestamp"].astype("int64"), unit="ms")
    df["review_date"] = ts.dt.date.astype(str)
    df["age_years"] = (ts.max() - ts).dt.days / 365.25  # reference = newest review in the pooled sample
    vader = SentimentIntensityAnalyzer()
    df["sentiment"] = df["text"].map(lambda s: vader.polarity_scores(s)["compound"])
    w = pd.read_excel(LEXICON)
    ar = dict(zip(w["Word"].astype(str).str.lower(), w["A.Mean.Sum"]))

    def arousal(s):
        v = [ar[x] for x in re.findall(r"[a-z']+", s.lower()) if x in ar]
        return (np.mean(v), len(v)) if v else (np.nan, 0)

    a = df["text"].map(arousal)
    df["arousal"] = a.map(lambda x: x[0])
    df["n_arousal_words"] = a.map(lambda x: x[1])
    df["experience"] = df["sub_category"].isin(EXPERIENCE).astype(int)
    # RQ4 (added 2026-12-13): emotional intensity and rating-text contradiction (VADER, thresholds fixed before modelling)
    df["emotion_intensity"] = df["sentiment"].abs()
    df["pos_star_neg_text"] = ((df["rating"] >= 4) & (df["sentiment"] <= -0.5)).astype(int)
    df["neg_star_pos_text"] = ((df["rating"] <= 2) & (df["sentiment"] >= 0.5)).astype(int)
    df["contradiction"] = df["pos_star_neg_text"] | df["neg_star_pos_text"]
    full = (df["title"] + " " + df["text"]).str.lower()
    for k, pat in TEXT_VARS.items():
        n = full.map(lambda s: len(re.findall(pat, s)))
        df[f"{k}_n"] = n
        df[f"{k}_per100"] = 100 * n / df["word_count"]
        df[f"{k}_any"] = (n > 0).astype(int)
    # highly helpful: >= P90 within sub-category (course definition) and > P90 sensitivity
    for l in LABELS:
        m = df.sub_category == l
        p90 = float(df.loc[m, "helpful_vote"].quantile(0.9))
        df.loc[m, "p90_threshold"] = p90
        log.setdefault("p90", {})[l] = p90
    df["highly_helpful"] = (df["helpful_vote"] >= df["p90_threshold"]).astype(int)
    df["highly_helpful_strict"] = (df["helpful_vote"] > df["p90_threshold"]).astype(int)

    cols = ["review_row", "sub_category", "product_type", "experience", "parent_asin", "product_title", "user_id",
            "review_date", "title", "text", "helpful_vote", "highly_helpful", "highly_helpful_strict", "p90_threshold",
            "word_count", "log_length", "rating", "extremity", "negative", "verified", "has_image", "age_years",
            "sentiment", "arousal", "n_arousal_words", "emotion_intensity", "pos_star_neg_text", "neg_star_pos_text",
            "contradiction"] + [c for c in df.columns if c.endswith(("_n", "_per100", "_any"))]
    df[cols].to_csv(f"{OUT}/Group16_features.csv", index=False, encoding="utf-8-sig")
    pd.concat(excluded, ignore_index=True).to_csv(f"{OUT}/excluded_reviews.csv", index=False, encoding="utf-8-sig")

    ex = []
    for k in TEXT_VARS:
        for l in LABELS:
            s = df[(df.sub_category == l) & (df[f"{k}_any"] == 1)]
            ex.append(s.sample(min(20, len(s)), random_state=16)[["review_row", "sub_category", "helpful_vote", "title", "text"]]
                      .assign(variable=k))
    pd.concat(ex).to_csv(f"{OUT}/text_var_examples.csv", index=False, encoding="utf-8-sig")

    summ = {}
    for l in LABELS:
        s = df[df.sub_category == l]
        summ[l] = {"final_rows": len(s), "products": int(s.parent_asin.nunique()),
                   "zero_vote_share": round((s.helpful_vote == 0).mean(), 4),
                   "mean_votes": round(s.helpful_vote.mean(), 3), "var_votes": round(s.helpful_vote.var(), 1),
                   "highly_helpful_share": round(s.highly_helpful.mean(), 4),
                   "highly_helpful_strict_share": round(s.highly_helpful_strict.mean(), 4),
                   "no_arousal_words": int(s.arousal.isna().sum()),
                   "contradiction_share": round(s.contradiction.mean(), 4),
                   "median_words": float(s.word_count.median()),
                   **{f"{k}_any_share": round(s[f"{k}_any"].mean(), 4) for k in TEXT_VARS},
                   "corr_log_length": {k: round(s[f"{k}_per100"].corr(s.log_length), 3) for k in TEXT_VARS}}
    log["final"] = summ
    log["age_reference_date"] = str(ts.max().date())
    log["tools"] = {"pandas": pd.__version__, "vaderSentiment": "VADER compound", "lexicon": os.path.basename(LEXICON)}
    with open(f"{OUT}/cleaning_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)
    with open(LOGS / "cleaning_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)
    print(json.dumps(log, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
