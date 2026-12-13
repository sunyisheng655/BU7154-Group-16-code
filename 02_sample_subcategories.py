"""Reproducible 20,000-review samples for four Appliances sub-categories (BU7154 Group 16).

Replaces Notebook Cell 3/4 when the sampling frame is a metadata leaf category instead of a
whole Amazon category file. Works locally or in Colab; accepts .jsonl or .jsonl.gz.

    python 02_sample_subcategories.py            # defaults: data/raw -> data/samples, seed BU7154G16, n 20000

Writes per sub-category: <label>_sample_<n>.csv, <label>_pilot_200.csv, and data_log_sampling.json.
The usable rule is the same as the course Notebook (required fields non-empty, rating 1-5,
helpful_vote a non-negative integer). Zero-vote and unverified reviews are kept.
"""
import argparse, csv, datetime, gzip, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import META_FILE, REVIEW_FILE, SAMPLES, LOGS

FRAMES = {
    "WaterFilters": "Appliances > Parts & Accessories > Refrigerator Parts & Accessories > Water Filters",
    "IceMakers": "Appliances > Refrigerators, Freezers & Ice Makers > Ice Makers",
    # added 2026-12-13 (second search / experience pair); each label has its own RNG, so the first two samples are unchanged
    "DryerParts": "Appliances > Parts & Accessories > Dryer Parts & Accessories > Replacement Parts",
    "PortableWashers": "Appliances > Laundry Appliances > Washers & Dryers > Portable Washers",
}
PRODUCT_TYPE = {"WaterFilters": "search", "IceMakers": "experience", "DryerParts": "search", "PortableWashers": "experience"}
REQUIRED = ["user_id", "parent_asin", "rating", "title", "text", "helpful_vote", "timestamp"]
COLS = ["review_row", "sub_category", "product_type", "parent_asin", "asin", "user_id", "rating",
        "title", "text", "helpful_vote", "verified_purchase", "n_images", "timestamp", "sampling_seed"]


def opener(path):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")


def is_usable(r):
    for k in REQUIRED:
        v = r.get(k)
        if v is None or (isinstance(v, str) and v.strip() == ""):
            return False
    try:
        if not 1 <= float(r["rating"]) <= 5:
            return False
        hv = float(r["helpful_vote"])
        return hv >= 0 and hv.is_integer()
    except (TypeError, ValueError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meta", nargs="?", default=str(META_FILE)); ap.add_argument("reviews", nargs="?", default=str(REVIEW_FILE))
    ap.add_argument("out", nargs="?", default=str(SAMPLES))
    ap.add_argument("--seed", default="BU7154G16"); ap.add_argument("--n", type=int, default=20_000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    asin2label = {}
    path2label = {v: k for k, v in FRAMES.items()}
    with opener(a.meta) as f:
        for line in f:
            d = json.loads(line)
            lab = path2label.get(" > ".join(d.get("categories") or []))
            if lab:
                asin2label[d["parent_asin"]] = lab

    # One independent RNG per sub-category, both derived from the group seed.
    rngs = {lab: random.Random(f"{a.seed}-{lab}") for lab in FRAMES}
    res = {lab: [] for lab in FRAMES}
    stats = {lab: {"products_in_meta": sum(v == lab for v in asin2label.values()),
                   "reviews_in_frame": 0, "usable": 0} for lab in FRAMES}
    total = 0
    with opener(a.reviews) as f:
        for row, line in enumerate(f):
            total += 1
            r = json.loads(line)
            lab = asin2label.get(r.get("parent_asin"))
            if not lab:
                continue
            s = stats[lab]; s["reviews_in_frame"] += 1
            if not is_usable(r):
                continue
            s["usable"] += 1
            r["review_row"] = row  # line number in the raw file = stable review identifier
            if len(res[lab]) < a.n:
                res[lab].append(r)
            else:
                j = rngs[lab].randint(1, s["usable"])
                if j <= a.n:
                    res[lab][j - 1] = r

    for lab, rows in res.items():
        rows.sort(key=lambda r: r["review_row"])
        out = [{"review_row": r["review_row"], "sub_category": lab, "product_type": PRODUCT_TYPE[lab],
                "parent_asin": r["parent_asin"], "asin": r.get("asin"), "user_id": r["user_id"],
                "rating": r["rating"], "title": r["title"], "text": r["text"],
                "helpful_vote": int(r["helpful_vote"]), "verified_purchase": int(bool(r.get("verified_purchase"))),
                "n_images": len(r.get("images") or []), "timestamp": r["timestamp"], "sampling_seed": a.seed}
               for r in rows]
        with open(os.path.join(a.out, f"{lab}_sample_{a.n}.csv"), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, COLS); w.writeheader(); w.writerows(out)
        pilot_idx = sorted(random.Random(f"{a.seed}-{lab}-pilot").sample(range(len(out)), min(200, len(out))))
        with open(os.path.join(a.out, f"{lab}_pilot_200.csv"), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, COLS); w.writeheader(); w.writerows(out[i] for i in pilot_idx)
        st = stats[lab]
        st.update(sample=len(out), zero_vote_share=round(sum(o["helpful_vote"] == 0 for o in out) / max(len(out), 1), 4),
                  category_path=FRAMES[lab], product_type=PRODUCT_TYPE[lab])

    log = {"run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "seed": a.seed, "sample_size": a.n, "meta_file": os.path.basename(a.meta),
           "meta_bytes": os.path.getsize(a.meta), "review_file": os.path.basename(a.reviews),
           "review_bytes": os.path.getsize(a.reviews), "total_reviews_in_file": total,
           "sampling_note": "Sampling frame = metadata leaf category; usable filter applied before sampling.",
           "sub_categories": stats}
    with open(os.path.join(a.out, "data_log_sampling.json"), "w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=2, ensure_ascii=False)
    with open(LOGS / "data_log_sampling.json", "w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=2, ensure_ascii=False)
    print(json.dumps(log, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
