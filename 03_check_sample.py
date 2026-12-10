"""Profile the two 20,000-review samples: votes/P90, length, ratings, verified/images, duplicates, rough off-type flags.

    python 03_check_sample.py                    # defaults: data/samples, data/raw/meta_Appliances.jsonl

Off-type regexes are a crude first pass; refine them after reading the pilot.
"""
import csv, json, os, sys, collections, re, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SAMPLES, META_FILE
D, meta = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else (str(SAMPLES), str(META_FILE))
rows = {lab: list(csv.DictReader(open(f"{D}/{lab}_sample_20000.csv", encoding="utf-8-sig"))) for lab in ["WaterFilters","IceMakers"]}
need = {r["parent_asin"] for v in rows.values() for r in v}
title = {}
for line in open(meta):
    d = json.loads(line)
    if d["parent_asin"] in need: title[d["parent_asin"]] = (d.get("title") or "").lower()
OFF = {"WaterFilters": r"laundry|lint|vacuum|dyson|faucet|pitcher|shower|hepa|air filter|range hood|bag",
       "IceMakers": r"refrigerator(?!.*ice)|heat mat|wine opener|faucet|seedling|freezer(?!.*ice)"}
for lab, v in rows.items():
    hv = sorted(int(r["helpful_vote"]) for r in v); n=len(hv)
    p90 = hv[int(0.9*(n-1))]
    w = [len(r["text"].split()) for r in v]
    rat = collections.Counter(int(float(r["rating"])) for r in v)
    prod = collections.Counter(r["parent_asin"] for r in v)
    dup = n - len({(r["user_id"], r["parent_asin"], r["text"]) for r in v})
    dup_text = n - len({r["text"].strip().lower() for r in v})
    nonasc = sum(1 for r in v if r["text"] and sum(ord(c)>127 for c in r["text"])/len(r["text"])>0.3)
    off = [r for r in v if re.search(OFF[lab], title.get(r["parent_asin"],""))]
    years = collections.Counter(int(r["timestamp"])//1000//31557600+1970 for r in v)
    print(f"\n== {lab} n={n} products={len(prod)} top-product share={prod.most_common(1)[0][1]/n:.3f}")
    print(f" helpful: mean={sum(hv)/n:.2f} var={st.pvariance(hv):.1f} zero={hv.count(0)/n:.3f} P90={p90} share>=P90={sum(x>=p90 for x in hv)/n:.3f} share>P90={sum(x>p90 for x in hv)/n:.3f} P95={hv[int(.95*(n-1))]} P99={hv[int(.99*(n-1))]} max={hv[-1]}")
    print(f" words median={st.median(w)} mean={sum(w)/n:.1f} words<=3={sum(x<=3 for x in w)/n:.3f}")
    print(f" ratings={dict(sorted(rat.items()))} verified={sum(r['verified_purchase']=='1' for r in v)/n:.3f} has_image={sum(r['n_images']!='0' for r in v)/n:.3f}")
    print(f" exact dup(user,product,text)={dup} same-text dup={dup_text} mostly-non-ascii={nonasc} off-type-title-flag={len(off)} ({len(off)/n:.3f})")
    print(f" years={dict(sorted(years.items()))}")
    for r in off[:5]: print("   off:", title[r["parent_asin"]][:90])
