"""Profile candidate Appliances leaf sub-categories for the product-type choice (BU7154 Group 16).

    python 01_profile_subcategories.py            # defaults: data/raw/*.jsonl

Prints review/product counts, helpful-vote mean/variance/zero share/P90, median words, image and
verified shares, rating mix, and the share of reviews with search-cue vs experience-cue words.
Cue words are a rough text signal, not proof of product type. Edit C to change candidates.
"""
import json, os, sys, collections, re, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import META_FILE, REVIEW_FILE, RESULTS
meta_path, rev_path = (sys.argv[1:3] if len(sys.argv) > 2 else (str(META_FILE), str(REVIEW_FILE)))
C = {'Appliances > Parts & Accessories > Refrigerator Parts & Accessories > Water Filters':'WaterFilter',
     'Appliances > Parts & Accessories > Dryer Parts & Accessories > Replacement Parts':'DryerParts',
     'Appliances > Refrigerators, Freezers & Ice Makers > Ice Makers':'IceMaker',
     'Appliances > Laundry Appliances > Washers & Dryers > Portable Washers':'PortWasher',
     'Appliances > Ranges, Ovens & Cooktops > Range Hoods':'RangeHood'}
a2c={}; titles=collections.defaultdict(list); price=collections.defaultdict(list)
for line in open(meta_path):
    d=json.loads(line); k=' > '.join(d.get('categories') or [])
    if k in C:
        c=C[k]; a2c[d['parent_asin']]=c
        if len(titles[c])<400: titles[c].append(d.get('title') or '')
        if d.get('price') not in (None,''):
            try: price[c].append(float(d['price']))
            except: pass
S=r"\b(fits?|fitted|compatible|model( number)?|part number|exact (match|fit)|as described|oem|genuine|nsf|dimensions?)\b"
E=r"\b(noisy|noise|loud|quiet|tastes?|smell|after (a|\d+|one|two|three|six) (weeks?|months?|years?)|stopped working|broke|lasted|leaks?|durab\w*|reliab\w*)\b"
st=collections.defaultdict(lambda: collections.Counter()); hv=collections.defaultdict(list); words=collections.defaultdict(list); rat=collections.defaultdict(collections.Counter)
for line in open(rev_path):
    d=json.loads(line); c=a2c.get(d['parent_asin'])
    if not c: continue
    t=(d.get('title','')+' '+(d.get('text') or '')).lower()
    s=st[c]; s['n']+=1; s['img']+=bool(d.get('images')); s['ver']+=bool(d.get('verified_purchase'))
    s['S']+=bool(re.search(S,t)); s['E']+=bool(re.search(E,t))
    hv[c].append(d.get('helpful_vote') or 0); words[c].append(len((d.get('text') or '').split())); rat[c][int(d['rating'])]+=1
def q(v,p): v=sorted(v); return v[int(p*(len(v)-1))]
for c in C.values():
    s=st[c]; n=s['n']; h=hv[c]; p90=q(h,0.9)
    print(f"\n== {c}: products={sum(1 for x in a2c.values() if x==c)} reviews={n} price_coverage={len(price[c])} median_price={q(price[c],.5) if price[c] else None}")
    print(f"  hv mean={sum(h)/n:.2f} var={sum((x-sum(h)/n)**2 for x in h)/n:.1f} zero={100*h.count(0)/n:.1f}% P90={p90} share>=P90={100*sum(x>=p90 for x in h)/n:.1f}% share>P90={100*sum(x>p90 for x in h)/n:.1f}% max={max(h)}")
    print(f"  words median={q(words[c],.5)} img={100*s['img']/n:.1f}% verified={100*s['ver']/n:.1f}% ratings={dict(sorted(rat[c].items()))}")
    print(f"  search-cue={100*s['S']/n:.1f}%  experience-cue={100*s['E']/n:.1f}%")
    random.seed(1); print('  titles:', [x[:70] for x in random.sample(titles[c],6)])
