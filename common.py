"""Shared paths, constants and helpers for the BU7154 Group 16 pipeline."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("BU_DATA", ROOT / "data"))
RAW = DATA / "raw"
SAMPLES = DATA / "samples"
CLEANED = DATA / "cleaned"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
LOGS = ROOT / "logs"

META_FILE = RAW / "meta_Appliances.jsonl"
REVIEW_FILE = RAW / "Appliances.jsonl"
LEXICON = RAW / "Warriner_VAD_Lexicon.xlsx"

SEED = "BU7154G16"
RANDOM_STATE = 16
# Two search goods (blue family) and two experience goods (orange family); order = search, experience, search, experience
LABELS = ["WaterFilters", "IceMakers", "DryerParts", "PortableWashers"]
SEARCH = ["WaterFilters", "DryerParts"]
EXPERIENCE = ["IceMakers", "PortableWashers"]
NICE = {"WaterFilters": "Water Filters (search)", "IceMakers": "Ice Makers (experience)",
        "DryerParts": "Dryer Parts (search)", "PortableWashers": "Portable Washers (experience)"}
COLORS = {"WaterFilters": "#257de0", "IceMakers": "#f47230", "DryerParts": "#103f7a", "PortableWashers": "#9c3a0c"}

CONTINUOUS = ["log_length", "age_years", "sentiment", "arousal", "emotion_intensity"]
TEXT_VARS = ["compat_info_per100", "usage_time_per100", "comparison_per100"]
# RQ1 predictors (rating is left out: r = -0.94 with `negative`; extremity + negative encode it)
PREDICTORS = ["log_length_z", "extremity", "negative", "verified", "has_image",
              "age_years_z", "sentiment_z", "arousal_z", "arousal_missing"]

for d in (RESULTS, FIGURES, LOGS):
    d.mkdir(exist_ok=True)


def load_features() -> pd.DataFrame:
    df = pd.read_csv(CLEANED / "Group16_features.csv", keep_default_na=True, low_memory=False)
    return df


def standardise(df: pd.DataFrame, cols, by=None) -> pd.DataFrame:
    """Add `<col>_z` columns (mean 0, SD 1), optionally within groups."""
    out = df.copy()
    for c in cols:
        if by is None:
            out[f"{c}_z"] = (out[c] - out[c].mean()) / out[c].std()
        else:
            g = out.groupby(by)[c]
            out[f"{c}_z"] = (out[c] - g.transform("mean")) / g.transform("std")
    return out


def prepare(df: pd.DataFrame, pooled: bool = False) -> pd.DataFrame:
    """Model-ready data: arousal mean-imputed (+ missing dummy), continuous predictors z-scored.

    Separate models: z-scores within sub-category. Pooled models: z-scores on the pooled data,
    so one SD means the same in both product types.
    """
    out = df.copy()
    out["arousal_missing"] = out["arousal"].isna().astype(int)
    out["arousal"] = out.groupby("sub_category")["arousal"].transform(lambda s: s.fillna(s.mean()))
    by = None if pooled else "sub_category"
    return standardise(out, CONTINUOUS + TEXT_VARS, by=by)


def cluster_groups(df: pd.DataFrame) -> np.ndarray:
    return pd.factorize(df["parent_asin"])[0]


def ratio_table(res, label, kind="IRR") -> pd.DataFrame:
    """exp(coef) with 95% CI and p-values from a fitted statsmodels result."""
    ci = res.conf_int()
    t = pd.DataFrame({
        "term": res.params.index,
        "coef": res.params.values,
        kind: np.exp(res.params.values),
        "ci_low": np.exp(ci[0].values),
        "ci_high": np.exp(ci[1].values),
        "p_value": res.pvalues.values,
    })
    t.insert(0, "model", label)
    return t


def stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def fit_nb(formula: str, d: pd.DataFrame):
    """NB2 with Poisson estimates as start values (Newton), SEs clustered by product.

    Default start values make the optimiser diverge on these heavy-tailed counts; starting from the
    Poisson solution converges reliably. Raises if the optimiser does not converge.
    """
    import statsmodels.formula.api as smf
    pois = smf.poisson(formula, d).fit(disp=0, maxiter=200)
    start = np.append(pois.params.values, 1.0)
    res = smf.negativebinomial(formula, d).fit(start_params=start, method="newton", maxiter=500, disp=0,
                                               cov_type="cluster", cov_kwds={"groups": cluster_groups(d)})
    if not res.mle_retvals.get("converged", False):
        raise RuntimeError(f"NB did not converge: {formula}")
    return res
