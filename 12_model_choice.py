"""Model choice: which count distribution, and which predictor set? (Tables 9-10, Fig 7)

    python 12_model_choice.py

1. Distribution, per sub-category, same predictors (common.PREDICTORS):
   Poisson, Negative Binomial (NB2), zero-inflated Poisson (ZIP), zero-inflated NB (ZINB).
   - Zero-inflated models assume an extra group of reviews that can only get 0 votes (e.g. never seen).
     The inflation (logit) part uses log_length_z, age_years_z and verified.
   - A hurdle NB (logit for "any vote" + zero-truncated NB) was also tried (statsmodels HurdleCountModel)
     but is not reported: its truncated-NB dispersion did not converge (alpha ran to ~10^5 for Water
     Filters and became negative for Dryer Parts), because most positive counts are exactly 1.
   ZINB count-part and inflation-part coefficients are saved with SEs clustered by product (Table 9c).
   Table 9c flags inflation rows whose model is not identified (Ice Makers: inflation collapses to 0,
   singular Hessian); their SEs/p-values differ across environments and must not be interpreted.
   We compare log-likelihood, number of parameters, AIC and BIC (lower = better), and the predicted
   share of 0, 1, 2, 3, 4 and 5+ votes against the observed share (Fig 7).
2. Predictor sets (nested NB models), per sub-category, AIC and BIC:
   M1 length -> M2 + rating (extremity, negative) -> M3 + trust cues (verified, has_image) -> M4 + age
   -> M5 + sentiment, arousal (= main model) -> M6 + text variables (RQ3) -> M7 + emotion, contradiction (RQ4)
Outputs: results/table9_distribution_choice.csv, results/table9b_predicted_counts.csv, results/table9c_zinb_coefficients.csv,
         results/table10_predictor_sets.csv, figures/fig7_observed_vs_predicted_counts.png
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP, ZeroInflatedPoisson
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from common import COLORS, FIGURES, LABELS, NICE, PREDICTORS, RESULTS, cluster_groups, fit_nb, load_features, prepare

FORMULA = "helpful_vote ~ " + " + ".join(PREDICTORS)
INFL = ["log_length_z", "age_years_z", "verified"]
COUNTS = [0, 1, 2, 3, 4]  # plus "5+"


def count_probs(dist_pmf):
    """Average predicted share of 0..4 and 5+ from an (n x K) pmf matrix."""
    p = dist_pmf[:, :5].mean(axis=0)
    return list(p) + [1 - p.sum()]


def pmf_matrix(res, kmax=5):
    """n x kmax matrix of predicted P(Y = k), k = 0..kmax-1."""
    k = np.arange(kmax)
    dist = res.get_distribution()
    return np.column_stack([dist.pmf(j) for j in k])


def fit_all(s):
    y, X = patsy.dmatrices(FORMULA, s, return_type="dataframe")
    Z = sm.add_constant(s[INFL].astype(float))
    out = {}
    pois = smf.poisson(FORMULA, s).fit(disp=0, maxiter=300)
    out["Poisson"] = pois
    out["NegBin"] = fit_nb(FORMULA, s)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        zip_ = ZeroInflatedPoisson(y, X, exog_infl=Z, inflation="logit")
        sp = np.r_[np.zeros(Z.shape[1]), pois.params.values]
        out["ZIP"] = zip_.fit(start_params=sp, method="bfgs", maxiter=3000, disp=0)
        zinb = ZeroInflatedNegativeBinomialP(y, X, exog_infl=Z, inflation="logit", p=2)
        nbp = out["NegBin"].params.values
        sp = np.r_[np.zeros(Z.shape[1]), nbp]
        out["ZINB"] = zinb.fit(start_params=sp, method="bfgs", maxiter=3000, disp=0,
                               cov_type="cluster", cov_kwds={"groups": cluster_groups(s)})
    return out


def main():
    df = prepare(load_features())
    rows, cnt, zc = [], [], []
    for lab in LABELS:
        s = df[df.sub_category == lab].reset_index(drop=True)
        obs = [(s.helpful_vote == k).mean() for k in COUNTS] + [(s.helpful_vote >= 5).mean()]
        cnt.append({"sub_category": lab, "model": "Observed", **{f"p{k}": v for k, v in zip(COUNTS + ["5+"], obs)}})
        fits = fit_all(s)
        z = fits["ZINB"]
        ci = z.conf_int()
        # Identification check (reporting only; estimates unchanged). If the inflation part collapses to the
        # boundary, the Hessian is (near-)singular, the inflation parameters are not identified and their SEs are
        # numerically unstable (they differ between machines). Flag those rows instead of interpreting them.
        eig = np.linalg.eigvalsh(-z.model.hessian(z.params.values))
        degenerate = eig.min() <= 0 or eig.max() / eig.min() > 1e8
        note = ("not identified: inflation probability ~0 (log-likelihood equals NB), singular Hessian; "
                "SE/CI/p numerically unstable - do not interpret") if degenerate else ""
        zc.append(pd.DataFrame({"sub_category": lab, "term": z.params.index, "coef": z.params.values,
                                "exp_coef": np.where(z.params.index == "alpha", np.nan, np.exp(z.params.values)), "ci_low": np.where(z.params.index == "alpha", ci[0].values, np.exp(ci[0].values)),
                                "ci_high": np.where(z.params.index == "alpha", ci[1].values, np.exp(ci[1].values)), "p_value": z.pvalues.values,
                                "part": ["inflation (logit: P(always zero))" if t.startswith("inflate_") else
                                         "dispersion" if t == "alpha" else "count (IRR)" for t in z.params.index],
                                "note": [note if t.startswith("inflate_") else "" for t in z.params.index]}))
        for name, res in fits.items():
            conv = bool(res.mle_retvals.get("converged", False))
            if not conv:
                raise RuntimeError(f"{name} did not converge for {lab}")
            k = len(res.params)
            rows.append({"sub_category": lab, "model": name, "n": int(res.nobs), "k_params": k,
                         "log_likelihood": res.llf, "AIC": res.aic, "BIC": res.bic, "converged": conv})
            try:
                pr = count_probs(pmf_matrix(res))
            except Exception:  # model without get_distribution
                pr = [np.nan] * 6
            cnt.append({"sub_category": lab, "model": name, **{f"p{k}": v for k, v in zip(COUNTS + ["5+"], pr)}})
    t = pd.DataFrame(rows)
    t["delta_AIC_vs_best"] = t.AIC - t.groupby("sub_category").AIC.transform("min")
    t["delta_BIC_vs_best"] = t.BIC - t.groupby("sub_category").BIC.transform("min")
    t.to_csv(RESULTS / "table9_distribution_choice.csv", index=False)
    pd.concat(zc).to_csv(RESULTS / "table9c_zinb_coefficients.csv", index=False)
    c = pd.DataFrame(cnt)
    c.to_csv(RESULTS / "table9b_predicted_counts.csv", index=False)
    print(t.round(1).to_string(index=False))
    print(c.round(4).to_string(index=False))

    # predictor sets (NB)
    sets = {
        "M1 length": ["log_length_z"],
        "M2 + rating": ["log_length_z", "extremity", "negative"],
        "M3 + trust cues": ["log_length_z", "extremity", "negative", "verified", "has_image"],
        "M4 + age": ["log_length_z", "extremity", "negative", "verified", "has_image", "age_years_z"],
        "M5 + sentiment, arousal (main)": PREDICTORS,
        "M6 + text variables (RQ3)": PREDICTORS + ["compat_info_per100_z", "usage_time_per100_z", "comparison_per100_z"],
        "M7 + emotion, contradiction (RQ4)": PREDICTORS + ["compat_info_per100_z", "usage_time_per100_z",
                                                           "comparison_per100_z", "emotion_intensity_z",
                                                           "pos_star_neg_text", "neg_star_pos_text"],
    }
    rows = []
    for lab in LABELS:
        s = df[df.sub_category == lab].reset_index(drop=True)
        for name, xs in sets.items():
            r = fit_nb("helpful_vote ~ " + " + ".join(xs), s)
            rows.append({"sub_category": lab, "predictor_set": name, "k_params": len(r.params),
                         "log_likelihood": r.llf, "AIC": r.aic, "BIC": r.bic})
    p = pd.DataFrame(rows)
    p["delta_AIC_vs_best"] = p.AIC - p.groupby("sub_category").AIC.transform("min")
    p["delta_BIC_vs_best"] = p.BIC - p.groupby("sub_category").BIC.transform("min")
    p.to_csv(RESULTS / "table10_predictor_sets.csv", index=False)
    print(p.round(1).to_string(index=False))

    # Fig 7: observed vs predicted share of 0..5+ votes, one panel per sub-category
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    models = ["Poisson", "NegBin", "ZINB"]
    styles = {"Poisson": ("#9a9a9a", "s"), "NegBin": ("#222222", "o"), "ZINB": ("#2a9d5c", "^")}
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), sharex=True)
    xs = np.arange(6)
    for ax, lab in zip(axes.flat, LABELS):
        o = c[(c.sub_category == lab) & (c.model == "Observed")].iloc[0]
        ax.bar(xs, [o[f"p{k}"] for k in COUNTS + ["5+"]], 0.7, color=COLORS[lab], alpha=0.35, label="Observed")
        for m in models:
            r = c[(c.sub_category == lab) & (c.model == m)].iloc[0]
            col, mk = styles[m]
            ax.plot(xs, [r[f"p{k}"] for k in COUNTS + ["5+"]], marker=mk, color=col, linewidth=1.2, markersize=5, label=m)
        ax.set_title(NICE[lab], loc="left", fontsize=9)
        ax.set_xticks(xs, ["0", "1", "2", "3", "4", "5+"])
        ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    for ax in axes[1]:
        ax.set_xlabel("Helpful votes")
    for ax in axes[:, 0]:
        ax.set_ylabel("Share of reviews")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.03))
    fig.suptitle("Fig 7. Observed vs predicted share of reviews by number of helpful votes", x=0.01, ha="left", fontsize=10)
    fig.text(0.01, 0.005, "Same predictors in every model. Bars = observed; lines = average predicted probability.",
             fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    fig.savefig(FIGURES / "fig7_observed_vs_predicted_counts.png", dpi=200)


if __name__ == "__main__":
    main()
