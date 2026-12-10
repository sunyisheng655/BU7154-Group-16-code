"""RQ1: Poisson vs Negative Binomial per sub-category (Tables 3-4; owner: Li).

    python 07_count_models.py

Model: helpful_vote ~ log_length_z + extremity + negative + verified + has_image
                     + age_years_z + sentiment_z + arousal_z + arousal_missing
NB is NB2 (statsmodels `negativebinomial`, dispersion alpha estimated, started from the Poisson fit). Standard errors are
clustered by product (parent_asin). Predicted zero share: Poisson mean(exp(-mu));
NB mean((1 + alpha*mu)^(-1/alpha)).
Outputs: results/table3_poisson_vs_nb.csv, results/table4_irr_by_subcategory.csv
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common import fit_nb, LABELS, PREDICTORS, RESULTS, cluster_groups, load_features, prepare, ratio_table, stars

FORMULA = "helpful_vote ~ " + " + ".join(PREDICTORS)


def fit_pair(s):
    g = cluster_groups(s)
    kw = dict(cov_type="cluster", cov_kwds={"groups": g}, disp=0, maxiter=500)
    pois = smf.poisson(FORMULA, s).fit(**kw)
    assert pois.mle_retvals["converged"], "Poisson did not converge"
    nb = fit_nb(FORMULA, s)
    return pois, nb


def main():
    df = prepare(load_features())
    comp, irr = [], []
    for lab in LABELS:
        s = df[df.sub_category == lab].reset_index(drop=True)
        pois, nb = fit_pair(s)
        mu_p = pois.predict(s)
        alpha = nb.params["alpha"]
        mu_n = nb.predict(s)
        obs0 = (s.helpful_vote == 0).mean()
        for name, res, p0 in [("Poisson", pois, np.mean(np.exp(-mu_p))),
                              ("NegBin", nb, np.mean((1 + alpha * mu_n) ** (-1 / alpha)))]:
            comp.append({"sub_category": lab, "model": name, "n": int(res.nobs), "log_likelihood": res.llf,
                         "AIC": res.aic, "BIC": res.bic, "observed_zero_share": obs0,
                         "predicted_zero_share": p0, "alpha": alpha if name == "NegBin" else np.nan,
                         "mean_votes": s.helpful_vote.mean(), "var_votes": s.helpful_vote.var()})
        t = ratio_table(nb, f"NB {lab}")
        t.insert(1, "sub_category", lab)
        irr.append(t[t.term != "alpha"])
    comp = pd.DataFrame(comp)
    comp.to_csv(RESULTS / "table3_poisson_vs_nb.csv", index=False)
    irr = pd.concat(irr)
    irr.to_csv(RESULTS / "table4_irr_by_subcategory.csv", index=False)
    print(comp.round(4).to_string(index=False))
    show = irr.assign(IRR_ci=lambda d: d.apply(lambda r: f"{r.IRR:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]{stars(r.p_value)}", axis=1))
    print(show.pivot(index="term", columns="sub_category", values="IRR_ci").to_string())


if __name__ == "__main__":
    main()
