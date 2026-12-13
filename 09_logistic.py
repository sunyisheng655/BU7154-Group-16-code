"""Robustness: logistic regression for 'highly helpful' (Tables 6-7; owner: Ma).

    python 09_logistic.py

highly_helpful = helpful_vote >= P90 of the sub-category (course definition).
Water Filters: P90 = 1 vote, so the label equals "any vote"; we also report highly_helpful_strict (> P90).
70/30 stratified train/test split, random_state = 16. ORs from the training fit (SEs clustered by
product); AUC on the test set, compared with a length-only model.
Note: z-scores and the arousal imputation use the full sub-category sample; logistic AUC is invariant
to these linear rescalings, so the test AUC is unaffected.
Outputs: results/table6_logistic_or.csv, results/table7_auc.csv
"""
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from common import LABELS, PREDICTORS, RANDOM_STATE, RESULTS, cluster_groups, load_features, prepare, ratio_table, stars


def run(s, label, outcome):
    train, test = train_test_split(s, test_size=0.3, stratify=s[outcome], random_state=RANDOM_STATE)
    train = train.reset_index(drop=True)
    kw = dict(disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": cluster_groups(train)})
    full = smf.logit(f"{outcome} ~ " + " + ".join(PREDICTORS), train).fit(**kw)
    base = smf.logit(f"{outcome} ~ log_length_z", train).fit(**kw)
    auc = {"sub_category": label, "outcome": outcome, "n_train": len(train), "n_test": len(test),
           "positive_share": s[outcome].mean(), "threshold": s.p90_threshold.iloc[0],
           "AUC_full": roc_auc_score(test[outcome], full.predict(test)),
           "AUC_length_only": roc_auc_score(test[outcome], base.predict(test)),
           "pseudo_R2_full": full.prsquared}
    t = ratio_table(full, f"Logit {label} {outcome}", kind="OR")
    t.insert(1, "sub_category", label); t.insert(2, "outcome", outcome)
    return t, auc


def main():
    df = prepare(load_features())
    ors, aucs = [], []
    for lab in LABELS:
        s = df[df.sub_category == lab]
        # where P90 is only 1 vote (Water Filters, Dryer Parts), ">= P90" equals "any vote": add the strict > P90 label
        outcomes = ["highly_helpful"] + (["highly_helpful_strict"] if s.p90_threshold.iloc[0] <= 1 else [])
        for out in outcomes:
            t, a = run(s, lab, out)
            ors.append(t); aucs.append(a)
    ors = pd.concat(ors); aucs = pd.DataFrame(aucs)
    ors.to_csv(RESULTS / "table6_logistic_or.csv", index=False)
    aucs.to_csv(RESULTS / "table7_auc.csv", index=False)
    print(aucs.round(4).to_string(index=False))
    show = ors.assign(OR_ci=lambda d: d.apply(lambda r: f"{r.OR:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]{stars(r.p_value)}", axis=1))
    print(show.pivot(index="term", columns="model", values="OR_ci").to_string())


if __name__ == "__main__":
    main()
