# BU7154 Group 16 code — What makes an Amazon review helpful?

Code and execution evidence for the BU7154 (Foundations of Business Analytics) group project, Trinity Business School, 2026/27.

**Question.** Which reviews will shoppers find helpful *before* the reviews have any votes, and does this depend on product type and rating extremity?
**Data.** Amazon Reviews 2023 (McAuley Lab, UC San Diego). The main analysis compares Appliances (search goods) and Musical Instruments (experience goods). A supplementary analysis examines variation within Appliances across four sub-categories:

| Sub-category | Product group | Reviews in frame | Sample | After cleaning |
|---|---|---:|---:|---:|
| Water Filters | Replacement parts | 328,861 | 20,000 | 19,350 |
| Ice Makers | Whole appliances | 105,100 | 20,000 | 19,896 |
| Dryer Parts | Replacement parts | 272,509 | 20,000 | 18,259 |
| Portable Washers | Whole appliances | 53,608 | 20,000 | 19,406 |

Seed **`BU7154G16`**. Sampling is reproducible: re-running step 02 gives byte-identical files (SHA-256 prefixes: Water Filters `4e47748a415566c3`, Ice Makers `c6be3335dc47773d`, Dryer Parts `6e36a7eaa586fc67`, Portable Washers `535197a8ffea693a`). Each sub-category has its own random-number stream, so adding the second pair left the first two samples unchanged.

## Two designs in this repository (updated 16 Dec 2026)

- **Main analysis in the report: Appliances vs Musical Instruments.** Two Amazon categories, one search good and one experience good (Choi, 2022, Table B1). Folder **`two_category/`** holds:
  - the group's Colab notebook;
  - a local runner;
  - result tables;
  - A reproduction check confirmed the model results. Of 73 automated checks, 68 matched directly and five required clarification due to differences in definitions or comparison formats.
- **Variation within search goods (report Section 5.8): four Appliances sub-categories.** Everything below this section is this design: scripts 01–15, `results/`, `figures/`, `ai_check/`.
  - Following the module leader's feedback (16 Dec 2026), the report presents these as **variation within one search category**: replacement parts (Water Filters, Dryer Parts) vs whole appliances (Ice Makers, Portable Washers). They are not extra search or experience categories.
  - The code below keeps its original variable name `experience` (= whole appliance). Read "experience good" in this design as "whole appliance, with some experience attributes".

## Research questions for the supplementary analysis

- **RQ1** Which review features are associated with helpful votes within each Appliances sub-category?
- **RQ2** Do the relationships between rating extremity, negative ratings and helpful votes differ between replacement parts and whole appliances?
- **RQ3** After controlling for review length, do compatibility information, time-in-use information and product comparisons add explanatory power? Do these associations differ between replacement parts and whole appliances?
- **RQ4** Are emotional intensity and rating–text mismatches associated with helpful votes? How often do VADER and an independent AI rater flag the same reviews in a sample of 200?
- **Method question:** which count distribution (Poisson, NB, zero-inflated) and which predictor set fit best by AIC/BIC, and do results depend on how missing values are handled?

## Pipeline

| Step | Script | What it does | Outputs |
|---|---|---|---|
| 01 | `01_profile_subcategories.py` | Compares candidate Appliances sub-categories (review counts, zero votes, P90, search/experience cue words) to justify the choice | console |
| 02 | `02_sample_subcategories.py` | Reservoir sampling (Vitter, 1985), 20,000 usable reviews per sub-category + 200-review pilot files | `data/samples/`, `logs/data_log_sampling.json` |
| 03 | `03_check_sample.py` | Sample check: votes, P90, length, duplicates, rough off-type flags | console |
| 04 | `04_clean_features.py` | Cleaning (duplicates, HTML, non-English, off-type products) and all features: length, extremity, negative, verified, image, age, VADER sentiment, Warriner arousal, text variables, highly-helpful labels | `data/cleaned/`, `logs/cleaning_log.json` |
| 05 | `05_descriptives.py` | Table 1, Figures 1–4 | `results/table1_*`, `figures/fig1–4` |
| 06 | `06_model_prep.py` | Correlations and VIF | `results/table2_*` |
| 07 | `07_count_models.py` | RQ1: Poisson vs Negative Binomial per sub-category; AIC/BIC; observed vs predicted zeros; IRR with product-clustered 95% CIs | `results/table3_*`, `table4_*` |
| 08 | `08_pooled_interactions.py` | RQ2: pooled NB with sub-category fixed effects and `experience` × extremity / negative / length; all four, and each pair separately | `results/table5_*`, `figures/fig5_*` |
| 09 | `09_logistic.py` | Robustness: logistic for ≥ P90 ("highly helpful"), OR, test AUC vs length-only; strict > P90 where P90 = 1 vote (Water Filters, Dryer Parts) | `results/table6_*`, `table7_*` |
| 10 | `10_text_variables.py` | RQ3: text variables added to NB (AIC, LR test); pooled `experience` interactions | `results/table8_*`, `figures/fig6_*` |
| 11 | `11_type_coding_agreement.py` | Product-type evidence: % agreement and Cohen's kappa between two independent coders on 30 pilot reviews (original pair) | `results/type_coding_agreement.csv` |
| 12 | `12_model_choice.py` | Distribution choice: Poisson, NB, ZIP, ZINB per sub-category (AIC, BIC, predicted 0–5+ votes); nested predictor sets M1–M7 (AIC, BIC) | `results/table9*`, `table10_*`, `figures/fig7_*` |
| 13 | `13_missing_values.py` | Missing arousal: who is missing; NB with mean-imputation + dummy vs complete cases vs arousal omitted | `results/table11*` |
| 14 | `14_emotion_contradiction.py` | RQ4: emotional intensity and rating–text contradiction (VADER), per sub-category and pooled | `results/table12*`, `figures/fig8_*` |
| 15 | `15_ai_rating_check.py` | RQ4 check: AI rater (blind to stars) vs real stars and vs VADER on 200 pilot reviews | `results/table13*`, `figures/fig9_*`, `ai_check/` |

Shared settings and helpers (paths, seed, predictor list, model-data preparation, NB fitting) are in `common.py`.

### Modelling decisions (also documented in each script)
- **Main model:** NB stays the reported model, because its IRRs are easy to read and its fit is close to ZINB.
  - ZINB wins on AIC and BIC for three of the four sub-categories (Table 9). Its count-part IRRs are in Table 9c as a robustness check.
  - Poisson is rejected everywhere.
- **Zero-vote and unverified reviews are kept.** Sampling happens after the course's "usable" filter only.
- **Predictors (RQ1):** `log_length`, `extremity` (|rating − 3|), `negative` (1–2 stars), `verified`, `has_image`, `age_years`, `sentiment` (VADER), `arousal` (Warriner) + `arousal_missing`.
  - `rating` is excluded because r = −0.94 with `negative`.
  - All VIF values are below 1.7.
- **Missing arousal** (reviews with no lexicon word: 985 water filters, 411 ice makers): filled with the sub-category mean, and a dummy is added.
- **Standardisation:** continuous predictors are z-scored within each sub-category. In the pooled models they are z-scored on the pooled data.
- **Negative Binomial (NB2):**
  - started from the Poisson estimates, because default start values diverge on these heavy-tailed counts;
  - convergence is checked, and the script raises an error if it fails;
  - standard errors are clustered by product (`parent_asin`).
- **Highly helpful:** at or above the sub-category's 90th percentile of votes.
  - The threshold is 1 vote for water filters (13.0% positive) and 3 votes for ice makers (10.4%).
  - Because the water-filter label then equals "any vote", a stricter > P90 label is also reported.
- **Logistic split:** 70/30 stratified train/test, `random_state = 16`.
- **Text variables:** counts per 100 words, defined before modelling (`[H]` = direction expected from literature, `[E]` = exploratory):
  - `compat_info` [H]
  - `usage_time` [H]
  - `comparison` [E]

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Put the input files in `data/raw/` (not on GitHub):
- `Appliances.jsonl` and `meta_Appliances.jsonl`, from https://amazon-reviews-2023.github.io/ (decompress the `.gz` files, or keep `.jsonl.gz`; the scripts read both).
- `Warriner_VAD_Lexicon.xlsx`, the course copy of Warriner et al. (2013).

```bash
python run_all.py --full   # Steps 02–15, including sampling, cleaning and analysis
python run_all.py          # Steps 05–15, using the existing cleaned dataset
```
Step 11 additionally requires the manually completed `data/type_coding.csv` file or the original pilot samples to generate the coding template.

Tested with Python 3.12, pandas 3.1, statsmodels 0.15, scikit-learn, matplotlib, vaderSentiment.

## What is (not) in this repository
- **Included:** code, logs (`logs/`), result tables (`results/`) and figures (`figures/`).
- **Not included:** review data (raw files, samples, the feature table) and the lexicon, which are under `data/` and excluded by `.gitignore`. This keeps the repository small and respects the dataset's terms. Anyone can regenerate them with the steps above.
- **Product-type coding:** `11_type_coding_agreement.py` first writes `data/type_coding_template.csv`. The two coders fill it in independently and save it as `data/type_coding.csv`, then the script is run again.

## Interpretation notes
- The models describe **associations**, not causal effects. Helpful votes also depend on exposure, which is not observed.
- `age_years` is a historical exposure control. It is not available for a newly posted review.
- The sub-categories also differ in price, review length and review age. These differences may reflect individual product characteristics within Appliances. The pooled models therefore include sub-category fixed effects and examine each pair separately.
- A rating–text "contradiction" can be a wrong star click, sarcasm, a complaint about delivery, or a mixed review. It is not evidence of dishonesty. VADER flags many more contradictions than the AI rater confirms (Table 13).
- **Ice Makers ZINB is not identified.**
  - The inflation part collapses to the boundary: the estimated structural-zero probability is about 0, and the log-likelihood equals NB.
  - The Hessian is singular (condition number about 3×10⁹), and statsmodels issues a `HessianInversionWarning`.
  - The four `inflate_*` rows for Ice Makers in Table 9c are flagged in the `note` column. Their SE, CI and p-values are numerically unstable and differ between machines: `inflate_verified` p = 0.032 here and 0.299 in an independent Colab run. Do not interpret them.
  - The count part (equal to NB) and the log-likelihood, AIC and BIC are unaffected. NB is the preferred model for Ice Makers.
- **Reproduction check (14–15 Dec 2026).**
  - Li re-ran the pipeline independently in Google Colab.
  - Apart from the Ice Makers inflation rows, the results matched to rounding level (about 0.1% in some SEs).
  - Local environment: Python 3.12.13, NumPy 2.5.5, SciPy 1.18.1, statsmodels 0.15.0, pandas 3.1.2.
- **Fixed 14 Dec (Li, `a97ac2f`).** Table 9c had wrongly exponentiated the CI of the dispersion parameter alpha. It is now reported on its raw scale.
- `ai_check/`:
  - The AI rater's labels (Claude, blind to the rating) and the prompt used.
  - Claude drafted explanations for three rating–text mismatches, which Wenyi Ma manually reviewed and confirmed against the original review content.
  - The 200 input texts are not stored in the repository; they are rebuilt from the pilot files.

## Team
Group 16: Sun Yisheng, Li Shuangjun, Ma Wenyi, Amanda Trimbovetchi-Manrakhan, Prachi Mawandia.

**AI use:** Claude assisted with code development and testing. ChatGPT supported code interpretation, statistical interpretation and the review of ambiguous text-validation cases. The team ran the analyses and checked the outputs. Further details are provided in Appendix D of the report.
