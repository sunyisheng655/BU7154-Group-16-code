# BU7154 Group 16 code — What makes an Amazon review helpful?

Code and execution evidence for the BU7154 (Foundations of Business Analytics) group project, Trinity Business School, 2026/27.

Which features of a newly posted review help predict whether shoppers will find it helpful? We use helpful votes in [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (McAuley Lab, UC San Diego) to examine this question.

## Where to start

| Analysis | Sample | Code and evidence |
|---|---|---|
| Main report, Sections 4–5.7 | 40,000 sampled reviews (20,000 per category); 39,748 in the cleaning robustness check | [Notebook and reproduction guide](two_category/README.md) · [Results](two_category/results/) · [Run log](two_category/run_log.txt) |
| Supplementary analysis, Section 5.8 | 76,911 reviews after cleaning across four Appliances sub-categories | [Pipeline](#pipeline) · [Results](results/) · [Figures](figures/) · [AI rating check](ai_check/) |

**Main comparison.** The main models compare 20,000 Appliances reviews with 20,000 Musical Instruments reviews. The separate [data-cleaning robustness check](two_category/results/step6_cleaning_log.csv) retains 19,881 and 19,867 reviews respectively. The main analysis treats Appliances as search goods and Musical Instruments as experience goods (Choi, 2022, Table B1). Each type is represented by one category, so observed differences may also reflect characteristics of those specific categories.

The team reproduced the model results. Of the [73 automated checks against the report draft](two_category/results/report_number_check.csv), 68 matched directly. Three required clarification of counting definitions and two compared a numerical increase in BIC with the condition `> 0`. The [verification notes](two_category/README.md#reproduction-check-16-dec-2026) explain the differences.

## Supplementary analysis within Appliances

The following sections cover the four Appliances sub-categories. Following the module leader’s feedback, Section 5.8 compares replacement parts with whole appliances within a single search category. In the original scripts, logs and figures, the labels `search` and `experience` refer to these two groups respectively. The indicator `experience` equals 1 for whole appliances and 0 for replacement parts.

| Sub-category | Product group | Reviews in frame | Sample | After cleaning |
|---|---|---:|---:|---:|
| Water Filters | Replacement parts | 328,861 | 20,000 | 19,350 |
| Ice Makers | Whole appliances | 105,100 | 20,000 | 19,896 |
| Dryer Parts | Replacement parts | 272,509 | 20,000 | 18,259 |
| Portable Washers | Whole appliances | 53,608 | 20,000 | 19,406 |

Seed **`BU7154G16`**. Sampling is reproducible: re-running step 02 gives byte-identical files (SHA-256 prefixes: Water Filters `4e47748a415566c3`, Ice Makers `c6be3335dc47773d`, Dryer Parts `6e36a7eaa586fc67`, Portable Washers `535197a8ffea693a`). Each sub-category has its own random-number stream, so adding the second pair left the first two samples unchanged.

## Research questions for the supplementary analysis

- **RQ1** Which review features are associated with helpful votes within each Appliances sub-category?
- **RQ2** Do the relationships between rating extremity, negative ratings and helpful votes differ between replacement parts and whole appliances?
- **RQ3** After controlling for review length, do compatibility information, time-in-use information and product comparisons add explanatory power? Do these associations differ between replacement parts and whole appliances?
- **RQ4** Are emotional intensity and rating–text mismatches associated with helpful votes? How often do VADER and an independent AI rater flag the same reviews in a sample of 200?
- **Method question** Which count model and predictor set fit best by AIC and BIC? How sensitive are the findings to the treatment of missing arousal scores?

## Pipeline

The step and table numbers below follow the supplementary scripts. Step 01 documents the choice of sub-categories. The automated pipeline starts at Step 02 or Step 05.

| Step | Script | What it does | Outputs |
|---|---|---|---|
| 01 | [`01_profile_subcategories.py`](01_profile_subcategories.py) | Profile candidate sub-categories by volume, zero votes, P90 and product-related terms | console |
| 02 | [`02_sample_subcategories.py`](02_sample_subcategories.py) | Draw 20,000 usable reviews per sub-category by reservoir sampling (Vitter, 1985) and select 200 pilot reviews from each sample | `data/samples/`, `logs/data_log_sampling.json` |
| 03 | [`03_check_sample.py`](03_check_sample.py) | Check votes, length, duplicates and possible off-topic reviews for Water Filters and Ice Makers | console |
| 04 | [`04_clean_features.py`](04_clean_features.py) | Clean all four samples and construct the text, rating, sentiment, arousal and helpfulness variables | `data/cleaned/`, `logs/cleaning_log.json` |
| 05 | [`05_descriptives.py`](05_descriptives.py) | Describe the samples and plot votes, ratings and review length (Table 1 and Figures 1–4) | `results/table1_*`, `figures/fig1–4` |
| 06 | [`06_model_prep.py`](06_model_prep.py) | Calculate correlations and variance inflation factors (VIFs) | `results/table2_*` |
| 07 | [`07_count_models.py`](07_count_models.py) | Compare Poisson and negative binomial (NB) models using AIC, BIC and predicted zero shares. Report incidence rate ratios with product-clustered 95% confidence intervals (RQ1) | `results/table3_*`, `results/table4_*` |
| 08 | [`08_pooled_interactions.py`](08_pooled_interactions.py) | Fit pooled NB models with sub-category fixed effects and group interactions for rating extremity, negative ratings and length. Repeat for each pair (RQ2) | `results/table5_*`, `figures/fig5_*` |
| 09 | [`09_logistic.py`](09_logistic.py) | Fit logistic models and compare test AUC with a length-only model. Repeat with a stricter threshold where P90 is one vote | `results/table6_*`, `results/table7_*` |
| 10 | [`10_text_variables.py`](10_text_variables.py) | Test the added value of three text variables using AIC, likelihood ratio tests and pooled interactions (RQ3) | `results/table8_*`, `figures/fig6_*` |
| 11 | [`11_type_coding_agreement.py`](11_type_coding_agreement.py) | Calculate agreement and Cohen’s kappa for 30 independently coded pilot reviews (15 Water Filters and 15 Ice Makers) | `results/type_coding_agreement.csv` |
| 12 | [`12_model_choice.py`](12_model_choice.py) | Compare Poisson, NB and their zero-inflated variants (ZIP and ZINB) and evaluate nested predictor sets M1–M7 | `results/table9*`, `results/table10_*`, `figures/fig7_*` |
| 13 | [`13_missing_values.py`](13_missing_values.py) | Compare mean imputation plus a missingness indicator, complete cases and a model without arousal | `results/table11*` |
| 14 | [`14_emotion_contradiction.py`](14_emotion_contradiction.py) | Examine emotional intensity and apparent rating–text mismatches in separate and pooled models (RQ4) | `results/table12*`, `figures/fig8_*` |
| 15 | [`15_ai_rating_check.py`](15_ai_rating_check.py) | Compare Claude’s blind ratings with actual ratings and its mismatch flags with VADER’s on 200 pilot reviews (RQ4) | `results/table13*`, `figures/fig9_*`, `ai_check/` |

Shared settings and helpers (paths, seed, predictor list, model-data preparation, NB fitting) are in `common.py`.

### Modelling decisions

- **Outcome.** The count models use helpful votes. The sample includes reviews with no votes and reviews from unverified purchasers.
- **Model choice.** We report negative binomial (NB2) models throughout for comparable incidence rate ratios. [Table 9](results/table9_distribution_choice.csv) shows that the zero-inflated negative binomial (ZINB) model has the lowest AIC and BIC in three sub-categories. NB2 has the lowest values for Ice Makers. [Table 9c](results/table9c_zinb_coefficients.csv) reports the ZINB estimates for comparison.
- **Predictors.** The baseline model includes log review length, rating extremity (absolute distance from three stars), a negative-rating indicator (one or two stars), verified purchase, image presence, review age, VADER sentiment, Warriner arousal and an indicator for missing arousal. The raw star rating is highly correlated with the negative-rating indicator ([r ranges from −0.940 to −0.922](results/table2_correlations.csv)), so we omit it. The [largest variance inflation factor](results/table2_vif.csv) is 1.737 for sentiment in Portable Washers.
- **Missing arousal.** For the 3,219 reviews with no matching lexicon words, we substitute the sub-category mean and include a missing-value indicator. Step 13 compares this approach with complete-case analysis and a model that omits arousal.
- **Standardisation.** We standardise continuous predictors within each sub-category for separate models and across the pooled sample for pooled models.
- **Estimation.** NB2 models start from Poisson estimates. The fitting routine checks convergence and clusters standard errors by product (`parent_asin`).
- **Text variables.** Step 10 uses counts per 100 words. Compatibility (`compat_info`) and time in use (`usage_time`) are hypothesis-driven. Product comparison (`comparison`) is exploratory.

### Helpful-vote thresholds and missing arousal

Step 09 classifies a review as highly helpful when its vote count reaches or exceeds its sub-category’s 90th percentile (P90). Ties at the threshold can raise the qualifying share above 10%. We use a stratified 70/30 train/test split with `random_state = 16`.

| Sub-category | P90 (votes) | Share ≥ P90 | Share > P90 in strict check | Missing arousal (reviews) |
|---|---:|---:|---:|---:|
| Water Filters | 1 | 13.0% | 5.7% | 985 |
| Ice Makers | 3 | 10.4% | — | 411 |
| Dryer Parts | 1 | 12.4% | 4.3% | 999 |
| Portable Washers | 6 | 10.6% | — | 824 |

For Water Filters and Dryer Parts, one vote qualifies a review. The strict check requires at least two votes. A dash means the strict model was not run for that sub-category. See [Table 7](results/table7_auc.csv) and [Table 11a](results/table11a_missingness.csv).

## How to run

For the **main two-category analysis**, follow the [separate instructions](two_category/README.md#how-to-run). Run those commands from the repository root.

For the **supplementary analysis**, open a terminal in the repository root. On macOS or Linux, set up the environment with the following commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Choose one of the following options. Rerunning the analysis writes to the existing results and figures directories.

### Start from raw data

Place the following files in `data/raw/`. Decompress the Amazon files first. The default paths in `common.py` and the metadata reader in Step 04 expect uncompressed JSON Lines files.

- `Appliances.jsonl` and `meta_Appliances.jsonl` from [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/).
- `Warriner_VAD_Lexicon.xlsx` from the course materials (Warriner et al., 2013).

```bash
python run_all.py --full   # Steps 02–15, including sampling and cleaning
```

### Start from the cleaned data

Use `data/cleaned/Group16_features.csv` and the Step 11 inputs described below.

```bash
python run_all.py          # Steps 05–15
```

### Manual inputs and saved outputs

- **Step 11.** To compute agreement, provide `data/type_coding.csv` with the two coders’ S/E/N labels in the `Ma` and `Amanda` columns. If this file is absent, Step 11 reads `WaterFilters_pilot_200.csv` and `IceMakers_pilot_200.csv` from `data/samples/` and writes `data/type_coding_template.csv`. Step 02 generates these pilot files. The pipeline continues without computing agreement when it creates the template. After independent coding, save the completed file as UTF-8 CSV at `data/type_coding.csv` and run `python 11_type_coding_agreement.py`.
- **Step 15.** The analysis uses the saved [sample identifiers](ai_check/ai_check_sample.csv) and [Claude labels](ai_check/ai_labels.csv). It needs no new AI calls.
- **Repository contents.** The repository includes code, [sampling and cleaning logs](logs/), result tables and figures. The local `data/` directory, including raw files, pilot samples, the feature table, manual coding inputs and the lexicon, is excluded by `.gitignore`.

## Interpretation notes

- The models estimate associations. Exposure can influence vote counts, and review age serves as a proxy for exposure in historical analyses. At posting time, elapsed review age is unavailable.
- The sub-categories also differ in price, review length and review age. These differences may reflect individual product characteristics within Appliances. The pooled models therefore include sub-category fixed effects and examine each pair separately.
- **Rating–text mismatches.** In the [200-review check](results/table13_ai_check_summary.csv), VADER flagged five reviews and Claude flagged three. They flagged one review in common. A complaint about an earlier product, a mixed review or a later update can explain an apparent mismatch.
- **Ice Makers.** The estimated structural-zero probability is close to zero. NB2 and ZINB have nearly identical log-likelihoods. The singular Hessian makes the four `inflate_*` rows in Table 9c unreliable. For example, the p-value for `inflate_verified` was 0.032 locally and 0.299 in an independent Colab run. We use NB2 for this sub-category.
- **Reproduction check (14–15 Dec 2026).**
  - Li re-ran the pipeline independently in Google Colab.
  - Apart from the Ice Makers inflation rows, the results matched to rounding level (about 0.1% in some SEs).
  - Local environment: Python 3.12.13, NumPy 2.5.5, SciPy 1.18.1, statsmodels 0.15.0, pandas 3.1.2.
- **Fixed 14 Dec (Li, `a97ac2f`).** Table 9c had wrongly exponentiated the CI of the dispersion parameter alpha. It is now reported on its raw scale.
- **AI rating check.** Claude inferred ratings without access to the actual stars. Wenyi Ma reviewed the [three proposed explanations](ai_check/mismatch_reasons.csv) against the original reviews. These explanations are interpretations of the text. The [prompt](ai_check/ai_rating_check_prompt.md) documents the procedure. The 200 input texts can be recovered from the pilot samples using the saved identifiers.

## Team

Group 16: Sun Yisheng, Li Shuangjun, Ma Wenyi, Amanda Trimbovetchi-Manrakhan, Prachi Mawandia.

**AI use:** Claude assisted with code development and testing. ChatGPT supported code interpretation, statistical interpretation and text validation, including the review of 11 ambiguous cases. ChatGPT also helped revise this README. The team ran the analyses and checked the outputs. Further details are provided in Appendix D of the report.
