# Two-category analysis: Appliances (search) vs Musical Instruments (experience)

This folder is the **main analysis in the report** (Sections 4–5.7). The sub-category pipeline in the repository root (scripts 01–15) is the analysis of variation within search goods (four Appliances sub-categories) reported in Section 5.8.

| File | What it is |
|---|---|
| `BU7154 Group 16 code notebook.ipynb` | The group's Colab notebook, with its saved outputs. Cells 1–8 are the course guided notebook, with only the Settings cell changed. Cells 8b–12 and 10c–10e were written by the group. |
| `run_notebook_local.py` | Runs the notebook outside Colab. The analysis code is unchanged; only the Colab-specific lines differ (see below). |
| `verify_report_numbers.py` | Recomputes the descriptive numbers that the report quotes but the notebook does not print, and refits the Section 5.5 comparison without the video flag. |
| `run_log.txt` | Printed output of every cell from the local run (16 Dec 2026). |
| `results/` | Result tables (`step6_*.csv`, `step7_*.csv`), the four first-look figures, and `report_number_check.csv`. |

## Reproduction check (16 Dec 2026)

The notebook was re-run locally from the raw category files with seed `BU7154G16`.

**Environment:** Python 3.12.13, pandas 3.1.2, statsmodels 0.15.0, NumPy 2.5.5, SciPy 1.18.1, scikit-learn, vaderSentiment, langdetect.

**Data log:**

| Category | Total reviews | Usable reviews | Sample | Zero helpful votes |
|---|---:|---:|---:|---:|
| Appliances | 2,128,605 | 2,126,540 | 20,000 | 80.8% |
| Musical_Instruments | 3,017,439 | 3,014,607 | 20,000 | 72.3% |

**Every model output matches the saved Colab outputs exactly.** This covers:
- Poisson and NB per category;
- ZIP and ZINB;
- the pooled interactions;
- logistic odds ratios and AUC;
- the missing-value, Poisson vs NB and data-cleaning checks;
- the correlations and VIF.

**Report verification:** all 73 numbers quoted in the report draft that the notebook does not print were recomputed, and all match (`results/report_number_check.csv`, updated 18 Dec 2026; five extra rows are for reference only). Counting definitions used:
- "653 matches of *fun*" counts word occurrences in Musical Instruments reviews (505 reviews contain the word).
- "17 and 23 pilot reviews contain HTML codes" counts reviews with any HTML: 15 and 21 have `<br>` line breaks and 2 in each file have character codes such as `&#34;`.
- "Raised BIC" for the text variables without the video flag: BIC rises by 54.8 (Appliances) and 46.5 (Musical Instruments).

An earlier version of the check script (16 Dec) used different definitions for these items and flagged five rows; the report numbers themselves were correct.

**One display issue in the saved notebook:** the Cell 8 output line "Reviews per group verified: {1: 18415, 0: 1585} has_image: {0: 18921, 1: 1079}" comes from an earlier Musical Instruments run. The current Appliances run prints {1: 19176, 0: 824} and {0: 19261, 1: 739}. The report quotes the Appliances numbers correctly.

## How to run

1. Put `Appliances.jsonl(.gz)`, `Musical_Instruments.jsonl.gz` and `Warriner_VAD_Lexicon.xlsx` in `data/raw/`. The category files come from https://amazon-reviews-2023.github.io/.
2. Run:

```bash
pip install -r requirements.txt langdetect
python two_category/run_notebook_local.py
python two_category/verify_report_numbers.py
```

The first command takes about 2 minutes. Samples and feature files are written to `data/two_category/`, which is not on GitHub.

**What `run_notebook_local.py` changes, and nothing else:**
- It removes the Drive mount, `google.colab` imports and the `!wget`, `!ls` and `!pip` lines.
- It saves outputs to `data/two_category/` instead of `MyDrive/reviews_project`.
- It reads the category files from `data/raw/`.
- It runs Cells 1–8 once per category, then Cell 6 for both categories, then the remaining cells once, in notebook order.
