"""Run the analysis pipeline in order.

    python run_all.py           # steps 05-15 (needs data/cleaned/Group16_features.csv)
    python run_all.py --full    # steps 02-15 (re-samples from data/raw; takes a few minutes)
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_STEPS = ["02_sample_subcategories.py", "03_check_sample.py", "04_clean_features.py"]
ANALYSIS = ["05_descriptives.py", "06_model_prep.py", "07_count_models.py", "08_pooled_interactions.py",
            "09_logistic.py", "10_text_variables.py", "11_type_coding_agreement.py",
            "12_model_choice.py", "13_missing_values.py", "14_emotion_contradiction.py", "15_ai_rating_check.py"]

steps = (DATA_STEPS if "--full" in sys.argv else []) + ANALYSIS
for s in steps:
    print(f"\n========== {s} ==========", flush=True)
    subprocess.run([sys.executable, str(ROOT / s)], check=True, cwd=ROOT)
