from pathlib import Path
import os
import runpy


PROJECT_DIR = Path(__file__).resolve().parent / "Loan_Prediction_Project"

os.chdir(PROJECT_DIR)
runpy.run_path(PROJECT_DIR / "train.py", run_name="__main__")
