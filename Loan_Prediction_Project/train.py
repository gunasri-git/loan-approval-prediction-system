"""
train.py
---------
Training script for the Loan Approval Prediction System.

Steps performed:
1. Data Loading
2. Data Preprocessing (missing values, duplicates, encoding, scaling)
3. Feature Engineering
4. Model Training (Random Forest, SVM)
5. Model Evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix)
6. Model Comparison + Best Model Selection
7. Saving model, scaler, encoders, and metrics to /models
"""

import pandas as pd
import numpy as np
import joblib
import json
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# ------------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------------
DATA_PATH = "dataset/loan.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

print("Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"Initial shape: {df.shape}")

# ------------------------------------------------------------------
# 2. DATA PREPROCESSING
# ------------------------------------------------------------------

# Drop Loan_ID (not useful for prediction)
df.drop(columns=["Loan_ID"], inplace=True)

# Remove duplicate rows
before = df.shape[0]
df.drop_duplicates(inplace=True)
print(f"Removed {before - df.shape[0]} duplicate rows")

# Handle missing values
# Categorical -> fill with mode
cat_cols = ["Gender", "Married", "Dependents", "Self_Employed"]
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Numeric -> fill with median
num_cols = ["LoanAmount", "Loan_Amount_Term", "Credit_History"]
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

print("Missing values after cleaning:\n", df.isnull().sum())

# ------------------------------------------------------------------
# 3. FEATURE ENGINEERING
# ------------------------------------------------------------------

# Derived feature: Total Income
df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]

# Derived feature: EMI (rough estimate -> loan amount / term)
df["EMI"] = df["LoanAmount"] / df["Loan_Amount_Term"]

# Derived feature: Income to Loan ratio (avoid div by zero)
df["IncomeLoanRatio"] = df["TotalIncome"] / (df["LoanAmount"] + 1)

# Encode categorical variables using Label Encoding
encoders = {}
categorical_features = [
    "Gender", "Married", "Dependents", "Education",
    "Self_Employed", "Property_Area"
]

for col in categorical_features:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# Encode target variable: Y -> 1, N -> 0
target_encoder = LabelEncoder()
df["Loan_Status"] = target_encoder.fit_transform(df["Loan_Status"])
encoders["Loan_Status"] = target_encoder

# ------------------------------------------------------------------
# 4. TRAIN-TEST SPLIT + SCALING
# ------------------------------------------------------------------

FEATURE_COLUMNS = [
    "Gender", "Married", "Dependents", "Education", "Self_Employed",
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
    "Loan_Amount_Term", "Credit_History", "Property_Area",
    "TotalIncome", "EMI", "IncomeLoanRatio"
]

X = df[FEATURE_COLUMNS]
y = df["Loan_Status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTrain shape: {X_train.shape}, Test shape: {X_test.shape}")

# ------------------------------------------------------------------
# 5. MODEL TRAINING + EVALUATION
# ------------------------------------------------------------------

def evaluate_model(name, model, X_test, y_test):
    """Evaluate a trained model and return a dict of metrics."""
    y_pred = model.predict(X_test)

    metrics = {
        "model": name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True)
    }
    return metrics, y_pred


print("\nTraining Random Forest Classifier...")
rf_model = RandomForestClassifier(
    n_estimators=200, max_depth=8, random_state=42, class_weight="balanced"
)
rf_model.fit(X_train_scaled, y_train)
rf_metrics, _ = evaluate_model("Random Forest", rf_model, X_test_scaled, y_test)

print("Training SVM Classifier...")
svm_model = SVC(kernel="rbf", probability=True, random_state=42, class_weight="balanced")
svm_model.fit(X_train_scaled, y_train)
svm_metrics, _ = evaluate_model("SVM", svm_model, X_test_scaled, y_test)

# ------------------------------------------------------------------
# 6. MODEL COMPARISON
# ------------------------------------------------------------------

comparison = pd.DataFrame([
    {
        "Model": rf_metrics["model"],
        "Accuracy": rf_metrics["accuracy"],
        "Precision": rf_metrics["precision"],
        "Recall": rf_metrics["recall"],
        "F1 Score": rf_metrics["f1_score"],
    },
    {
        "Model": svm_metrics["model"],
        "Accuracy": svm_metrics["accuracy"],
        "Precision": svm_metrics["precision"],
        "Recall": svm_metrics["recall"],
        "F1 Score": svm_metrics["f1_score"],
    },
])

print("\nModel Comparison:")
print(comparison.to_string(index=False))

# Pick best model based on F1 Score
if rf_metrics["f1_score"] >= svm_metrics["f1_score"]:
    best_model = rf_model
    best_name = "Random Forest"
    best_metrics = rf_metrics
else:
    best_model = svm_model
    best_name = "SVM"
    best_metrics = svm_metrics

print(f"\nBest Model: {best_name} (F1 Score: {best_metrics['f1_score']})")

# Feature importance (only for Random Forest)
if hasattr(rf_model, "feature_importances_"):
    feature_importance = dict(zip(FEATURE_COLUMNS, rf_model.feature_importances_.tolist()))
    feature_importance = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
else:
    feature_importance = {}

# ------------------------------------------------------------------
# 7. SAVE ARTIFACTS
# ------------------------------------------------------------------

joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.pkl"))
joblib.dump(rf_model, os.path.join(MODEL_DIR, "random_forest_model.pkl"))
joblib.dump(svm_model, os.path.join(MODEL_DIR, "svm_model.pkl"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
joblib.dump(encoders, os.path.join(MODEL_DIR, "encoders.pkl"))

# Save metrics + comparison + feature importance for the dashboard
results = {
    "best_model_name": best_name,
    "feature_columns": FEATURE_COLUMNS,
    "random_forest": {
        "accuracy": rf_metrics["accuracy"],
        "precision": rf_metrics["precision"],
        "recall": rf_metrics["recall"],
        "f1_score": rf_metrics["f1_score"],
        "confusion_matrix": rf_metrics["confusion_matrix"],
        "classification_report": rf_metrics["classification_report"],
    },
    "svm": {
        "accuracy": svm_metrics["accuracy"],
        "precision": svm_metrics["precision"],
        "recall": svm_metrics["recall"],
        "f1_score": svm_metrics["f1_score"],
        "confusion_matrix": svm_metrics["confusion_matrix"],
        "classification_report": svm_metrics["classification_report"],
    },
    "feature_importance": feature_importance,
}

with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
    json.dump(results, f, indent=2)

# Also save the cleaned dataset (used for EDA dashboard) before scaling/encoding ID drop
df.to_csv(os.path.join(MODEL_DIR, "processed_data.csv"), index=False)

print("\nAll artifacts saved to /models")
print("Training complete!")
