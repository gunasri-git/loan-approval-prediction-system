# 💰 Loan Approval Prediction System

An end-to-end Machine Learning project that predicts whether a bank loan application will be **Approved** or **Rejected**, based on applicant demographic, employment, and financial data. Built with **Scikit-Learn** for modeling and **Streamlit** for an interactive web dashboard.

---

## 📌 Project Overview

Banks receive thousands of loan applications and need a fast, data-driven way to assess approval likelihood. This project builds a complete pipeline:

- Cleans and preprocesses raw applicant data
- Performs exploratory data analysis (EDA) with rich visualizations
- Engineers new features (Total Income, EMI, Income-to-Loan ratio)
- Trains and compares **Random Forest** and **SVM** classifiers
- Selects the best model automatically (based on F1 Score)
- Deploys a multi-page Streamlit app for live predictions with a downloadable PDF report

---

## 📂 Dataset Description

The dataset (`dataset/loan.csv`) contains **605 records** with the following columns:

| Column | Description |
|---|---|
| `Loan_ID` | Unique loan application ID |
| `Gender` | Male / Female |
| `Married` | Yes / No |
| `Dependents` | Number of dependents (0, 1, 2, 3+) |
| `Education` | Graduate / Not Graduate |
| `Self_Employed` | Yes / No |
| `ApplicantIncome` | Monthly income of applicant |
| `CoapplicantIncome` | Monthly income of co-applicant |
| `LoanAmount` | Loan amount requested (in thousands) |
| `Loan_Amount_Term` | Loan repayment term (in days) |
| `Credit_History` | 1 = good credit history, 0 = bad |
| `Property_Area` | Urban / Semiurban / Rural |
| `Loan_Status` | Target: Y = Approved, N = Rejected |

> **Note:** This dataset is a synthetically generated version modeled on the popular Kaggle "Loan Prediction" dataset format, with realistic missing values and distributions for demonstration purposes. Replace `dataset/loan.csv` with the real Kaggle dataset (same column names) for production use.

---

## 🗂 Project Structure

```
Loan_Prediction_Project/
│
├── dataset/
│   └── loan.csv                 # Raw dataset
│
├── notebooks/
│   └── EDA.ipynb                # Exploratory Data Analysis notebook
│
├── models/                       # Generated after running train.py
│   ├── best_model.pkl
│   ├── random_forest_model.pkl
│   ├── svm_model.pkl
│   ├── scaler.pkl
│   ├── encoders.pkl
│   ├── metrics.json
│   └── processed_data.csv
│
├── app.py                        # Streamlit web application
├── train.py                      # Training pipeline
├── requirements.txt              # Dependencies
└── README.md
```

---

## ⚙️ Installation Steps

1. **Clone / download the project folder**

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the models** (generates `/models` folder with `.pkl` files)
   ```bash
   python train.py
   ```

5. **Run the Streamlit app**
   ```bash
   streamlit run app.py
   ```

6. Open the URL shown in the terminal (typically `http://localhost:8501`)

---

## 📊 Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Random Forest | 87.5% | 0.892 | 0.958 | 0.924 |
| SVM | 77.5% | 0.886 | 0.821 | 0.853 |

**🏆 Best Model: Random Forest** (selected automatically based on F1 Score)

Key findings from EDA:
- `Credit_History` is the strongest predictor of loan approval.
- Graduates have a higher approval rate than non-graduates.
- Semiurban properties show the highest approval rates.
- Income alone is a weak predictor without good credit history.

---

## 🖥 Application Pages

1. **Home** – Project overview, key stats, and best model summary
2. **EDA Dashboard** – Interactive charts: missing values, distributions, correlations, categorical comparisons
3. **Model Performance** – Comparison table, confusion matrices, feature importance, classification reports
4. **Loan Prediction** – Input form for live predictions with approval probability and PDF report download

---

## 🌟 Bonus Features

- ✅ Dark mode toggle
- ✅ Interactive Plotly charts
- ✅ Feature importance visualization
- ✅ Downloadable PDF prediction report

---

## 🚀 Future Enhancements

- Replace synthetic dataset with real-world Kaggle Loan Prediction dataset
- Add XGBoost / LightGBM models to comparison
- Hyperparameter tuning with GridSearchCV / Optuna
- Add SHAP explainability for individual predictions
- Deploy on Streamlit Community Cloud / Render / AWS
- Add user authentication for loan officers
- Connect to a live database (PostgreSQL) for storing applications

---

## 🛠 Tech Stack

- **Language:** Python 3.12
- **Data Processing:** Pandas, NumPy
- **ML:** Scikit-Learn (Random Forest, SVM)
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Web App:** Streamlit
- **PDF Reports:** ReportLab

---

## 🎤 Interview Talking Points

- **Why Random Forest over SVM here?** Random Forest handled the mixed categorical/numeric features and class imbalance better, giving a higher F1 score and recall — important since missing a "should-approve" applicant has a real business cost.
- **Why scale features for SVM but not strictly needed for RF?** SVM is distance-based, so unscaled features (e.g., income in thousands vs. binary flags) would dominate the decision boundary. I applied `StandardScaler` uniformly for consistency and reproducibility.
- **How did you handle missing data?** Mode imputation for categorical columns, median imputation for numeric columns — median is robust to the income/loan amount outliers visible in the EDA.
- **What's `class_weight="balanced"` doing?** The dataset has more approvals than rejections; balancing weights prevents the model from just predicting "Approved" every time.
- **What would you do differently for production?** Add cross-validation, hyperparameter tuning, model monitoring for data drift, and replace label encoding with one-hot encoding for non-ordinal categories like `Property_Area`.
