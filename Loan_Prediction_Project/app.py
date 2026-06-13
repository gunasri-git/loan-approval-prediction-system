"""
app.py
------
Streamlit web application for the Loan Approval Prediction System.

Pages:
1. Home
2. EDA Dashboard
3. Model Performance
4. Loan Prediction (with PDF report download)
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from io import BytesIO
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

# ------------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Loan Approval Prediction System",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------------------------------------------
# DARK MODE TOGGLE + CUSTOM CSS
# ------------------------------------------------------------------
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

def apply_custom_css(dark_mode):
    if dark_mode:
        bg, text, card, accent = "#0E1117", "#FAFAFA", "#1C1F26", "#4ADE80"
    else:
        bg, text, card, accent = "#FFFFFF", "#1A1A1A", "#F5F7FA", "#2563EB"

    st.markdown(f"""
        <style>
        .stApp {{
            background-color: {bg};
            color: {text};
        }}
        .metric-card {{
            background-color: {card};
            padding: 20px;
            border-radius: 12px;
            border-left: 4px solid {accent};
            margin-bottom: 10px;
        }}
        .main-title {{
            font-size: 2.2rem;
            font-weight: 700;
            color: {accent};
        }}
        .sub-title {{
            font-size: 1.1rem;
            opacity: 0.8;
        }}
        </style>
    """, unsafe_allow_html=True)

apply_custom_css(st.session_state.dark_mode)

# ------------------------------------------------------------------
# LOAD ARTIFACTS (cached)
# ------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("models/best_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    encoders = joblib.load("models/encoders.pkl")
    with open("models/metrics.json") as f:
        metrics = json.load(f)
    return model, scaler, encoders, metrics

@st.cache_data
def load_data():
    df = pd.read_csv("dataset/loan.csv")
    return df

@st.cache_data
def load_processed_data():
    df = pd.read_csv("models/processed_data.csv")
    return df

try:
    model, scaler, encoders, metrics = load_artifacts()
    artifacts_loaded = True
except FileNotFoundError:
    artifacts_loaded = False

# ------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ------------------------------------------------------------------
st.sidebar.title("💰 Loan Predictor")
page = st.sidebar.radio(
    "Navigate to:",
    ["🏠 Home", "📊 EDA Dashboard", "🤖 Model Performance", "🔮 Loan Prediction"]
)

st.session_state.dark_mode = st.sidebar.toggle("🌙 Dark Mode", value=st.session_state.dark_mode)
apply_custom_css(st.session_state.dark_mode)

st.sidebar.markdown("---")
st.sidebar.markdown("**Project:** Loan Approval Prediction System")
st.sidebar.markdown("**Stack:** Python · Scikit-Learn · Streamlit")

if not artifacts_loaded:
    st.error("⚠ Model artifacts not found. Please run `train.py` first to generate the model files.")
    st.stop()

# ==================================================================
# PAGE 1: HOME
# ==================================================================
if page == "🏠 Home":
    st.markdown('<p class="main-title">Loan Approval Prediction System</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-title">Predict loan approval outcomes using Machine Learning '
        'based on applicant demographics, employment, and financial data.</p>',
        unsafe_allow_html=True
    )
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    df = load_data()

    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Total Applications", len(df))
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        approved = (df["Loan_Status"] == "Y").sum()
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Approved", approved, f"{approved/len(df)*100:.1f}%")
        st.markdown('</div>', unsafe_allow_html=True)

    with col3:
        rejected = (df["Loan_Status"] == "N").sum()
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Rejected", rejected, f"{rejected/len(df)*100:.1f}%")
        st.markdown('</div>', unsafe_allow_html=True)

    with col4:
        best_acc = max(metrics["random_forest"]["accuracy"], metrics["svm"]["accuracy"])
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Best Model Accuracy", f"{best_acc*100:.2f}%")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📌 Project Overview")
        st.write("""
        This project is an end-to-end ML pipeline that predicts whether a bank
        loan application will be **Approved** or **Rejected**, based on:

        - Applicant demographics (Gender, Marital status, Dependents)
        - Education and Employment status
        - Income (Applicant + Co-applicant)
        - Loan amount and term
        - Credit history
        - Property area
        """)

    with col2:
        st.subheader("🛠 Tech Stack")
        st.write("""
        - **Data Processing:** Pandas, NumPy
        - **Visualization:** Matplotlib, Seaborn, Plotly
        - **ML Models:** Random Forest, SVM (Scikit-Learn)
        - **Web App:** Streamlit
        - **Report Export:** ReportLab (PDF)
        """)

    st.markdown("---")
    st.info(f"🏆 **Best performing model:** {metrics['best_model_name']} — "
            f"used for live predictions in the **Loan Prediction** tab.")

# ==================================================================
# PAGE 2: EDA DASHBOARD
# ==================================================================
elif page == "📊 EDA Dashboard":
    st.markdown('<p class="main-title">📊 Exploratory Data Analysis</p>', unsafe_allow_html=True)
    df = load_data()

    # --- Dataset Overview ---
    st.subheader("1. Dataset Overview")
    col1, col2 = st.columns([2, 1])
    with col1:
        st.dataframe(df.head(10), use_container_width=True)
    with col2:
        st.write("**Shape:**", df.shape)
        st.write("**Columns:**", list(df.columns))

    st.markdown("---")

    # --- Missing Value Analysis ---
    st.subheader("2. Missing Value Analysis")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        fig = px.bar(
            x=missing.index, y=missing.values,
            labels={"x": "Column", "y": "Missing Count"},
            title="Missing Values per Column",
            color=missing.values, color_continuous_scale="Reds"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.success("No missing values found!")

    st.markdown("---")

    # --- Loan Approval Distribution ---
    st.subheader("3. Loan Approval Distribution")
    col1, col2 = st.columns(2)
    with col1:
        fig = px.pie(
            df, names="Loan_Status", title="Loan Status Distribution",
            color="Loan_Status", color_discrete_map={"Y": "#4ADE80", "N": "#F87171"},
            hole=0.4
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.histogram(
            df, x="ApplicantIncome", nbins=30, title="Applicant Income Distribution",
            color_discrete_sequence=["#2563EB"]
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # --- Education vs Loan Status ---
    st.subheader("4. Education vs Loan Status")
    col1, col2 = st.columns(2)
    with col1:
        cross_edu = pd.crosstab(df["Education"], df["Loan_Status"])
        fig = px.bar(
            cross_edu, barmode="group", title="Education vs Loan Status",
            color_discrete_sequence=["#F87171", "#4ADE80"]
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        cross_area = pd.crosstab(df["Property_Area"], df["Loan_Status"])
        fig = px.bar(
            cross_area, barmode="group", title="Property Area vs Loan Status",
            color_discrete_sequence=["#F87171", "#4ADE80"]
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # --- Correlation Heatmap ---
    st.subheader("5. Correlation Heatmap (Numeric Features)")
    numeric_df = df.select_dtypes(include=[np.number])
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    st.pyplot(fig)

# ==================================================================
# PAGE 3: MODEL PERFORMANCE
# ==================================================================
elif page == "🤖 Model Performance":
    st.markdown('<p class="main-title">🤖 Model Performance Comparison</p>', unsafe_allow_html=True)

    rf = metrics["random_forest"]
    svm = metrics["svm"]

    # --- Comparison Table ---
    st.subheader("1. Comparison Table")
    comparison_df = pd.DataFrame([
        {"Model": "Random Forest", "Accuracy": rf["accuracy"], "Precision": rf["precision"],
         "Recall": rf["recall"], "F1 Score": rf["f1_score"]},
        {"Model": "SVM", "Accuracy": svm["accuracy"], "Precision": svm["precision"],
         "Recall": svm["recall"], "F1 Score": svm["f1_score"]},
    ])
    st.dataframe(comparison_df.style.highlight_max(axis=0, subset=comparison_df.columns[1:], color="#4ADE80"),
                 use_container_width=True)

    st.success(f"🏆 Best Model: **{metrics['best_model_name']}**")

    st.markdown("---")

    # --- Metrics Bar Chart ---
    st.subheader("2. Metric-wise Comparison")
    melted = comparison_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig = px.bar(
        melted, x="Metric", y="Score", color="Model", barmode="group",
        title="Model Metrics Comparison", text_auto=".3f"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # --- Confusion Matrices ---
    st.subheader("3. Confusion Matrices")
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Random Forest**")
        fig, ax = plt.subplots(figsize=(4, 3.5))
        sns.heatmap(rf["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Rejected", "Approved"], yticklabels=["Rejected", "Approved"], ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

    with col2:
        st.write("**SVM**")
        fig, ax = plt.subplots(figsize=(4, 3.5))
        sns.heatmap(svm["confusion_matrix"], annot=True, fmt="d", cmap="Greens",
                    xticklabels=["Rejected", "Approved"], yticklabels=["Rejected", "Approved"], ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

    st.markdown("---")

    # --- Feature Importance ---
    st.subheader("4. Feature Importance (Random Forest)")
    fi = metrics["feature_importance"]
    fi_df = pd.DataFrame(list(fi.items()), columns=["Feature", "Importance"]).sort_values("Importance")
    fig = px.bar(
        fi_df, x="Importance", y="Feature", orientation="h",
        title="Feature Importance", color="Importance", color_continuous_scale="Viridis"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # --- Classification Reports ---
    st.subheader("5. Classification Reports")
    tab1, tab2 = st.tabs(["Random Forest", "SVM"])
    with tab1:
        st.dataframe(pd.DataFrame(rf["classification_report"]).transpose(), use_container_width=True)
    with tab2:
        st.dataframe(pd.DataFrame(svm["classification_report"]).transpose(), use_container_width=True)

# ==================================================================
# PAGE 4: LOAN PREDICTION
# ==================================================================
elif page == "🔮 Loan Prediction":
    st.markdown('<p class="main-title">🔮 Loan Prediction</p>', unsafe_allow_html=True)
    st.write("Fill in the applicant details below to get an instant loan approval prediction.")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Personal Details")
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])

    with col2:
        st.subheader("Employment & Income")
        self_employed = st.selectbox("Self Employed", ["Yes", "No"])
        applicant_income = st.number_input("Applicant Income (monthly)", min_value=0, value=5000, step=500)
        coapplicant_income = st.number_input("Coapplicant Income (monthly)", min_value=0, value=0, step=500)
        credit_history = st.selectbox("Credit History", ["Good (1)", "Bad (0)"])

    with col3:
        st.subheader("Loan Details")
        loan_amount = st.number_input("Loan Amount (in thousands)", min_value=1, value=150, step=10)
        loan_term = st.selectbox("Loan Amount Term (days)", [360, 180, 480, 300, 240, 120, 60, 84, 36])
        property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

    st.markdown("---")

    if st.button("🔍 Predict Loan Status", use_container_width=True, type="primary"):

        # Build raw input dictionary
        raw_input = {
            "Gender": gender,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_term,
            "Credit_History": 1.0 if credit_history.startswith("Good") else 0.0,
            "Property_Area": property_area,
        }

        # Encode categorical fields using saved label encoders
        encoded_input = {}
        for col in ["Gender", "Married", "Dependents", "Education", "Self_Employed", "Property_Area"]:
            le = encoders[col]
            encoded_input[col] = le.transform([raw_input[col]])[0]

        encoded_input["ApplicantIncome"] = raw_input["ApplicantIncome"]
        encoded_input["CoapplicantIncome"] = raw_input["CoapplicantIncome"]
        encoded_input["LoanAmount"] = raw_input["LoanAmount"]
        encoded_input["Loan_Amount_Term"] = raw_input["Loan_Amount_Term"]
        encoded_input["Credit_History"] = raw_input["Credit_History"]

        # Derived features (same logic as train.py)
        total_income = raw_input["ApplicantIncome"] + raw_input["CoapplicantIncome"]
        emi = raw_input["LoanAmount"] / raw_input["Loan_Amount_Term"]
        income_loan_ratio = total_income / (raw_input["LoanAmount"] + 1)

        encoded_input["TotalIncome"] = total_income
        encoded_input["EMI"] = emi
        encoded_input["IncomeLoanRatio"] = income_loan_ratio

        # Arrange in correct feature order
        feature_order = metrics["feature_columns"]
        input_df = pd.DataFrame([encoded_input])[feature_order]

        # Scale
        input_scaled = scaler.transform(input_df)

        # Predict
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]

        approved_prob = probability[1] * 100
        rejected_prob = probability[0] * 100

        # Display result
        st.markdown("---")
        if prediction == 1:
            st.success("✅ **Loan Approved**")
        else:
            st.error("❌ **Loan Rejected**")

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Approval Probability", f"{approved_prob:.2f}%")
        with col2:
            st.metric("Rejection Probability", f"{rejected_prob:.2f}%")

        # Probability gauge chart
        fig = px.bar(
            x=["Approved", "Rejected"], y=[approved_prob, rejected_prob],
            color=["Approved", "Rejected"],
            color_discrete_map={"Approved": "#4ADE80", "Rejected": "#F87171"},
            title="Prediction Confidence", labels={"x": "Outcome", "y": "Probability (%)"}
        )
        st.plotly_chart(fig, use_container_width=True)

        # ----------------------------------------------------------
        # PDF REPORT GENERATION
        # ----------------------------------------------------------
        def generate_pdf_report():
            buffer = BytesIO()
            c = canvas.Canvas(buffer, pagesize=A4)
            width, height = A4

            c.setFont("Helvetica-Bold", 18)
            c.drawString(50, height - 50, "Loan Prediction Report")

            c.setFont("Helvetica", 10)
            c.drawString(50, height - 75, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            c.line(50, height - 85, width - 50, height - 85)

            c.setFont("Helvetica-Bold", 12)
            c.drawString(50, height - 110, "Applicant Details")
            c.setFont("Helvetica", 10)

            details = [
                f"Gender: {gender}",
                f"Married: {married}",
                f"Dependents: {dependents}",
                f"Education: {education}",
                f"Self Employed: {self_employed}",
                f"Applicant Income: {applicant_income}",
                f"Coapplicant Income: {coapplicant_income}",
                f"Loan Amount: {loan_amount} (thousands)",
                f"Loan Amount Term: {loan_term} days",
                f"Credit History: {credit_history}",
                f"Property Area: {property_area}",
            ]

            y_pos = height - 130
            for line in details:
                c.drawString(60, y_pos, line)
                y_pos -= 18

            y_pos -= 10
            c.setFont("Helvetica-Bold", 12)
            c.drawString(50, y_pos, "Prediction Result")
            y_pos -= 20
            c.setFont("Helvetica", 11)
            result_text = "Loan Approved" if prediction == 1 else "Loan Rejected"
            c.drawString(60, y_pos, f"Result: {result_text}")
            y_pos -= 18
            c.drawString(60, y_pos, f"Approval Probability: {approved_prob:.2f}%")
            y_pos -= 18
            c.drawString(60, y_pos, f"Rejection Probability: {rejected_prob:.2f}%")
            y_pos -= 18
            c.drawString(60, y_pos, f"Model Used: {metrics['best_model_name']}")

            c.showPage()
            c.save()
            buffer.seek(0)
            return buffer

        pdf_buffer = generate_pdf_report()
        st.download_button(
            label="📄 Download Prediction Report (PDF)",
            data=pdf_buffer,
            file_name=f"loan_prediction_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            mime="application/pdf",
            use_container_width=True
        )
