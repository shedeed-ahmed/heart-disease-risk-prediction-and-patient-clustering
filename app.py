import streamlit as st
import pandas as pd
import numpy as np
import joblib

# =========================
# Page Configuration
# =========================
st.set_page_config(
    page_title="Heart Disease Risk Prediction",
    page_icon="❤️",
    layout="wide"
)

# =========================
# Custom CSS
# =========================
st.markdown("""
<style>
.main {
    background-color: #f8fafc;
}

.title-box {
    background: linear-gradient(90deg, #0f172a, #1e3a8a);
    padding: 28px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.title-box h1 {
    margin: 0;
    font-size: 34px;
}

.title-box p {
    margin-top: 8px;
    font-size: 16px;
    color: #dbeafe;
}

.metric-card {
    background-color: white;
    padding: 20px;
    border-radius: 16px;
    border: 1px solid #e5e7eb;
    box-shadow: 0px 2px 10px rgba(0,0,0,0.05);
}

.info-box {
    background-color: #eff6ff;
    padding: 16px;
    border-radius: 12px;
    border-left: 5px solid #2563eb;
    color: #1e3a8a;
    margin-bottom: 15px;
}

.warning-box {
    background-color: #fff7ed;
    padding: 16px;
    border-radius: 12px;
    border-left: 5px solid #f97316;
    color: #7c2d12;
}

.success-box {
    background-color: #ecfdf5;
    padding: 16px;
    border-radius: 12px;
    border-left: 5px solid #10b981;
    color: #064e3b;
}

.danger-box {
    background-color: #fef2f2;
    padding: 16px;
    border-radius: 12px;
    border-left: 5px solid #ef4444;
    color: #7f1d1d;
}

.small-text {
    font-size: 13px;
    color: #64748b;
}
</style>
""", unsafe_allow_html=True)

# =========================
# Load Saved Model Files
# =========================
@st.cache_resource
def load_artifacts():
    model = joblib.load("heart_disease_model.pkl")
    robust_scaler = joblib.load("robust_scaler.pkl")
    standard_scaler = joblib.load("standard_scaler.pkl")
    model_features = joblib.load("model_features.pkl")
    return model, robust_scaler, standard_scaler, model_features

model, robust_scaler, standard_scaler, model_features = load_artifacts()

# =========================
# Helper Functions
# =========================
def preprocess_input(data: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the same preprocessing used during training.
    """
    processed = data.copy()

    robust_cols = ["height", "weight", "ap_hi", "ap_lo"]
    standard_cols = ["age_years"]

    processed[robust_cols] = robust_scaler.transform(processed[robust_cols])
    processed[standard_cols] = standard_scaler.transform(processed[standard_cols])

    processed = processed[model_features]

    return processed


def get_risk_category(probability: float) -> str:
    if probability < 0.35:
        return "Low Risk"
    elif probability < 0.65:
        return "Medium Risk"
    else:
        return "High Risk"


def show_risk_message(category: str, probability: float):
    if category == "Low Risk":
        st.markdown(
            f"""
            <div class="success-box">
                <h3>Low Cardiovascular Risk</h3>
                <p>The model predicts a lower risk of cardiovascular disease.</p>
                <b>Estimated risk probability: {probability:.2%}</b>
            </div>
            """,
            unsafe_allow_html=True
        )

    elif category == "Medium Risk":
        st.markdown(
            f"""
            <div class="warning-box">
                <h3>Medium Cardiovascular Risk</h3>
                <p>The model predicts a moderate risk of cardiovascular disease.</p>
                <b>Estimated risk probability: {probability:.2%}</b>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:
        st.markdown(
            f"""
            <div class="danger-box">
                <h3>High Cardiovascular Risk</h3>
                <p>The model predicts a higher risk of cardiovascular disease.</p>
                <b>Estimated risk probability: {probability:.2%}</b>
            </div>
            """,
            unsafe_allow_html=True
        )


def predict_patient(input_df: pd.DataFrame):
    processed_input = preprocess_input(input_df)
    prediction = model.predict(processed_input)[0]

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(processed_input)[0][1]
    else:
        probability = float(prediction)

    return prediction, probability


# =========================
# Header
# =========================
st.markdown(
    """
    <div class="title-box">
        <h1>Heart Disease Risk Prediction</h1>
        <p>Machine Learning application for cardiovascular disease risk prediction using patient health data.</p>
    </div>
    """,
    unsafe_allow_html=True
)

# =========================
# Sidebar
# =========================
with st.sidebar:
    st.header("Project Info")

    st.markdown("""
    **Project:** Heart Disease Prediction  
    **Model:** Traditional ML model  
    **Task:** Binary Classification  
    **Target:** Cardiovascular Disease Risk  
    """)

    st.markdown("---")

    st.subheader("Input Features")
    st.write("Age, gender, height, weight, blood pressure, cholesterol, glucose, smoking, alcohol intake, and physical activity.")

    st.markdown("---")

    st.caption("Educational project built using Python, Scikit-learn, and Streamlit.")

# =========================
# Tabs
# =========================
tab1, tab2, tab3 = st.tabs([
    "Single Patient Prediction",
    "Batch Prediction",
    "Model Information"
])

# =========================
# Tab 1: Single Prediction
# =========================
with tab1:
    st.subheader("Single Patient Assessment")

    st.markdown(
        """
        <div class="info-box">
            Enter patient health information below, then click Predict to estimate cardiovascular disease risk.
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        age_years = st.number_input("Age", min_value=18, max_value=100, value=45)
        gender_label = st.selectbox("Gender", ["Female", "Male"])
        height = st.number_input("Height (cm)", min_value=100, max_value=230, value=170)
        weight = st.number_input("Weight (kg)", min_value=30, max_value=200, value=75)

    with col2:
        ap_hi = st.number_input("Systolic Blood Pressure (ap_hi)", min_value=70, max_value=250, value=120)
        ap_lo = st.number_input("Diastolic Blood Pressure (ap_lo)", min_value=40, max_value=200, value=80)
        cholesterol_label = st.selectbox("Cholesterol Level", ["Normal", "Above Normal", "Well Above Normal"])
        gluc_label = st.selectbox("Glucose Level", ["Normal", "Above Normal", "Well Above Normal"])

    with col3:
        smoke_label = st.selectbox("Smoking", ["No", "Yes"])
        alco_label = st.selectbox("Alcohol Intake", ["No", "Yes"])
        active_label = st.selectbox("Physical Activity", ["No", "Yes"])

    gender = 1 if gender_label == "Female" else 2

    cholesterol_map = {
        "Normal": 1,
        "Above Normal": 2,
        "Well Above Normal": 3
    }

    gluc_map = {
        "Normal": 1,
        "Above Normal": 2,
        "Well Above Normal": 3
    }

    input_data = pd.DataFrame([{
        "gender": gender,
        "height": height,
        "weight": weight,
        "ap_hi": ap_hi,
        "ap_lo": ap_lo,
        "cholesterol": cholesterol_map[cholesterol_label],
        "gluc": gluc_map[gluc_label],
        "smoke": 1 if smoke_label == "Yes" else 0,
        "alco": 1 if alco_label == "Yes" else 0,
        "active": 1 if active_label == "Yes" else 0,
        "age_years": age_years
    }])

    st.markdown("---")

    if st.button("Predict Risk", use_container_width=True):
        prediction, probability = predict_patient(input_data)
        category = get_risk_category(probability)

        res_col1, res_col2, res_col3 = st.columns(3)

        with res_col1:
            st.metric("Prediction", "High Risk" if prediction == 1 else "Low Risk")

        with res_col2:
            st.metric("Risk Probability", f"{probability:.2%}")

        with res_col3:
            st.metric("Risk Category", category)

        st.progress(float(probability))

        show_risk_message(category, probability)

        st.subheader("Patient Input Summary")
        st.dataframe(input_data, use_container_width=True)

# =========================
# Tab 2: Batch Prediction
# =========================
with tab2:
    st.subheader("Batch Prediction")

    st.markdown(
        """
        <div class="info-box">
            Upload a CSV file containing patient records to generate cardiovascular risk predictions for multiple patients.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("Required columns:")
    st.code(", ".join(model_features))

    sample_data = pd.DataFrame([{
        "gender": 1,
        "height": 170,
        "weight": 75,
        "ap_hi": 120,
        "ap_lo": 80,
        "cholesterol": 1,
        "gluc": 1,
        "smoke": 0,
        "alco": 0,
        "active": 1,
        "age_years": 45
    }])

    st.download_button(
        label="Download Sample CSV Template",
        data=sample_data.to_csv(index=False),
        file_name="sample_patient_input.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader("Upload patient CSV file", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Data Preview")
        st.dataframe(batch_df.head(), use_container_width=True)

        missing_cols = [col for col in model_features if col not in batch_df.columns]

        if missing_cols:
            st.error(f"Missing required columns: {missing_cols}")
        else:
            batch_processed = preprocess_input(batch_df[model_features])

            batch_predictions = model.predict(batch_processed)

            if hasattr(model, "predict_proba"):
                batch_probabilities = model.predict_proba(batch_processed)[:, 1]
            else:
                batch_probabilities = batch_predictions

            output_df = batch_df.copy()
            output_df["prediction"] = batch_predictions
            output_df["risk_probability"] = batch_probabilities
            output_df["risk_category"] = output_df["risk_probability"].apply(get_risk_category)

            st.subheader("Prediction Results")
            st.dataframe(output_df, use_container_width=True)

            st.download_button(
                label="Download Prediction Results",
                data=output_df.to_csv(index=False),
                file_name="heart_disease_predictions.csv",
                mime="text/csv"
            )

# =========================
# Tab 3: Model Information
# =========================
with tab3:
    st.subheader("Model Information")

    st.markdown("""
    This application uses a traditional machine learning model trained on cardiovascular patient data.
    The model predicts whether a patient is at risk of cardiovascular disease based on clinical and lifestyle features.
    """)

    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.metric("Model Type", type(model).__name__)

    with col_b:
        st.metric("Number of Features", len(model_features))

    with col_c:
        st.metric("Task", "Binary Classification")

    st.markdown("---")

    st.subheader("Model Features")
    st.dataframe(pd.DataFrame({"Feature": model_features}), use_container_width=True)

    if hasattr(model, "feature_importances_"):
        st.subheader("Feature Importance")

        importance_df = pd.DataFrame({
            "Feature": model_features,
            "Importance": model.feature_importances_
        }).sort_values(by="Importance", ascending=False)

        st.dataframe(importance_df, use_container_width=True)
        st.bar_chart(importance_df.set_index("Feature"))

    st.markdown("---")

    st.markdown(
        """
        <div class="warning-box">
            <b>Medical Disclaimer:</b> This application is built for educational and project demonstration purposes only.
            It should not be used as a medical diagnosis tool. Real medical decisions must always be made by qualified healthcare professionals.
        </div>
        """,
        unsafe_allow_html=True
    )