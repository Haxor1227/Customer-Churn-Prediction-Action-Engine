import sys
import os

# Fix import path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.explain import get_shap_values
import shap
import matplotlib.pyplot as plt
import streamlit as st

from src.predict import predict_churn
from src.actions import recommend_action

st.set_page_config(page_title="Churn Dashboard", layout="wide")

st.title("📊 Customer Churn Prediction")

# ---------------- INPUT ----------------
col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly = st.number_input("Monthly Charges", value=50.0)
    total = st.number_input("Total Charges", value=500.0)

with col2:
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

st.subheader("Services")

col3, col4 = st.columns(2)

with col3:
    online_sec = st.selectbox("Online Security", ["Yes", "No"])

with col4:
    tech_support = st.selectbox("Tech Support", ["Yes", "No"])

paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
payment = st.selectbox("Payment Method", [
    "Electronic check", "Mailed check", "Bank transfer", "Credit card"
])
senior = st.selectbox("Senior Citizen", ["No", "Yes"])

# ---------------- ENCODING ----------------
contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
internet_map = {"DSL": 0, "Fiber optic": 1, "No": 2}
yes_no_map = {"No": 0, "Yes": 1}
payment_map = {
    "Electronic check": 0,
    "Mailed check": 1,
    "Bank transfer": 2,
    "Credit card": 3
}

# ---------------- PREDICTION ----------------
if st.button("🚀 Predict"):

    input_dict = {
        'tenure': tenure,
        'MonthlyCharges': monthly,
        'TotalCharges': total,
        'Contract': contract_map[contract],
        'InternetService': internet_map[internet],
        'OnlineSecurity': yes_no_map[online_sec],
        'TechSupport': yes_no_map[tech_support],
        'PaperlessBilling': yes_no_map[paperless],
        'PaymentMethod': payment_map[payment],
        'SeniorCitizen': yes_no_map[senior]
    }

    prediction, probability = predict_churn(input_dict)

    # ---------------- SHAP EXPLAINABILITY ----------------
    st.subheader("🧠 Model Explanation (SHAP)")

    shap_values, input_array = get_shap_values(input_dict)

    plt.clf()

    fig, ax = plt.subplots()
    shap.plots.waterfall(shap_values[0, :, 1], show=False)
    st.pyplot(fig)

    st.subheader("Results")

    st.write(f"Churn Probability: {round(probability, 2)}")

    if prediction == 1:
        st.error("⚠️ High Risk of Churn")
    else:
        st.success("✅ Customer Likely to Stay")

    action = recommend_action(input_dict)
    st.info(f"💡 Recommended Action: {action}")

    if probability > 0.8:
        st.error("🔴 High Risk")
    elif probability > 0.5:
        st.warning("🟠 Medium Risk")
    else:
        st.success("🟢 Low Risk")