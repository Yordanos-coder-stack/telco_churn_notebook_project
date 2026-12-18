from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "best_model.joblib"
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

st.set_page_config(page_title="Telco Churn Intelligence", page_icon="📊", layout="wide")
st.title("Customer Churn Prediction")
st.caption("Telco customer analytics | Predict churn risk using the trained notebook pipeline")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        return None
    frame = pd.read_csv(DATA_PATH)
    frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"], errors="coerce")
    return frame

model = load_model()
data = load_data()

if model is None:
    st.warning("Trained model not found. Run notebooks/01_customer_churn_analysis.ipynb through the save-model section first.")
    st.stop()

if data is not None:
    total = len(data)
    churned = int((data["Churn"] == "Yes").sum())
    retained = total - churned
    rate = churned / total if total else 0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{total:,}")
    c2.metric("Churned", f"{churned:,}")
    c3.metric("Retained", f"{retained:,}")
    c4.metric("Churn rate", f"{rate:.1%}")

    st.subheader("Dataset overview")
    col1, col2 = st.columns(2)
    with col1:
        st.bar_chart(data["Churn"].value_counts())
    with col2:
        churn_by_contract = pd.crosstab(data["Contract"], data["Churn"])
        st.bar_chart(churn_by_contract)
else:
    st.info("Dataset file not found. Prediction can still be used below.")

st.divider()
st.subheader("Predict churn for a customer")
st.write("Enter customer details. The app uses the same preprocessing pipeline fitted in the notebook.")

with st.form("customer_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
        partner = st.selectbox("Has partner", ["Yes", "No"])
        dependents = st.selectbox("Has dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        phone = st.selectbox("Phone service", ["Yes", "No"])
    with c2:
        multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
        backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
        protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
        support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
    with c3:
        tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        payment = st.selectbox("Payment method", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        monthly = st.number_input("Monthly charges", min_value=0.0, max_value=300.0, value=70.0, step=1.0)
        total_charges = st.number_input("Total charges", min_value=0.0, max_value=20000.0, value=840.0, step=10.0)

    submitted = st.form_submit_button("Predict churn risk", type="primary")

if submitted:
    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total_charges
    }])

    probability = float(model.predict_proba(customer)[0, 1])
    prediction = "Likely to churn" if probability >= 0.5 else "Likely to stay"
    st.subheader(prediction)
    st.metric("Estimated churn probability", f"{probability:.1%}")
    st.progress(min(max(probability, 0.0), 1.0))
    if probability >= 0.5:
        st.warning("This customer is in the higher-risk group under the default 0.50 threshold. Consider reviewing service experience and contract needs.")
    else:
        st.success("This customer is in the lower-risk group under the default 0.50 threshold.")

st.divider()
st.subheader("Batch prediction")
uploaded = st.file_uploader("Upload a CSV containing the same feature columns used during training", type=["csv"])
if uploaded is not None:
    batch = pd.read_csv(uploaded)
    required = list(model.feature_names_in_) if hasattr(model, "feature_names_in_") else None
    if required and all(col in batch.columns for col in required):
        batch_features = batch[required].copy()
        batch["churn_probability"] = model.predict_proba(batch_features)[:, 1]
        batch["predicted_churn"] = (batch["churn_probability"] >= 0.5).map({True: "Yes", False: "No"})
        st.dataframe(batch.head(100), use_container_width=True)
        st.download_button("Download predictions", batch.to_csv(index=False).encode("utf-8"), "churn_predictions.csv", "text/csv")
    else:
        st.error("The uploaded CSV does not contain all required feature columns. Please use the training feature columns, excluding customerID and Churn.")
