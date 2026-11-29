"""Streamlit app: predict whether a customer will buy the Wellness Tourism Package."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "best_tourism_model_v1.joblib"
THRESHOLD = 0.45  # same threshold used during training/evaluation (train.py)

st.set_page_config(page_title="Wellness Package Predictor", page_icon="🧳")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error("Model file not found. Run the GitHub Actions pipeline so it commits "
             "`best_tourism_model_v1.joblib` to tourism_project/deployment/.")
    st.stop()

model = load_model()

# Dropdown options come from the categories the model actually learned,
# so the labels always match the training data.
preprocessor = model.named_steps["preprocess"]
cat_options = {}
for name, transformer, cols in preprocessor.transformers_:
    if name == "cat":
        onehot = transformer.named_steps["onehot"]
        cat_options = {c: list(cats) for c, cats in zip(cols, onehot.categories_)}

st.title("🧳 Wellness Tourism Package - Purchase Predictor")
st.write("Enter the customer details to estimate whether they are likely to buy the package.")

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", 18, 100, 35)
    type_of_contact = st.selectbox("Type of Contact", cat_options["TypeofContact"])
    city_tier = st.selectbox("City Tier", [1, 2, 3])
    occupation = st.selectbox("Occupation", cat_options["Occupation"])
    gender = st.selectbox("Gender", cat_options["Gender"])
    marital_status = st.selectbox("Marital Status", cat_options["MaritalStatus"])
    designation = st.selectbox("Designation", cat_options["Designation"])
    monthly_income = st.number_input("Monthly Income", 0, 1_000_000, 25000, step=500)
    passport = st.selectbox("Holds a valid passport?", ["Yes", "No"])
    own_car = st.selectbox("Owns a car?", ["Yes", "No"])
with col2:
    persons = st.number_input("Number of People Visiting", 1, 10, 3)
    children = st.number_input("Children Visiting (under 5)", 0, 5, 0)
    trips = st.number_input("Trips per Year", 0, 30, 3)
    star = st.selectbox("Preferred Property Star", [3, 4, 5])
    product = st.selectbox("Product Pitched", cat_options["ProductPitched"])
    duration = st.number_input("Duration of Pitch (minutes)", 1, 120, 15)
    followups = st.number_input("Number of Follow-ups", 0, 10, 3)
    satisfaction = st.slider("Pitch Satisfaction Score", 1, 5, 3)

# Collect the inputs into a dataframe (column names match the training data)
input_df = pd.DataFrame([{
    "Age": age,
    "TypeofContact": type_of_contact,
    "CityTier": city_tier,
    "DurationOfPitch": duration,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": persons,
    "NumberOfFollowups": followups,
    "ProductPitched": product,
    "PreferredPropertyStar": star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": trips,
    "Passport": 1 if passport == "Yes" else 0,
    "PitchSatisfactionScore": satisfaction,
    "OwnCar": 1 if own_car == "Yes" else 0,
    "NumberOfChildrenVisiting": children,
    "Designation": designation,
    "MonthlyIncome": monthly_income,
}])

with st.expander("Input data sent to the model"):
    st.dataframe(input_df)

if st.button("Predict", type="primary"):
    proba = float(model.predict_proba(input_df)[0, 1])
    if proba >= THRESHOLD:
        st.success(f"Likely to purchase the Wellness Tourism Package (probability {proba:.1%})")
    else:
        st.warning(f"Unlikely to purchase the package (probability {proba:.1%})")
