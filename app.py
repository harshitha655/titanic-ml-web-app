import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("Titanic Survival Predictor")
st.write("Enter passenger details below to estimate their survival chance.")

pclass = st.selectbox("Ticket Class (1 = First, 2 = Second, 3 = Third)", [1, 2, 3])
sex = st.radio("Gender", ["female", "male"], horizontal=True)
age = st.slider("Age (years)", min_value=1, max_value=80, value=25)
fare = st.slider("Ticket Fare ($)", min_value=0, max_value=500, value=32)

if st.button("Predict Survival Chance"):
    try:
        model = load_model()
    except FileNotFoundError:
        st.error("Model file (model.joblib) not found. Please upload it to the repository.")
        st.stop()

    try:
        sex_num = 1 if sex == "female" else 0
        input_data = pd.DataFrame([[pclass, sex_num, age, fare]], columns=FEATURES)
        probability = model.predict_proba(input_data)[0][1]

        st.metric("Estimated Survival Probability", f"{probability:.1%}")
        st.caption("Educational demo built with a Random Forest model trained on the Titanic dataset. Not real-world advice.")
    except Exception:
        st.error("Could not run prediction. Please check the input values and try again.")
