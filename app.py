import joblib
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

FEATURES = ["pclass", "sex", "age", "fare"]

@st.cache_resource
def load_model():
    try:
        return joblib.load("model.joblib")
    except Exception:
        df = sns.load_dataset("titanic")
        df = df[["survived", "pclass", "sex", "age", "fare"]].dropna()
        df["sex"] = df["sex"].map({"male": 0, "female": 1})
        model = RandomForestClassifier(random_state=42)
        model.fit(df[FEATURES], df["survived"])
        joblib.dump(model, "model.joblib")
        return model

st.title("Titanic Survival Predictor")
st.write("Enter passenger details below to estimate their survival chance.")

pclass = st.selectbox("Ticket Class (1 = First, 2 = Second, 3 = Third)", [1, 2, 3])
sex = st.radio("Gender", ["female", "male"], horizontal=True)
age = st.slider("Age (years)", min_value=1, max_value=80, value=25)
fare = st.slider("Ticket Fare ($)", min_value=0, max_value=500, value=32)

if st.button("Predict Survival Chance"):
    try:
        model = load_model()
        sex_num = 1 if sex == "female" else 0
        input_data = pd.DataFrame([[pclass, sex_num, age, fare]], columns=FEATURES)
        probability = model.predict_proba(input_data)[0][1]

        st.metric("Estimated Survival Probability", f"{probability:.1%}")
        st.caption("Educational demo built with a Random Forest model trained on the Titanic dataset. Not real-world advice.")
    except Exception as e:
        st.error(f"Could not run prediction. Please check the input values and try again.")
