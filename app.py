from turtle import setx
from sklearn.covariance import fast_mcd
import streamlit as st
import pandas as pd
import joblib

model = joblib.load("KNN_heart.pkl")
scaler = joblib.load("scaler.pkl")
expected_column = joblib.load("columns.pkl")

st.title("Heart Disease Prediction")
st.markdown("Enter the patient details to predict the likelihood of heart disease.")

age = st.slider("Age", 18, 100, 40)
sex = st.selectbox("SEX", ['M', 'F'])
chestpain = st.selectbox("Chest Pain Type", ['NAP', 'ATA', 'TA', 'ASY'])
resting_bp = st.number_input("Resting Blood Pressure ( mm Hg)", min_value=80, max_value=200, value=120)
cholesterol = st.number_input("Cholesterol (in mg/dL)", min_value=  100, max_value=600, value=200)
fast_mcd = st.selectbox("Fasting Blood Sugar > 120 mg/dL", ['True', 'False'])
rest_ecg = st.selectbox("Resting Electrocardiographic Results", ['Normal', 'ST-T wave abnormality', 'Left ventricular hypertrophy'])
max_heart_rate = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=220, value=150)
exercise_angina = st.selectbox("Exercise Induced Angina", ['Y', 'N'])
oldpeak = st.number_input("Oldpeak (ST depression induced by exercise)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
slope = st.selectbox("Slope of the peak exercise ST segment", ['Upsloping', 'Flat', 'Downsloping'])
if st.button("Predict"):
    raw_input = {
        "age": age,
        "sex": sex,
        "chestpain": chestpain,
        "resting_bp": resting_bp,
        "cholesterol": cholesterol,
        "fast_mcd": fast_mcd,
        "rest_ecg": rest_ecg,
        "max_heart_rate": max_heart_rate,
        "exercise_angina": exercise_angina,
        "oldpeak": oldpeak,
        "slope": slope
    }
    input_df = pd.DataFrame([raw_input])
    for col in expected_column:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[expected_column]

    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]

    if prediction == 1:
        st.error("The model predicts that the patient is likely to have heart disease.")
    else:
        st.success("The model predicts that the patient is unlikely to have heart disease.")