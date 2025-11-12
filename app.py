import streamlit as st
import pandas as pd
import joblib
import numpy as np
import time
from streamlit_lottie import st_lottie
import requests

# --- Load your model and assets ---
model = joblib.load('heart_disease_model.pkl')
scaler = joblib.load('scaler.pkl')
model_columns = joblib.load('model_columns.pkl')

# --- Page Config ---
st.set_page_config(page_title="❤️ Heart Disease Prediction App", page_icon=":heart:", layout="wide")

# --- Load Lottie Animations (Safe Loader) ---
def load_lottie_url(url: str):
    try:
        r = requests.get(url)
        if r.status_code != 200:
            st.warning(f"⚠️ Failed to load Lottie file from {url}")
            return None
        return r.json()
    except Exception as e:
        st.error(f"Error loading Lottie file: {e}")
        return None

# ✅ Working Lottie URLs
heart_lottie = load_lottie_url("https://assets9.lottiefiles.com/packages/lf20_tutvdkg0.json")   # heart beat animation
success_lottie = load_lottie_url("https://assets2.lottiefiles.com/packages/lf20_jbrw3hcz.json")  # success tick animation

# --- Custom CSS Styling (Dark Mode) ---
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
        font-family: 'Poppins', sans-serif;
    }

    .main-title {
        text-align: center;
        color: #14b8a6;
        font-size: 2.8em;
        font-weight: 700;
        margin-bottom: 8px;
        animation: fadeIn 1s ease-in-out;
    }

    .sub-text {
        text-align: center;
        color: #cbd5e1;
        margin-bottom: 25px;
        font-size: 1.15em;
        font-weight: 500;
    }

    .css-1d391kg, .css-1q8dd3e {
        background: #1e293b !important;
        border-radius: 14px !important;
        padding: 1.3rem !important;
        box-shadow: 0 3px 10px rgba(0, 0, 0, 0.4);
    }

    .predict-btn button, .stButton button {
        background: linear-gradient(90deg, #14b8a6, #0ea5e9);
        color: white !important;
        font-weight: 600;
        border-radius: 12px;
        border: none;
        transition: 0.3s ease;
    }

    .stButton button:hover {
        transform: scale(1.05);
        box-shadow: 0px 4px 20px rgba(20, 184, 166, 0.4);
    }

    .stProgress > div > div > div > div {
        background: linear-gradient(to right, #22c55e, #16a34a);
    }

    .stAlert {
        border-radius: 10px !important;
        color: #111;
    }

    .stSuccess {
        background-color: #e6fff9 !important;
        border-left: 6px solid #14b8a6 !important;
    }

    .stError {
        background-color: #ffe4e6 !important;
        border-left: 6px solid #ef4444 !important;
    }

    @keyframes fadeIn {
        from {opacity: 0; transform: translateY(-10px);}
        to {opacity: 1; transform: translateY(0);}
    }
    </style>
""", unsafe_allow_html=True)

# --- Header Section ---
st.markdown("<div class='main-title'>💓 Heart Disease Prediction</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-text'>A quick AI-based health assessment tool — enter your vitals to check your heart health risk.</div>", unsafe_allow_html=True)

if heart_lottie:
    st_lottie(heart_lottie, height=180, key="heart")
else:
    st.info("💡 Animation unavailable, but app is ready!")

st.markdown("---")

# --- Input Fields ---
st.subheader("🩺 Enter Your Health Details")
col1, col2, col3 = st.columns(3)
with col1:
    age = st.slider("Age", 18, 100, 40)
    sex = st.radio("Sex", ["Male", "Female"], horizontal=True)
    chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
with col2:
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
    cholestrol = st.number_input("Serum Cholesterol (mg/dl)", 100, 600, 200)
    fasting_bs = st.radio("Fasting Blood Sugar > 120 mg/dl", [0, 1], horizontal=True)
with col3:
    resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
    max_hr = st.slider("Max Heart Rate Achieved", 60, 220, 150)
    exercise_angina = st.radio("Exercise Induced Angina", ["Yes", "No"], horizontal=True)
    oldpeak = st.slider("Oldpeak (ST depression by exercise)", 0.0, 6.0, 1.0)
    st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

st.markdown("---")

# --- Prediction Logic ---
col_button = st.container()
with col_button:
    predict_clicked = st.button("💡 Predict My Heart Health", use_container_width=True, type="primary")

if predict_clicked:
    with st.spinner("🩻 Running model prediction... Please wait..."):
        time.sleep(1.5)

    raw_input = pd.DataFrame([{
        'Age': age,
        'Sex': sex,
        'ChestPainType': chest_pain,
        'RestingBP': resting_bp,
        'Cholesterol': cholestrol,
        'FastingBS': fasting_bs,
        'RestingECG': resting_ecg,
        'MaxHR': max_hr,
        'ExerciseAngina': exercise_angina,
        'Oldpeak': oldpeak,
        'ST_Slope': st_slope
    }])

    # One-hot encoding to match model features
    input_encoded = pd.get_dummies(raw_input, drop_first=True)
    for col in model_columns:
        if col not in input_encoded.columns:
            input_encoded[col] = 0
    input_encoded = input_encoded[model_columns]
    input_scaled = scaler.transform(input_encoded)

    # Predict
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(input_scaled)[0]
        prob_pos = float(proba[1])
        is_positive = int(model.predict(input_scaled)[0])
    else:
        prob_pos = float(model.predict(input_scaled)[0])
        is_positive = int(round(prob_pos))

    # --- Output Section ---
    st.markdown("### 📊 Prediction Result")
    progress_val = int(prob_pos * 100)
    st.progress(progress_val)
    time.sleep(0.5)

    if is_positive:
        st.error(f"💔 **High Risk of Heart Disease Detected! ({prob_pos:.2%})**")
        st.warning("⚠️ Please consult a doctor for further evaluation and preventive care.")
    else:
        st.success(f"💚 **No Heart Disease Detected! ({prob_pos:.2%})**")
        st.balloons()
        if success_lottie:
            st_lottie(success_lottie, height=200, key="success")
        else:
            st.write("✅ Prediction successful! (Animation unavailable)")

    st.markdown("---")
    with st.expander("🔬 Model Insights"):
        st.write("Processed Input Data:", input_encoded)
        st.write("Scaled Values:", pd.DataFrame(input_scaled, columns=model_columns).round(3))
        if hasattr(model, 'predict_proba'):
            st.write("Prediction Probabilities:", proba.round(4))
