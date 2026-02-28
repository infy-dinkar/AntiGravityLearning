import streamlit as st
import pickle
import numpy as np
import os

# Configuration variables
st.set_page_config(page_title="Heart Attack Risk Predictor", page_icon="❤️", layout="wide")

# Render CSS styles
st.markdown("<style>.prediction-box { padding: 20px; border-radius: 10px; font-size: 24px; text-align: center; font-weight: bold; color: white; margin-bottom: 20px; } .risk-high { background-color: #dc3545; } .risk-low { background-color: #28a745; }</style>", unsafe_allow_html=True)

# Setup headers
st.title("Heart Attack Risk Predictor")
st.markdown("Enter patient medical parameters below to assess the likelihood of a high risk of heart attack.")

# Layout
col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age (years)", value=50)
    sex = 1 if st.selectbox("Sex", options=["Male", "Female"]) == "Male" else 0
    cp_map = {"Typical Angina": 0, "Atypical Angina": 1, "Non-anginal Pain": 2, "Asymptomatic": 3}
    cp = cp_map[st.selectbox("Chest Pain Type", options=list(cp_map.keys()))]
    exng = 1 if st.selectbox("Exercise Induced Angina", options=["No", "Yes"]) == "Yes" else 0

with col2:
    trtbps = st.number_input("Resting Blood Pressure", value=120)
    thalachh = st.number_input("Maximum Heart Rate Achieved", value=150)
    chol = st.number_input("Cholesterol", value=200)
    fbs = 1 if st.selectbox("Fasting Blood Sugar > 120", options=["False", "True"]) == "True" else 0

with col3:
    restecg_map = {"Normal": 0, "ST-T wave abnormality": 1, "Left ventricular hypertrophy": 2}
    restecg = restecg_map[st.selectbox("Resting ECG", options=list(restecg_map.keys()))]
    oldpeak = st.number_input("ST Depression", value=1.0, step=0.1)
    slp_map = {"Unsloping": 0, "Flat": 1, "Downsloping": 2}
    slp = slp_map[st.selectbox("Slope of Peak Exercise ST Segment", options=list(slp_map.keys()), index=1)]
    ca = st.selectbox("Major Vessels Colored", options=[0, 1, 2, 3, 4])
    thall_map = {"Null": 0, "Fixed Defect": 1, "Normal": 2, "Reversable Defect": 3}
    thall = thall_map[st.selectbox("Thalassemia", options=list(thall_map.keys()), index=2)]

if st.button("🚀 Analyze Patient Risk", type="primary"):
    # Load models robustly using relative path finding
    model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'model.pkl')
    scaler_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'scaler.pkl')

    # Fallback to current working directory 'models/' if __file__ isn't set nicely by Streamlit
    if not os.path.exists(model_path):
        model_path = os.path.join('models', 'model.pkl')
        scaler_path = os.path.join('models', 'scaler.pkl')

    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
        
    input_features = [age, sex, cp, trtbps, chol, fbs, restecg, thalachh, exng, oldpeak, slp, ca, thall]
    scaled_input = scaler.transform(np.array(input_features).reshape(1, -1))
    
    prediction = model.predict(scaled_input)[0]
    prob = np.max(model.predict_proba(scaled_input)[0])
    
    if prediction == 1:
        st.markdown("<div class='prediction-box risk-high'>🚨 HIGH RISK: The model indicates a higher chance of heart attack.</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='prediction-box risk-low'>✅ LOW RISK: The model indicates a lower chance of heart attack.</div>", unsafe_allow_html=True)
    
    st.info(f"Confidence Level: **{prob * 100:.1f}%**")
