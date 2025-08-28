import streamlit as st
import pandas as pd
import joblib
import os
from PIL import Image

# -------------------------------
# 1️⃣ Load model safely
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "Finall_model.pkl")
MODEL_PATH = os.path.normpath(MODEL_PATH)

try:
    pipeline = joblib.load(MODEL_PATH)
except FileNotFoundError:
    st.error(f"Model file not found at: {MODEL_PATH}")
    st.stop()

# -------------------------------
# 2️⃣ Set page config
st.set_page_config(
    page_title="❤️ Heart Disease Prediction",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------
# 3️⃣ Sidebar greeting & input
st.sidebar.header("Welcome!")
name = st.sidebar.text_input("Enter your name", "")
if name:
    st.sidebar.write(f"Hi, {name}! 👋 Welcome to the Heart Disease Predictor.")

st.sidebar.header("Input Your Health Data")

def user_input_features():
    age = st.sidebar.number_input("Age", min_value=1, max_value=120, value=50)
    sex = st.sidebar.selectbox("Sex", ["male", "female"])
    cp = st.sidebar.selectbox("Chest Pain Type (cp)", [0,1,2,3])
    trestbps = st.sidebar.number_input("Resting Blood Pressure (trestbps)", min_value=50, max_value=250, value=120)
    chol = st.sidebar.number_input("Serum Cholesterol (chol)", min_value=100, max_value=600, value=200)
    fbs = st.sidebar.selectbox("Fasting Blood Sugar > 120 mg/dl", [0,1])
    restecg = st.sidebar.selectbox("Resting ECG results (restecg)", [0,1,2])
    thalach = st.sidebar.number_input("Max Heart Rate Achieved (thalach)", min_value=60, max_value=250, value=150)
    exang = st.sidebar.selectbox("Exercise Induced Angina (exang)", [0,1])
    oldpeak = st.sidebar.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, step=0.1, value=1.0)
    slope = st.sidebar.selectbox("Slope of ST segment (slope)", [0,1,2])
    ca = st.sidebar.selectbox("Number of major vessels colored by fluoroscopy (ca)", [0,1,2,3,4])
    thal = st.sidebar.selectbox("Thalassemia (thal)", [1,2,3])
    
    data = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

# -------------------------------
# 4️⃣ Layout columns
left_col, right_col = st.columns([2, 1])

with left_col:
    st.write("Click the ❓ button to Predict heart disease:")

    # Centered big ❓ button with hover tooltip
    btn_col1, btn_col2, btn_col3 = st.columns([1,1,1])
    with btn_col2:  # middle
        clicked = st.button("❓", help="Predict")  # ❓ is the button

    if clicked:
        prediction = pipeline.predict(input_df)[0]
        prediction_proba = pipeline.predict_proba(input_df)[0][1]

        # Prediction result
        if prediction == 1:
            st.markdown(f"""
            <div style="background-color:#ff4c4c;padding:15px;border-radius:10px;color:white;">
            ⚠️ **High risk of heart disease** ({prediction_proba*100:.2f}%)
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="background-color:#4CAF50;padding:15px;border-radius:10px;color:white;">
            ✅ **Low risk of heart disease** ({prediction_proba*100:.2f}%)
            </div>
            """, unsafe_allow_html=True)

        # Progress bar
        st.progress(int(prediction_proba*100))

        # Advice box
        def get_advice(prob):
            if prob < 0.2:
                return "💚 Your heart looks healthy! Maintain a balanced diet and regular exercise."
            elif prob < 0.4:
                return "💛 Mild risk detected. Consider regular check-ups and healthy lifestyle."
            elif prob < 0.6:
                return "🟠 Moderate risk. Consult a doctor and monitor your blood pressure & cholesterol."
            elif prob < 0.8:
                return "🔴 High risk. Please see a cardiologist soon and follow medical advice."
            else:
                return "⚠️ Very high risk! Immediate medical attention is recommended."

        st.markdown(f"""
        <div style="background-color:#f0f0f0;padding:15px;border-radius:10px;color:black;">
        <b>Personalized Advice:</b> {get_advice(prediction_proba)}
        </div>
        """, unsafe_allow_html=True)

with right_col:
    # Related image
    IMG_PATH = os.path.join(BASE_DIR, "..", "images", "heart.jpg")
    IMG_PATH = os.path.normpath(IMG_PATH)

    try:
        image = Image.open(IMG_PATH)
        st.image(image, caption="Heart Health Awareness", use_container_width=True)
    except FileNotFoundError:
        st.info("Place a heart-related image in ../images/ folder named 'heart.jpg' to see it.")

   