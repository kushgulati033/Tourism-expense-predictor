import streamlit as st
import pandas as pd
import numpy as np
import pickle

# -----------------------------
# Custom CSS for better design
# -----------------------------

# st.markdown("""
#     <style>

#     /* Page Background */
#     body {
#         background: #e8f0fe !important;   /* Soft Blue Background */
#     }

#     /* Main Title */
#     .main-title {
#         text-align: center;
#         color: #1e3a8a;
#         font-size: 46px;
#         font-weight: 900;
#         margin-bottom: 12px;
#         letter-spacing: 1.2px;
#         text-shadow: 0px 2px 4px rgba(0, 0, 0, 0.15);
#     }

#     /* Sub Title */
#     .sub-title {
#         text-align: center;
#         color: #3b82f6;
#         font-size: 22px;
#         margin-bottom: 35px;
#         font-weight: 500;
#     }

#     /* Card Style */
#     .card {
#         background: #ffffff;
#         padding: 30px 25px;
#         border-radius: 20px;
#         box-shadow: 0px 6px 20px rgba(0, 0, 0, 0.12);
#         margin-bottom: 25px;
#         transition: all 0.3s ease;
#         border: 1px solid #dbeafe;
#     }

#     /* Hover Animation */
#     .card:hover {
#         transform: translateY(-6px);
#         box-shadow: 0px 12px 30px rgba(0,0,0,0.18);
#     }

#     /* Prediction Box */
#     .predict-box {
#         background: linear-gradient(135deg, #3b82f6, #1e40af);
#         padding: 20px;
#         border-radius: 16px;
#         font-size: 28px;
#         font-weight: 800;
#         color: blue;
#         text-align: center;
#         margin-top: 30px;
#         border: 2px solid rgba(255, 255, 255, 0.3);
#         box-shadow: 0px 6px 18px rgba(30, 64, 175, 0.4);
#     }

#     </style>
# """, unsafe_allow_html=True)
st.markdown("""
    <style>

    /* Page Background */
    body {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    }

    /* Main Title */
    .main-title {
        text-align: center;
        color: #ffffff;
        font-size: 46px;
        font-weight: 900;
        margin-bottom: 12px;
        letter-spacing: 1.2px;
        text-shadow: 0px 4px 8px rgba(0, 0, 0, 0.3);
    }

    /* Sub Title */
    .sub-title {
        text-align: center;
        color: #f0e7ff;
        font-size: 22px;
        margin-bottom: 35px;
        font-weight: 500;
    }

    /* Card Style */
    .card {
        background: rgba(255, 255, 255, 0.95);
        padding: 30px 25px;
        border-radius: 20px;
        box-shadow: 0px 8px 25px rgba(0, 0, 0, 0.2);
        margin-bottom: 25px;
        transition: all 0.3s ease;
        border: 1px solid rgba(255, 255, 255, 0.4);
        backdrop-filter: blur(10px);
    }

    /* Hover Animation */
    .card:hover {
        transform: translateY(-8px);
        box-shadow: 0px 15px 35px rgba(0,0,0,0.25);
    }

    /* Prediction Box */
    .predict-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 20px;
        border-radius: 16px;
        font-size: 28px;
        font-weight: 800;
        color: #ffffff;
        text-align: center;
        margin-top: 30px;
        border: 2px solid rgba(255, 255, 255, 0.3);
        box-shadow: 0px 8px 20px rgba(245, 87, 108, 0.4);
    }

    /* Button Styling */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: 700;
        font-size: 18px;
        padding: 12px 40px;
        border-radius: 12px;
        border: none;
        box-shadow: 0px 6px 15px rgba(102, 126, 234, 0.4);
        transition: all 0.3s ease;
    }

    .stButton>button:hover {
        transform: translateY(-3px);
        box-shadow: 0px 10px 25px rgba(102, 126, 234, 0.5);
    }

    /* Input Fields */
    .stNumberInput>div>div>input,
    .stSelectbox>div>div>select {
        border-radius: 10px;
        border: 2px solid #e0e0e0;
        padding: 10px;
        font-size: 16px;
    }

    </style>
""", unsafe_allow_html=True)


# -----------------------------
# Load model, scaler, poly, cols
# -----------------------------
with open("linear_model.pkl", "rb") as f:
    saved_data = pickle.load(f)

model = saved_data["model"]
scaler = saved_data["scaler"]
poly = saved_data["poly"]
columns = saved_data["columns"]  # saved training columns


# -----------------------------
# Page Header
# -----------------------------
st.markdown("<div class='main-title'>Trip Budget Predictor 💼🌍</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Predict your estimated total trip cost using ML</div>", unsafe_allow_html=True)


# -----------------------------
# Input Card Layout
# -----------------------------
with st.container():
    st.markdown("<div class='card'>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Your Age", min_value=10, max_value=100, value=20)
        gender = st.selectbox("Gender", ["Male", "Female"])
        current_status = st.selectbox("Current Status", ["Student", "Working", "Other"])

    with col2:
        monthly_budget = st.number_input("Monthly Budget (₹)", value=2000)
        trip_type = st.selectbox("Trip Type", ["Friends trip", "Family trip", "Solo"])
        mode_of_travel = st.selectbox("Mode of Travel", ["Bus", "Train", "Car", "Bike", "Other"])

    days_trip = st.number_input("Number of Days", min_value=1, max_value=30, value=5)

    st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------
# Prepare Input
# -----------------------------
# ----------------------------------------------------
# BUILD EXACT DATAFRAME MATCHING TRAINING FEATURE SPACE
# ----------------------------------------------------
input_df = pd.DataFrame([{
    "Age": age,
    "Gender": gender,
    "Current Status": current_status,
    "Monthly Budget": monthly_budget,
    "Trip Type": trip_type,
    "Mode of Travel": mode_of_travel,
    "Days Trip": days_trip
}])

# Convert to dummy columns like training
input_df = pd.get_dummies(input_df)

# Add any missing columns
for col in columns:
    if col not in input_df.columns:
        input_df[col] = 0

# Remove extra columns the model never saw
input_df = input_df[columns]

# Apply scaler → poly → predict
input_scaled = scaler.transform(input_df)
input_poly = poly.transform(input_scaled)



# -----------------------------
# Prediction Button
# -----------------------------
st.markdown("<br>", unsafe_allow_html=True)
if st.button("Predict Trip Budget 💰", use_container_width=True):
    pred = model.predict(input_poly)[0]

    st.markdown(
        f"<div class='predict-box'>Estimated Trip Budget: ₹{pred:,.2f}</div>",
        unsafe_allow_html=True
    )
