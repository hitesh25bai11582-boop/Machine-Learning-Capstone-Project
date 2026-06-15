import streamlit as st
import numpy as np
import json
import os

# Set page config
st.set_page_config(page_title="Football Score Predictor", page_icon="⚽", layout="centered")

st.title("⚽ Live Football Score Predictor")
st.markdown("""
**Author:** Hitesh Katariya

Welcome to my Capstone Project Deployment Demo!  
I built this application using a custom **NumPy Linear Regression** model that I trained from scratch on the real **International Football Results** dataset. It predicts the home team's final score based on a few inputs.
""")

st.divider()

# Load model weights
model_path = 'model_weights.json'

if not os.path.exists(model_path):
    st.error("Model weights not found! I need to run the Jupyter Notebook first to generate 'model_weights.json'.")
else:
    with open(model_path, 'r') as f:
        model_data = json.load(f)
        
    weights = np.array(model_data['weights'])
    bias = model_data['bias']
    scaler_mean = np.array(model_data['scaler_mean'])
    scaler_std = np.array(model_data['scaler_std'])
    
    st.subheader("Match Configuration")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Home Team Settings**")
        home_strength = st.slider(
            "Historical Avg Goals (Home)", 
            min_value=0.0, max_value=5.0, value=1.5, step=0.1,
            help="The average number of goals the home team usually scores at home."
        )
        
    with col2:
        st.markdown("**Away Team Settings**")
        away_strength = st.slider(
            "Historical Avg Goals (Away)", 
            min_value=0.0, max_value=5.0, value=1.0, step=0.1,
            help="The average number of goals the away team usually scores away."
        )
        
    st.markdown("**Match Context**")
    col3, col4 = st.columns(2)
    with col3:
        is_neutral = st.radio("Is it a Neutral Venue?", options=["No", "Yes"])
        is_neutral_val = 1 if is_neutral == "Yes" else 0
        
    with col4:
        is_important = st.radio("Is it a Major Tournament?", options=["No", "Yes"], help="Like a World Cup or Euro match")
        is_important_val = 1 if is_important == "Yes" else 0
        
    st.divider()
    
    if st.button("Predict Score!", type="primary", use_container_width=True):
        # Prepare input features
        X_input = np.array([home_strength, away_strength, is_neutral_val, is_important_val])
        
        # Scale input
        X_scaled = (X_input - scaler_mean) / scaler_std
        
        # Predict
        predicted_score_raw = np.dot(X_scaled, weights) + bias
        predicted_score = max(0, predicted_score_raw) # Can't score negative goals
        
        st.success(f"### 🎯 Predicted Home Score: {predicted_score:.2f} goals")
        st.info(f"*Raw regression output: {predicted_score_raw:.3f}*")
        
        st.markdown("### Underlying Math (From Scratch)")
        st.latex(r"y = \sum_{i=1}^{n} (w_i \cdot x_i) + b")
        st.markdown(f"**Calculated Weights:** `{[round(w, 3) for w in weights]}`")
        st.markdown(f"**Calculated Bias:** `{bias:.3f}`")
        st.markdown("These coefficients show how much each scaled feature impacts the final predicted score in my model.")

st.markdown("---")
st.caption("Machine Learning Capstone Project | Built by Hitesh Katariya")
