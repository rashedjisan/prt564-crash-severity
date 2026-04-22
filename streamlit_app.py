"""
SA Road Crash Severity Predictor — Streamlit Dashboard
Group ECP (G13) · PRT564 Assessment 2


"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="SA Crash Severity Predictor",
    page_icon="🚗",
    layout="wide"
)

# Custom CSS for cleaner look
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #23395B;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1rem;
        color: #64748B;
        font-style: italic;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        margin: 1rem 0;
    }
    .stSelectbox label, .stSlider label {
        font-weight: 600;
        color: #23395B;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# HEADER
# ============================================================
st.markdown('<p class="main-header">🚗 SA Road Crash Severity Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Group ECP (G13) · Gradient Boosting model trained on 5 years of data.gov.au crash data</p>', unsafe_allow_html=True)

# ============================================================
# LOAD MODEL
# ============================================================
@st.cache_resource
def load_model():
    """Load the trained pipeline (preprocessor + Gradient Boosting model)."""
    model_path = 'best_model.joblib'
    if not os.path.exists(model_path):
        st.error(f"Model file not found at {model_path}. Please ensure best_model.joblib is in the same folder as this script.")
        st.stop()
    return joblib.load(model_path)

model = load_model()

# ============================================================
# SIDEBAR — ABOUT + MODEL INFO
# ============================================================
with st.sidebar:
    st.header("About")
    st.write(
        "This app predicts the severity score of a potential road crash in "
        "South Australia based on crash conditions. Built for the SA Department "
        "for Infrastructure & Transport (DIT) to support emergency-response triage "
        "and infrastructure planning."
    )

    st.markdown("---")
    st.header("Model performance")
    col_m1, col_m2 = st.columns(2)
    col_m1.metric("RMSE", "2.155")
    col_m2.metric("R²", "0.137")
    st.caption("10-fold cross-validation on 19,471 injury crashes")

    st.markdown("---")
    st.header("Severity score guide")
    st.markdown("""
    - **0 – 2** · Minor injury expected
    - **2 – 5** · Serious injury likely
    - **5 – 10** · Multiple serious injuries
    - **10+** · Fatality possible
    """)

    st.markdown("---")
    st.caption("Formula: 10×fatal + 4×serious + 1×minor")

# ============================================================
# MAIN FORM
# ============================================================
st.markdown("### Enter crash conditions")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Crash details**")
    crash_type = st.selectbox(
        "Crash type",
        ['Head On', 'Rear End', 'Right Angle', 'Right Turn', 'Side Swipe',
         'Hit Pedestrian', 'Hit Fixed Object', 'Hit Parked Vehicle',
         'Roll Over', 'Hit Animal', 'Hit Object on Road',
         'Left Road - Out of Control', 'Other']
    )
    n_units = st.slider("Number of vehicles involved", 1, 6, 2)
    area_speed = st.selectbox("Posted speed limit (km/h)", [40, 50, 60, 70, 80, 90, 100, 110], index=2)

with col2:
    st.markdown("**Road & environment**")
    weather = st.selectbox("Weather", ['Not Raining', 'Raining', 'Unknown'])
    daynight = st.selectbox("Lighting", ['Daylight', 'Night'])
    road_surface = st.selectbox("Road surface", ['Sealed', 'Unsealed', 'Unknown'])
    moisture = st.selectbox("Moisture condition", ['Dry', 'Wet', 'Unknown'])

with col3:
    st.markdown("**Location & time**")
    position_type = st.selectbox(
        "Position type",
        ['Not Divided', 'T-Junction', 'Cross Road', 'Divided Road',
         'Freeway', 'Pedestrian Crossing', 'Multiple', 'Other']
    )
    horizontal_align = st.selectbox(
        "Horizontal alignment",
        ['STRAIGHT', 'CURVED, VIEW OPEN', 'CURVED, VIEW OBSCURED', 'Unknown']
    )
    hour = st.slider("Hour of day (0-23)", 0, 23, 14)
    is_weekend = st.checkbox("Weekend?")

# Impairment flags
st.markdown("**Impairment**")
col_i1, col_i2 = st.columns(2)
dui = col_i1.checkbox("DUI involved")
drugs = col_i2.checkbox("Drugs involved")

# ============================================================
# PREDICTION
# ============================================================
st.markdown("---")

if st.button("🔮 Predict severity", type="primary", use_container_width=True):

    # Build the feature row — MUST match the training columns exactly
    # Determine time-of-day band
    if hour <= 5:
        tod_band = 'LateNight'
    elif hour <= 9:
        tod_band = 'AMPeak'
    elif hour <= 15:
        tod_band = 'MidDay'
    elif hour <= 18:
        tod_band = 'PMPeak'
    elif hour <= 21:
        tod_band = 'Evening'
    else:
        tod_band = 'Night'

    # Build the input row
    input_data = pd.DataFrame([{
        'Crash Type': crash_type,
        'Weather Cond': weather,
        'DayNight': daynight,
        'Road Surface': road_surface,
        'Moisture Cond': moisture,
        'Position Type': position_type,
        'Horizontal Align': horizontal_align,
        'Vertical Align': 'Level',   # default, low-impact feature
        'Traffic Ctrls': 'No Control',
        'tod_band': tod_band,
        'Area Speed': area_speed,
        'n_units': n_units,
        'dui_flag': 1 if dui else 0,
        'drugs_flag': 1 if drugs else 0,
        'hour': hour,
        'is_weekend': 1 if is_weekend else 0,
        'any_heavy': 0,
        'any_motorcycle': 0,
        'Month': 6,  # mid-year default
    }])

    # Predict
    try:
        prediction = model.predict(input_data)[0]
        prediction = max(0, prediction)  # sanity clip

        # Determine risk tier
        if prediction < 2:
            tier = "LOW RISK"
            color = "#10B981"
            emoji = "🟢"
            description = "Minor injury likely. Standard emergency response."
        elif prediction < 5:
            tier = "MODERATE RISK"
            color = "#F59E0B"
            emoji = "🟡"
            description = "Serious injury possible. Priority emergency response."
        elif prediction < 10:
            tier = "HIGH RISK"
            color = "#EF4444"
            emoji = "🟠"
            description = "Multiple serious injuries likely. Full emergency response."
        else:
            tier = "CRITICAL RISK"
            color = "#B85042"
            emoji = "🔴"
            description = "Fatal outcome probable. Immediate highest-priority response."

        # Display prediction
        st.markdown(f"""
        <div class="prediction-box" style="background-color: {color}; color: white;">
            <div style="font-size: 0.9rem; opacity: 0.9;">PREDICTED SEVERITY SCORE</div>
            <div style="font-size: 5rem; font-weight: bold; line-height: 1;">{prediction:.1f}</div>
            <div style="font-size: 1.5rem; margin-top: 0.5rem;">{emoji} {tier}</div>
            <div style="font-size: 1rem; margin-top: 0.5rem; opacity: 0.9;">{description}</div>
        </div>
        """, unsafe_allow_html=True)

        # Risk factor summary
        st.markdown("### Risk factors in this scenario")
        risk_factors = []
        if crash_type == 'Head On':
            risk_factors.append("• **Head-on collision** — 4.3× higher severity than rear-end (physics of relative impact velocity)")
        if area_speed >= 80:
            risk_factors.append(f"• **High speed zone ({area_speed} km/h)** — posted speed is the single biggest predictor (27% model importance)")
        if dui:
            risk_factors.append("• **DUI involvement** — impaired reaction times amplify severity")
        if drugs:
            risk_factors.append("• **Drugs involvement** — strong predictor of severe outcomes")
        if daynight == 'Night':
            risk_factors.append("• **Night-time** — reduced visibility increases severity")
        if moisture == 'Wet':
            risk_factors.append("• **Wet road** — reduced traction and longer stopping distance")
        if is_weekend and hour <= 5:
            risk_factors.append("• **Late-night weekend** — highest-risk temporal regime (fatigue + alcohol)")
        if n_units >= 3:
            risk_factors.append(f"• **Multi-vehicle crash ({n_units} units)** — compound injuries across parties")

        if risk_factors:
            for factor in risk_factors:
                st.markdown(factor)
        else:
            st.info("Relatively low-risk combination of conditions for an injury crash.")

        # Model info footer
        st.markdown("---")
        st.caption(f"Model: Gradient Boosting · Trained on 19,471 SA injury crashes (2020-2024) · Hold-out R² = 0.128")

    except Exception as e:
        st.error(f"Prediction error: {e}")
        st.write("Please check that all input values are valid.")

# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #64748B; font-size: 0.85rem;'>
PRT564 Assessment 2 · Group ECP · Charles Darwin University<br>
Data: SA Department for Infrastructure & Transport · data.gov.au
</div>
""", unsafe_allow_html=True)
