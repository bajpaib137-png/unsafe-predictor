import streamlit as st
import pickle
import numpy as np

with open('unsafe_predictor.pkl', 'rb') as f:
    model = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

st.set_page_config(page_title="Workplace Decision Risk Predictor", layout="centered")

st.title("Workplace Decision Risk Predictor")
st.write("This tool predicts unsafe decision-making tendency based on psychological profile.")
st.write("Trained on n=97 respondents using 5-fold cross-validation.")
st.divider()

st.subheader("Enter psychological scores")

col1, col2 = st.columns(2)

with col1:
    imp = st.slider(
        "Impulsivity (BIS-11 total score)",
        min_value=30, max_value=120, value=72,
        help="BIS-11 range: 30–120. Higher = more impulsive."
    )
    stress = st.slider(
        "Perceived Stress (PSS-10 total score)",
        min_value=0, max_value=40, value=19,
        help="PSS-10 range: 0–40. Higher = more stressed."
    )
    oc = st.slider(
        "Overconfidence gap (%)",
        min_value=-40, max_value=60, value=17,
        help="Mean confidence minus accuracy. Positive = overconfident."
    )

with col2:
    rp = st.slider(
        "Risk perception (scenario average)",
        min_value=1.0, max_value=5.0, value=2.4, step=0.1,
        help="Average risk rating across scenarios. Higher = perceives more risk."
    )
    jt = st.selectbox(
        "Job type",
        options=["Clerical / Office", "Manufacturing / Production"],
        help="Job environment the respondent identifies with."
    )
    jt_val = 0 if "Clerical" in jt else 1

st.divider()

if st.button("Predict decision risk pattern", type="primary"):
    input_data = scaler.transform([[imp, stress, oc, rp, jt_val]])
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    prob_unsafe = probability[1] * 100
    prob_safe   = probability[0] * 100

    st.subheader("Prediction Result")

    col3, col4 = st.columns(2)
    with col3:
        if prediction == 1:
            st.error(f"Higher unsafe decision tendency")
        else:
            st.success(f"Lower unsafe decision tendency")

    with col4:
        st.metric("Probability of unsafe pattern", f"{prob_unsafe:.1f}%")
        st.metric("Probability of safe pattern",   f"{prob_safe:.1f}%")

    st.divider()
    st.subheader("Profile breakdown")

    factors = {
        "Impulsivity": (imp - 30) / 90,
        "Stress": stress / 40,
        "Overconfidence": (oc + 40) / 100,
        "Low risk perception": 1 - (rp - 1) / 4,
    }

    for factor, level in factors.items():
        level_clamped = max(0.0, min(1.0, level))
        if level_clamped > 0.66:
            st.warning(f"{factor}: High")
        elif level_clamped > 0.33:
            st.info(f"{factor}: Moderate")
        else:
            st.success(f"{factor}: Low")

    st.divider()
    st.caption(
        "This tool is a research instrument built on scenario-based survey data (n=97). "
        "It predicts decision-making tendency, not actual workplace behaviour. "
        "Not intended for clinical or HR evaluation purposes."
    )
