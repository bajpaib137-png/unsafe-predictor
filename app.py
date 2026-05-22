import streamlit as st
import pickle
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Unsafe Behaviour Predictor",
    page_icon="⚠️",
    layout="wide"
)

# ── Custom CSS for nicer UI ──────────────────────────────────
st.markdown("""
<style>
    .block-container { padding-top: 2rem; }
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.5rem;
    }
    .result-safe {
        background: #e1f5ee;
        border: 1px solid #5dcaa5;
        border-radius: 10px;
        padding: 1.2rem;
        color: #0f6e56;
    }
    .result-unsafe {
        background: #fcebeb;
        border: 1px solid #f09595;
        border-radius: 10px;
        padding: 1.2rem;
        color: #a32d2d;
    }
</style>
""", unsafe_allow_html=True)

# ── Load model & scaler ──────────────────────────────────────
@st.cache_resource
def load_model():
    with open("unsafe_predictor.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

model, scaler = load_model()

# ── Header ───────────────────────────────────────────────────
st.title("⚠️ Unsafe Behaviour Predictor")
st.caption("Logistic regression model · 5 features · Threshold: unsafe_total > 3")

# ── Model metrics row ────────────────────────────────────────
m1, m2, m3, m4 = st.columns(4)
m1.metric("Test Accuracy", "60%")
m2.metric("CV F1 Score",   "0.544")
m3.metric("Test AUC",      "0.606")
m4.metric("Training Size", "77")

st.divider()

# ── Main layout: inputs (left) | charts (right) ──────────────
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.subheader("Worker Profile")

    impulsivity     = st.slider("⚡ Impulsivity",      1, 10, 5)
    stress          = st.slider("😟 Stress",           1, 10, 5)
    overconfidence  = st.slider("⭐ Overconfidence",   1, 10, 5)
    risk_perception = st.slider("👁️ Risk Perception",  1, 10, 5)
    job_type        = st.radio(
        "💼 Job Type",
        options=[0, 1],
        format_func=lambda x: "Low Risk (0)" if x == 0 else "High Risk (1)",
        horizontal=True
    )

    if st.button("Run Prediction ▶", type="primary", use_container_width=True):
        input_data   = np.array([[impulsivity, stress, overconfidence,
                                   risk_perception, job_type]])
        input_scaled = scaler.transform(input_data)
        prediction   = model.predict(input_scaled)[0]
        probability  = model.predict_proba(input_scaled)[0][1]

        st.session_state["prediction"]  = prediction
        st.session_state["probability"] = probability

    if "prediction" in st.session_state:
        pred = st.session_state["prediction"]
        prob = st.session_state["probability"]

        if pred == 1:
            st.markdown(f"""
            <div class="result-unsafe">
                <strong>🔴 Likely UNSAFE behaviour</strong><br>
                Probability of unsafe behaviour: <strong>{prob:.1%}</strong>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-safe">
                <strong>🟢 Likely SAFE behaviour</strong><br>
                Probability of unsafe behaviour: <strong>{prob:.1%}</strong>
            </div>
            """, unsafe_allow_html=True)

with col_right:
    st.subheader("Feature Importance")

    features = ["risk_perception", "stress", "impulsivity",
                 "job_type", "overconfidence"]
    coefs    = [0.318, 0.250, -0.200, 0.181, -0.057]
    colors   = ["#D85A30" if c > 0 else "#1D9E75" for c in coefs]

    fig = go.Figure(go.Bar(
        x=coefs,
        y=features,
        orientation="h",
        marker_color=colors,
        text=[f"{c:+.3f}" for c in coefs],
        textposition="outside"
    ))
    fig.update_layout(
        xaxis_title="Coefficient",
        height=280,
        margin=dict(l=0, r=40, t=10, b=40),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(zeroline=True, zerolinecolor="#ccc")
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Confusion Matrix")

    cm_data = [[5, 4], [4, 7]]
    cm_labels = [["TN: 5", "FP: 4"], ["FN: 4", "TP: 7"]]
    cm_colors = [["#E1F5EE", "#FCEBEB"], ["#FCEBEB", "#E1F5EE"]]

    cm_fig = go.Figure(go.Heatmap(
        z=cm_data,
        x=["Predicted Safe", "Predicted Unsafe"],
        y=["Actual Safe", "Actual Unsafe"],
        text=cm_labels,
        texttemplate="%{text}",
        colorscale=[[0, "#E1F5EE"], [1, "#5DCAA5"]],
        showscale=False
    ))
    cm_fig.update_layout(
        height=220,
        margin=dict(l=0, r=0, t=10, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(cm_fig, use_container_width=True)
