"""
app.py
======
Streamlit web interface for the Sleep Health & Lifestyle AI Classifier.
Loads the trained Scikit-Learn Random Forest pipeline ('lifestyle_model.pkl')
and provides interactive controls and one-click presets for testing predictions.
"""

import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Sleep Health & Lifestyle AI Classifier",
    page_icon="🌙",
    layout="wide",
)

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "lifestyle_model.pkl"
)

OCCUPATIONS = [
    "Accountant",
    "Doctor",
    "Engineer",
    "Lawyer",
    "Manager",
    "Nurse",
    "Sales Representative",
    "Salesperson",
    "Scientist",
    "Software Engineer",
    "Teacher",
]

GENDERS = ["Male", "Female"]

FEATURE_COLUMNS = [
    "Gender",
    "Age",
    "Occupation",
    "Sleep Duration",
    "Quality of Sleep",
    "Physical Activity Level",
    "Stress Level",
    "Heart Rate",
    "Daily Steps",
    "Systolic_BP",
    "Diastolic_BP",
]

PRESETS = {
    "Healthy Profile": {
        "Gender": "Female",
        "Age": 34,
        "Occupation": "Engineer",
        "Sleep Duration": 7.8,
        "Quality of Sleep": 8,
        "Physical Activity Level": 75,
        "Stress Level": 4,
        "Heart Rate": 68,
        "Daily Steps": 8500,
        "Systolic_BP": 118,
        "Diastolic_BP": 78,
    },
    "Unhealthy Profile": {
        "Gender": "Male",
        "Age": 29,
        "Occupation": "Sales Representative",
        "Sleep Duration": 5.8,
        "Quality of Sleep": 4,
        "Physical Activity Level": 30,
        "Stress Level": 8,
        "Heart Rate": 86,
        "Daily Steps": 3000,
        "Systolic_BP": 140,
        "Diastolic_BP": 90,
    },
    "Borderline Profile": {
        "Gender": "Male",
        "Age": 32,
        "Occupation": "Teacher",
        "Sleep Duration": 6.9,
        "Quality of Sleep": 7,
        "Physical Activity Level": 60,
        "Stress Level": 5,
        "Heart Rate": 72,
        "Daily Steps": 6000,
        "Systolic_BP": 125,
        "Diastolic_BP": 82,
    },
}


@st.cache_resource
def load_model():
    """Loads and caches the trained scikit-learn pipeline."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at '{MODEL_PATH}'. Please run train_model.py first."
        )
    return joblib.load(MODEL_PATH)


def init_session_state():
    """Initializes widget defaults in session state."""
    defaults = PRESETS["Healthy Profile"]
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val
    if "show_result" not in st.session_state:
        st.session_state["show_result"] = False


def apply_preset(preset_name: str):
    """Callback to populate all feature controls from a preset and trigger prediction."""
    preset = PRESETS[preset_name]
    for key, val in preset.items():
        st.session_state[key] = val
    st.session_state["show_result"] = True
    st.session_state["active_preset"] = preset_name


def build_input_dataframe() -> pd.DataFrame:
    """Constructs a single-row DataFrame matching the exact training schema."""
    row = {
        "Gender": str(st.session_state["Gender"]),
        "Age": int(st.session_state["Age"]),
        "Occupation": str(st.session_state["Occupation"]),
        "Sleep Duration": float(st.session_state["Sleep Duration"]),
        "Quality of Sleep": int(st.session_state["Quality of Sleep"]),
        "Physical Activity Level": int(st.session_state["Physical Activity Level"]),
        "Stress Level": int(st.session_state["Stress Level"]),
        "Heart Rate": int(st.session_state["Heart Rate"]),
        "Daily Steps": int(st.session_state["Daily Steps"]),
        "Systolic_BP": int(st.session_state["Systolic_BP"]),
        "Diastolic_BP": int(st.session_state["Diastolic_BP"]),
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def main():
    init_session_state()

    try:
        model = load_model()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    st.title("🌙 Sleep Health & Lifestyle AI Classifier")
    st.markdown(
        "Predict whether a lifestyle profile is **Healthy** or **Unhealthy** using a "
        "trained Scikit-Learn Random Forest pipeline (`lifestyle_model.pkl`)."
    )

    # Quick-test preset buttons
    st.subheader("Quick-Test Presets")
    preset_cols = st.columns(3)
    with preset_cols[0]:
        st.button(
            "✅ Healthy Profile",
            use_container_width=True,
            on_click=apply_preset,
            args=("Healthy Profile",),
        )
    with preset_cols[1]:
        st.button(
            "⚠️ Unhealthy Profile",
            use_container_width=True,
            on_click=apply_preset,
            args=("Unhealthy Profile",),
        )
    with preset_cols[2]:
        st.button(
            "⚖️ Borderline Profile",
            use_container_width=True,
            on_click=apply_preset,
            args=("Borderline Profile",),
        )

    st.divider()

    # Input controls organized into clear sections
    st.subheader("Lifestyle & Biometric Inputs")
    col_demo, col_sleep, col_vitals = st.columns(3)

    with col_demo:
        st.markdown("**Demographics**")
        st.selectbox("Gender", options=GENDERS, key="Gender")
        st.number_input("Age (years)", min_value=18, max_value=100, step=1, key="Age")
        st.selectbox("Occupation", options=OCCUPATIONS, key="Occupation")

    with col_sleep:
        st.markdown("**Sleep & Activity**")
        st.slider(
            "Sleep Duration (hours)",
            min_value=4.0,
            max_value=10.0,
            step=0.1,
            key="Sleep Duration",
        )
        st.slider(
            "Quality of Sleep (1–10)",
            min_value=1,
            max_value=10,
            step=1,
            key="Quality of Sleep",
        )
        st.slider(
            "Physical Activity Level (min/day)",
            min_value=0,
            max_value=120,
            step=5,
            key="Physical Activity Level",
        )
        st.slider(
            "Stress Level (1–10)",
            min_value=1,
            max_value=10,
            step=1,
            key="Stress Level",
        )

    with col_vitals:
        st.markdown("**Biometrics & Vitals**")
        st.number_input(
            "Heart Rate (bpm)", min_value=40, max_value=150, step=1, key="Heart Rate"
        )
        st.number_input(
            "Daily Steps", min_value=0, max_value=30000, step=100, key="Daily Steps"
        )
        st.number_input(
            "Systolic BP (mmHg)",
            min_value=80,
            max_value=200,
            step=1,
            key="Systolic_BP",
        )
        st.number_input(
            "Diastolic BP (mmHg)",
            min_value=50,
            max_value=130,
            step=1,
            key="Diastolic_BP",
        )

    predict_clicked = st.button(
        "🔍 Predict Lifestyle", type="primary", use_container_width=True
    )
    if predict_clicked:
        st.session_state["show_result"] = True
        st.session_state["active_preset"] = None

    if st.session_state.get("show_result"):
        input_df = build_input_dataframe()
        prediction = int(model.predict(input_df)[0])
        probabilities = model.predict_proba(input_df)[0]

        prob_unhealthy = float(probabilities[0])
        prob_healthy = float(probabilities[1])
        confidence = float(probabilities[prediction]) * 100.0

        st.divider()
        st.subheader("Prediction Result")

        if st.session_state.get("active_preset"):
            st.caption(f"Preset loaded: {st.session_state['active_preset']}")

        res_col1, res_col2, res_col3 = st.columns([2, 1, 1])
        with res_col1:
            if prediction == 1:
                st.success("✅ **Healthy Lifestyle** (Class 1)")
            else:
                st.error("⚠️ **Unhealthy Lifestyle** (Class 0)")
        with res_col2:
            st.metric("Confidence", f"{confidence:.2f}%")
        with res_col3:
            st.metric("P(Healthy) / P(Unhealthy)", f"{prob_healthy*100:.1f}% / {prob_unhealthy*100:.1f}%")

        st.progress(prob_healthy, text=f"Healthy Lifestyle Probability: {prob_healthy*100:.1f}%")

        st.markdown("**Key Lifestyle Inputs Summary**")
        summary_cols = st.columns(5)
        summary_cols[0].metric("Sleep Duration", f"{input_df['Sleep Duration'].iloc[0]:.1f} hrs")
        summary_cols[1].metric("Sleep Quality", f"{input_df['Quality of Sleep'].iloc[0]} / 10")
        summary_cols[2].metric("Activity", f"{input_df['Physical Activity Level'].iloc[0]} min")
        summary_cols[3].metric("Stress Level", f"{input_df['Stress Level'].iloc[0]} / 10")
        summary_cols[4].metric(
            "Blood Pressure",
            f"{input_df['Systolic_BP'].iloc[0]}/{input_df['Diastolic_BP'].iloc[0]} mmHg",
        )

        with st.expander("View Full Input DataFrame"):
            st.dataframe(input_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
