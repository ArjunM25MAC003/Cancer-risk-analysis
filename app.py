"""
Cancer Risk Level Predictor -- Streamlit app

Loads the model bundle saved by the notebook (cancer_risk_model.joblib) and
serves a simple form: fill in the patient's details, get back a predicted
risk tier (Low / Medium / High) with a probability breakdown.

Run locally:
    streamlit run app.py

Run on a server (e.g. the EC2 box in README.md):
    streamlit run app.py --server.port 8501 --server.address 0.0.0.0
"""

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Cancer Risk Predictor", page_icon="🩺", layout="centered")

MODEL_PATH = "cancer_risk_model.joblib"

# Severity-score columns all share the same 1-8 scale, so we can loop over them
# instead of writing 20 near-identical slider blocks.
SEVERITY_COLUMNS = [
    "Air Pollution", "Alcohol use", "Dust Allergy", "OccuPational Hazards",
    "Genetic Risk", "chronic Lung Disease", "Balanced Diet", "Obesity",
    "Smoking", "Passive Smoker", "Chest Pain", "Coughing of Blood", "Fatigue",
    "Weight Loss", "Shortness of Breath", "Wheezing", "Swallowing Difficulty",
    "Clubbing of Finger Nails", "Frequent Cold", "Dry Cough", "Snoring",
]


@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)


def build_input_row(age, gender, severity_values, feature_columns, encoders):
    """Assemble a single-row DataFrame in the exact column order the model
    was trained on, applying the same encoders used during training.

    Gender in the source dataset is already numeric (1 = Male, 2 = Female),
    so we map the form's text choice to that same coding rather than relying
    on a LabelEncoder that only exists for text columns.
    """
    gender_code = {"Male": 1, "Female": 2}.get(gender, gender)
    row = {"Age": age, "Gender": gender_code}
    row.update(severity_values)

    df_row = pd.DataFrame([row])

    for col, encoder in encoders.items():
        if col in df_row.columns and df_row[col].dtype == object:
            df_row[col] = encoder.transform(df_row[col])

    # Reorder to match training-time column order; anything missing gets 0
    for col in feature_columns:
        if col not in df_row.columns:
            df_row[col] = 0
    df_row = df_row[feature_columns]

    return df_row


def main():
    st.title("🩺 Cancer Risk Level Predictor")
    st.caption(
        "A triage aid, not a diagnosis -- estimates a risk tier from demographic "
        "and lifestyle inputs so a clinic can prioritize who to screen next."
    )

    try:
        artifact = load_artifact()
    except FileNotFoundError:
        st.error(
            f"Couldn't find `{MODEL_PATH}`. Run the notebook first so it saves "
            "the model bundle, then place it next to this app.py."
        )
        st.stop()

    model = artifact["model"]
    scaler = artifact["scaler"]
    encoders = artifact["encoders"]
    feature_columns = artifact["feature_columns"]
    level_inverse_map = artifact["level_inverse_map"]

    with st.form("patient_form"):
        st.subheader("Demographics")
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age", min_value=1, max_value=120, value=45)
        with col2:
            gender = st.selectbox("Gender", options=["Male", "Female"])

        st.subheader("Exposure, lifestyle & symptom severity (1 = lowest, 8 = highest)")
        severity_values = {}
        cols = st.columns(3)
        for i, feature in enumerate(SEVERITY_COLUMNS):
            with cols[i % 3]:
                severity_values[feature] = st.slider(feature, min_value=1, max_value=8, value=4)

        submitted = st.form_submit_button("Predict risk level")

    if submitted:
        gender_encoded = gender  # encoder below will convert if the model expects raw text
        input_df = build_input_row(age, gender_encoded, severity_values, feature_columns, encoders)
        input_scaled = scaler.transform(input_df)

        pred_class = model.predict(input_scaled)[0]
        pred_proba = model.predict_proba(input_scaled)[0]
        pred_label = level_inverse_map[pred_class]

        st.divider()
        st.subheader("Result")

        color = {"Low": "green", "Medium": "orange", "High": "red"}[pred_label]
        st.markdown(f"### Predicted risk level: :{color}[{pred_label}]")

        proba_df = pd.DataFrame({
            "Risk level": [level_inverse_map[i] for i in range(len(pred_proba))],
            "Probability": pred_proba,
        }).sort_values("Risk level", key=lambda s: s.map({"Low": 0, "Medium": 1, "High": 2}))

        st.bar_chart(proba_df.set_index("Risk level"))
        st.caption(
            "This is a statistical estimate for triage purposes only -- it is not "
            "a medical diagnosis. Follow up with a clinician for any elevated result."
        )


if __name__ == "__main__":
    main()
