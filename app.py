"""
Streamlit dashboard for the Heart Disease Prediction model.

Run with:
    streamlit run app.py
"""

import os
import random
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Disease Risk Predictor", page_icon="❤️", layout="wide")

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(THIS_DIR, "models", "logistic_regression.joblib")
OUT_DIR = os.path.join(THIS_DIR, "outputs")

CATEGORICAL_COLS = ["cp", "restecg", "slope", "sex", "fbs", "exang"]
NUMERIC_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]

TEAM_LEAD = ("P S Aadhish", "VML24AD092")
TEAM_REST = [
    ("Abin Biju", "VML24AD007"),
    ("Arya Krishnan", "VML24AD037"),
    ("Devapriya C", "VML24AD048"),
    ("Prajwal Pratheev", "VML24AD091"),
    ("Muzeen K", "VML24AD083"),
]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&family=Playfair+Display:wght@700&display=swap');

.stApp {
    background: linear-gradient(160deg, #fff5f6 0%, #ffe9ec 45%, #ffffff 100%);
    font-family: 'Poppins', sans-serif;
}
h1, h2, h3 {
    font-family: 'Playfair Display', serif !important;
    color: #c2185b !important;
}
p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
    font-family: 'Poppins', sans-serif !important;
    color: #4a2c33;
}
[data-testid="stMetricValue"] {
    color: #c2185b !important;
    font-family: 'Poppins', sans-serif !important;
    font-weight: 700 !important;
}
.stButton > button {
    background: linear-gradient(135deg, #ff6f91, #c2185b) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 30px !important;
    font-family: 'Poppins', sans-serif !important;
    font-weight: 600 !important;
    padding: 0.6em 1.2em;
    box-shadow: 0 4px 14px rgba(194,24,91,0.35);
    transition: all 0.2s ease-in-out;
}
.stButton > button:hover {
    box-shadow: 0 6px 20px rgba(194,24,91,0.5);
    transform: translateY(-1px);
}
[data-testid="stTabs"] button {
    font-family: 'Poppins', sans-serif !important;
    font-weight: 600 !important;
    color: #9b4a5a !important;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #c2185b !important;
    border-bottom-color: #c2185b !important;
}
.header-banner {
    border-radius: 16px;
    padding: 28px 32px;
    background: linear-gradient(135deg, #ffe1e6, #fff0f2);
    box-shadow: 0 6px 24px rgba(194,24,91,0.12);
    margin-bottom: 24px;
    border: 1px solid #ffd0da;
}
.header-banner p {
    color: #7a4550;
    font-size: 0.95em;
}
.team-card {
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 10px;
    background: #ffffff;
    border: 1px solid #ffd7de;
    box-shadow: 0 2px 8px rgba(194,24,91,0.06);
    font-family: 'Poppins', sans-serif;
    color: #4a2c33;
}
.team-lead-card {
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 14px;
    background: linear-gradient(135deg, #c2185b, #ff6f91);
    color: #ffffff !important;
    box-shadow: 0 4px 14px rgba(194,24,91,0.3);
    font-family: 'Poppins', sans-serif;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["scaler"], bundle["features"]


def build_input_row(raw: dict, feature_names: list) -> pd.DataFrame:
    row = {}
    for feat in feature_names:
        if feat in NUMERIC_COLS:
            row[feat] = raw[feat]
            continue
        for cat_col in CATEGORICAL_COLS:
            prefix = cat_col + "_"
            if feat.startswith(prefix):
                level_str = feat[len(prefix):]
                try:
                    level_val = float(level_str)
                except ValueError:
                    level_val = level_str
                row[feat] = 1 if float(raw[cat_col]) == level_val else 0
                break
    return pd.DataFrame([row])[feature_names]


def render_predict_tab(model, scaler, feature_names):
    st.subheader("🩺 Enter Patient Details")
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.slider("Age", 20, 90, 50)
        sex = st.selectbox("Sex", options=[1, 0], format_func=lambda x: "Male" if x == 1 else "Female")
        cp = st.selectbox(
            "Chest Pain Type", options=[1, 2, 3, 4],
            format_func=lambda x: {
                1: "1 - Typical angina", 2: "2 - Atypical angina",
                3: "3 - Non-anginal pain", 4: "4 - Asymptomatic",
            }[x],
        )
        fbs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl", options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )

    with col2:
        trestbps = st.slider("Resting Blood Pressure (mm Hg)", 80, 220, 130)
        chol = st.slider("Serum Cholesterol (mg/dl)", 100, 600, 240)
        thalach = st.slider("Max Heart Rate Achieved", 60, 220, 150)
        restecg = st.selectbox(
            "Resting ECG Result", options=[0, 1, 2],
            format_func=lambda x: {
                0: "0 - Normal", 1: "1 - ST-T abnormality", 2: "2 - LV hypertrophy",
            }[x],
        )

    with col3:
        exang = st.selectbox(
            "Exercise-Induced Angina", options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )
        oldpeak = st.slider("ST Depression (oldpeak)", 0.0, 6.0, 1.0, step=0.1)
        slope = st.selectbox(
            "Slope of Peak Exercise ST Segment", options=[1, 2, 3],
            format_func=lambda x: {
                1: "1 - Upsloping", 2: "2 - Flat", 3: "3 - Downsloping",
            }[x],
        )

    st.divider()

    if st.button("❤️ Predict Risk", type="primary", use_container_width=True):
        raw_input = {
            "age": age, "sex": sex, "cp": cp, "trestbps": trestbps,
            "chol": chol, "fbs": fbs, "restecg": restecg, "thalach": thalach,
            "exang": exang, "oldpeak": oldpeak, "slope": slope,
        }
        row = build_input_row(raw_input, feature_names)
        row[feature_names] = scaler.transform(row[feature_names])

        proba = model.predict_proba(row)[0, 1]
        pred = model.predict(row)[0]

        result_col, metric_col = st.columns([1, 1])
        with result_col:
            if pred == 1:
                st.error(f"### 💔 High Risk — {proba:.1%} probability of heart disease")
            else:
                st.success(f"### 💚 Low Risk — {proba:.1%} probability of heart disease")
            st.progress(min(int(proba * 100), 100))
            st.caption("Statistical estimate from a course project model, not a medical diagnosis.")

        with metric_col:
            st.metric("Predicted Probability", f"{proba:.1%}")
            st.metric("Predicted Class", "Disease" if pred == 1 else "No Disease")


def render_insights_tab():
    st.subheader("📊 Model Performance & Interpretation")
    st.markdown(
        "Metrics on the held-out test set: **Accuracy 0.788**, **Precision 0.779**, "
        "**Recall 0.863**, **F1 0.819**, **ROC-AUC 0.897**."
    )

    plot_files = [
        ("01_class_distribution.png", "Target Class Distribution"),
        ("02_correlation_heatmap.png", "Feature Correlation Heatmap"),
        ("05_confusion_matrix.png", "Confusion Matrix"),
        ("06_roc_curve.png", "ROC Curve"),
        ("07_feature_coefficients.png", "Logistic Regression Coefficients"),
    ]

    cols = st.columns(2)
    for i, (fname, caption) in enumerate(plot_files):
        path = os.path.join(OUT_DIR, fname)
        if os.path.exists(path):
            with cols[i % 2]:
                st.image(path, caption=caption, use_container_width=True)
        else:
            st.warning(f"Missing plot: {fname} — run `python src/main.py` to generate it.")


def render_team_tab():
    st.subheader("👥 Project Team")
    name, reg_no = TEAM_LEAD
    st.markdown(
        f'<div class="team-lead-card"><b>{name}</b> &nbsp;|&nbsp; {reg_no} &nbsp;•&nbsp; Team Lead</div>',
        unsafe_allow_html=True,
    )

    rest_shuffled = TEAM_REST.copy()
    random.shuffle(rest_shuffled)
    for name, reg_no in rest_shuffled:
        st.markdown(
            f'<div class="team-card"><b>{name}</b> &nbsp;|&nbsp; {reg_no}</div>',
            unsafe_allow_html=True,
        )


def main():
    st.markdown(
        '<div class="header-banner"><h1>❤️ Heart Disease Risk Predictor</h1>'
        '<p>Logistic Regression trained on the merged UCI Heart Disease dataset '
        '(Cleveland, Hungarian, Switzerland, VA — 920 patients).</p></div>',
        unsafe_allow_html=True,
    )

    try:
        model, scaler, feature_names = load_model()
    except FileNotFoundError:
        st.error(f"Model not found at `{MODEL_PATH}`. Run `python src/main.py` first to train and save it.")
        return

    tab_predict, tab_insights, tab_team = st.tabs(["Predict", "Model Insights", "Team"])

    with tab_predict:
        render_predict_tab(model, scaler, feature_names)

    with tab_insights:
        render_insights_tab()

    with tab_team:
        render_team_tab()


if __name__ == "__main__":
    main()