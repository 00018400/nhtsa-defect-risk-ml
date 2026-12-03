import json
import os
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="4. Live Risk Predictor", page_icon="🔍", layout="wide")
st.title("🔍 Live Vehicle Defect Crash/Fire Risk Predictor")
st.markdown("Enter pre-incident vehicle and complaint attributes to run real-time inference through the saved **ColumnTransformer + ML models**.")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART_DIR = os.path.join(BASE_DIR, "artifacts")
if ART_DIR not in sys.path:
    sys.path.insert(0, ART_DIR)
import custom_transformers  # noqa: F401

@st.cache_resource
def load_models_and_meta():
    with open(os.path.join(ART_DIR, "metadata.json")) as f:
        meta = json.load(f)
    prep = joblib.load(os.path.join(ART_DIR, "preprocessor.joblib"))
    models = {
        "XGBoost": joblib.load(os.path.join(ART_DIR, "xgb_model.joblib")),
        "Random Forest": joblib.load(os.path.join(ART_DIR, "rf_model.joblib")),
        "MLP (Neural Net)": joblib.load(os.path.join(ART_DIR, "mlp_model.joblib")),
        "Logistic Regression": joblib.load(os.path.join(ART_DIR, "logreg_model.joblib")),
    }
    return prep, models, meta

preprocessor, models, meta = load_models_and_meta()
ui = meta["ui_options"]

col1, col2, col3 = st.columns(3)
with col1:
    make = st.selectbox("Vehicle Make", ui["makes"], index=0)
    model_list = ui["make_to_models"].get(make, ["UNKNOWN"])
    veh_model = st.selectbox("Vehicle Model", model_list, index=0)
    model_year = st.slider("Model Year", min_value=1995, max_value=2027, value=2021)
    state = st.selectbox("State", ui["states"], index=ui["states"].index("CA") if "CA" in ui["states"] else 0)

with col2:
    primary_comp = st.selectbox("Primary Component System", ui["primary_comps"], index=0)
    desc_list = ui["comp_to_desc"].get(primary_comp, [primary_comp])
    comp_desc = st.selectbox("Specific Component Description", desc_list, index=0)
    num_components = st.slider("Number of Components Reported", min_value=1, max_value=3, value=1)
    cmpl_type = st.selectbox("Complaint Channel", ui["cmpl_types"], index=0)

with col3:
    miles_unknown = st.checkbox("Mileage Not Reported (Missing)", value=False)
    miles_val = st.number_input("Vehicle Mileage (Miles)", min_value=0, max_value=450000, value=45000, step=5000, disabled=miles_unknown)
    fail_month = st.slider("Failure Month (1=Jan, 12=Dec)", min_value=1, max_value=12, value=6)
    report_delay = st.number_input("Reporting Delay (Days since failure)", min_value=0, max_value=3650, value=10, step=1)
    vin_present = st.checkbox("VIN Provided", value=True)

st.divider()
m_col1, m_col2 = st.columns([1, 2])
with m_col1:
    selected_model_name = st.selectbox("Primary Model for Triage Decision", list(models.keys()), index=0)
with m_col2:
    opt_thr = float(meta["optimal_thresholds"][selected_model_name])
    use_thr = st.slider("Classification Alert Threshold", 0.02, 0.50, opt_thr, 0.01)

if st.button("Predict Crash/Fire Risk", type="primary"):
    veh_age = max(0, 2026 - model_year)
    miles_clean = np.nan if miles_unknown else float(miles_val)
    mfr_name = ui["make_to_mfr"].get(make, "UNKNOWN")

    row = pd.DataFrame([{
        "VEHICLE_AGE": float(veh_age),
        "LOG_MILES": np.nan if miles_unknown else float(np.log1p(miles_clean)),
        "MILES_PER_YEAR": np.nan if miles_unknown else float(np.log1p(miles_clean / (veh_age + 1.0))),
        "LOG_REPORT_DELAY": float(np.log1p(report_delay)),
        "NUM_COMPONENTS": int(num_components),
        "FAIL_MONTH": int(fail_month),
        "REPORT_DOW": 2,
        "COMP_DEPTH": int(comp_desc.count(":") + 1),
        "MILES_MISSING": int(miles_unknown),
        "VIN_PRESENT": int(vin_present),
        "IS_WINTER": int(fail_month in [12, 1, 2]),
        "CMPL_TYPE": cmpl_type,
        "PRIMARY_COMP": primary_comp,
        "MAKETXT": make,
        "MODELTXT": veh_model,
        "MFR_NAME": mfr_name,
        "PRIMARY_COMPDESC": comp_desc,
        "STATE": state
    }])

    X_input = preprocessor.transform(row)
    probs = {name: float(mdl.predict_proba(X_input)[0, 1]) for name, mdl in models.items()}
    sel_prob = probs[selected_model_name]
    baseline_2026 = 0.0569
    lift = sel_prob / baseline_2026

    c1, c2, c3 = st.columns(3)
    c1.metric(f"{selected_model_name} Risk Probability", f"{sel_prob*100:.2f}%")
    c2.metric("Relative Risk vs 2026 Baseline (5.69%)", f"{lift:.2f}x")
    if sel_prob >= use_thr:
        c3.error(f"HIGH PRIORITY TRIAGE (>= {use_thr*100:.0f}% threshold)")
    else:
        c3.success(f"STANDARD QUEUE (< {use_thr*100:.0f}% threshold)")

    st.subheader("Comparison Across All 4 Trained Models")
    comp_rows = []
    for name, p in probs.items():
        m_thr = float(meta["optimal_thresholds"][name])
        comp_rows.append({
            "Model": name,
            "Predicted Probability (%)": round(p * 100, 2),
            "Val-Tuned Threshold (%)": round(m_thr * 100, 1),
            "Triage Decision": "FLAG FOR REVIEW" if p >= m_thr else "Standard Queue"
        })
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)
