import json
import os
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="4. Live Risk Predictor", page_icon="🔍", layout="wide")
st.title("Live Crash / Fire Risk Predictor")
st.caption("Real-time inference using the fitted leakage-free preprocessor and all 4 trained models.")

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

# Инициализация состояния для пресетов и формы
default_make = ui["makes"][0]
default_comp = ui["primary_comps"][0]
default_state = "CA" if "CA" in ui["states"] else ui["states"][0]

defaults = {
    "make": default_make,
    "veh_model": ui["make_to_models"].get(default_make, ["UNKNOWN"])[0],
    "model_year": 2021,
    "primary_comp": default_comp,
    "comp_desc": ui["comp_to_desc"].get(default_comp, [default_comp])[0],
    "miles_unknown": False,
    "miles_val": 45000,
    "state": default_state,
    "num_components": 1,
    "cmpl_type": ui["cmpl_types"][0],
    "fail_month": 6,
    "report_delay": 10,
    "vin_present": True,
    "run_prediction": False,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val


def apply_high_risk():
    mk = ui["makes"][0]
    comp = "AIR BAGS" if "AIR BAGS" in ui["primary_comps"] else ui["primary_comps"][0]
    st.session_state["make"] = mk
    st.session_state["veh_model"] = ui["make_to_models"].get(mk, ["UNKNOWN"])[0]
    st.session_state["model_year"] = 2019
    st.session_state["primary_comp"] = comp
    st.session_state["comp_desc"] = ui["comp_to_desc"].get(comp, [comp])[0]
    st.session_state["miles_unknown"] = False
    st.session_state["miles_val"] = 65000
    st.session_state["num_components"] = 2
    st.session_state["fail_month"] = 1
    st.session_state["report_delay"] = 3
    st.session_state["vin_present"] = True
    st.session_state["run_prediction"] = True


def apply_routine():
    mk = ui["makes"][0]
    low_candidates = ["EXTERIOR LIGHTING", "VISIBILITY", "EQUIPMENT", "BACK OVER PREVENTION"]
    comp = next((c for c in low_candidates if c in ui["primary_comps"]), ui["primary_comps"][-1])
    st.session_state["make"] = mk
    st.session_state["veh_model"] = ui["make_to_models"].get(mk, ["UNKNOWN"])[0]
    st.session_state["model_year"] = 2024
    st.session_state["primary_comp"] = comp
    st.session_state["comp_desc"] = ui["comp_to_desc"].get(comp, [comp])[0]
    st.session_state["miles_unknown"] = False
    st.session_state["miles_val"] = 12000
    st.session_state["num_components"] = 1
    st.session_state["fail_month"] = 6
    st.session_state["report_delay"] = 30
    st.session_state["vin_present"] = True
    st.session_state["run_prediction"] = True


# Быстрые пресеты для демонстрации
p1, p2, _ = st.columns([1.2, 1.2, 2])
p1.button("Load High-Risk Example (Air Bags)", on_click=apply_high_risk, use_container_width=True)
p2.button("Load Routine Example", on_click=apply_routine, use_container_width=True)

st.divider()

# Основные поля (только 6 главных параметров на виду)
col1, col2 = st.columns(2)

with col1:
    make = st.selectbox("Vehicle Make", ui["makes"], key="make")
    model_list = ui["make_to_models"].get(make, ["UNKNOWN"])
    if st.session_state["veh_model"] not in model_list:
        st.session_state["veh_model"] = model_list[0]
    veh_model = st.selectbox("Vehicle Model", model_list, key="veh_model")
    model_year = st.slider("Model Year", min_value=1995, max_value=2027, key="model_year")

with col2:
    primary_comp = st.selectbox("Primary Component System", ui["primary_comps"], key="primary_comp")
    desc_list = ui["comp_to_desc"].get(primary_comp, [primary_comp])
    if st.session_state["comp_desc"] not in desc_list:
        st.session_state["comp_desc"] = desc_list[0]
    comp_desc = st.selectbox("Specific Component Description", desc_list, key="comp_desc")
    miles_col1, miles_col2 = st.columns([2, 1])
    with miles_col2:
        miles_unknown = st.checkbox("Unknown", key="miles_unknown")
    with miles_col1:
        miles_val = st.number_input(
            "Vehicle Mileage (Miles)",
            min_value=0,
            max_value=450000,
            step=5000,
            disabled=miles_unknown,
            key="miles_val",
        )

# Второстепенные настройки спрятаны, чтобы не перегружать экран
with st.expander("Advanced Complaint & Triage Settings (Optional)"):
    a1, a2, a3 = st.columns(3)
    with a1:
        state = st.selectbox("State", ui["states"], key="state")
        cmpl_type = st.selectbox("Complaint Channel", ui["cmpl_types"], key="cmpl_type")
    with a2:
        num_components = st.slider("Number of Components Reported", 1, 3, key="num_components")
        fail_month = st.slider("Failure Month (1=Jan, 12=Dec)", 1, 12, key="fail_month")
    with a3:
        report_delay = st.number_input("Reporting Delay (Days)", 0, 3650, step=1, key="report_delay")
        vin_present = st.checkbox("VIN Provided", key="vin_present")

    st.divider()
    m1, m2 = st.columns([1, 2])
    with m1:
        selected_model_name = st.selectbox("Primary Triage Model", list(models.keys()), index=0)
    with m2:
        opt_thr = float(meta["optimal_thresholds"][selected_model_name])
        use_thr = st.slider(
            "Alert Threshold",
            0.02,
            0.50,
            opt_thr,
            0.01,
            key=f"live_thr_{selected_model_name}",
        )

predict_clicked = st.button("Predict Crash / Fire Risk", type="primary")

if predict_clicked or st.session_state["run_prediction"]:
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
        "STATE": state,
    }])

    X_input = preprocessor.transform(row)
    probs = {name: float(mdl.predict_proba(X_input)[0, 1]) for name, mdl in models.items()}
    sel_prob = probs[selected_model_name]
    lift = sel_prob / 0.0569

    st.divider()
    r1, r2, r3 = st.columns(3)
    r1.metric(f"{selected_model_name} Risk Score", f"{sel_prob * 100:.2f}%")
    r2.metric("Relative Risk vs 2026 Baseline (5.69%)", f"{lift:.2f}x")
    if sel_prob >= use_thr:
        r3.error(f"HIGH PRIORITY TRIAGE (>= {use_thr * 100:.0f}% threshold)")
    else:
        r3.success(f"STANDARD QUEUE (< {use_thr * 100:.0f}% threshold)")

    with st.expander("Compare predictions across all 4 models"):
        comp_rows = []
        for name, p in probs.items():
            m_thr = float(meta["optimal_thresholds"][name])
            comp_rows.append({
                "Model": name,
                "Predicted Risk (%)": round(p * 100, 2),
                "Val-Tuned Threshold (%)": round(m_thr * 100, 1),
                "Decision": "FLAG FOR REVIEW" if p >= m_thr else "Standard Queue",
            })
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)
