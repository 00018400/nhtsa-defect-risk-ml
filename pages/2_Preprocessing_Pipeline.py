import os
import pandas as pd
import streamlit as st

st.set_page_config(page_title="2. Preprocessing & Pipeline", page_icon="⚙️", layout="wide")
st.title("⚙️ Data Preparation, Leakage Control & Imbalance Handling")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
imb_df = pd.read_csv(os.path.join(BASE_DIR, "artifacts", "imbalance_experiment.csv"))

st.subheader("1. Empirical Target Leakage Audit (Excluded Post-Incident Columns)")
st.markdown("Before modeling, all 51 raw NHTSA columns were audited. Post-incident variables exhibit extreme target leakage and were strictly removed:")
leak_df = pd.DataFrame([
    {"Excluded Column": "POLICE_RPT_YN", "Crash/Fire Rate when 'Y'": "85.74%", "Crash/Fire Rate when 'N'": "2.74%", "Reason": "Police report filed after crash/fire"},
    {"Excluded Column": "MEDICAL_ATTN", "Crash/Fire Rate when 'Y'": "79.18%", "Crash/Fire Rate when 'N'": "3.91%", "Reason": "Medical attention occurs post-incident"},
    {"Excluded Column": "VEHICLES_TOWED_YN", "Crash/Fire Rate when 'Y'": "46.13%", "Crash/Fire Rate when 'N'": "2.76%", "Reason": "Towing is an outcome of severe failure"},
    {"Excluded Column": "INJURED / DEATHS / CDESCR / DATEA", "Crash/Fire Rate when 'Y'": "Outcome / Text", "Crash/Fire Rate when 'N'": "—", "Reason": "Direct outcome counts & narrative text"},
])
st.dataframe(leak_df, use_container_width=True, hide_index=True)

col1, col2 = st.columns(2)
with col1:
    st.subheader("2. Error Correction Audit")
    err_df = pd.DataFrame([
        {"Issue Detected": "Sentinel Model Year (YEARTXT = 9999)", "Rows Fixed": "216", "Action": "Replaced with NaN -> Train median"},
        {"Issue Detected": "Negative Report Delay (FAILDATE > LDATE)", "Rows Fixed": "6", "Action": "Replaced with NaN -> Train median"},
        {"Issue Detected": "Anomalous Failure Dates (< 1990)", "Rows Fixed": "582", "Action": "Replaced with NaN -> Train median"},
        {"Issue Detected": "Extreme Mileage (> 500,000 miles)", "Rows Fixed": "18", "Action": "Replaced with NaN + IQR cap (3x IQR)"},
        {"Issue Detected": "Multi-row Complaints (Same ODINO)", "Rows Fixed": "216,374 -> 146,190", "Action": "Aggregated to unique ODINO + NUM_COMPONENTS"},
    ])
    st.dataframe(err_df, use_container_width=True, hide_index=True)

with col2:
    st.subheader("3. Leakage-Free Pipeline (Split -> Fit -> Transform)")
    pipe_df = pd.DataFrame([
        {"Feature Group": "Numerical (8)", "Columns": "VEHICLE_AGE, LOG_MILES, MILES_PER_YEAR, LOG_REPORT_DELAY, NUM_COMPONENTS, FAIL_MONTH, REPORT_DOW, COMP_DEPTH", "Transform": "Median Impute -> IQR Cap -> StandardScaler"},
        {"Feature Group": "Binary (3)", "Columns": "MILES_MISSING, VIN_PRESENT, IS_WINTER", "Transform": "Passthrough (0/1)"},
        {"Feature Group": "Low-Card Cats (2)", "Columns": "CMPL_TYPE, PRIMARY_COMP", "Transform": "Constant UNKNOWN -> OneHotEncoder"},
        {"Feature Group": "High-Card Cats (5)", "Columns": "MAKETXT, MODELTXT, MFR_NAME, PRIMARY_COMPDESC, STATE", "Transform": "Cross-fitted Mean TargetEncoder -> StandardScaler"},
    ])
    st.dataframe(pipe_df, use_container_width=True, hide_index=True)

st.divider()
st.subheader("4. Imbalance Handling Experiment (Train-Only Resampling vs Cost-Sensitive)")
st.markdown("Evaluated on the chronological **Validation set (Oct-Dec 2025)**. **SMOTE** degrades XGBoost PR-AUC in 62-dimensional space (confirming Lecture 9 theory) and **scale_pos_weight** inflates Brier Score (0.1757 vs 0.0438). Training on true class priors + tuning the **F2 decision threshold** preserves probability calibration while maximizing Recall and F2.")
st.dataframe(imb_df, use_container_width=True, hide_index=True)
