import os
import pandas as pd
import streamlit as st

st.set_page_config(page_title="2. Preprocessing & Pipeline", page_icon="⚙️", layout="wide")
st.title("Data Preparation, Leakage Control & Imbalance Strategy")
st.caption("All transformers are fitted strictly on the 2025 Train split (Split -> Fit -> Transform).")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
imb_df = pd.read_csv(os.path.join(BASE_DIR, "artifacts", "imbalance_experiment.csv"))

c1, c2, c3 = st.columns(3)
c1.metric("Deduplication (ODINO)", "216,374 -> 146,190", "Aggregated multi-component rows")
c2.metric("Raw -> Model Features", "51 -> 18", "Strictly pre-incident attributes")
c3.metric("Imbalance Solution", "True Priors + F2 Thr", "Beats SMOTE & class weighting")

tab1, tab2, tab3 = st.tabs([
    "1. Target Leakage Removal",
    "2. Cleaning & Feature Pipeline",
    "3. Imbalance Experiment",
])

with tab1:
    leak_df = pd.DataFrame([
        {
            "Excluded Column": "POLICE_RPT_YN",
            "Crash/Fire Rate ('Y')": "85.74%",
            "Crash/Fire Rate ('N')": "2.74%",
            "Reason for Removal": "Filed only after an incident occurs",
        },
        {
            "Excluded Column": "MEDICAL_ATTN",
            "Crash/Fire Rate ('Y')": "79.18%",
            "Crash/Fire Rate ('N')": "3.91%",
            "Reason for Removal": "Post-incident outcome indicator",
        },
        {
            "Excluded Column": "VEHICLES_TOWED_YN",
            "Crash/Fire Rate ('Y')": "46.13%",
            "Crash/Fire Rate ('N')": "2.76%",
            "Reason for Removal": "Direct consequence of severe failure",
        },
        {
            "Excluded Column": "INJURED / DEATHS / CDESCR / DATEA",
            "Crash/Fire Rate ('Y')": "Outcome / Narrative",
            "Crash/Fire Rate ('N')": "—",
            "Reason for Removal": "Outcome counts & post-hoc text",
        },
    ])
    st.dataframe(leak_df, use_container_width=True, hide_index=True)

    st.info(
        "**Key takeaway:** Keeping post-incident fields would inflate AUC artificially but make the model useless "
        "for early defect triage. All 4 groups above were excluded before training."
    )

with tab2:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Error Corrections")
        err_df = pd.DataFrame([
            {"Issue Detected": "Sentinel year (YEARTXT = 9999)", "Rows": "216", "Fix": "NaN -> Train median"},
            {"Issue Detected": "Negative report delay (FAILDATE > LDATE)", "Rows": "6", "Fix": "NaN -> Train median"},
            {"Issue Detected": "Anomalous failure dates (< 1990)", "Rows": "582", "Fix": "NaN -> Train median"},
            {"Issue Detected": "Extreme mileage (> 500,000 mi)", "Rows": "18", "Fix": "NaN + 3x IQR cap"},
            {"Issue Detected": "Multi-row complaints (same ODINO)", "Rows": "70,184", "Fix": "Merged + NUM_COMPONENTS"},
        ])
        st.dataframe(err_df, use_container_width=True, hide_index=True)

    with col2:
        st.subheader("ColumnTransformer Pipeline")
        pipe_df = pd.DataFrame([
            {"Group": "Numerical (8)", "Transform": "Median Impute -> 3x IQR Cap -> StandardScaler"},
            {"Group": "Binary Flags (3)", "Transform": "Passthrough (MILES_MISSING, VIN_PRESENT, IS_WINTER)"},
            {"Group": "Low-Card Cats (2)", "Transform": "Fill 'UNKNOWN' -> OneHotEncoder"},
            {"Group": "High-Card Cats (5)", "Transform": "Cross-fitted TargetEncoder -> StandardScaler"},
        ])
        st.dataframe(pipe_df, use_container_width=True, hide_index=True)

    with st.expander("View exact 18 engineered & raw input features"):
        st.markdown(
            "- **Numerical (8):** `VEHICLE_AGE`, `LOG_MILES`, `MILES_PER_YEAR`, `LOG_REPORT_DELAY`, "
            "`NUM_COMPONENTS`, `FAIL_MONTH`, `REPORT_DOW`, `COMP_DEPTH`\n"
            "- **Binary (3):** `MILES_MISSING`, `VIN_PRESENT`, `IS_WINTER`\n"
            "- **Low-Cardinality Categoricals (2):** `CMPL_TYPE`, `PRIMARY_COMP`\n"
            "- **High-Cardinality Categoricals (5):** `MAKETXT`, `MODELTXT`, `MFR_NAME`, `PRIMARY_COMPDESC`, `STATE`"
        )

with tab3:
    st.dataframe(imb_df, use_container_width=True, hide_index=True)

    st.info(
        "**Key takeaway (Lecture 9):** SMOTE degraded XGBoost PR-AUC in 62D space, while `scale_pos_weight` "
        "severely hurt probability calibration (Brier 0.1757 vs 0.0438). Training on true priors and tuning the "
        "**F2 decision threshold** on Validation gave the best balance of Recall and calibration."
    )
