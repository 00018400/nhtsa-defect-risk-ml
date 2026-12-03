import json
import os
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="NHTSA Defect Risk ML | 00018400",
    page_icon="🚗",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "artifacts", "metadata.json")) as f:
    meta = json.load(f)

test_df = pd.read_csv(os.path.join(BASE_DIR, "artifacts", "test_results.csv"))
xgb = test_df[
    (test_df["Model"] == "XGBoost") & (test_df["Mode"] == "Tuned (Val F2 Thr)")
].iloc[0]

st.title("NHTSA Vehicle Defect Crash/Fire Risk Prediction")
st.caption("6COSC017C-n Machine Learning and Data Analytics (CW1) · Student ID: 00018400")

st.markdown(
    "Predicts whether an incoming NHTSA vehicle defect complaint involves a **crash or fire** "
    "using **strictly pre-incident attributes**, helping investigators prioritize high-risk cases."
)

# 4 главные цифры проекта
total_n = (
    meta["split_counts"]["train"]
    + meta["split_counts"]["val"]
    + meta["split_counts"]["test"]
)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Unique Complaints", f"{total_n:,}", "2025–2026 NHTSA ODI")
c2.metric("Crash / Fire Rate", "5.15%", "Severe imbalance")
c3.metric("Best Model (XGBoost)", f"ROC-AUC {xgb['ROC_AUC']:.3f}", f"PR-AUC {xgb['PR_AUC']:.3f}")
c4.metric("F2-Score (Thr = 0.07)", f"{xgb['F2_Score']:.3f}", f"Recall {xgb['Recall_TPR']*100:.1f}%")

st.divider()

col_left, col_right = st.columns([1.2, 1])

with col_left:
    st.subheader("Chronological Split (Zero Temporal Leakage)")
    split_table = pd.DataFrame([
        {
            "Split": "Train",
            "Period": "Jan–Sep 2025",
            "Complaints": f"{meta['split_counts']['train']:,}",
            "Crash/Fire Rate": f"{meta['split_counts']['train_pos']/meta['split_counts']['train']*100:.2f}%",
        },
        {
            "Split": "Validation",
            "Period": "Oct–Dec 2025",
            "Complaints": f"{meta['split_counts']['val']:,}",
            "Crash/Fire Rate": f"{meta['split_counts']['val_pos']/meta['split_counts']['val']*100:.2f}%",
        },
        {
            "Split": "Held-Out Test",
            "Period": "Jan–Nov 2026",
            "Complaints": f"{meta['split_counts']['test']:,}",
            "Crash/Fire Rate": f"{meta['split_counts']['test_pos']/meta['split_counts']['test']*100:.2f}%",
        },
    ])
    st.dataframe(split_table, use_container_width=True, hide_index=True)

with col_right:
    st.subheader("Dashboard Guide")
    st.markdown(
        """
        1. **Data Exploration** — temporal drift, high-risk vehicle systems, and key correlations.
        2. **Preprocessing & Pipeline** — leakage removal, data cleaning, and imbalance tests.
        3. **Model Evaluation** — 4-model comparison, live threshold simulator, and feature drivers.
        4. **Live Risk Predictor** — instant triage risk score for a single complaint.
        """
    )
