import json
import os
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="NHTSA Crash/Fire Risk ML | ID 00018400",
    page_icon="🚗",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "artifacts", "metadata.json")) as f:
    meta = json.load(f)

test_df = pd.read_csv(os.path.join(BASE_DIR, "artifacts", "test_results.csv"))
xgb_row = test_df[(test_df["Model"] == "XGBoost") & (test_df["Mode"] == "Tuned (Val F2 Thr)")].iloc[0]

st.title("🚗 NHTSA Vehicle Defect Crash/Fire Risk Prediction (2025–2026)")
st.caption("6COSC017C-n: Machine Learning and Data Analytics (CW1) | Student ID: 00018400")

st.markdown("""
### Business & Safety Case
The U.S. National Highway Traffic Safety Administration (**NHTSA**) Office of Defects Investigation (**ODI**) receives tens of thousands of vehicle defect complaints each year. Only **~5.15%** of unique complaints involve a **crash or fire**, yet missing a safety-critical defect (**False Negative**) carries severe human and regulatory costs.

This application demonstrates an end-to-end, leakage-free machine learning pipeline that prioritizes incoming defect complaints using **strictly pre-incident vehicle and component attributes**.
""")

total_n = meta["split_counts"]["train"] + meta["split_counts"]["val"] + meta["split_counts"]["test"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Unique Complaints (ODINO)", f"{total_n:,}")
c2.metric("2026 Held-Out Test Set", f"{meta['split_counts']['test']:,}", "5.69% Crash/Fire")
c3.metric("Best Model (XGBoost) ROC-AUC", f"{xgb_row['ROC_AUC']:.4f}", f"PR-AUC: {xgb_row['PR_AUC']:.4f}")
c4.metric("XGBoost F2-Score (Thr=0.07)", f"{xgb_row['F2_Score']:.4f}", f"Recall: {xgb_row['Recall_TPR']*100:.1f}%")

st.divider()
st.subheader("Chronological Data Split (Zero Temporal Leakage)")
split_table = pd.DataFrame([
    {"Split": "Train", "Period": "Jan – Sep 2025", "Complaints": meta["split_counts"]["train"],
     "Crash/Fire": meta["split_counts"]["train_pos"],
     "Positive Rate (%)": round(meta["split_counts"]["train_pos"] / meta["split_counts"]["train"] * 100, 2)},
    {"Split": "Validation", "Period": "Oct – Dec 2025", "Complaints": meta["split_counts"]["val"],
     "Crash/Fire": meta["split_counts"]["val_pos"],
     "Positive Rate (%)": round(meta["split_counts"]["val_pos"] / meta["split_counts"]["val"] * 100, 2)},
    {"Split": "Held-Out Test", "Period": "Jan – Nov 2026", "Complaints": meta["split_counts"]["test"],
     "Crash/Fire": meta["split_counts"]["test_pos"],
     "Positive Rate (%)": round(meta["split_counts"]["test_pos"] / meta["split_counts"]["test"] * 100, 2)},
])
st.dataframe(split_table, use_container_width=True, hide_index=True)

st.info("👈 Use the sidebar to explore **Data Exploration**, **Preprocessing & Pipeline**, **Model Evaluation**, and the **Live Risk Predictor**.")
