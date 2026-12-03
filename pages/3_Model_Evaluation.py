import json
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, fbeta_score,
    precision_recall_curve, roc_auc_score, roc_curve
)

st.set_page_config(page_title="3. Model Evaluation", page_icon="📈", layout="wide")
st.title("📈 Model Evaluation, Threshold Tuning & Interpretability (2026 Test Set)")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@st.cache_data
def load_eval_artifacts():
    test_res = pd.read_csv(os.path.join(BASE_DIR, "artifacts", "test_results.csv"))
    gen_df = pd.read_csv(os.path.join(BASE_DIR, "artifacts", "generalization_check.csv"))
    probs_df = pd.read_csv(os.path.join(BASE_DIR, "artifacts", "test_probabilities.csv.gz"), compression="gzip")
    fi_df = pd.read_csv(os.path.join(BASE_DIR, "artifacts", "xgb_feature_importance.csv"))
    coef_df = pd.read_csv(os.path.join(BASE_DIR, "artifacts", "logreg_coefficients.csv"))
    with open(os.path.join(BASE_DIR, "artifacts", "metadata.json")) as f:
        meta = json.load(f)
    return test_res, gen_df, probs_df, fi_df, coef_df, meta

test_res, gen_df, probs_df, fi_df, coef_df, meta = load_eval_artifacts()

st.subheader("1. Held-Out 2026 Test Set Comparison (n = 72,190)")
st.dataframe(test_res, use_container_width=True, hide_index=True)

with st.expander("View Generalization Check (Train vs Validation vs 2026 Test)"):
    st.dataframe(gen_df, use_container_width=True, hide_index=True)

st.divider()
st.subheader("2. Interactive Decision Threshold Simulator (2026 Test Set)")
col_sel1, col_sel2 = st.columns([1, 2])
model_names = ["XGBoost", "Random Forest", "MLP (Neural Net)", "Logistic Regression"]
with col_sel1:
    chosen_model = st.selectbox("Select Model", model_names, index=0)
    default_thr = float(meta["optimal_thresholds"][chosen_model])
with col_sel2:
    thr = st.slider(
        f"Decision Probability Threshold (Validation-optimal F2 = {default_thr:.2f})",
        min_value=0.02, max_value=0.50, value=default_thr, step=0.01
    )

y_true = probs_df["y_true"].values
y_prob = probs_df[chosen_model].values
y_pred = (y_prob >= thr).astype(int)
tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
rec = tp / (tp + fn)
spec = tn / (tn + fp)
prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
f1 = f1_score(y_true, y_pred, zero_division=0)
f2 = fbeta_score(y_true, y_pred, beta=2, zero_division=0)
gmean = np.sqrt(rec * spec)

m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Recall (TPR)", f"{rec*100:.2f}%")
m2.metric("Specificity (TNR)", f"{spec*100:.2f}%")
m3.metric("Precision", f"{prec*100:.2f}%")
m4.metric("F2-Score", f"{f2:.4f}")
m5.metric("F1-Score", f"{f1:.4f}")
m6.metric("G-Mean", f"{gmean:.4f}")

cm_fig = px.imshow(
    [[tn, fp], [fn, tp]],
    text_auto=",",
    x=["Predicted: No Incident", "Predicted: Crash/Fire"],
    y=["Actual: No Incident", "Actual: Crash/Fire"],
    color_continuous_scale="Blues",
    title=f"Confusion Matrix — {chosen_model} @ Threshold = {thr:.2f}"
)
st.plotly_chart(cm_fig, use_container_width=True)

st.divider()
st.subheader("3. ROC & Precision-Recall Curves (All 4 Models)")
c1, c2 = st.columns(2)
with c1:
    fig_roc = go.Figure()
    for name in model_names:
        fpr, tpr, _ = roc_curve(y_true, probs_df[name].values)
        auc_v = roc_auc_score(y_true, probs_df[name].values)
        step = max(1, len(fpr) // 300)
        fig_roc.add_trace(go.Scatter(x=fpr[::step], y=tpr[::step], mode="lines", name=f"{name} ({auc_v:.4f})"))
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="No-Skill (0.50)", line=dict(dash="dash", color="black")))
    fig_roc.update_layout(title="ROC Curves (2026 Test)", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    st.plotly_chart(fig_roc, use_container_width=True)

with c2:
    fig_pr = go.Figure()
    for name in model_names:
        p, r, _ = precision_recall_curve(y_true, probs_df[name].values)
        ap_v = average_precision_score(y_true, probs_df[name].values)
        step = max(1, len(r) // 300)
        fig_pr.add_trace(go.Scatter(x=r[::step], y=p[::step], mode="lines", name=f"{name} ({ap_v:.4f})"))
    fig_pr.add_hline(y=y_true.mean(), line_dash="dash", line_color="black", annotation_text=f"Baseline ({y_true.mean():.4f})")
    fig_pr.update_layout(title="Precision-Recall Curves (2026 Test)", xaxis_title="Recall", yaxis_title="Precision")
    st.plotly_chart(fig_pr, use_container_width=True)

st.divider()
st.subheader("4. Model Interpretability (Global Feature Drivers)")
ic1, ic2 = st.columns(2)
with ic1:
    top15 = fi_df.head(15).iloc[::-1]
    fig_fi = px.bar(top15, x="Importance", y="Feature", orientation="h",
                    title="Top 15 Feature Importances — XGBoost", color_discrete_sequence=["#c44e52"])
    st.plotly_chart(fig_fi, use_container_width=True)

with ic2:
    lr_top = pd.concat([
        coef_df.sort_values("Coefficient", ascending=False).head(8),
        coef_df.sort_values("Coefficient", ascending=True).head(7)
    ]).sort_values("Coefficient")
    lr_top["Direction"] = np.where(lr_top["Coefficient"] >= 0, "Increases Risk", "Decreases Risk")
    fig_lr = px.bar(lr_top, x="Coefficient", y="Feature", color="Direction", orientation="h",
                    title="Top Positive & Negative Log-Odds — Logistic Regression",
                    color_discrete_map={"Increases Risk": "#d9534f", "Decreases Risk": "#2b5c8f"})
    st.plotly_chart(fig_lr, use_container_width=True)
