import json
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

st.set_page_config(page_title="3. Model Evaluation", page_icon="📈", layout="wide")
st.title("Model Evaluation & Interpretability (2026 Held-Out Test)")
st.caption("Evaluated on 72,190 unseen 2026 complaints (5.69% positive rate).")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@st.cache_data
def load_eval_artifacts():
    test_res = pd.read_csv(os.path.join(BASE_DIR, "artifacts", "test_results.csv"))
    gen_df = pd.read_csv(os.path.join(BASE_DIR, "artifacts", "generalization_check.csv"))
    probs_df = pd.read_csv(
        os.path.join(BASE_DIR, "artifacts", "test_probabilities.csv.gz"),
        compression="gzip",
    )
    fi_df = pd.read_csv(os.path.join(BASE_DIR, "artifacts", "xgb_feature_importance.csv"))
    coef_df = pd.read_csv(os.path.join(BASE_DIR, "artifacts", "logreg_coefficients.csv"))
    with open(os.path.join(BASE_DIR, "artifacts", "metadata.json")) as f:
        meta = json.load(f)
    return test_res, gen_df, probs_df, fi_df, coef_df, meta


test_res, gen_df, probs_df, fi_df, coef_df, meta = load_eval_artifacts()
model_names = ["XGBoost", "Random Forest", "MLP (Neural Net)", "Logistic Regression"]
y_true = probs_df["y_true"].values

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Model Comparison",
    "2. Threshold Simulator",
    "3. ROC & PR Curves",
    "4. Feature Drivers",
])

with tab1:
    st.dataframe(test_res, use_container_width=True, hide_index=True)

    with st.expander("Check Train vs Validation vs 2026 Test Generalization"):
        st.dataframe(gen_df, use_container_width=True, hide_index=True)

    st.info(
        "**Key takeaway:** **XGBoost** is the champion model on the 2026 test set "
        "(ROC-AUC = **0.8020**, PR-AUC = **0.2887**, F2 = **0.4131** at threshold 0.07), "
        "generalizing more cleanly than Random Forest and outperforming linear and MLP baselines."
    )

with tab2:
    c_sel1, c_sel2 = st.columns([1, 2])
    with c_sel1:
        chosen_model = st.selectbox("Select Model", model_names, index=0)
        default_thr = float(meta["optimal_thresholds"][chosen_model])
    with c_sel2:
        thr = st.slider(
            f"Decision Threshold (Validation-optimal F2 = {default_thr:.2f})",
            min_value=0.02,
            max_value=0.50,
            value=default_thr,
            step=0.01,
            key=f"eval_thr_{chosen_model}",
        )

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
    m1.metric("Recall (TPR)", f"{rec * 100:.1f}%")
    m2.metric("Specificity (TNR)", f"{spec * 100:.1f}%")
    m3.metric("Precision", f"{prec * 100:.1f}%")
    m4.metric("F2-Score", f"{f2:.4f}")
    m5.metric("F1-Score", f"{f1:.4f}")
    m6.metric("G-Mean", f"{gmean:.4f}")

    cm_fig = px.imshow(
        [[tn, fp], [fn, tp]],
        text_auto=",",
        x=["Predicted: Standard", "Predicted: High Risk"],
        y=["Actual: No Incident", "Actual: Crash / Fire"],
        color_continuous_scale="Blues",
        template="plotly_white",
        title=f"Confusion Matrix — {chosen_model} @ Threshold {thr:.2f}",
    )
    cm_fig.update_layout(height=360, margin=dict(l=20, r=20, t=45, b=20))
    st.plotly_chart(cm_fig, use_container_width=True)

    st.info(
        "**Key takeaway:** Lowering the threshold from the default 0.50 to **0.07** prioritizes safety recall "
        "(catching **56.6%** of crash/fire cases while still filtering out **85%+** of routine complaints)."
    )

with tab3:
    col1, col2 = st.columns(2)
    colors = ["#C0392B", "#1F4E79", "#2E8B57", "#7F8C8D"]

    with col1:
        fig_roc = go.Figure()
        for name, color in zip(model_names, colors):
            fpr, tpr, _ = roc_curve(y_true, probs_df[name].values)
            auc_v = roc_auc_score(y_true, probs_df[name].values)
            step = max(1, len(fpr) // 250)
            fig_roc.add_trace(
                go.Scatter(
                    x=fpr[::step],
                    y=tpr[::step],
                    mode="lines",
                    name=f"{name} ({auc_v:.3f})",
                    line=dict(color=color, width=2),
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random (0.500)",
                line=dict(dash="dash", color="#94A3B8"),
            )
        )
        fig_roc.update_layout(
            template="plotly_white",
            title="ROC Curves (2026 Test)",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            margin=dict(l=20, r=20, t=45, b=20),
            legend=dict(yanchor="bottom", y=0.02, xanchor="right", x=0.98),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with col2:
        fig_pr = go.Figure()
        for name, color in zip(model_names, colors):
            p, r, _ = precision_recall_curve(y_true, probs_df[name].values)
            ap_v = average_precision_score(y_true, probs_df[name].values)
            step = max(1, len(r) // 250)
            fig_pr.add_trace(
                go.Scatter(
                    x=r[::step],
                    y=p[::step],
                    mode="lines",
                    name=f"{name} ({ap_v:.3f})",
                    line=dict(color=color, width=2),
                )
            )
        fig_pr.add_hline(
            y=y_true.mean(),
            line_dash="dash",
            line_color="#94A3B8",
            annotation_text=f"Baseline ({y_true.mean():.3f})",
        )
        fig_pr.update_layout(
            template="plotly_white",
            title="Precision-Recall Curves (2026 Test)",
            xaxis_title="Recall",
            yaxis_title="Precision",
            margin=dict(l=20, r=20, t=45, b=20),
            legend=dict(yanchor="top", y=0.98, xanchor="right", x=0.98),
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    st.info(
        "**Key takeaway:** Under 5.69% class prevalence, **PR-AUC** is more informative than ROC-AUC. "
        "XGBoost achieves **5x lift** over the no-skill baseline (0.2887 vs 0.0569)."
    )

with tab4:
    ic1, ic2 = st.columns(2)
    with ic1:
        top12 = fi_df.head(12).iloc[::-1]
        fig_fi = px.bar(
            top12,
            x="Importance",
            y="Feature",
            orientation="h",
            template="plotly_white",
            title="Top 12 Feature Importances — XGBoost",
            color_discrete_sequence=["#C0392B"],
        )
        fig_fi.update_layout(margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_fi, use_container_width=True)

    with ic2:
        lr_top = pd.concat([
            coef_df.sort_values("Coefficient", ascending=False).head(6),
            coef_df.sort_values("Coefficient", ascending=True).head(6),
        ]).sort_values("Coefficient")
        lr_top["Direction"] = np.where(
            lr_top["Coefficient"] >= 0, "Increases Risk", "Decreases Risk"
        )
        fig_lr = px.bar(
            lr_top,
            x="Coefficient",
            y="Feature",
            color="Direction",
            orientation="h",
            template="plotly_white",
            title="Top Log-Odds Drivers — Logistic Regression",
            color_discrete_map={
                "Increases Risk": "#C0392B",
                "Decreases Risk": "#1F4E79",
            },
        )
        fig_lr.update_layout(margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_lr, use_container_width=True)

    st.info(
        "**Key takeaway:** Both models independently confirm that **component system** (Air Bags, Fuel, Brakes), "
        "**specific defect description**, and **multi-component reports** are the strongest pre-incident risk signals."
    )
