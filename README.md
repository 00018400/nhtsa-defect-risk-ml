# NHTSA ODI Vehicle Defect Crash/Fire Risk Prediction (2025-2026)

**Module:** 6COSC017C-n - Machine Learning and Data Analytics (CW1)
**Student ID:** 00018400

## Overview
End-to-end machine learning pipeline and multi-page Streamlit dashboard predicting whether a vehicle defect complaint results in a crash or fire (CRASH='Y' or FIRE='Y') using strictly pre-incident attributes from the official 2025-2026 NHTSA ODI dataset (n = 146,190 unique complaints).

- **Chronological Split:** Train (Jan-Sep 2025, 56,650), Validation (Oct-Dec 2025, 17,350), Test (All 2026, 72,190).
- **Models Evaluated:** Logistic Regression, Random Forest, XGBoost, and MLP (Neural Network).
- **Best Model:** Tuned XGBoost (Test ROC-AUC = 0.8020, PR-AUC = 0.2887, F2-Score = 0.4131, Recall = 56.55% at threshold 0.07).

## Quick Start (Local)
    pip install -r requirements.txt
    streamlit run app.py

## Run with Docker
    docker build -t nhtsa-risk-ml .
    docker run -p 8501:8501 nhtsa-risk-ml

## Data Source & License
Public domain data from NHTSA (U.S. Department of Transportation). Code released under the MIT License.
