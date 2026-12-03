import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="1. Data Exploration", page_icon="📊", layout="wide")
st.title("Exploratory Data Analysis (EDA)")
st.caption("Interactive overview of 2025–2026 NHTSA ODI unique complaints (ODINO).")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@st.cache_data
def load_data():
    df = pd.read_csv(
        os.path.join(BASE_DIR, "data", "nhtsa_odino_2025_2026.csv.gz"),
        compression="gzip",
    )
    df["LDATE_DT"] = pd.to_datetime(df["LDATE"].astype(str), format="%Y%m%d", errors="coerce")
    df["FAILDATE_DT"] = pd.to_datetime(df["FAILDATE"].astype(str), format="%Y%m%d", errors="coerce")
    df["REPORT_YEAR"] = df["LDATE_DT"].dt.year
    df["REPORT_YM"] = df["LDATE_DT"].dt.to_period("M").astype(str)
    year_num = pd.to_numeric(df["YEARTXT"], errors="coerce").replace(9999, np.nan)
    df["VEHICLE_AGE"] = (df["FAILDATE_DT"].dt.year - year_num).where(
        lambda s: (s >= -1) & (s <= 40)
    ).clip(lower=0)
    df["MILES_NUM"] = pd.to_numeric(df["MILES"], errors="coerce").where(
        lambda s: (s >= 0) & (s <= 500000)
    )
    return df


df = load_data()

st.sidebar.header("Filters")
year_opt = st.sidebar.multiselect("Report Year", [2025, 2026], default=[2025, 2026])
cmpl_opt = st.sidebar.multiselect("Complaint Channel", ["IVOQ", "EVOQ"], default=["IVOQ", "EVOQ"])
fdf = df[df["REPORT_YEAR"].isin(year_opt) & df["CMPL_TYPE"].isin(cmpl_opt)]

if fdf.empty:
    st.warning("No data matches the selected filters.")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Filtered Complaints", f"{len(fdf):,}")
c2.metric("Crash / Fire Incidents", f"{int(fdf['TARGET'].sum()):,}")
c3.metric("Incident Rate", f"{fdf['TARGET'].mean() * 100:.2f}%")

tab1, tab2, tab3 = st.tabs([
    "Trends & High-Risk Systems",
    "Vehicle Age & Mileage",
    "Correlations (Lecture 2)",
])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        monthly = fdf.groupby("REPORT_YM")["TARGET"].agg(["count", "mean"]).reset_index()
        monthly["rate_pct"] = monthly["mean"] * 100
        fig_trend = px.line(
            monthly,
            x="REPORT_YM",
            y="rate_pct",
            markers=True,
            template="plotly_white",
            title="Monthly Crash/Fire Rate (%)",
            labels={"REPORT_YM": "Month", "rate_pct": "Rate (%)"},
            color_discrete_sequence=["#1F4E79"],
        )
        fig_trend.update_layout(margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_trend, use_container_width=True)

    with col2:
        comp_stats = (
            fdf.groupby("PRIMARY_COMP")["TARGET"]
            .agg(count="count", rate="mean")
            .reset_index()
        )
        comp_stats = (
            comp_stats[comp_stats["count"] >= 200]
            .sort_values("rate", ascending=False)
            .head(10)
        )
        comp_stats["rate_pct"] = comp_stats["rate"] * 100
        fig_comp = px.bar(
            comp_stats.iloc[::-1],
            x="rate_pct",
            y="PRIMARY_COMP",
            orientation="h",
            template="plotly_white",
            title="Top 10 Component Systems by Crash/Fire Rate (n >= 200)",
            labels={"rate_pct": "Rate (%)", "PRIMARY_COMP": ""},
            color_discrete_sequence=["#C0392B"],
        )
        fig_comp.update_layout(margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_comp, use_container_width=True)

    st.info(
        "**Key takeaway:** The crash/fire rate drifts slightly upward into 2026 (justifying a chronological split), "
        "and safety-critical systems like **AIR BAGS** and **FUEL SYSTEM** carry several times the baseline risk."
    )

with tab2:
    col3, col4 = st.columns(2)
    with col3:
        fig_age = px.histogram(
            fdf.dropna(subset=["VEHICLE_AGE"]),
            x="VEHICLE_AGE",
            color="TARGET",
            nbins=25,
            barmode="overlay",
            histnorm="percent",
            template="plotly_white",
            title="Vehicle Age Distribution by Outcome (%)",
            labels={"VEHICLE_AGE": "Vehicle Age (Years)", "TARGET": "Crash/Fire"},
            color_discrete_map={0: "#1F4E79", 1: "#C0392B"},
        )
        fig_age.update_layout(margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_age, use_container_width=True)

    with col4:
        miles_sub = fdf.dropna(subset=["MILES_NUM"])
        miles_sub = miles_sub[miles_sub["MILES_NUM"] <= 250000]
        fig_miles = px.box(
            miles_sub,
            x="TARGET",
            y="MILES_NUM",
            color="TARGET",
            template="plotly_white",
            title="Mileage Distribution by Outcome (<= 250k miles)",
            labels={"TARGET": "Crash/Fire (0=No, 1=Yes)", "MILES_NUM": "Mileage"},
            color_discrete_map={0: "#1F4E79", 1: "#C0392B"},
        )
        fig_miles.update_layout(showlegend=False, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_miles, use_container_width=True)

    st.info(
        "**Key takeaway:** Mileage is strongly right-skewed (addressed via `log1p` transformation and 3x IQR capping), "
        "while missing mileage itself is tracked via a dedicated binary indicator (`MILES_MISSING`)."
    )

with tab3:
    assoc_df = pd.DataFrame([
        {"Variable Pair": "PRIMARY_COMP vs TARGET", "Method": "Cramer's V (Categorical vs Binary)", "Value": 0.2604},
        {"Variable Pair": "MODELTXT vs TARGET", "Method": "Cramer's V (Categorical vs Binary)", "Value": 0.2179},
        {"Variable Pair": "MAKETXT vs TARGET", "Method": "Cramer's V (Categorical vs Binary)", "Value": 0.1311},
        {"Variable Pair": "NUM_COMPONENTS vs TARGET", "Method": "Point-Biserial r (Numeric vs Binary)", "Value": 0.0948},
        {"Variable Pair": "MILES_MISSING vs TARGET", "Method": "Phi Coefficient (Binary vs Binary)", "Value": -0.0234},
        {"Variable Pair": "YEARTXT vs VEHICLE_AGE", "Method": "Pearson r (Multicollinearity Check)", "Value": -0.9670},
    ])
    st.dataframe(assoc_df, use_container_width=True, hide_index=True)

    st.info(
        "**Key takeaway:** `PRIMARY_COMP` is the strongest single predictor (Cramer's V = 0.2604). "
        "Because `YEARTXT` and `VEHICLE_AGE` are nearly collinear (r = -0.9670), only `VEHICLE_AGE` was kept in the model."
    )
