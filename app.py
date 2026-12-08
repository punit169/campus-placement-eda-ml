import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Engineering Placement & Salary Explorer | IT462",
    page_icon="🎓",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "ameo_encoded.csv")
RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "Engineering_graduate_salary.csv")
BUNDLE_PATH = os.path.join(BASE_DIR, "models", "champion_placement_bundle.joblib")


@st.cache_data
def load_dataset():
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
    else:
        df = pd.read_csv(RAW_PATH)
        df["Salary"] = pd.to_numeric(df["Salary"], errors="coerce")
        df["collegeGPA"] = pd.to_numeric(df["collegeGPA"], errors="coerce")
        df = df.dropna(subset=["Salary", "collegeGPA"])
        df["placed_tier"] = (df["Salary"] >= df["Salary"].quantile(0.75)).astype(int)
    df["CollegeTier_Label"] = df["CollegeTier"].map({1: "Tier 1", 2: "Tier 2"}).fillna("Tier 2")
    return df


@st.cache_resource
def load_or_train_bundle(df):
    if os.path.exists(BUNDLE_PATH):
        return joblib.load(BUNDLE_PATH)

    drop_cols = [
        "ID", "DOB", "DOB_parsed", "10board", "12board", "12graduation",
        "CollegeID", "CollegeCityID", "CollegeState", "GraduationYear",
        "Salary", "log_Salary", "placed_tier", "JobCity", "Designation",
    ]
    feature_df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    X = feature_df.select_dtypes(include=[np.number]).fillna(0)
    y = df["placed_tier"]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    scaler = StandardScaler()
    scaler.fit(X_train)
    model = GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42)
    model.fit(X_train, y_train)
    return {
        "model_name": "Gradient Boosting",
        "model": model,
        "scaler": scaler,
        "uses_scaled": False,
        "feature_columns": list(X.columns),
        "feature_medians": X_train.median().to_dict(),
        "salary_q75_threshold": float(df["Salary"].quantile(0.75)),
    }


def build_feature_vector(inputs, bundle):
    cols = bundle["feature_columns"]
    medians = bundle["feature_medians"]
    row = {col: 0.0 for col in cols}
    for k, v in medians.items():
        if k in row and not pd.isna(v):
            row[k] = float(v)

    # Zero out optional branch modules before setting active candidate values
    for opt_col in [
        "ElectronicsAndSemicon", "ComputerScience", "MechanicalEngg",
        "ElectricalEngg", "TelecomEngg", "CivilEngg",
        "Spec_Civil", "Spec_ECE_Telecom", "Spec_Electrical", "Spec_Mechanical", "Spec_Other",
    ]:
        if opt_col in row:
            row[opt_col] = 0.0

    for k, v in inputs.items():
        if k in row:
            row[k] = float(v)

    return pd.DataFrame([row], columns=cols)


df = load_dataset()
bundle = load_or_train_bundle(df)

st.markdown(
    """
    <style>
    .block-container { padding-top: 2.2rem; padding-bottom: 1.5rem; }
    [data-testid="stMetricValue"] { font-size: 1.65rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🎓 Placement & Salary Explorer")
st.caption("AMEO 2015 Empirical Benchmark (N = 2,998 Graduates across 1,173 Colleges) | IT 462 Exploratory Data Analysis")

# Sidebar candidate profile inputs
st.sidebar.header("Candidate Profile")
college_gpa = st.sidebar.slider("College GPA (%)", 50.0, 100.0, 74.0, 0.5)
perc_10 = st.sidebar.slider("10th Percentage (%)", 45.0, 99.0, 80.0, 0.5)
perc_12 = st.sidebar.slider("12th Percentage (%)", 45.0, 99.0, 76.0, 0.5)

quant = st.sidebar.slider("AMCAT Quant Score", 150, 900, 560, 10)
logical = st.sidebar.slider("AMCAT Logical Score", 200, 800, 530, 10)
english = st.sidebar.slider("AMCAT English Score", 200, 875, 520, 10)
coding = st.sidebar.slider("Computer Programming Score", 100, 800, 480, 10)
domain = st.sidebar.slider("Domain Module Score (0 - 1)", 0.05, 1.0, 0.65, 0.02)

tier_label = st.sidebar.selectbox("College Tier", ["Tier 1", "Tier 2"], index=1)
city_tier_label = st.sidebar.selectbox("College City Tier", ["Metro / Tier 1 City (1)", "Non-Metro (0)"], index=0)
branch = st.sidebar.selectbox("Specialization", ["CS / IT", "ECE / Telecom", "Electrical", "Mechanical", "Civil / Other"])
degree_label = st.sidebar.selectbox("Degree Level", ["B.Tech / B.E.", "M.Tech / MCA / MSc"])
gender_label = st.sidebar.selectbox("Gender", ["Male", "Female"])

with st.sidebar.expander("Personality Traits (Big-Five Z-Scores)"):
    consc = st.slider("Conscientiousness", -3.0, 3.0, 0.0, 0.1)
    agree = st.slider("Agreeableness", -3.0, 3.0, 0.0, 0.1)
    extra = st.slider("Extraversion", -3.0, 3.0, 0.0, 0.1)
    neuro = st.slider("Neuroticism", -3.0, 3.0, 0.0, 0.1)
    openn = st.slider("Openness to Experience", -3.0, 3.0, 0.0, 0.1)

user_inputs = {
    "10percentage": perc_10,
    "12percentage": perc_12,
    "collegeGPA": college_gpa,
    "CollegeTier": 1 if tier_label == "Tier 1" else 2,
    "CollegeCityTier": 1 if "1" in city_tier_label else 0,
    "English": english,
    "Logical": logical,
    "Quant": quant,
    "Domain": domain,
    "ComputerProgramming": coding,
    "conscientiousness": consc,
    "agreeableness": agree,
    "extraversion": extra,
    "nueroticism": neuro,
    "openess_to_experience": openn,
    "attempted_Domain": 1,
    "attempted_ComputerProgramming": 1,
    "Gender_m": 1 if gender_label == "Male" else 0,
    "Degree_Postgrad (M.Tech/MCA/MSc)": 1 if "M.Tech" in degree_label else 0,
    "Spec_ECE_Telecom": 1 if branch == "ECE / Telecom" else 0,
    "Spec_Electrical": 1 if branch == "Electrical" else 0,
    "Spec_Mechanical": 1 if branch == "Mechanical" else 0,
    "Spec_Civil": 1 if branch == "Civil / Other" else 0,
}

X_input = build_feature_vector(user_inputs, bundle)
model = bundle["model"]
if bundle.get("uses_scaled", False):
    X_pred = bundle["scaler"].transform(X_input)
else:
    X_pred = X_input

prob_high = float(model.predict_proba(X_pred)[0, 1])
q75_cut = bundle["salary_q75_threshold"]

# Compute nearest 50 empirical peers for realistic salary band estimate
peer_cols = ["collegeGPA", "Quant", "Logical", "English"]
peer_scaled = (df[peer_cols] - df[peer_cols].mean()) / df[peer_cols].std()
cand_scaled = (pd.Series([college_gpa, quant, logical, english], index=peer_cols) - df[peer_cols].mean()) / df[peer_cols].std()
dists = np.sqrt(((peer_scaled - cand_scaled) ** 2).sum(axis=1))
peers = df.loc[dists.nsmallest(50).index]
est_med = float(peers["Salary"].median())
est_p25 = float(peers["Salary"].quantile(0.25))
est_p75 = float(peers["Salary"].quantile(0.75))

tab1, tab2 = st.tabs(["🎯 Live Placement Predictor", "📊 Cohort Analytics & Benchmarks"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Top-Quartile Odds", f"{prob_high * 100:.1f}%", help=f"Probability of Salary >= INR {q75_cut:,.0f}")
    c2.metric("Placement Tier", "High Tier" if prob_high >= 0.45 else "Standard")
    c3.metric("Est. Median CTC", f"INR {est_med:,.0f}")
    c4.metric("Peer IQR Band", f"{est_p25/1e5:.1f}L – {est_p75/1e5:.1f}L")

    col_left, col_right = st.columns(2)
    with col_left:
        hist_df = df[df["Salary"] <= 1_200_000]
        fig_hist = px.histogram(
            hist_df, x="Salary", nbins=40, color="CollegeTier_Label",
            barmode="overlay", opacity=0.65,
            title="Salary Distribution vs. Peer Median (<= 12 LPA)",
            labels={"Salary": "Annual CTC (INR)", "CollegeTier_Label": "Tier"},
        )
        peer_pos = "top left" if est_med <= q75_cut else "top right"
        q3_pos = "top right" if est_med <= q75_cut else "top left"
        fig_hist.add_vline(
            x=est_med, line_dash="dash", line_color="#ff4b4b",
            annotation_text=f"Peer: {est_med/1e5:.2f}L", annotation_position=peer_pos,
        )
        fig_hist.add_vline(
            x=q75_cut, line_dash="dot", line_color="#00c853",
            annotation_text=f"Q3: {q75_cut/1e5:.2f}L", annotation_position=q3_pos,
        )
        fig_hist.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=70, b=40),
            height=420,
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_right:
        radar_cols = ["collegeGPA", "10percentage", "12percentage", "Quant", "Logical", "English", "ComputerProgramming"]
        radar_labels = ["GPA", "10th %", "12th %", "Quant", "Logical", "English", "Coding"]
        means = df[radar_cols].mean()
        stds = df[radar_cols].std()
        cand_vals = pd.Series([college_gpa, perc_10, perc_12, quant, logical, english, coding], index=radar_cols)
        cand_z = ((cand_vals - means) / stds).tolist()
        high_z = ((df[df["placed_tier"] == 1][radar_cols].mean() - means) / stds).tolist()

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(r=cand_z + cand_z[:1], theta=radar_labels + radar_labels[:1], fill="toself", name="Candidate"))
        fig_radar.add_trace(go.Scatterpolar(r=high_z + high_z[:1], theta=radar_labels + radar_labels[:1], fill="toself", name="Top-Quartile Avg"))
        fig_radar.update_layout(
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True, range=[-2, 2], gridcolor="rgba(128,128,128,0.3)"),
                angularaxis=dict(gridcolor="rgba(128,128,128,0.3)"),
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            title="Profile Comparison (Standardized Z-Scores)",
            legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="center", x=0.5),
            margin=dict(l=55, r=55, t=60, b=65),
            height=420,
        )
        st.plotly_chart(fig_radar, use_container_width=True)

with tab2:
    c_a, c_b = st.columns(2)
    with c_a:
        sample_df = df.sample(min(1000, len(df)), random_state=42)
        fig_scat = px.scatter(
            sample_df[sample_df["Salary"] <= 1_500_000],
            x="Quant", y="Salary", color="CollegeTier_Label", size="collegeGPA",
            hover_data=["English", "Logical", "GraduationYear"],
            title="Quant Score vs. Starting CTC by Institutional Tier",
            labels={"CollegeTier_Label": "Tier"},
        )
        fig_scat.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=70, b=40),
        )
        st.plotly_chart(fig_scat, use_container_width=True)

    with c_b:
        cohort = df[(df["GraduationYear"] >= 2010) & (df["GraduationYear"] <= 2015)]
        cohort_agg = cohort.groupby("GraduationYear")["Salary"].agg(["mean", "median"]).reset_index()
        fig_line = px.line(
            cohort_agg, x="GraduationYear", y=["mean", "median"], markers=True,
            title="Longitudinal Batch Cohort Salary Trend (2010–2015)",
            labels={"value": "Annual Salary (INR)", "variable": "Statistic"},
        )
        fig_line.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=70, b=40),
        )
        st.plotly_chart(fig_line, use_container_width=True)
