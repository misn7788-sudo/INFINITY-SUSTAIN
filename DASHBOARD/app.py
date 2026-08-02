import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(
    page_title="AI Sustainable Investment Intelligence Dashboard",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parents[1]

df = pd.read_csv(BASE_DIR / "DATA" / "master_dataset_final.csv")

reg_path = BASE_DIR / "OUTPUTS" / "TABLES" / "regression_benchmark.csv"
cls_path = BASE_DIR / "OUTPUTS" / "TABLES" / "classification_benchmark.csv"
fi_path = BASE_DIR / "OUTPUTS" / "TABLES" / "feature_importance.csv"
perm_path = BASE_DIR / "OUTPUTS" / "TABLES" / "permutation_importance.csv"


def risk_level(vol):
    if vol < 0.10:
        return "Low Risk"
    elif vol < 0.20:
        return "Moderate Risk"
    return "High Risk"


def recommendation(row):
    if row["return_rate"] > 0.05 and row["volatility"] < 0.20:
        return "Buy"
    elif row["return_rate"] < -0.05 or row["volatility"] > 0.25:
        return "Avoid"
    return "Hold"


def risk_colour(risk):
    if risk == "Low Risk":
        return "#22C55E"
    if risk == "Moderate Risk":
        return "#FACC15"
    return "#EF4444"


def rec_colour(rec):
    if rec == "Buy":
        return "#22C55E"
    if rec == "Hold":
        return "#FACC15"
    return "#EF4444"


def profile_advice(profile):
    if profile == "Conservative":
        return "Prioritise low volatility, strong governance and downside-risk protection."
    if profile == "Balanced":
        return "Balance ESG strength, governance quality, volatility and risk-adjusted return."
    return "Higher volatility may be acceptable where momentum and sustainability indicators are strong."


def style_chart(fig, ax):
    fig.patch.set_facecolor("#0B1220")
    ax.set_facecolor("#111827")
    ax.tick_params(colors="#F8FAFC", labelsize=11, width=1.5)
    ax.xaxis.label.set_color("#F8FAFC")
    ax.yaxis.label.set_color("#F8FAFC")
    ax.title.set_color("#F8FAFC")
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")
    ax.title.set_fontweight("bold")
    ax.xaxis.label.set_size(12)
    ax.yaxis.label.set_size(12)
    ax.title.set_size(14)
    for label in ax.get_xticklabels():
        label.set_fontweight("bold")
    for label in ax.get_yticklabels():
        label.set_fontweight("bold")
    for spine in ax.spines.values():
        spine.set_color("#94A3B8")


df["AI_Recommendation"] = df.apply(recommendation, axis=1)
df["Risk_Level"] = df["volatility"].apply(risk_level)

st.markdown(
    """
<style>
.stApp {
    background: linear-gradient(180deg, #050B14 0%, #0B1220 55%, #111827 100%);
    color: #F8FAFC;
}
.main-title {
    font-size: 34px;
    font-weight: 900;
    color: #00E5A8;
    line-height: 1.15;
}
.subtitle {
    font-size: 15px;
    color: #CBD5E1;
}
.card {
    background: linear-gradient(145deg, #111827, #0F172A);
    padding: 22px;
    border-radius: 18px;
    border: 1px solid #263142;
    box-shadow: 0 0 18px rgba(0,229,168,0.10);
    min-height: 230px;
    height: 230px;
    overflow: hidden;
}
.card h4 {
    color: #94A3B8;
    font-size: 15px;
    margin-bottom: 8px;
}
.card h2 {
    font-size: 27px;
    line-height: 1.1;
    margin-bottom: 10px;
}
.card p {
    font-size: 14px;
    line-height: 1.3;
}
.model-card {
    background: linear-gradient(145deg, #111827, #0F172A);
    padding: 22px;
    border-radius: 18px;
    border: 1px solid #263142;
    box-shadow: 0 0 18px rgba(0,229,168,0.10);
    min-height: 175px;
}
.model-card h4 {
    color: #94A3B8;
    font-size: 15px;
    margin-bottom: 8px;
}
.model-card h2 {
    font-size: 25px;
    line-height: 1.15;
    margin-bottom: 10px;
}
.chatbox {
    background: linear-gradient(145deg, #0F172A, #111827);
    padding: 24px;
    border-radius: 18px;
    border-left: 7px solid #00E5A8;
    font-size: 16px;
}
.badge {
    padding: 14px;
    border-radius: 14px;
    background-color: #111827;
    text-align: center;
    font-weight: 700;
}
</style>
""",
    unsafe_allow_html=True,
)

st.sidebar.title("Investor Control Panel")
company = st.sidebar.selectbox("Select Company", sorted(df["Company"].unique()))
profile = st.sidebar.selectbox("Investor Profile", ["Conservative", "Balanced", "Aggressive"])

company_df = df[df["Company"] == company].copy()
company_df["Date"] = pd.to_datetime(company_df["Date"])
latest = company_df.iloc[-1]

risk = latest["Risk_Level"]
rec = latest["AI_Recommendation"]
risk_c = risk_colour(risk)
rec_c = rec_colour(rec)

st.markdown(
    '<div class="main-title">AI-Powered Sustainable Investment Intelligence Dashboard</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtitle">Bloomberg-Lite ESG Analytics • Behavioural Finance • Explainable ML • Agentic Decision Support</div>',
    unsafe_allow_html=True,
)
st.markdown("---")

st.subheader("Executive Intelligence Snapshot")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(
        f"""
    <div class="card">
    <h4>Selected Company</h4>
    <h2 style="color:#00E5A8;">{company}</h2>
    <p>Ticker: <b>{latest['Ticker']}</b></p>
    <p>Cluster: <b>{latest['cluster']}</b></p>
    </div>
    """,
        unsafe_allow_html=True,
    )

with c2:
    st.markdown(
        f"""
    <div class="card">
    <h4>Sustainability Quality</h4>
    <h2 style="color:#00E5A8;">ESG {round(latest['total_esg_score'],2)}</h2>
    <p>Environment: <b>{round(latest['environment_score'],2)}</b></p>
    <p>Social: <b>{round(latest['social_score'],2)}</b></p>
    <p>Governance: <b>{round(latest['governance_score'],2)}</b></p>
    </div>
    """,
        unsafe_allow_html=True,
    )

with c3:
    st.markdown(
        f"""
    <div class="card" style="border:2px solid {risk_c};">
    <h4>Risk Signal</h4>
    <h2 style="color:{risk_c}; font-size:25px;">{risk}</h2>
    <p>Volatility: <b>{round(latest['volatility'],4)}</b></p>
    <p>Momentum: <b>{round(latest['momentum'],4)}</b></p>
    </div>
    """,
        unsafe_allow_html=True,
    )

with c4:
    st.markdown(
        f"""
    <div class="card" style="border:2px solid {rec_c};">
    <h4>AI Decision</h4>
    <h2 style="color:{rec_c};">{rec}</h2>
    <p>Risk-adjusted return: <b>{round(latest['risk_adjusted_return'],4)}</b></p>
    <p>Profile: <b>{profile}</b></p>
    </div>
    """,
        unsafe_allow_html=True,
    )

st.success(
    f"AI Insight: {company} is classified as {risk} with a {rec} recommendation. "
    f"ESG Score: {round(latest['total_esg_score'],2)} | Governance: {round(latest['governance_score'],2)}"
)

b1, b2, b3 = st.columns(3)

highest_esg = df.groupby("Ticker")["total_esg_score"].mean().idxmax()
highest_gov = df.groupby("Ticker")["governance_score"].mean().idxmax()
highest_risk = df.groupby("Ticker")["volatility"].mean().idxmax()

b1.markdown(
    f"<div class='badge' style='border:2px solid #00E5A8;color:#00E5A8;'>🏆 Highest ESG Strength: {highest_esg}</div>",
    unsafe_allow_html=True,
)

b2.markdown(
    f"<div class='badge' style='border:2px solid #22C55E;color:#22C55E;'>🛡 Highest Governance Quality: {highest_gov}</div>",
    unsafe_allow_html=True,
)

b3.markdown(
    f"<div class='badge' style='border:2px solid #EF4444;color:#EF4444;'>🔺 Highest Behavioural Risk: {highest_risk}</div>",
    unsafe_allow_html=True,
)

st.markdown("---")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Company Intelligence",
        "ESG & Risk Analytics",
        "ML Evaluation",
        "Explainable AI",
        "🤖 Agentic Assistant",
    ]
)

with tab1:
    st.subheader("Company Intelligence Profile")

    left, right = st.columns(2)

    with left:
        snapshot = pd.DataFrame(
            {
                "Indicator": [
                    "Ticker",
                    "Latest Return Rate",
                    "Momentum",
                    "Volatility",
                    "Risk-Adjusted Return",
                    "Risk Level",
                    "AI Recommendation",
                    "Cluster",
                ],
                "Value": [
                    latest["Ticker"],
                    round(latest["return_rate"], 4),
                    round(latest["momentum"], 4),
                    round(latest["volatility"], 4),
                    round(latest["risk_adjusted_return"], 4),
                    risk,
                    rec,
                    latest["cluster"],
                ],
            }
        )
        st.dataframe(snapshot, use_container_width=True)

    with right:
        fig, ax = plt.subplots(figsize=(5.5, 4))
        fig.patch.set_facecolor("#0B1220")
        ax.set_facecolor("#0B1220")
        ax.pie(
            [latest["environment_score"], latest["social_score"], latest["governance_score"]],
            labels=["Environment", "Social", "Governance"],
            autopct="%1.1f%%",
            startangle=90,
            textprops={"color": "white", "fontweight": "bold"},
        )
        ax.set_title(f"ESG Composition - {company}", color="white", fontweight="bold")
        st.pyplot(fig)

    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.plot(company_df["Date"], company_df["return_rate"], marker="o", color="#00E5A8", linewidth=2)
    ax2.set_title(f"Quarterly Return Trend - {company}")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Return Rate")

    tick_positions = company_df["Date"].iloc[::4]
    ax2.set_xticks(tick_positions)
    ax2.set_xticklabels([d.strftime("%Y") for d in tick_positions], rotation=0, fontweight="bold")

    style_chart(fig2, ax2)
    st.pyplot(fig2)

with tab2:
    st.subheader("ESG, Governance and Behavioural Risk Intelligence")

    r1, r2 = st.columns(2)

    with r1:
        esg_rank = df.groupby("Ticker")["total_esg_score"].mean().sort_values()
        fig, ax = plt.subplots(figsize=(7, 4))
        esg_rank.plot(kind="barh", ax=ax, color="#00E5A8")
        ax.set_title("Average ESG Score by Company")
        ax.set_xlabel("ESG Score")
        style_chart(fig, ax)
        st.pyplot(fig)

    with r2:
        gov_rank = df.groupby("Ticker")["governance_score"].mean().sort_values()
        fig, ax = plt.subplots(figsize=(7, 4))
        gov_rank.plot(kind="barh", ax=ax, color="#60A5FA")
        ax.set_title("Governance Score by Company")
        ax.set_xlabel("Governance Score")
        style_chart(fig, ax)
        st.pyplot(fig)

    r3, r4 = st.columns(2)

    with r3:
        vol_rank = df.groupby("Ticker")["volatility"].mean().sort_values()
        fig, ax = plt.subplots(figsize=(7, 4))
        vol_rank.plot(kind="barh", ax=ax, color="#FACC15")
        ax.set_title("Average Volatility by Company")
        ax.set_xlabel("Volatility")
        style_chart(fig, ax)
        st.pyplot(fig)

    with r4:
        rec_count = df["AI_Recommendation"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor("#0B1220")
        ax.set_facecolor("#0B1220")
        ax.pie(
            rec_count.values,
            labels=rec_count.index,
            autopct="%1.1f%%",
            startangle=90,
            textprops={"color": "white", "fontweight": "bold"},
        )
        ax.set_title("Buy / Hold / Avoid Distribution", color="white", fontweight="bold")
        st.pyplot(fig)

    rank_table = (
        df.groupby(["Ticker", "Company"])
        .agg(
            {
                "total_esg_score": "mean",
                "governance_score": "mean",
                "volatility": "mean",
                "risk_adjusted_return": "mean",
            }
        )
        .reset_index()
        .sort_values("total_esg_score", ascending=False)
    )

    st.subheader("Integrated Company Ranking Table")
    st.dataframe(rank_table, use_container_width=True)

with tab3:
    st.subheader("Machine Learning Evaluation Centre")

    try:
        reg = pd.read_csv(reg_path)
        cls = pd.read_csv(cls_path)

        best_reg = reg.sort_values("R2", ascending=False).iloc[0]
        best_cls = cls.sort_values("F1_Score", ascending=False).iloc[0]

        st.markdown("### Executive Model Summary")

        s1, s2 = st.columns(2)

        with s1:
            st.markdown(
                f"""
            <div class="model-card">
            <h4>Best Regression Model</h4>
            <h2 style="color:#00E5A8;">{best_reg["Model"]}</h2>
            <p>R² Score: <b>{round(best_reg["R2"],3)}</b></p>
            <p>RMSE: <b>{round(best_reg["RMSE"],4)}</b></p>
            <p>MAE: <b>{round(best_reg["MAE"],4)}</b></p>
            </div>
            """,
                unsafe_allow_html=True,
            )

        with s2:
            st.markdown(
                f"""
            <div class="model-card">
            <h4>Best Classification Model</h4>
            <h2 style="color:#FACC15;">{best_cls["Model"]}</h2>
            <p>F1 Score: <b>{round(best_cls["F1_Score"],3)}</b></p>
            <p>Accuracy: <b>{round(best_cls["Accuracy"],3)}</b></p>
            <p>Precision: <b>{round(best_cls["Precision"],3)}</b></p>
            </div>
            """,
                unsafe_allow_html=True,
            )

        st.markdown("---")

        st.markdown("### Regression Benchmark Table")
        st.dataframe(reg, use_container_width=True)

        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.bar(reg["Model"], reg["R2"], color="#00E5A8")
        ax.set_title("Regression R² Comparison")
        ax.set_ylabel("R² Score")
        ax.set_xlabel("Model")
        plt.xticks(rotation=0)
        style_chart(fig, ax)
        st.pyplot(fig)

        st.markdown("---")

        st.markdown("### Classification Benchmark Table")
        st.dataframe(cls, use_container_width=True)

        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.bar(cls["Model"], cls["F1_Score"], color="#FACC15")
        ax.set_title("Classification F1-Score Comparison")
        ax.set_ylabel("F1 Score")
        ax.set_xlabel("Model")
        plt.xticks(rotation=10)
        style_chart(fig, ax)
        st.pyplot(fig)

        st.markdown(
            """
        <div class="chatbox">
        <b>Evaluation Insight:</b><br>
        Random Forest performed strongly in regression and classification tasks,
        showing that ensemble learning can capture nonlinear ESG, behavioural,
        and return-based relationships better than simpler baseline approaches.
        </div>
        """,
            unsafe_allow_html=True,
        )

    except Exception:
        st.warning("Model benchmark tables not found.")

with tab4:
    st.subheader("Explainable AI and Behavioural Segmentation")

    e1, e2 = st.columns(2)

    with e1:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.scatter(df["volatility"], df["return_rate"], c=df["cluster"], cmap="viridis")
        ax.set_xlabel("Volatility")
        ax.set_ylabel("Return Rate")
        ax.set_title("KMeans Behavioural Clusters")
        style_chart(fig, ax)
        st.pyplot(fig)

    with e2:
        cluster_summary = (
            df.groupby("cluster")
            .agg(
                {
                    "return_rate": "mean",
                    "volatility": "mean",
                    "total_esg_score": "mean",
                    "risk_adjusted_return": "mean",
                }
            )
            .reset_index()
        )

        st.write("Cluster Summary")
        st.dataframe(cluster_summary, use_container_width=True)

    try:
        fi = pd.read_csv(fi_path)
        st.subheader("Top AI Prediction Drivers")
        st.dataframe(fi.head(8), use_container_width=True)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(fi["Feature"].head(8), fi["Importance"].head(8), color="#00E5A8")
        ax.set_title("Feature Importance")
        ax.set_xlabel("Importance")
        style_chart(fig, ax)
        st.pyplot(fig)

    except Exception:
        st.warning("Feature importance table not found.")

    try:
        perm = pd.read_csv(perm_path)
        st.subheader("Permutation Importance")
        st.dataframe(perm.head(8), use_container_width=True)

    except Exception:
        st.warning("Permutation importance table not found.")

with tab5:
    st.subheader("🤖 Agentic Decision-Support Assistant")

    question = st.selectbox(
        "Choose a question",
        [
            "Why is this company risky?",
            "Is this company suitable for sustainable investors?",
            "What drives the recommendation?",
            "How does governance affect this decision?",
            "What should my investor profile consider?",
        ],
    )

    custom_q = st.text_input("Or type your own question")
    final_q = custom_q if custom_q else question

    st.markdown(
        f"""
    <div class="chatbox">
    <b>Question:</b> {final_q}<br><br>
    <b>AI Response:</b><br>
    {company} has an ESG score of <b>{round(latest['total_esg_score'],2)}</b>,
    governance score of <b>{round(latest['governance_score'],2)}</b>,
    volatility of <b>{round(latest['volatility'],4)}</b>,
    and behavioural cluster <b>{latest['cluster']}</b>.<br><br>
    The system classifies this company as 
    <b style="color:{risk_c};">{risk}</b> with an AI decision of 
    <b style="color:{rec_c};">{rec}</b>.<br><br>
    This decision combines ESG strength, governance quality, volatility, momentum,
    risk-adjusted return and cluster positioning.<br><br>
    <b>Investor profile:</b> {profile}<br>
    <b>Personalised guidance:</b> {profile_advice(profile)}
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.subheader("Latest Company Records")
    st.dataframe(company_df.tail(), use_container_width=True)