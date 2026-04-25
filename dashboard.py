# streamlit run dashboard.py
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="IIT Bhilai Mess Dashboard",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem 1.4rem;
        border-radius: 12px;
        color: #ffffff !important;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .metric-card h2 { margin: 0; font-size: 2rem; color: #ffffff !important; }
    .metric-card p  { margin: 0; font-size: 0.85rem; color: #ffffff !important; opacity: 0.95; }

    .insight-box {
        background: #1e2a4a;
        border-left: 4px solid #7c9ef8;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        margin: 0.5rem 0 0.8rem;
        font-size: 0.93rem;
        color: #e8eeff !important;
        line-height: 1.6;
    }
    .insight-box strong, .insight-box b {
        color: #a8c1ff !important;
    }
    .section-header {
        font-size: 1.25rem;
        font-weight: 700;
        color: #c8d8ff !important;
        margin: 1.2rem 0 0.6rem;
        border-bottom: 2px solid #3a4a7a;
        padding-bottom: 4px;
    }
    div[data-testid="stMetric"] { background:#1e2a4a; border-radius:10px; padding:0.5rem; }
    div[data-testid="stMetric"] label, div[data-testid="stMetric"] div { color: #e8eeff !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_data.csv")
    return df

df = load_data()

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://www.iitbhilai.ac.in/images/logo.png", width=120)
    st.title("🍽️ Mess Survey")
    st.markdown("**IIT Bhilai · April 2026**")
    st.divider()

    page = st.radio("Navigate to", [
        "📊 Overview",
        "🏠 Demographics",
        "🍛 Mess Satisfaction",
        "🥡 Food Habits",
        "💸 Spending & Delivery",
        "🤖 ML Model",
        "💡 Insights"
    ])

    st.divider()
    st.caption(f"Total Responses: **{len(df)}**")
    st.caption("Dataset: Mess Preferences Survey")

# ─────────────────────────────────────────────
# HELPER
# ─────────────────────────────────────────────
PALETTE = px.colors.qualitative.Pastel

def insight(text):
    st.markdown(f'<div class="insight-box">💡 {text}</div>', unsafe_allow_html=True)

def section(text):
    st.markdown(f'<div class="section-header">{text}</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════
# PAGE: OVERVIEW
# ══════════════════════════════════════════════
if page == "📊 Overview":
    st.title("📊 IIT Bhilai Mess Preferences — Survey Dashboard")
    st.markdown("A comprehensive analysis of **110 student responses** on mess food quality, habits, and spending patterns.")

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown('<div class="metric-card"><h2>110</h2><p>Total Respondents</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><h2>{df["quality_score"].mean():.1f}/5</h2><p>Avg Quality Score</p></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><h2>{df["price_score"].mean():.1f}/5</h2><p>Avg Price Score</p></div>', unsafe_allow_html=True)
    with c4:
        pos = ((df["recommend_mess"].isin(["Definitely Yes","Probably Yes"])).sum() / len(df) * 100)
        st.markdown(f'<div class="metric-card"><h2>{pos:.0f}%</h2><p>Positive Recommendation</p></div>', unsafe_allow_html=True)
    with c5:
        avg_spend = df["spending_num"].mean()
        st.markdown(f'<div class="metric-card"><h2>₹{avg_spend:.0f}</h2><p>Avg Daily Spending</p></div>', unsafe_allow_html=True)

    st.divider()

    # Overview charts
    col1, col2 = st.columns(2)

    with col1:
        section("Mess Recommendation")
        rec = df["recommend_mess"].value_counts().reset_index()
        rec.columns = ["Response", "Count"]
        fig = px.pie(rec, names="Response", values="Count",
                     color_discrete_sequence=PALETTE, hole=0.45)
        fig.update_layout(margin=dict(t=10,b=10), legend_title_text="Response")
        st.plotly_chart(fig, use_container_width=True)
        insight(f"Only **{(df['recommend_mess']=='Definitely Yes').sum()}** students would definitely recommend the mess. **{(df['recommend_mess']=='No').sum()}** would not.")

    with col2:
        section("Quality & Price Ratings Distribution")
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Quality", "Price"))
        q_counts = df["quality_score"].value_counts().sort_index()
        p_counts = df["price_score"].value_counts().sort_index()
        fig.add_trace(go.Bar(x=q_counts.index.astype(str), y=q_counts.values,
                             marker_color="#667eea", name="Quality"), row=1, col=1)
        fig.add_trace(go.Bar(x=p_counts.index.astype(str), y=p_counts.values,
                             marker_color="#f6a623", name="Price"), row=1, col=2)
        fig.update_layout(showlegend=False, margin=dict(t=30,b=10))
        st.plotly_chart(fig, use_container_width=True)
        insight(f"Mean quality: **{df['quality_score'].mean():.2f}/5** | Mean price satisfaction: **{df['price_score'].mean():.2f}/5** — students are marginally more critical of quality than price.")

    col3, col4 = st.columns(2)
    with col3:
        section("Healthy Habits Self-Assessment")
        hh = df["healthy_habits"].value_counts().reset_index()
        hh.columns = ["Habit", "Count"]
        fig = px.bar(hh, x="Count", y="Habit", orientation="h",
                     color="Count", color_continuous_scale="Purples")
        fig.update_layout(margin=dict(t=10,b=10), coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        section("Mess Skipping Frequency")
        sf = df["skip_mess_freq"].value_counts().reset_index()
        sf.columns = ["Frequency", "Count"]
        order = ["Never – I always eat at mess","Rarely","Once a week","2–3 times a week","4–5 times a week","Every day"]
        sf["Frequency"] = pd.Categorical(sf["Frequency"], categories=order, ordered=True)
        sf = sf.sort_values("Frequency")
        fig = px.bar(sf, x="Frequency", y="Count",
                     color="Count", color_continuous_scale="Blues")
        fig.update_layout(margin=dict(t=10,b=10), xaxis_tickangle=-30, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════
# PAGE: DEMOGRAPHICS
# ══════════════════════════════════════════════
elif page == "🏠 Demographics":
    st.title("🏠 Demographics")

    col1, col2 = st.columns(2)
    with col1:
        section("Gender Distribution")
        g = df["gender"].value_counts().reset_index()
        g.columns = ["Gender","Count"]
        fig = px.pie(g, names="Gender", values="Count",
                     color_discrete_sequence=["#4C72B0","#DD8452"], hole=0.4)
        fig.update_layout(margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)
        insight("**80.9%** of respondents are male — survey skews heavily towards male students.")

    with col2:
        section("Food Preference")
        fp = df["food_pref"].value_counts().reset_index()
        fp.columns = ["Pref","Count"]
        fig = px.pie(fp, names="Pref", values="Count",
                     color_discrete_sequence=["#55A868","#DD8452"], hole=0.4)
        fig.update_layout(margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)
        insight("**58.2%** prefer non-vegetarian food, shaping demand across different messes.")

    col3, col4 = st.columns(2)
    with col3:
        section("Year of Study")
        yr = df["year"].value_counts().reset_index()
        yr.columns = ["Year","Count"]
        fig = px.bar(yr, x="Year", y="Count", color="Year",
                     color_discrete_sequence=PALETTE)
        fig.update_layout(showlegend=False, margin=dict(t=10,b=10), xaxis_tickangle=-15)
        st.plotly_chart(fig, use_container_width=True)
        insight("**1st & 2nd year** students dominate (91%), providing a fresh perspective on mess satisfaction.")

    with col4:
        section("Hostel Distribution")
        h = df["hostel"].value_counts().reset_index()
        h.columns = ["Hostel","Count"]
        fig = px.bar(h, x="Hostel", y="Count", color="Hostel",
                     color_discrete_sequence=PALETTE)
        fig.update_layout(showlegend=False, margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)

    section("Gender × Food Preference Cross-tab")
    ct = pd.crosstab(df["gender"], df["food_pref"]).reset_index()
    ct_melted = ct.melt(id_vars="gender", var_name="Preference", value_name="Count")
    fig = px.bar(ct_melted, x="gender", y="Count", color="Preference",
                 barmode="group", color_discrete_sequence=["#55A868","#DD8452"])
    fig.update_layout(margin=dict(t=10,b=10))
    st.plotly_chart(fig, use_container_width=True)



# PAGE: MESS SATISFACTION

elif page == "🍛 Mess Satisfaction":
    st.title("🍛 Mess Usage & Satisfaction")

    col1, col2 = st.columns(2)
    with col1:
        section("Mess Usage")
        mu = df["mess_used"].value_counts().reset_index()
        mu.columns = ["Mess","Count"]
        fig = px.bar(mu, x="Count", y="Mess", orientation="h",
                     color="Count", color_continuous_scale="Teal")
        fig.update_layout(margin=dict(t=10,b=10), coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        section("Average Quality Score by Mess")
        ms = df.groupby("mess_used")["quality_score"].mean().sort_values().reset_index()
        ms.columns = ["Mess","Avg Quality"]
        fig = px.bar(ms, x="Avg Quality", y="Mess", orientation="h",
                     color="Avg Quality", color_continuous_scale="RdYlGn",
                     range_color=[1,5])
        fig.update_layout(margin=dict(t=10,b=10), coloraxis_showscale=True)
        st.plotly_chart(fig, use_container_width=True)
        best = ms.iloc[-1]
        insight(f"**{best['Mess']}** has the highest avg quality score: **{best['Avg Quality']:.2f}/5**.")

    col3, col4 = st.columns(2)
    with col3:
        section("Best Meal Time at Mess")
        bm = df["best_meal_time"].value_counts().reset_index()
        bm.columns = ["Meal","Count"]
        fig = px.pie(bm, names="Meal", values="Count",
                     color_discrete_sequence=PALETTE, hole=0.35)
        fig.update_layout(margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)
        insight("Lunch tends to get the best meal-time rating from students.")

    with col4:
        section("Meals Per Day")
        mpd = df["meals_per_day"].value_counts().reset_index()
        mpd.columns = ["Meals","Count"]
        fig = px.bar(mpd, x="Meals", y="Count", color="Meals",
                     color_discrete_sequence=PALETTE)
        fig.update_layout(showlegend=False, margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)
        insight(f"**{(df['meals_per_day']=='3 meals').sum()}** students eat 3 meals/day; many skip at least one.")

    section("Most Desired Mess Improvements")
    all_imp = []
    for row in df["improvements"].dropna():
        for item in str(row).split(";"):
            all_imp.append(item.strip())
    imp_series = pd.Series(all_imp).value_counts().reset_index()
    imp_series.columns = ["Improvement","Votes"]
    fig = px.bar(imp_series.head(10), x="Votes", y="Improvement", orientation="h",
                 color="Votes", color_continuous_scale="Oranges")
    fig.update_layout(margin=dict(t=10,b=10), coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)
    insight(f"Top demand: **{imp_series.iloc[0]['Improvement']}** with **{imp_series.iloc[0]['Votes']}** votes.")

    section("Quality vs Price Score Scatter (by Mess)")
    fig = px.scatter(df, x="quality_score", y="price_score",
                     color="mess_used", symbol="gender",
                     size_max=12, opacity=0.7,
                     labels={"quality_score":"Quality Score","price_score":"Price Score"},
                     color_discrete_sequence=PALETTE)
    fig.update_layout(margin=dict(t=10,b=10))
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════
# PAGE: FOOD HABITS
# ══════════════════════════════════════════════
elif page == "🥡 Food Habits":
    st.title("🥡 Food Habits & Health")

    col1, col2 = st.columns(2)
    with col1:
        section("Junk Food Frequency")
        jf = df["junk_food_freq"].value_counts().reset_index()
        jf.columns = ["Frequency","Count"]
        order = ["Never","Rarely","Once a week","2–3 times a week","4–5 times a week","Every day"]
        jf["Frequency"] = pd.Categorical(jf["Frequency"], categories=order, ordered=True)
        jf = jf.sort_values("Frequency")
        fig = px.bar(jf, x="Frequency", y="Count",
                     color="Count", color_continuous_scale="Reds")
        fig.update_layout(margin=dict(t=10,b=10), xaxis_tickangle=-20, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
        pct = (df["junk_num"] >= 3).mean() * 100
        insight(f"**{pct:.1f}%** of students eat junk food 3 or more times a week.")

    with col2:
        section("Fruits & Vegetables Frequency")
        fv = df["fruits_veg_freq"].value_counts().reset_index()
        fv.columns = ["Frequency","Count"]
        fig = px.bar(fv, x="Count", y="Frequency", orientation="h",
                     color="Count", color_continuous_scale="Greens")
        fig.update_layout(margin=dict(t=10,b=10), coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        section("Junk Food by Gender")
        jg = df.groupby("gender")["junk_num"].mean().reset_index()
        jg.columns = ["Gender","Avg Junk Score"]
        fig = px.bar(jg, x="Gender", y="Avg Junk Score", color="Gender",
                     color_discrete_sequence=["#4C72B0","#DD8452"])
        fig.update_layout(showlegend=False, margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)
        m = jg[jg["Gender"]=="Male"]["Avg Junk Score"].values[0]
        f = jg[jg["Gender"]=="Female"]["Avg Junk Score"].values[0]
        insight(f"Male avg junk score: **{m:.2f}** | Female: **{f:.2f}** (scale 0–5).")

    with col4:
        section("Breakfast Frequency")
        bf = df["breakfast_freq"].value_counts().reset_index()
        bf.columns = ["Frequency","Count"]
        fig = px.pie(bf, names="Frequency", values="Count",
                     color_discrete_sequence=PALETTE, hole=0.35)
        fig.update_layout(margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)

    section("Meal Skipped Most Often")
    ms = df["meal_skipped"].value_counts().reset_index()
    ms.columns = ["Meal","Count"]
    fig = px.bar(ms, x="Meal", y="Count", color="Meal",
                 color_discrete_sequence=PALETTE)
    fig.update_layout(showlegend=False, margin=dict(t=10,b=10))
    st.plotly_chart(fig, use_container_width=True)
    insight(f"**{ms.iloc[0]['Meal']}** is the most commonly skipped meal (**{ms.iloc[0]['Count']}** students).")

    section("Most Common Reason for Skipping")
    sr = df["skip_reason"].value_counts().reset_index()
    sr.columns = ["Reason","Count"]
    fig = px.bar(sr, x="Count", y="Reason", orientation="h",
                 color="Count", color_continuous_scale="Purples")
    fig.update_layout(margin=dict(t=10,b=10), coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════
# PAGE: SPENDING & DELIVERY
# ══════════════════════════════════════════════
elif page == "💸 Spending & Delivery":
    st.title("💸 Spending & Food Delivery")

    col1, col2 = st.columns(2)
    with col1:
        section("Daily Spending Outside Mess")
        ds = df["daily_spending"].value_counts().reset_index()
        ds.columns = ["Spending","Count"]
        spend_order = ["₹0 – I only eat at mess","Less than ₹50","₹50 – ₹100",
                       "₹100 – ₹150","₹150 – ₹200","More than ₹200"]
        ds["Spending"] = pd.Categorical(ds["Spending"], categories=spend_order, ordered=True)
        ds = ds.sort_values("Spending")
        fig = px.bar(ds, x="Spending", y="Count",
                     color="Count", color_continuous_scale="Blues")
        fig.update_layout(margin=dict(t=10,b=10), xaxis_tickangle=-25, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
        insight(f"Average daily spend outside mess: **₹{df['spending_num'].mean():.0f}**")

    with col2:
        section("Zomato / Swiggy Order Frequency")
        zf = df["zomato_freq"].value_counts().reset_index()
        zf.columns = ["Frequency","Count"]
        order = ["Never","Rarely","Once a week","2–3 times a week","4–5 times a week","Every day"]
        zf["Frequency"] = pd.Categorical(zf["Frequency"], categories=order, ordered=True)
        zf = zf.sort_values("Frequency")
        fig = px.bar(zf, x="Frequency", y="Count",
                     color="Count", color_continuous_scale="Oranges")
        fig.update_layout(margin=dict(t=10,b=10), xaxis_tickangle=-20, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
        pct_rare = (df["zomato_num"] <= 1).mean() * 100
        insight(f"**{pct_rare:.1f}%** of students rarely or never order from Swiggy/Zomato.")

    col3, col4 = st.columns(2)
    with col3:
        section("Average Spending by Year of Study")
        sy = df.groupby("year")["spending_num"].mean().sort_values().reset_index()
        sy.columns = ["Year","Avg Spending"]
        fig = px.bar(sy, x="Year", y="Avg Spending", color="Year",
                     color_discrete_sequence=PALETTE)
        fig.update_layout(showlegend=False, margin=dict(t=10,b=10), xaxis_tickangle=-10)
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        section("Lunch Location")
        # simplify multi-select to primary location
        def primary_loc(val):
            if pd.isna(val): return "Unknown"
            parts = str(val).split(",")
            return parts[0].strip()
        loc = df["lunch_location"].apply(primary_loc).value_counts().reset_index()
        loc.columns = ["Location","Count"]
        fig = px.pie(loc, names="Location", values="Count",
                     color_discrete_sequence=PALETTE, hole=0.35)
        fig.update_layout(margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)
        insight("Most students have lunch at the **hostel mess**, but a notable share orders online.")

    section("Spending vs Zomato Frequency (Bubble Chart)")
    fig = px.scatter(df, x="zomato_num", y="spending_num",
                     color="gender", size="junk_num",
                     size_max=18, opacity=0.7,
                     labels={"zomato_num":"Zomato Frequency (0–5)","spending_num":"Daily Spending (₹)"},
                     color_discrete_sequence=["#4C72B0","#DD8452"])
    fig.update_layout(margin=dict(t=10,b=10))
    st.plotly_chart(fig, use_container_width=True)
    corr = df[["zomato_num","spending_num"]].corr().iloc[0,1]
    insight(f"Correlation between Zomato usage and spending: **{corr:.2f}** — students who order more spend significantly more.")


# ══════════════════════════════════════════════
# PAGE: ML MODEL
# ══════════════════════════════════════════════
elif page == "🤖 ML Model":
    st.title("🤖 Machine Learning — Predicting Mess Recommendation")
    st.markdown("""
    **Goal:** Predict whether a student will recommend the mess (*Definitely Yes / Probably Yes* → **Positive**, else **Negative**).  
    Features used: quality score, price score, junk food frequency, Zomato frequency, mess skip frequency, daily spending, and hostel.
    """)

    # Prepare data
    df_ml = df.copy()
    df_ml["recommend_binary"] = df_ml["recommend_mess"].isin(["Definitely Yes","Probably Yes"]).astype(int)

    features = ["quality_score","price_score","junk_num","zomato_num","skip_mess_num","spending_num"]
    cat_features = ["hostel","food_pref","gender"]

    le = {}
    for cf in cat_features:
        le[cf] = LabelEncoder()
        df_ml[cf + "_enc"] = le[cf].fit_transform(df_ml[cf].astype(str))

    feat_cols = features + [cf + "_enc" for cf in cat_features]
    df_clean = df_ml[feat_cols + ["recommend_binary"]].dropna()

    X = df_clean[feat_cols]
    y = df_clean["recommend_binary"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    # Two models
    lr = LogisticRegression(max_iter=500, random_state=42)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    lr.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    lr_acc = accuracy_score(y_test, lr.predict(X_test))
    rf_acc = accuracy_score(y_test, rf.predict(X_test))

    # ── Model comparison ──
    section("Model Accuracy Comparison")
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Logistic Regression Accuracy", f"{lr_acc*100:.1f}%")
    with c2:
        st.metric("Random Forest Accuracy", f"{rf_acc*100:.1f}%")

    best_model = rf if rf_acc >= lr_acc else lr
    best_name = "Random Forest" if rf_acc >= lr_acc else "Logistic Regression"
    st.success(f"✅ Best model: **{best_name}** ({max(lr_acc,rf_acc)*100:.1f}% accuracy on test set)")

    col1, col2 = st.columns(2)

    with col1:
        section("Confusion Matrix (Random Forest)")
        cm = confusion_matrix(y_test, rf.predict(X_test))
        fig = px.imshow(cm, text_auto=True,
                        labels=dict(x="Predicted", y="Actual", color="Count"),
                        x=["Negative","Positive"], y=["Negative","Positive"],
                        color_continuous_scale="Blues")
        fig.update_layout(margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        section("Feature Importance (Random Forest)")
        fi = pd.DataFrame({
            "Feature": feat_cols,
            "Importance": rf.feature_importances_
        }).sort_values("Importance", ascending=True)
        fig = px.bar(fi, x="Importance", y="Feature", orientation="h",
                     color="Importance", color_continuous_scale="Purples")
        fig.update_layout(margin=dict(t=10,b=10), coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    section("Classification Report")
    report = classification_report(y_test, rf.predict(X_test),
                                   target_names=["Negative","Positive"], output_dict=True)
    report_df = pd.DataFrame(report).T.round(2)
    st.dataframe(report_df.style.background_gradient(cmap="YlGn", axis=None), use_container_width=True)

    # ── Live Predictor ──
    st.divider()
    section("🎯 Live Prediction — Will a student recommend the mess?")
    st.markdown("Adjust the sliders and hit **Predict** to see what the model says.")

    p1, p2 = st.columns(2)
    with p1:
        q = st.slider("Quality Score", 1, 5, 3)
        p = st.slider("Price Score", 1, 5, 2)
        junk = st.slider("Junk Food Frequency (0=Never, 5=Everyday)", 0, 5, 2)
        zom = st.slider("Zomato Frequency (0=Never, 5=Everyday)", 0, 5, 1)
    with p2:
        skip = st.slider("Mess Skip Frequency (0=Never, 5=Everyday)", 0, 5, 2)
        spend = st.number_input("Daily Spending Outside Mess (₹)", 0, 225, 75, step=25)
        hostel_choice = st.selectbox("Hostel", df["hostel"].unique())
        food_choice = st.selectbox("Food Preference", df["food_pref"].unique())
        gender_choice = st.selectbox("Gender", df["gender"].unique())

    if st.button("🔮 Predict", type="primary"):
        h_enc = le["hostel"].transform([hostel_choice])[0] if hostel_choice in le["hostel"].classes_ else 0
        f_enc = le["food_pref"].transform([food_choice])[0] if food_choice in le["food_pref"].classes_ else 0
        g_enc = le["gender"].transform([gender_choice])[0] if gender_choice in le["gender"].classes_ else 0
        row = [[q, p, junk, zom, skip, spend, h_enc, f_enc, g_enc]]
        pred = rf.predict(row)[0]
        prob = rf.predict_proba(row)[0]
        if pred == 1:
            st.success(f"✅ **Likely to Recommend** — Probability: {prob[1]*100:.1f}%")
        else:
            st.error(f"❌ **Unlikely to Recommend** — Probability: {prob[0]*100:.1f}%")
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob[1]*100,
            title={"text":"Recommendation Probability (%)"},
            gauge={"axis":{"range":[0,100]},
                   "bar":{"color":"#667eea"},
                   "steps":[{"range":[0,40],"color":"#ffcccc"},
                             {"range":[40,60],"color":"#fff3cc"},
                             {"range":[60,100],"color":"#ccf0d8"}]}
        ))
        fig.update_layout(height=280, margin=dict(t=30,b=10))
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════
# PAGE: INSIGHTS
# ══════════════════════════════════════════════
elif page == "💡 Insights":
    st.title("💡 Key Insights & Recommendations")

    # ── Extra CSS scoped to this page ──
    st.markdown("""
    <style>
    .finding-card {
        background: #1e2a4a;
        border: 1.5px solid #3a4a7a;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.3);
    }
    .finding-card .fc-title {
        font-size: 1rem;
        font-weight: 700;
        color: #a8c1ff;
        margin-bottom: 0.35rem;
    }
    .finding-card .fc-body {
        font-size: 0.92rem;
        color: #d0d8f0;
        line-height: 1.6;
    }
    .finding-card .fc-body b { color: #a8c1ff; }
    .rec-card {
        background: #162032;
        border-left: 5px solid #4f8ef7;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.6rem;
        color: #d0e4ff;
        font-size: 0.93rem;
        line-height: 1.6;
    }
    .rec-card strong { color: #7cb8ff; }
    .heatmap-note {
        background: #1e2a10;
        border-left: 5px solid #85c74a;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-top: 0.5rem;
        color: #d4f0a8;
        font-size: 0.93rem;
        line-height: 1.6;
    }
    .heatmap-note strong { color: #aaee66; }
    </style>
    """, unsafe_allow_html=True)

    # ── KPI row ──
    section("📌 Survey Snapshot")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Respondents", "110")
    col2.metric("Avg Quality Rating", f"{df['quality_score'].mean():.2f} / 5")
    col3.metric("Positive Rec. Rate",
                f"{(df['recommend_mess'].isin(['Definitely Yes','Probably Yes'])).mean()*100:.1f}%")

    st.divider()

    # ── Key Findings as clean white cards ──
    section("🔍 Key Findings")
    findings = [
        ("👨‍🎓 Demographics",
         f"Respondents are overwhelmingly 1st/2nd-year male Btech students (89 male, 104 Btech out of 110). "
         f"Findings may not fully represent senior or postgraduate students."),
        ("🍛 Mess Quality",
         f"Average quality score is only <b>{df['quality_score'].mean():.2f}/5</b> — students rate mess food as mediocre. "
         f"Galav (Non-veg) and Gopal mess have the highest footfall."),
        ("💰 Price Satisfaction",
         f"Price satisfaction (<b>{df['price_score'].mean():.2f}/5</b>) is lower than quality, "
         f"meaning students do not feel they get value for money."),
        ("🚫 Skipping Meals",
         f"<b>{(df['meal_skipped']=='Breakfast').sum()}</b> students skip breakfast most often. "
         f"Tight morning schedules and early class timings are the likely culprits."),
        ("🍔 Junk Food Habits",
         f"<b>{(df['junk_num']>=3).sum()} students ({(df['junk_num']>=3).mean()*100:.1f}%)</b> eat junk food "
         f"3 or more times a week — a concern for campus health and wellness initiatives."),
        ("📦 Delivery Apps",
         f"Average Zomato/Swiggy usage is <b>{df['zomato_num'].mean():.1f}/5</b>. "
         f"Most students order rarely, but those who do spend significantly more overall."),
        ("💸 Spending",
         f"Average daily spend outside mess is <b>₹{df['spending_num'].mean():.0f}</b>. "
         f"Strong correlation (r = {df[['zomato_num','spending_num']].corr().iloc[0,1]:.2f}) "
         f"between delivery app usage and spending."),
        ("👍 Recommendation",
         f"Only <b>7 students</b> would 'Definitely Yes' recommend the mess. "
         f"<b>40 are 'Not Sure'</b> and <b>24 said No</b> — indicating significant room for improvement."),
    ]

    col_a, col_b = st.columns(2)
    for i, (title, body) in enumerate(findings):
        target = col_a if i % 2 == 0 else col_b
        with target:
            st.markdown(f"""
            <div class="finding-card">
                <div class="fc-title">{title}</div>
                <div class="fc-body">{body}</div>
            </div>
            """, unsafe_allow_html=True)

    st.divider()

    # ── Recommendations ──
    section("🛠️ Recommendations for IIT Bhilai Administration")
    recs = [
        ("🍳 Improve breakfast options & timing",
         "Skipping breakfast is the #1 problem. Consider extending breakfast hours or adding grab-and-go counters before 8 AM classes."),
        ("⭐ Focus on quality over quantity",
         "Students rate quality poorly. Regular surprise quality audits and monthly student feedback panels can drive improvement."),
        ("💵 Address price perception",
         "Even if prices are reasonable, students don't feel they get value. Better presentation and consistent portion sizes can shift this perception."),
        ("🥦 Reduce junk food dependency",
         "Partner with health initiatives to promote fruit and vegetable counters and subsidise healthy snacks near hostel common areas."),
        ("📱 Digital feedback system",
         "Implement a real-time daily mess rating app so the kitchen team gets immediate feedback and can course-correct quickly."),
        ("🎯 Target 2nd-year students",
         "1st years are still adjusting; 2nd-year students have formed stronger opinions and are most at risk of switching permanently to delivery apps."),
    ]
    for rec_title, rec_body in recs:
        st.markdown(f"""
        <div class="rec-card">
            <strong>{rec_title}</strong><br>{rec_body}
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # ── Correlation Heatmap ──
    section("📊 Correlation Heatmap — Numeric Variables")
    num_cols = ["quality_score","price_score","junk_num","zomato_num","skip_mess_num","spending_num"]
    corr = df[num_cols].corr()
    fig = px.imshow(
        corr, text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1, aspect="auto",
        labels=dict(color="Correlation")
    )
    fig.update_traces(textfont_size=13, textfont_color="black")
    fig.update_layout(margin=dict(t=20, b=10), font=dict(color="#1a1f3c"))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    <div class="heatmap-note">
        <strong>Reading the heatmap:</strong> Red = positive correlation, Blue = negative.
        Quality score and price score move together (students who rate quality higher also rate price better).
        Zomato usage has a strong positive link with daily spending — students ordering more spend considerably more outside the mess.
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ── Download ──
    section("📥 Download Cleaned Dataset")
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download CSV",
        data=csv,
        file_name="cleaned_data.csv",
        mime="text/csv"
    )