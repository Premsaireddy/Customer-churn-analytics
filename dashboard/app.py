"""
dashboard/app.py
-----------------
Streamlit Customer Churn Analytics Dashboard
Run: streamlit run dashboard/app.py
"""

import os, sys, json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from preprocessing import run_pipeline, clean, engineer_features, encode, NUMERIC_COLS
from predict import align_features, risk_tier, recommend

# ── Page config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Analytics",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"]  { font-family: 'DM Sans', sans-serif; }
.main { background: #0f1117; }

.metric-card {
    background: linear-gradient(135deg, #1a1d2e 0%, #16192a 100%);
    border: 1px solid #2d3154;
    border-radius: 12px;
    padding: 20px 24px;
    margin: 4px 0;
}
.metric-value { font-size: 2.2rem; font-weight: 700; color: #e2e8f0; line-height: 1; }
.metric-label { font-size: 0.8rem; color: #94a3b8; text-transform: uppercase;
                letter-spacing: 0.08em; margin-top: 4px; }
.metric-delta { font-size: 0.85rem; margin-top: 6px; }

.risk-critical { color: #f87171; }
.risk-high     { color: #fb923c; }
.risk-medium   { color: #fbbf24; }
.risk-low      { color: #4ade80; }

.section-header {
    font-size: 1.1rem; font-weight: 600; color: #e2e8f0;
    border-left: 3px solid #6366f1; padding-left: 10px;
    margin: 20px 0 12px 0;
}
</style>
""", unsafe_allow_html=True)

# ── Data loading ──────────────────────────────────────────────────
BASE = os.path.join(os.path.dirname(__file__), "..")

# Columns in the raw Telco CSV use spaced names such as
# "Senior Citizen", "Tenure Months", and "Monthly Charges".
# The training/preprocessing code uses compact names such as
# "SeniorCitizen", "tenure", and "MonthlyCharges".
# This mapping keeps the dashboard, prediction file, and training pipeline aligned.
COLUMN_RENAME_MAP = {
    "CustomerID": "customerID",
    "Gender": "gender",
    "Senior Citizen": "SeniorCitizen",
    "Tenure Months": "tenure",
    "Phone Service": "PhoneService",
    "Multiple Lines": "MultipleLines",
    "Internet Service": "InternetService",
    "Online Security": "OnlineSecurity",
    "Online Backup": "OnlineBackup",
    "Device Protection": "DeviceProtection",
    "Tech Support": "TechSupport",
    "Streaming TV": "StreamingTV",
    "Streaming Movies": "StreamingMovies",
    "Paperless Billing": "PaperlessBilling",
    "Payment Method": "PaymentMethod",
    "Monthly Charges": "MonthlyCharges",
    "Total Charges": "TotalCharges",
    "Churn Label": "Churn",
    "Churn Value": "ChurnValue",
    "Churn Score": "ChurnScore",
    "Churn Reason": "ChurnReason",
}

def standardize_telco_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with column names aligned to preprocessing.py."""
    out = df.copy()
    out = out.rename(columns={k: v for k, v in COLUMN_RENAME_MAP.items() if k in out.columns})

    # Convert key numeric fields safely. This prevents dtype issues during charts and scaling.
    for col in ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "ChurnValue", "ChurnScore", "CLTV"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if "TotalCharges" in out.columns:
        out["TotalCharges"] = out["TotalCharges"].fillna(0.0)

    return out

def standardize_prediction_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Make prediction output columns consistent for dashboard display."""
    out = standardize_telco_columns(df)
    aliases = {
        "Churn Probability": "churn_probability",
        "Risk Tier": "risk_tier",
        "Recommendation": "recommendation",
    }
    out = out.rename(columns={k: v for k, v in aliases.items() if k in out.columns})
    return out

@st.cache_data
def load_data():
    raw_df = pd.read_csv(os.path.join(BASE, "data", "telco_customer_churn.csv"))
    return standardize_telco_columns(raw_df)

@st.cache_data
def load_predictions():
    pred_df = pd.read_csv(os.path.join(BASE, "reports", "churn_predictions.csv"))
    return standardize_prediction_columns(pred_df)

@st.cache_resource
def load_model():
    meta   = json.load(open(os.path.join(BASE, "models", "metadata.json")))
    model  = joblib.load(os.path.join(BASE, "models", "best_model.pkl"))
    scaler = joblib.load(os.path.join(BASE, "data",   "scaler.pkl"))
    fi     = json.load(open(os.path.join(BASE, "reports", "feature_importance.json")))
    return model, scaler, meta, fi

raw   = load_data()
preds = load_predictions()
model, scaler, meta, fi_dict = load_model()

# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📡 Churn Analytics")
    st.markdown("---")
    page = st.radio("Navigate", [
        "📊 Overview",
        "🔍 Customer Explorer",
        "🤖 Model Performance",
        "⚡ Live Predictor",
    ])
    st.markdown("---")
    st.markdown(f"**Dataset:** {len(raw):,} customers")
    st.markdown(f"**Best Model:** {meta['best_model']}")
    st.markdown(f"**ROC-AUC:** {meta['best_auc']:.4f}")

# ─────────────────────────────────────────────────────────────────
# PAGE 1 — OVERVIEW
# ─────────────────────────────────────────────────────────────────
if page == "📊 Overview":
    st.markdown("# 📊 Customer Churn Overview")
    st.markdown("Real-time analytics powered by Random Forest · IBM Telco dataset")

    # KPI row
    total     = len(preds)
    churned   = (raw["Churn"] == "Yes").sum()
    critical  = (preds["risk_tier"].str.contains("Critical")).sum()
    high_risk = (preds["risk_tier"].str.contains("High")).sum()
    avg_prob  = preds["churn_probability"].mean()
    if "MonthlyCharges" in preds.columns:
        revenue_at_risk = preds[preds["churn_probability"] >= 0.45]["MonthlyCharges"].sum()
    else:
        revenue_at_risk = 0.0

    c1, c2, c3, c4, c5 = st.columns(5)
    def kpi(col, val, label, delta=None, delta_good=True):
        color = "#4ade80" if delta_good else "#f87171"
        delta_html = f'<div class="metric-delta" style="color:{color}">{delta}</div>' if delta else ""
        col.markdown(f"""
        <div class="metric-card">
          <div class="metric-value">{val}</div>
          <div class="metric-label">{label}</div>
          {delta_html}
        </div>""", unsafe_allow_html=True)

    kpi(c1, f"{total:,}",       "Total Customers")
    kpi(c2, f"{churned:,}",     "Actual Churned",   f"{churned/total:.1%} rate", False)
    kpi(c3, f"{critical:,}",    "Critical Risk",    "Needs immediate action", False)
    kpi(c4, f"{avg_prob:.1%}",  "Avg Churn Prob")
    kpi(c5, f"${revenue_at_risk:,.0f}", "MRR at Risk", "High + Critical segment", False)

    st.markdown("---")
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown('<div class="section-header">Churn by Contract Type</div>',
                    unsafe_allow_html=True)
        ct = raw.groupby("Contract")["Churn"].value_counts(normalize=True).unstack()
        ct = ct.reset_index()
        fig = px.bar(ct, x="Contract", y=["No","Yes"],
                     color_discrete_map={"No":"#4ade80","Yes":"#f87171"},
                     barmode="stack", labels={"value":"Proportion","variable":"Churn"},
                     template="plotly_dark")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          legend_title_text="Churn")
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.markdown('<div class="section-header">Risk Tier Distribution</div>',
                    unsafe_allow_html=True)
        tier_counts = preds["risk_tier"].value_counts().reset_index()
        tier_counts.columns = ["Tier","Count"]
        color_map = {"🔴 Critical":"#f87171","🟠 High":"#fb923c",
                     "🟡 Medium":"#fbbf24","🟢 Low":"#4ade80"}
        fig2 = px.pie(tier_counts, names="Tier", values="Count",
                      color="Tier", color_discrete_map=color_map,
                      hole=0.5, template="plotly_dark")
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, use_container_width=True)

    # Churn probability distribution
    st.markdown('<div class="section-header">Churn Probability Distribution</div>',
                unsafe_allow_html=True)
    fig3 = px.histogram(preds, x="churn_probability", nbins=40,
                        color_discrete_sequence=["#6366f1"], template="plotly_dark",
                        labels={"churn_probability":"Churn Probability"})
    fig3.add_vline(x=0.45, line_dash="dash", line_color="#fb923c",
                   annotation_text="High-risk threshold")
    fig3.add_vline(x=0.70, line_dash="dash", line_color="#f87171",
                   annotation_text="Critical threshold")
    fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig3, use_container_width=True)

    # Tenure vs monthly charges scatter
    st.markdown('<div class="section-header">Tenure vs Monthly Charges (coloured by churn)</div>',
                unsafe_allow_html=True)
    sample = raw.sample(min(2000, len(raw)), random_state=42)
    fig4 = px.scatter(sample, x="tenure", y="MonthlyCharges",
                      color="Churn", color_discrete_map={"No":"#4ade80","Yes":"#f87171"},
                      opacity=0.5, template="plotly_dark",
                      labels={"tenure":"Tenure (months)","MonthlyCharges":"Monthly Charges ($)"})
    fig4.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig4, use_container_width=True)


# ─────────────────────────────────────────────────────────────────
# PAGE 2 — CUSTOMER EXPLORER
# ─────────────────────────────────────────────────────────────────
elif page == "🔍 Customer Explorer":
    st.markdown("# 🔍 Customer Explorer")

    col1, col2, col3 = st.columns(3)
    tiers_filter = col1.multiselect("Risk Tier", preds["risk_tier"].unique().tolist(),
                                     default=preds["risk_tier"].unique().tolist())
    min_prob = col2.slider("Min Churn Probability", 0.0, 1.0, 0.0, 0.05)
    sort_options = [col for col in ["churn_probability","MonthlyCharges","tenure"] if col in preds.columns]
    sort_col = col3.selectbox("Sort By", sort_options)

    filtered = preds[
        (preds["risk_tier"].isin(tiers_filter)) &
        (preds["churn_probability"] >= min_prob)
    ].sort_values(sort_col, ascending=False)

    st.markdown(f"**Showing {len(filtered):,} customers**")

    def colour_risk(val):
        if "Critical" in str(val): return "color: #f87171; font-weight:600"
        if "High"     in str(val): return "color: #fb923c; font-weight:600"
        if "Medium"   in str(val): return "color: #fbbf24"
        return "color: #4ade80"

    preferred_display_cols = ["customerID","churn_probability","risk_tier",
                              "tenure","MonthlyCharges","Contract","recommendation"]
    display_cols = [col for col in preferred_display_cols if col in filtered.columns]

    format_map = {}
    if "churn_probability" in display_cols:
        format_map["churn_probability"] = "{:.1%}"
    if "MonthlyCharges" in display_cols:
        format_map["MonthlyCharges"] = "${:.2f}"

    styled_df = filtered[display_cols].style
    if "risk_tier" in display_cols:
        styled_df = styled_df.map(colour_risk, subset=["risk_tier"])
    if format_map:
        styled_df = styled_df.format(format_map)

    st.dataframe(styled_df, use_container_width=True, height=450)

    st.download_button(
        "⬇️ Download Filtered Predictions",
        filtered[display_cols].to_csv(index=False),
        "filtered_predictions.csv", "text/csv",
    )


# ─────────────────────────────────────────────────────────────────
# PAGE 3 — MODEL PERFORMANCE
# ─────────────────────────────────────────────────────────────────
elif page == "🤖 Model Performance":
    st.markdown("# 🤖 Model Performance")

    # Model comparison table
    st.markdown('<div class="section-header">Model Comparison</div>',
                unsafe_allow_html=True)
    comp_data = []
    for name, scores in meta["all_results"].items():
        comp_data.append({
            "Model": name,
            "ROC-AUC": f'{scores["auc"]:.4f}',
            "Avg Precision": f'{scores["avg_precision"]:.4f}',
            "Best": "✅" if name == meta["best_model"] else "",
        })
    st.dataframe(pd.DataFrame(comp_data), use_container_width=True, hide_index=True)

    # Feature importance
    st.markdown('<div class="section-header">Top 20 Feature Importances</div>',
                unsafe_allow_html=True)
    fi_series = pd.Series(fi_dict).nlargest(20).sort_values()
    fig_fi = px.bar(
        x=fi_series.values, y=fi_series.index,
        orientation="h", template="plotly_dark",
        color=fi_series.values,
        color_continuous_scale=["#4ade80","#fbbf24","#f87171"],
        labels={"x":"Importance","y":"Feature"},
    )
    fig_fi.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         coloraxis_showscale=False, height=550)
    st.plotly_chart(fig_fi, use_container_width=True)

    # Saved report images
    for img_name, title in [
        ("roc_curves.png",         "ROC Curves"),
        ("confusion_matrices.png", "Confusion Matrices"),
    ]:
        img_path = os.path.join(BASE, "reports", img_name)
        if os.path.exists(img_path):
            st.markdown(f'<div class="section-header">{title}</div>',
                        unsafe_allow_html=True)
            st.image(img_path, use_container_width=True)


# ─────────────────────────────────────────────────────────────────
# PAGE 4 — LIVE PREDICTOR
# ─────────────────────────────────────────────────────────────────
elif page == "⚡ Live Predictor":
    st.markdown("# ⚡ Live Churn Predictor")
    st.markdown("Enter customer details to get an instant churn risk score.")

    with st.form("predictor_form"):
        c1, c2, c3 = st.columns(3)
        tenure          = c1.slider("Tenure (months)", 0, 72, 12)
        monthly         = c2.number_input("Monthly Charges ($)", 18.0, 120.0, 65.0, 1.0)
        senior          = c3.selectbox("Senior Citizen", [0, 1])

        c4, c5, c6 = st.columns(3)
        contract        = c4.selectbox("Contract", ["Month-to-month","One year","Two year"])
        internet        = c5.selectbox("Internet Service", ["DSL","Fiber optic","No"])
        payment         = c6.selectbox("Payment Method",
                             ["Electronic check","Mailed check",
                              "Bank transfer (automatic)","Credit card (automatic)"])

        c7, c8, c9 = st.columns(3)
        partner         = c7.selectbox("Partner", ["Yes","No"])
        dependents      = c8.selectbox("Dependents", ["Yes","No"])
        paperless       = c9.selectbox("Paperless Billing", ["Yes","No"])

        submitted = st.form_submit_button("🔮 Predict Churn Risk", use_container_width=True)

    if submitted:
        # Build minimal row and run through pipeline
        row = {
            "customerID": "LIVE-001",
            "gender": "Male", "SeniorCitizen": senior,
            "Partner": partner, "Dependents": dependents,
            "tenure": tenure, "PhoneService": "Yes",
            "MultipleLines": "No", "InternetService": internet,
            "OnlineSecurity": "No", "OnlineBackup": "No",
            "DeviceProtection": "No", "TechSupport": "No",
            "StreamingTV": "No", "StreamingMovies": "No",
            "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": tenure * monthly,
        }
        df_live = pd.DataFrame([row])
        df_c = clean(df_live)
        df_e = engineer_features(df_c)
        df_enc, _ = encode(df_e)
        X = align_features(df_enc, meta["feature_names"])
        # Scale the same numeric columns used during training.
        # Use feature_names_in_ when available so the order exactly matches the fitted scaler.
        if hasattr(scaler, "feature_names_in_"):
            num_cols = [col for col in scaler.feature_names_in_ if col in X.columns]
        else:
            num_cols = [
                col for col in NUMERIC_COLS + [
                    "AvgMonthlySpend", "NumServices", "CLTVPerMonth", "TotalChargesPerTenure"
                ]
                if col in X.columns
            ]

        X_sc = X.copy()
        if num_cols:
            numeric_input = X_sc[num_cols].apply(pd.to_numeric, errors="coerce").astype(float)
            scaled_values = scaler.transform(numeric_input)
            scaled_df = pd.DataFrame(scaled_values, columns=num_cols, index=X_sc.index)
            for col in num_cols:
                X_sc[col] = scaled_df[col].astype(float)

        prob = float(model.predict_proba(X_sc)[0, 1])
        tier = risk_tier(prob)

        # Gauge chart
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=prob * 100,
            number={"suffix":"%", "font":{"size":42}},
            delta={"reference": 26, "valueformat":".1f"},
            gauge={
                "axis":{"range":[0,100]},
                "bar":{"color":"#6366f1"},
                "steps":[
                    {"range":[0,25],  "color":"#14532d"},
                    {"range":[25,45], "color":"#713f12"},
                    {"range":[45,70], "color":"#7c2d12"},
                    {"range":[70,100],"color":"#450a0a"},
                ],
                "threshold":{"line":{"color":"white","width":3},"value":prob*100},
            },
            title={"text": f"Churn Risk — {tier}", "font":{"size":18}},
        ))
        fig_g.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
                             height=300)
        st.plotly_chart(fig_g, use_container_width=True)

        # Recommendation
        rec_row = pd.Series({
            "churn_probability": prob,
            "IsMonthToMonth":   int(contract == "Month-to-month"),
            "HasFiberOptic":    int(internet == "Fiber optic"),
            "tenure":           tenure,
            "NumServices":      2,
        })
        recs = recommend(rec_row)
        st.markdown("### 💡 Recommended Actions")
        for r in recs.split(" | "):
            st.markdown(f"- {r}")
