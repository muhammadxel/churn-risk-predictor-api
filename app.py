import os
import time
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

from api import CustomerProfile, bundle, score_customer

# --- Page Configuration ---
st.set_page_config(
    page_title="Customer Churn & Revenue Risk Predictor",
    page_icon="📉",
    layout="wide",
)

# --- Environment & Gemini Client ---
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key and "GEMINI_API_KEY" in st.secrets:
    api_key = st.secrets["GEMINI_API_KEY"]


@st.cache_resource
def get_gemini_client():
    if not api_key:
        return None
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=25000),
    )


gemini_client = get_gemini_client()


def generate_retention_playbook(profile: CustomerProfile, prediction: dict) -> str:
    """Use Gemini to craft an actionable retention offer & email based on SHAP risk drivers."""
    if not gemini_client:
        return "GEMINI_API_KEY is missing. Add it to your .env or Streamlit Secrets to unlock AI Retention Playbooks."

    drivers_text = "\n".join(
        f"- {d['feature']}: SHAP impact {d['shap_value']:+.4f} ({d['direction']})"
        for d in prediction["top_risk_drivers"]
    )

    prompt = f"""
You are a Senior Customer Success & Revenue Retention Strategist for a SaaS/Telecom company.
Analyze the customer profile and SHAP machine learning risk drivers below, then produce a concrete retention action plan.

Customer Profile:
- Tenure: {profile.tenure_months} months
- Monthly Charges: ${profile.monthly_charges:.2f}
- Contract Type: {profile.contract_type}
- Payment Method: {profile.payment_method}
- Service Tier: {profile.internet_tier}
- Support Tickets (Last 30 Days): {profile.support_tickets_last_30d}
- Weekly Active Days: {profile.weekly_active_days} / 7
- Late Payments: {profile.late_payments_count}

Model Risk Assessment:
- Churn Probability: {prediction['churn_probability'] * 100:.1f}% ({prediction['risk_tier']} Risk)
- Estimated Annual Revenue at Risk: ${prediction['annual_revenue_at_risk']:,.2f}

Top SHAP Feature Drivers:
{drivers_text}

Deliverables (keep concise, specific, and executive-ready):
1. **Root-Cause Diagnosis (2 sentences):** Explain why this specific customer is at risk based on the top SHAP drivers.
2. **Recommended Retention Offer:** Propose 1 targeted incentive (e.g., priority engineering escalation, annual-plan discount, autopay credit, or onboarding check-in) directly addressing their top risk factor.
3. **Personalized Outreach Email Draft:** Write a short, empathetic email from their Account Manager ready to send today.
"""

    preferred_order = [
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-3.5-flash",
        "gemini-3.8-pro",
    ]
    available_models = []
    try:
        for m in gemini_client.models.list():
            name = m.name.replace("models/", "")
            if (
                "gemini" in name
                and "2.5" not in name
                and "2.0" not in name
                and "embedding" not in name
                and "tts" not in name
                and "image" not in name
            ):
                available_models.append(name)
    except Exception:
        available_models = preferred_order

    ordered_models = [m for m in preferred_order if m in available_models] + [
        m for m in available_models if m not in preferred_order
    ]
    if not ordered_models:
        ordered_models = preferred_order

    last_error = ""
    for attempt in range(2):
        for model_name in ordered_models:
            try:
                response = gemini_client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                return response.text
            except Exception as e:
                last_error = str(e)
                if "404" in last_error:
                    continue
                time.sleep(1)

    return f"Gemini service is temporarily busy (Last error: {last_error}). Please retry in a moment."


# --- Header ---
st.title("📉 Customer Churn & Revenue Risk Predictor")
st.write(
    "Real-time **XGBoost** churn scoring, **SHAP** individual feature attribution, and **Gemini AI** retention strategy generation."
)

# --- Sidebar: Customer Simulator Controls ---
with st.sidebar:
    st.header("🎛️ Customer Profile Simulator")
    st.caption(f"Model ROC-AUC: `{bundle['metrics']['roc_auc']}` | REST API: `api.py`")

    preset = st.selectbox(
        "Quick Load Preset",
        ["Custom Profile", "High-Risk At-Risk Account", "Loyal Enterprise Account"],
    )

    if preset == "High-Risk At-Risk Account":
        def_tenure, def_charges, def_tickets, def_active, def_late = 3, 95.0, 5, 1, 2
        def_contract, def_pay, def_tier = "Month-to-Month", "Electronic Check", "Fiber Pro"
    elif preset == "Loyal Enterprise Account":
        def_tenure, def_charges, def_tickets, def_active, def_late = 48, 125.0, 0, 6, 0
        def_contract, def_pay, def_tier = "Two-Year", "Credit Card", "Enterprise"
    else:
        def_tenure, def_charges, def_tickets, def_active, def_late = 6, 84.5, 3, 2, 1
        def_contract, def_pay, def_tier = "Month-to-Month", "Electronic Check", "Fiber Pro"

    tenure_months = st.slider("Tenure (Months)", 1, 72, def_tenure)
    monthly_charges = st.slider("Monthly Charges ($)", 20.0, 150.0, float(def_charges), step=0.5)
    support_tickets = st.slider("Support Tickets (Last 30d)", 0, 10, def_tickets)
    weekly_active_days = st.slider("Weekly Active Days", 0, 7, def_active)
    late_payments = st.slider("Late Payments Count", 0, 6, def_late)

    contract_options = ["Month-to-Month", "One-Year", "Two-Year"]
    payment_options = ["Electronic Check", "Bank Transfer", "Credit Card"]
    tier_options = ["Basic", "Fiber Pro", "Enterprise"]

    contract_type = st.selectbox("Contract Type", contract_options, index=contract_options.index(def_contract))
    payment_method = st.selectbox("Payment Method", payment_options, index=payment_options.index(def_pay))
    internet_tier = st.selectbox("Service Tier", tier_options, index=tier_options.index(def_tier))

# --- Run Real-Time Scoring & SHAP Attribution ---
customer = CustomerProfile(
    tenure_months=tenure_months,
    monthly_charges=monthly_charges,
    support_tickets_last_30d=support_tickets,
    weekly_active_days=weekly_active_days,
    late_payments_count=late_payments,
    contract_type=contract_type,
    payment_method=payment_method,
    internet_tier=internet_tier,
)
result = score_customer(customer)

# --- Top KPI Metrics Row ---
col1, col2, col3, col4 = st.columns(4)
prob_pct = result["churn_probability"] * 100
tier = result["risk_tier"]

col1.metric("Churn Probability", f"{prob_pct:.1f}%")
col2.metric("Risk Classification", f"{'🔴' if tier == 'High' else '🟡' if tier == 'Medium' else '🟢'} {tier}")
col3.metric("Annual Revenue at Risk", f"${result['annual_revenue_at_risk']:,.2f}")
col4.metric("Annual Contract Value", f"${monthly_charges * 12:,.2f}")

st.markdown("---")

# --- Left: SHAP Explainability Chart | Right: Gemini Retention Strategist ---
left_col, right_col = st.columns([1.15, 1])

with left_col:
    st.subheader("🔍 Individual SHAP Risk Attribution")
    st.caption(
        "Positive values (red) push the customer toward churning; negative values (blue) protect against churn."
    )

    drivers_df = pd.DataFrame(result["top_risk_drivers"])
    drivers_df = drivers_df.sort_values(by="shap_value", ascending=True)

    fig = px.bar(
        drivers_df,
        x="shap_value",
        y="feature",
        orientation="h",
        color="direction",
        color_discrete_map={
            "Increases Risk": "#EF4444",
            "Reduces Risk": "#3B82F6",
        },
        labels={"shap_value": "SHAP Log-Odds Impact", "feature": ""},
    )
    fig.update_layout(
        height=360,
        margin=dict(l=10, r=10, t=20, b=20),
        legend_title_text="Impact Direction",
    )
    st.plotly_chart(fig, use_container_width=True)

with right_col:
    st.subheader("🤖 Gemini AI Retention Strategist")
    st.caption(
        "Generates a custom retention offer and outreach email grounded in this customer's top SHAP drivers."
    )

    if st.button("✨ Generate Retention Playbook", type="primary", use_container_width=True):
        with st.spinner("Analyzing SHAP drivers & drafting retention strategy..."):
            playbook = generate_retention_playbook(customer, result)
            st.session_state["last_playbook"] = playbook

    if "last_playbook" in st.session_state:
        st.markdown(st.session_state["last_playbook"])
    else:
        st.info(
            "Adjust the customer sliders in the sidebar (or select a preset), then click **Generate Retention Playbook**."
        )