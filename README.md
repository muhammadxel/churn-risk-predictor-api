# 📉 Customer Churn & Revenue Risk Predictor (XGBoost + SHAP + FastAPI)

## 🗺️ System Architecture & End-to-End Pipeline

![Customer Churn & Revenue Risk Predictor Architecture](assets/architecture_flowchart.png)

An end-to-end predictive machine learning and explainable AI (XAI) application that scores customer churn probability, calculates annual revenue at risk, explains individual predictions using **SHAP**, serves real-time predictions via a **FastAPI** REST API, and generates tailored retention playbooks with **Google Gemini**.

## 🏗️ Architecture & Key Components
1. **ML & Explainability Pipeline (`train_pipeline.py`):**
   - Preprocesses numerical and categorical subscription features using a `scikit-learn` `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`).
   - Trains a regularized **XGBoost Classifier** (`ROC-AUC: ~0.80+`) and serializes the preprocessing pipeline, model, and `shap.TreeExplainer` via `joblib`.
2. **Production REST API (`api.py`):**
   - Built with **FastAPI** and **Pydantic** request/response schemas (`GET /health`, `POST /predict`, and auto-generated OpenAPI Swagger UI at `/docs`).
   - Computes real-time per-customer SHAP feature attributions and annualized revenue exposure.
3. **Interactive Executive Dashboard & AI Retention Strategist (`app.py`):**
   - Built with **Streamlit** and **Plotly** to simulate customer profiles, visualize individual SHAP risk drivers, and generate personalized retention offers and outreach emails using the **Google Gemini API**.

## 🔌 REST API Contract (`POST /predict`)
**Sample Request:**
```json
{
  "tenure_months": 4,
  "monthly_charges": 89.5,
  "support_tickets_last_30d": 4,
  "weekly_active_days": 1,
  "late_payments_count": 2,
  "contract_type": "Month-to-Month",
  "payment_method": "Electronic Check",
  "internet_tier": "Fiber Pro"
}