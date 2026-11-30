import os
from typing import Literal
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from train_pipeline import train_and_save_bundle

BUNDLE_PATH = "artifacts/churn_bundle.joblib"


def load_or_train_bundle() -> dict:
    """Load serialized model + SHAP explainer, or train automatically if missing."""
    if not os.path.exists(BUNDLE_PATH):
        return train_and_save_bundle(BUNDLE_PATH)
    return joblib.load(BUNDLE_PATH)


bundle = load_or_train_bundle()

app = FastAPI(
    title="Customer Churn & Revenue Risk API",
    description="Production XGBoost + SHAP Explainability REST API for SaaS & Telecom Retention.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Pydantic Request & Response Contracts ---
class CustomerProfile(BaseModel):
    tenure_months: int = Field(..., ge=1, le=120, example=4)
    monthly_charges: float = Field(..., ge=10.0, le=500.0, example=89.50)
    support_tickets_last_30d: int = Field(..., ge=0, le=50, example=4)
    weekly_active_days: int = Field(..., ge=0, le=7, example=1)
    late_payments_count: int = Field(..., ge=0, le=24, example=2)
    contract_type: Literal["Month-to-Month", "One-Year", "Two-Year"] = Field(
        ..., example="Month-to-Month"
    )
    payment_method: Literal["Electronic Check", "Bank Transfer", "Credit Card"] = Field(
        ..., example="Electronic Check"
    )
    internet_tier: Literal["Basic", "Fiber Pro", "Enterprise"] = Field(
        ..., example="Fiber Pro"
    )


class FeatureImpact(BaseModel):
    feature: str
    shap_value: float
    direction: str


class ChurnPredictionResponse(BaseModel):
    churn_probability: float
    risk_tier: str
    annual_revenue_at_risk: float
    top_risk_drivers: list[FeatureImpact]


def _clean_feature_label(raw_name: str) -> str:
    """Convert sklearn ColumnTransformer feature names into human-readable labels."""
    return (
        raw_name.replace("num__", "")
        .replace("cat__", "")
        .replace("_", " ")
        .title()
    )


def score_customer(profile: CustomerProfile) -> dict:
    """Run preprocessing, XGBoost inference, and per-customer SHAP attribution."""
    input_df = pd.DataFrame([profile.model_dump()])
    preprocessor = bundle["preprocessor"]
    model = bundle["model"]
    explainer = bundle["explainer"]
    feature_names = bundle["feature_names"]

    X_transformed = preprocessor.transform(input_df)
    prob = float(model.predict_proba(X_transformed)[0, 1])

    if prob >= 0.60:
        risk_tier = "High"
    elif prob >= 0.30:
        risk_tier = "Medium"
    else:
        risk_tier = "Low"

    # Compute individual SHAP values for this specific customer
    shap_vals = explainer.shap_values(X_transformed)
    if isinstance(shap_vals, list):
        customer_shap = np.array(shap_vals[1])[0]
    else:
        customer_shap = np.array(shap_vals)[0]

    impacts = []
    for raw_name, val in zip(feature_names, customer_shap):
        val_float = round(float(val), 4)
        impacts.append({
            "feature": _clean_feature_label(raw_name),
            "shap_value": val_float,
            "direction": "Increases Risk" if val_float > 0 else "Reduces Risk",
        })

    # Sort by absolute SHAP contribution descending
    impacts.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

    annual_revenue = profile.monthly_charges * 12.0
    revenue_at_risk = round(annual_revenue * prob, 2)

    return {
        "churn_probability": round(prob, 4),
        "risk_tier": risk_tier,
        "annual_revenue_at_risk": revenue_at_risk,
        "top_risk_drivers": impacts[:5],
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_type": "XGBoostClassifier",
        "validation_roc_auc": bundle["metrics"]["roc_auc"],
    }


@app.post("/predict", response_model=ChurnPredictionResponse)
def predict_churn(customer: CustomerProfile):
    try:
        return score_customer(customer)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc