import os
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "support_tickets_last_30d",
    "weekly_active_days",
    "late_payments_count",
]

CATEGORICAL_FEATURES = [
    "contract_type",
    "payment_method",
    "internet_tier",
]


def generate_customer_dataset(n_samples: int = 3000, random_state: int = 42) -> pd.DataFrame:
    """Generate a realistic telecom/SaaS customer churn dataset with clear causal drivers."""
    rng = np.random.default_rng(random_state)

    tenure_months = rng.integers(1, 73, size=n_samples)
    contract_type = rng.choice(
        ["Month-to-Month", "One-Year", "Two-Year"],
        size=n_samples,
        p=[0.55, 0.25, 0.20],
    )
    payment_method = rng.choice(
        ["Electronic Check", "Bank Transfer", "Credit Card"],
        size=n_samples,
        p=[0.40, 0.30, 0.30],
    )
    internet_tier = rng.choice(
        ["Basic", "Fiber Pro", "Enterprise"],
        size=n_samples,
        p=[0.35, 0.45, 0.20],
    )

    base_charge = np.where(
        internet_tier == "Basic", 35.0, np.where(internet_tier == "Fiber Pro", 75.0, 120.0)
    )
    monthly_charges = np.round(base_charge + rng.normal(0, 8, size=n_samples), 2).clip(20.0, 150.0)
    support_tickets_last_30d = rng.poisson(1.4, size=n_samples).clip(0, 10)
    weekly_active_days = rng.integers(0, 8, size=n_samples)
    late_payments_count = rng.poisson(0.7, size=n_samples).clip(0, 6)

    # Log-odds churn risk equation (realistic business behavior)
    logit = (
        -1.2
        - 0.035 * tenure_months
        + 0.022 * (monthly_charges - 60.0)
        + 0.48 * support_tickets_last_30d
        - 0.28 * weekly_active_days
        + 0.42 * late_payments_count
        + np.where(contract_type == "Month-to-Month", 1.15, np.where(contract_type == "One-Year", -0.35, -1.10))
        + np.where(payment_method == "Electronic Check", 0.45, -0.15)
        + rng.normal(0, 0.35, size=n_samples)
    )

    churn_prob = 1.0 / (1.0 + np.exp(-logit))
    churn = rng.binomial(1, churn_prob)

    return pd.DataFrame({
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges,
        "support_tickets_last_30d": support_tickets_last_30d,
        "weekly_active_days": weekly_active_days,
        "late_payments_count": late_payments_count,
        "contract_type": contract_type,
        "payment_method": payment_method,
        "internet_tier": internet_tier,
        "churn": churn,
    })


def train_and_save_bundle(output_path: str = "artifacts/churn_bundle.joblib") -> dict:
    """Train XGBoost + preprocessing pipeline, attach SHAP explainer, and serialize artifact."""
    df = generate_customer_dataset()
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )

    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)
    feature_names = list(preprocessor.get_feature_names_out())

    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train_transformed, y_train)

    y_pred = model.predict(X_test_transformed)
    y_proba = model.predict_proba(X_test_transformed)[:, 1]
    roc_auc = round(float(roc_auc_score(y_test, y_proba)), 4)

    print(f"Validation ROC-AUC: {roc_auc}")
    print(classification_report(y_test, y_pred))

    # Build SHAP TreeExplainer for fast per-customer explanations
    explainer = shap.TreeExplainer(model)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    bundle = {
        "preprocessor": preprocessor,
        "model": model,
        "explainer": explainer,
        "feature_names": feature_names,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "metrics": {
            "roc_auc": roc_auc,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "churn_rate": round(float(y.mean()), 4),
        },
    }
    joblib.dump(bundle, output_path)
    print(f"Saved trained model + SHAP bundle to {output_path}")
    return bundle


if __name__ == "__main__":
    train_and_save_bundle()