"""
predict.py
----------
Load the saved best churn model and run predictions on Telco customer data.
This version normalises the newer Telco CSV column names, for example:
Senior Citizen -> SeniorCitizen, Tenure Months -> tenure, Monthly Charges -> MonthlyCharges.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "src" else Path.cwd()
sys.path.insert(0, str(SCRIPT_DIR))

from preprocessing import clean, engineer_features, encode, NUMERIC_COLS  # noqa: E402

MODEL_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
REPORT_DIR = PROJECT_ROOT / "reports"

DEFAULT_INPUT_PATH = DATA_DIR / "telco_customer_churn.csv"
DEFAULT_OUTPUT_PATH = REPORT_DIR / "churn_predictions.csv"

# New Telco dataset names -> training/preprocessing names
COLUMN_RENAMES = {
    "CustomerID": "customerID",
    "Customer ID": "customerID",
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
}

# Extra columns in the newer Telco dataset that were not part of the common training dataset.
EXTRA_COLUMNS_TO_DROP = [
    "Count", "Country", "State", "City", "Zip Code", "Lat Long",
    "Latitude", "Longitude", "Churn Value", "Churn Score", "CLTV", "Churn Reason",
]

COLUMN_ALIASES = {
    "customer_id": ["customerID", "CustomerID", "Customer ID", "customer_id"],
    "tenure": ["tenure", "Tenure Months", "Tenure", "tenure_months"],
    "monthly_charges": ["MonthlyCharges", "Monthly Charges", "monthly_charges"],
    "contract": ["Contract", "contract"],
}


def first_existing_column(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def column_values(df: pd.DataFrame, candidates: Iterable[str], default_value="") -> pd.Series:
    col = first_existing_column(df, candidates)
    if col is not None:
        return df[col]
    return pd.Series([default_value] * len(df), index=df.index)


def normalise_telco_columns(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Rename the uploaded Telco CSV columns to the names expected by preprocessing.py."""
    df = raw_df.copy()
    df = df.rename(columns={old: new for old, new in COLUMN_RENAMES.items() if old in df.columns})

    # Make sure required columns exist before clean() is called.
    required_defaults = {
        "SeniorCitizen": 0,
        "tenure": 0,
        "MonthlyCharges": 0.0,
        "TotalCharges": 0.0,
    }
    for col, default in required_defaults.items():
        if col not in df.columns:
            df[col] = default

    # Convert SeniorCitizen safely: Yes/No -> 1/0, already numeric stays numeric.
    if "SeniorCitizen" in df.columns:
        df["SeniorCitizen"] = (
            df["SeniorCitizen"]
            .replace({"Yes": 1, "No": 0, "yes": 1, "no": 0, True: 1, False: 0})
            .fillna(0)
        )

    # Convert charge columns to numeric. Blank TotalCharges values become 0 before clean/feature engineering.
    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Drop columns not used during training to avoid accidental leakage/noise.
    drop_cols = [col for col in EXTRA_COLUMNS_TO_DROP if col in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    return df


def load_artifacts():
    metadata_path = MODEL_DIR / "metadata.json"
    model_path = MODEL_DIR / "best_model.pkl"
    scaler_path = DATA_DIR / "scaler.pkl"

    missing = [str(p) for p in [metadata_path, model_path, scaler_path] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required training artifact(s):\n"
            + "\n".join(missing)
            + "\nRun `python src/train_model.py` first."
        )

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler, metadata


def align_features(df: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    aligned_df = df.copy()
    for col in feature_names:
        if col not in aligned_df.columns:
            aligned_df[col] = 0
    return aligned_df[feature_names]


def scale_numeric_features(X: pd.DataFrame, scaler) -> pd.DataFrame:
    """Scale only the numeric columns used during training.

    Pandas can throw dtype errors when assigning float scaler outputs back into
    integer columns. To avoid that, each scaled column is explicitly recreated as
    float instead of assigning a mixed DataFrame block.
    """
    X_scaled = X.copy()

    if hasattr(scaler, "feature_names_in_"):
        scale_cols = [col for col in scaler.feature_names_in_ if col in X_scaled.columns]
    else:
        candidate_cols = list(NUMERIC_COLS) + [
            "AvgMonthlySpend",
            "NumServices",
            "CLTVPerMonth",
            "TotalChargesPerTenure",
        ]
        scale_cols = [col for col in candidate_cols if col in X_scaled.columns]

    if scale_cols:
        numeric_input = X_scaled[scale_cols].apply(pd.to_numeric, errors="coerce").astype(float)
        scaled_values = scaler.transform(numeric_input)
        scaled_df = pd.DataFrame(scaled_values, columns=scale_cols, index=X_scaled.index)

        for col in scale_cols:
            X_scaled[col] = scaled_df[col].astype(float)

    return X_scaled


def risk_tier(probability: float) -> str:
    if probability >= 0.70:
        return "Critical"
    if probability >= 0.45:
        return "High"
    if probability >= 0.25:
        return "Medium"
    return "Low"


def recommend(row: pd.Series) -> str:
    recommendations = []

    if row["churn_probability"] >= 0.70:
        recommendations.append("Immediate outreach by retention specialist")

    if row.get("IsMonthToMonth", 0) == 1:
        recommendations.append("Offer discounted 1- or 2-year contract")

    if row.get("HasFiberOptic", 0) == 1 and row.get("tenure", 12) < 12:
        recommendations.append("Run service-quality check and provide support assurance")

    if row.get("NumServices", 5) <= 2:
        recommendations.append("Offer bundle discount for additional services")

    if row["churn_probability"] >= 0.45:
        recommendations.append("Send personalised loyalty reward")

    if not recommendations:
        recommendations.append("Continue standard customer engagement")

    return " | ".join(recommendations)


def predict(
    input_path: str | os.PathLike = DEFAULT_INPUT_PATH,
    output_path: str | os.PathLike | None = DEFAULT_OUTPUT_PATH,
) -> pd.DataFrame:
    model, scaler, metadata = load_artifacts()
    feature_names = metadata["feature_names"]

    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    raw_df = pd.read_csv(input_path)
    normalised_df = normalise_telco_columns(raw_df)

    customer_ids = column_values(normalised_df, COLUMN_ALIASES["customer_id"], default_value="unknown_customer")

    processed_df = clean(normalised_df.copy())
    processed_df = engineer_features(processed_df)

    # Remove target columns if the CSV includes true churn labels.
    for target_col in ["Churn", "Churn Label", "churn"]:
        if target_col in processed_df.columns:
            processed_df = processed_df.drop(columns=[target_col])

    encoded_df, _ = encode(processed_df)
    X = align_features(encoded_df, feature_names)
    X_scaled = scale_numeric_features(X, scaler)

    churn_probabilities = model.predict_proba(X_scaled)[:, 1]

    results = pd.DataFrame({
        "customerID": customer_ids.values,
        "churn_probability": np.round(churn_probabilities, 4),
        "risk_tier": [risk_tier(prob) for prob in churn_probabilities],
        "tenure": column_values(normalised_df, COLUMN_ALIASES["tenure"], default_value=np.nan).values,
        "MonthlyCharges": column_values(normalised_df, COLUMN_ALIASES["monthly_charges"], default_value=np.nan).values,
        "Contract": column_values(normalised_df, COLUMN_ALIASES["contract"], default_value="Unknown").values,
        "IsMonthToMonth": encoded_df.get("IsMonthToMonth", pd.Series(0, index=encoded_df.index)).values,
        "HasFiberOptic": encoded_df.get("HasFiberOptic", pd.Series(0, index=encoded_df.index)).values,
        "NumServices": encoded_df.get("NumServices", pd.Series(0, index=encoded_df.index)).values,
    })

    results["recommendation"] = results.apply(recommend, axis=1)
    results = results.sort_values("churn_probability", ascending=False)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(output_path, index=False)
        print(f"[predict] Predictions saved → {output_path}")

    print("\n── Churn Risk Summary ──────────────────────")
    for tier, count in results["risk_tier"].value_counts().items():
        print(f"  {tier}: {count} customers")
    print(f"  Mean churn probability: {churn_probabilities.mean():.1%}")

    return results


if __name__ == "__main__":
    prediction_results = predict(
        input_path=DEFAULT_INPUT_PATH,
        output_path=DEFAULT_OUTPUT_PATH,
    )
    print(prediction_results.head(10).to_string(index=False))
