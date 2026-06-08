"""
preprocessing.py
----------------
Handles all data cleaning, encoding, and feature engineering
for the IBM Telco Customer Churn dataset (real Kaggle version).
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os

# ── Raw → canonical column rename map ───────────────────────────
RENAME_MAP = {
    "CustomerID":         "customerID",
    "Gender":             "gender",
    "Senior Citizen":     "SeniorCitizen",   # string "Yes"/"No" → binarised in clean()
    "Partner":            "Partner",
    "Dependents":         "Dependents",
    "Tenure Months":      "tenure",
    "Phone Service":      "PhoneService",
    "Multiple Lines":     "MultipleLines",
    "Internet Service":   "InternetService",
    "Online Security":    "OnlineSecurity",
    "Online Backup":      "OnlineBackup",
    "Device Protection":  "DeviceProtection",
    "Tech Support":       "TechSupport",
    "Streaming TV":       "StreamingTV",
    "Streaming Movies":   "StreamingMovies",
    "Contract":           "Contract",
    "Paperless Billing":  "PaperlessBilling",
    "Payment Method":     "PaymentMethod",
    "Monthly Charges":    "MonthlyCharges",
    "Total Charges":      "TotalCharges",
    "Churn Label":        "Churn",            # canonical target name
    "Churn Value":        "ChurnValue",       # numeric version, kept as feature option
    "Churn Score":        "ChurnScore",       # model-generated score — dropped before training
    "CLTV":               "CLTV",             # customer lifetime value — kept as feature
    "Churn Reason":       "ChurnReason",      # free-text, dropped before training
}

# Columns that exist in the real dataset but carry no predictive signal
# (geo metadata, admin fields, leakage columns, free-text)
DROP_COLS = [
    "customerID", "Count", "Country", "State", "City",
    "Zip Code", "Lat Long", "Latitude", "Longitude",
    "ChurnScore",    # target leakage: derived from churn probability
    "ChurnValue",    # duplicate of target
    "ChurnReason",   # free-text; 73% missing; post-hoc label
]

# ── Column groups (after renaming) ──────────────────────────────
BINARY_COLS = [
    "gender", "SeniorCitizen", "Partner", "Dependents",
    "PhoneService", "PaperlessBilling", "Churn",
]
MULTI_CAT_COLS = [
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaymentMethod",
]
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "CLTV"]


# ── 1. Load ──────────────────────────────────────────────────────
def load_raw(path: str) -> pd.DataFrame:
    """
    Load CSV, rename columns to canonical names, coerce TotalCharges.
    Works with both the real Kaggle dataset and the synthetic version.
    """
    df = pd.read_csv(path)

    # Rename only the columns that are present (handles both dataset formats)
    rename = {k: v for k, v in RENAME_MAP.items() if k in df.columns}
    df = df.rename(columns=rename)

    # TotalCharges: real dataset ships as float, synthetic may have blanks
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


# ── 2. Clean ─────────────────────────────────────────────────────
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    1. Binarise SeniorCitizen: "Yes"/"No" → 1/0  (real dataset ships as string).
    2. Fill missing TotalCharges with tenure × MonthlyCharges.
    3. Strip whitespace from all string columns.
    4. Drop non-predictive / leakage / geo columns.
    """
    df = df.copy()

    # Binarise SeniorCitizen if it arrived as string
    if df["SeniorCitizen"].dtype == object:
        df["SeniorCitizen"] = df["SeniorCitizen"].map({"Yes": 1, "No": 0})

    # Fill missing TotalCharges
    mask = df["TotalCharges"].isna()
    if mask.any():
        df.loc[mask, "TotalCharges"] = (
            df.loc[mask, "tenure"] * df.loc[mask, "MonthlyCharges"]
        )

    # Strip whitespace from string columns
    str_cols = df.select_dtypes("object").columns
    df[str_cols] = df[str_cols].apply(lambda s: s.str.strip())

    # Drop irrelevant columns (only those present)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    return df


# ── 3. Feature engineering ───────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived features.
    New vs synthetic: CLTV is now available as a raw feature too.
    """
    df = df.copy()

    df["AvgMonthlySpend"]    = df["TotalCharges"] / (df["tenure"] + 1)
    df["IsNewCustomer"]      = (df["tenure"] <= 6).astype(int)
    df["IsLongTermCustomer"] = (df["tenure"] >= 48).astype(int)

    df["NumServices"] = (
        (df["PhoneService"]    == "Yes").astype(int) +
        (df["MultipleLines"]   == "Yes").astype(int) +
        (df["InternetService"] != "No").astype(int)  +
        (df["OnlineSecurity"]  == "Yes").astype(int) +
        (df["OnlineBackup"]    == "Yes").astype(int) +
        (df["DeviceProtection"]== "Yes").astype(int) +
        (df["TechSupport"]     == "Yes").astype(int) +
        (df["StreamingTV"]     == "Yes").astype(int) +
        (df["StreamingMovies"] == "Yes").astype(int)
    )

    df["HasFiberOptic"]   = (df["InternetService"] == "Fiber optic").astype(int)
    df["IsMonthToMonth"]  = (df["Contract"] == "Month-to-month").astype(int)

    # CLTV-based feature (real dataset only; no-op if column absent)
    if "CLTV" in df.columns:
        df["CLTVPerMonth"] = df["CLTV"] / (df["tenure"] + 1)

    return df


# ── 4. Encode ────────────────────────────────────────────────────
def encode(df: pd.DataFrame):
    """
    Label-encode binary cols, one-hot multi-category cols.
    Returns (encoded_df, label_encoders_dict).
    """
    df = df.copy()
    encoders = {}

    for col in BINARY_COLS:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le

    df = pd.get_dummies(
        df,
        columns=[c for c in MULTI_CAT_COLS if c in df.columns],
        drop_first=False,
    )
    return df, encoders


# ── 5. Split & scale ─────────────────────────────────────────────
def split_scale(df: pd.DataFrame, target: str = "Churn",
                test_size: float = 0.20, random_state: int = 42):
    """
    Stratified train/test split, then standard-scale numeric features.
    Returns X_train, X_test, y_train, y_test, scaler, feature_names.
    """
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    scaler = StandardScaler()
    scale_candidates = NUMERIC_COLS + ["AvgMonthlySpend", "NumServices",
                                       "CLTVPerMonth"]
    num_cols = [c for c in scale_candidates if c in X_train.columns]
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols]  = scaler.transform(X_test[num_cols])

    return X_train, X_test, y_train, y_test, scaler, list(X.columns)


# ── 6. Full pipeline ─────────────────────────────────────────────
def run_pipeline(raw_path: str, save_dir: str = None):
    """
    Full pipeline: load → clean → engineer → encode → split/scale.
    Optionally saves processed CSV, scaler, and encoders.
    """
    df = load_raw(raw_path)
    df = clean(df)
    df = engineer_features(df)
    df_enc, encoders = encode(df)

    X_train, X_test, y_train, y_test, scaler, feat_names = split_scale(df_enc)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        df_enc.to_csv(os.path.join(save_dir, "processed.csv"), index=False)
        joblib.dump(scaler,   os.path.join(save_dir, "scaler.pkl"))
        joblib.dump(encoders, os.path.join(save_dir, "encoders.pkl"))
        print(f"[preprocessing] Saved processed data and artifacts → {save_dir}")

    print(f"[preprocessing] Train: {X_train.shape} | Test: {X_test.shape}")
    print(f"[preprocessing] Churn rate (train): {y_train.mean():.1%}")
    return X_train, X_test, y_train, y_test, scaler, feat_names, encoders


if __name__ == "__main__":
    run_pipeline(
        raw_path = "data/telco_customer_churn.csv",
        save_dir = "data",
    )
