"""
Feature definitions and preprocessing shared by training and serving.

Everything that turns raw patient fields into model inputs lives here, so the
API and the training script can never disagree about it. The fitted pipeline
pickles a reference to `add_engineered_features`, which means this module must
stay importable as `app.ml` wherever the model is loaded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

# Raw input fields (what the user types in). Order is the order of the form.
NUMERIC_INPUTS = ["age", "blood_pressure", "cholesterol", "bmi", "crp_level", "homocysteine"]
BINARY_INPUTS = ["gender", "smoking", "family_history", "diabetes", "high_bp"]
ORDINAL_INPUTS = ["exercise_habits", "stress_level", "sugar_consumption"]
NOMINAL_INPUTS = ["alcohol"]  # has a "None" level, so it is not a clean ordinal scale
ENGINEERED = ["chol_bmi_ratio", "age_bp_product"]

INPUT_FEATURES = NUMERIC_INPUTS + BINARY_INPUTS + ORDINAL_INPUTS + NOMINAL_INPUTS

LEVELS = ["Low", "Medium", "High"]
CATEGORIES = {
    "gender": ["Female", "Male"],
    "smoking": ["No", "Yes"],
    "family_history": ["No", "Yes"],
    "diabetes": ["No", "Yes"],
    "high_bp": ["No", "Yes"],
    "exercise_habits": LEVELS,
    "stress_level": LEVELS,
    "sugar_consumption": LEVELS,
    "alcohol": ["None", "Low", "Medium", "High"],
}

# Human-readable names used in explanations and plots.
LABELS = {
    "age": "Age",
    "gender": "Sex",
    "blood_pressure": "Blood pressure",
    "cholesterol": "Cholesterol",
    "bmi": "BMI",
    "smoking": "Smoking",
    "family_history": "Family history",
    "diabetes": "Diabetes",
    "high_bp": "Diagnosed high blood pressure",
    "exercise_habits": "Exercise",
    "stress_level": "Stress",
    "alcohol": "Alcohol",
    "sugar_consumption": "Sugar intake",
    "crp_level": "CRP",
    "homocysteine": "Homocysteine",
    "chol_bmi_ratio": "Cholesterol / BMI",
    "age_bp_product": "Age x blood pressure",
}


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """Row-wise derived features. Uses only the row itself, so it cannot leak."""
    X = X.copy()
    X["chol_bmi_ratio"] = X["cholesterol"] / X["bmi"].where(X["bmi"] > 0)
    X["age_bp_product"] = X["age"] * X["blood_pressure"]
    return X


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    """Feature engineering + ColumnTransformer. Every statistic is learned in fit()."""
    numeric = NUMERIC_INPUTS + ENGINEERED
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))

    columns = ColumnTransformer(
        [
            ("num", Pipeline(num_steps), numeric),
            (
                "bin",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(
                            categories=[CATEGORIES[c] for c in BINARY_INPUTS],
                            drop="first", handle_unknown="error")),
                    ]
                ),
                BINARY_INPUTS,
            ),
            (
                "ord",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OrdinalEncoder(categories=[LEVELS] * len(ORDINAL_INPUTS))),
                        *([("scale", StandardScaler())] if scale_numeric else []),
                    ]
                ),
                ORDINAL_INPUTS,
            ),
            (
                "nom",
                OneHotEncoder(categories=[CATEGORIES["alcohol"]], handle_unknown="ignore"),
                NOMINAL_INPUTS,
            ),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline(
        [
            ("engineer", FunctionTransformer(add_engineered_features, feature_names_out=_engineered_names)),
            ("columns", columns),
        ]
    )


def _engineered_names(_transformer, input_features):
    return list(input_features) + ENGINEERED


# ── Raw data loading / cleaning ────────────────────────────────────────────
RAW_COLUMNS = [
    "age", "gender", "blood_pressure", "cholesterol", "exercise_habits",
    "smoking", "family_history", "diabetes", "bmi", "high_bp",
    "low_hdl", "high_ldl", "alcohol", "stress_level", "sleep_hours",
    "sugar_consumption", "triglyceride", "fasting_blood_sugar",
    "crp_level", "homocysteine", "target",
]


def load_raw(path: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load the Kaggle CSV (or the original .xlsx export) and normalise it.

    Only deterministic, row-wise cleaning happens here (renaming, trimming text,
    mapping the target). Imputation is deliberately left to the pipeline so its
    statistics come from the training split only.
    """
    df = pd.read_excel(path) if str(path).endswith((".xlsx", ".xls")) else pd.read_csv(path)
    if df.shape[1] != len(RAW_COLUMNS):
        raise ValueError(f"Expected {len(RAW_COLUMNS)} columns, got {df.shape[1]}")
    df.columns = RAW_COLUMNS

    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].astype("string").str.strip().str.title()

    # ~26% of alcohol values are blank while every other column is ~0.25% blank.
    # Low/Medium/High each cover ~25% of rows, so blank is almost certainly the
    # missing fourth level ("none"), not random missingness.
    df["alcohol"] = df["alcohol"].fillna("None")

    y = df.pop("target").map({"Yes": 1, "No": 0})
    if y.isna().any():
        raise ValueError("Target column has values other than Yes/No")

    X = df[INPUT_FEATURES].copy()
    for col in NUMERIC_INPUTS:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    for col in CATEGORIES:
        X[col] = X[col].astype(object).where(X[col].notna(), np.nan)
    return X, y.astype(int)
