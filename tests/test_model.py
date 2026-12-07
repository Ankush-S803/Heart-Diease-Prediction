"""The saved model artefacts load, behave, and match their metadata."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sklearn

from app.ml import INPUT_FEATURES, add_engineered_features, build_preprocessor, load_raw
from app.predictor import Predictor

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def predictor():
    return Predictor.load()


def row(**kw):
    base = {"age": 50, "gender": "Female", "blood_pressure": 140, "cholesterol": 220, "bmi": 27.0,
            "smoking": "No", "family_history": "No", "diabetes": "No", "high_bp": "No",
            "exercise_habits": "Medium", "stress_level": "Medium", "alcohol": "Low",
            "sugar_consumption": "Medium", "crp_level": 7.0, "homocysteine": 12.0}
    return base | kw


def test_artefacts_exist():
    assert (ROOT / "models" / "model.joblib").is_file()
    assert (ROOT / "models" / "model_meta.json").is_file()
    assert (ROOT / "reports" / "metrics.json").is_file()


def test_model_loads_and_predicts_probabilities(predictor):
    frame = pd.DataFrame([row(), row(age=79, smoking="Yes")], columns=INPUT_FEATURES)
    p = predictor.pipeline.predict_proba(frame)
    assert p.shape == (2, 2)
    assert np.allclose(p.sum(axis=1), 1)
    assert ((p >= 0) & (p <= 1)).all()


def test_pipeline_is_a_single_object_with_preprocessing(predictor):
    # CalibratedClassifierCV wrapping Pipeline(prep -> model): preprocessing travels with the model
    inner = predictor.pipeline.calibrated_classifiers_[0].estimator
    assert list(inner.named_steps) == ["prep", "model"]


def test_pipeline_imputes_missing_values(predictor):
    frame = pd.DataFrame([row(cholesterol=np.nan, smoking=np.nan)], columns=INPUT_FEATURES)
    assert np.isfinite(predictor.pipeline.predict_proba(frame)).all()


def test_predictions_are_deterministic(predictor):
    a = predictor.predict(row())
    b = predictor.predict(row())
    assert a == b


def test_trained_with_installed_sklearn(predictor):
    assert predictor.meta["versions"]["scikit-learn"] == sklearn.__version__


def test_metadata_matches_metrics(predictor):
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    assert metrics["selection"]["chosen"] == predictor.meta["model_name"]
    assert metrics["threshold"]["value"] == pytest.approx(predictor.meta["threshold"], abs=1e-4)
    assert 0 <= metrics["test"]["roc_auc"] <= 1


def test_engineered_features_are_row_wise():
    X = pd.DataFrame([row(), row(cholesterol=300, bmi=30)], columns=INPUT_FEATURES)
    out = add_engineered_features(X)
    assert out.loc[1, "chol_bmi_ratio"] == pytest.approx(10.0)
    assert out.loc[0, "age_bp_product"] == 50 * 140
    # result for row 0 doesn't depend on other rows
    assert add_engineered_features(X.iloc[[0]]).loc[0, "chol_bmi_ratio"] == out.loc[0, "chol_bmi_ratio"]


def test_preprocessor_learns_only_from_what_it_is_fit_on():
    train = pd.DataFrame([row(age=20), row(age=40)], columns=INPUT_FEATURES)
    prep = build_preprocessor().fit(train)
    scaler = prep.named_steps["columns"].named_transformers_["num"].named_steps["scale"]
    assert scaler.mean_[0] == pytest.approx(30)


def test_load_raw_keeps_sugar_levels_and_alcohol_none(tmp_path):
    """Regression: sugar_consumption used to be mapped as Yes/No and became all zeros."""
    header = ("Age,Gender,Blood Pressure,Cholesterol Level,Exercise Habits,Smoking,Family Heart Disease,"
              "Diabetes,BMI,High Blood Pressure,Low HDL Cholesterol,High LDL Cholesterol,Alcohol Consumption,"
              "Stress Level,Sleep Hours,Sugar Consumption,Triglyceride Level,Fasting Blood Sugar,CRP Level,"
              "Homocysteine Level,Heart Disease Status")
    rows = ["56,Male,153,155,High,Yes,Yes,No,25,Yes,Yes,No,,Medium,7.6,High,342,,12.9,12.3,No",
            "69,Female,146,286,Low,No,Yes,Yes,25,No,Yes,No,Low,High,8.7, medium ,133,157,9.3,19.2,Yes"]
    f = tmp_path / "d.csv"
    f.write_text("\n".join([header, *rows]))
    X, y = load_raw(str(f))
    assert list(X["sugar_consumption"]) == ["High", "Medium"]
    assert list(X["alcohol"]) == ["None", "Low"]
    assert list(y) == [0, 1]
