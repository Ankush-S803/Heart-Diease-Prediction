"""Request and response models. Limits mirror static/js/check.js."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

YesNo = Literal["Yes", "No"]
Level = Literal["Low", "Medium", "High"]


class PatientInput(BaseModel):
    """One person's answers.

    Hard limits are physiologically plausible bounds, wider than the training
    data. Values inside them but outside the training range are accepted and
    reported back as warnings.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {
                "age": 55, "gender": "Male", "blood_pressure": 140, "cholesterol": 230, "bmi": 28.5,
                "smoking": "Yes", "family_history": "No", "diabetes": "No", "high_bp": "Yes",
                "exercise_habits": "Low", "stress_level": "Medium", "alcohol": "Low",
                "sugar_consumption": "Medium", "crp_level": 4.2, "homocysteine": 14.0,
            }
        },
    )

    age: int = Field(..., ge=18, le=100, description="Years")
    gender: Literal["Female", "Male"]
    bmi: float = Field(..., ge=12, le=70, description="kg/m²")
    blood_pressure: int = Field(..., ge=70, le=250, description="Systolic, mmHg")
    cholesterol: float = Field(..., ge=80, le=500, description="Total cholesterol, mg/dL")
    crp_level: float = Field(..., ge=0, le=200, description="C-reactive protein, mg/L")
    homocysteine: float = Field(..., ge=1, le=100, description="µmol/L")
    smoking: YesNo
    family_history: YesNo
    diabetes: YesNo
    high_bp: YesNo
    exercise_habits: Level
    stress_level: Level
    sugar_consumption: Level
    alcohol: Literal["None", "Low", "Medium", "High"]


class Factor(BaseModel):
    feature: str
    label: str
    value: float | str
    typical: float | str
    effect_pct_points: float = Field(..., description="Change in probability vs the typical answer")
    direction: Literal["up", "down"]


class InputWarning(BaseModel):
    feature: str
    label: str
    message: str


class PredictionResponse(BaseModel):
    probability: float = Field(..., ge=0, le=1, description="Calibrated probability of heart disease")
    probability_pct: float
    risk_level: Literal["lower", "average", "higher"] = Field(
        ..., description="Compared with the training base rate (±10% relative is 'average')")
    base_rate_pct: float
    flagged: bool | None = Field(
        ..., description="Above the decision threshold; null when the model doesn't support a yes/no rule")
    top_factors: list[Factor]
    warnings: list[InputWarning]
    model: str
    model_trained_at: str
    disclaimer: str = (
        "Statistical estimate for learning purposes only. Not a medical diagnosis. "
        "On its test data this model performs no better than chance."
    )


class Health(BaseModel):
    status: Literal["ok"]
    model: str
    model_trained_at: str
    version: str
