"""
FastAPI backend for heart disease risk estimates.
Start:  uvicorn app.main:app --reload
"""
from fastapi import FastAPI
from pydantic import BaseModel

from app.predictor import get_predictor

app = FastAPI(title="Heart Risk Check")


class PatientInput(BaseModel):
    age: float
    gender: str
    blood_pressure: float
    cholesterol: float
    bmi: float
    smoking: str
    family_history: str
    diabetes: str
    high_bp: str
    exercise_habits: str
    stress_level: str
    alcohol: str
    sugar_consumption: str
    crp_level: float
    homocysteine: float


@app.post("/predict")
def predict(data: PatientInput):
    return get_predictor().predict(data.model_dump())
