"""
FastAPI backend for heart disease prediction.
Start:  uvicorn main:app --reload
"""
import pickle
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── Load saved artefacts ─────────────────────────────────────
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# ── App ──────────────────────────────────────────────────────
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request schema ───────────────────────────────────────────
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

# ── Predict endpoint ─────────────────────────────────────────
@app.post("/predict")
def predict(data: PatientInput):
    ord_map = {"Low": 0, "Medium": 1, "High": 2}

    g  = 1 if data.gender.title()            == "Male" else 0
    sm = 1 if data.smoking.title()           == "Yes"  else 0
    fh = 1 if data.family_history.title()    == "Yes"  else 0
    db = 1 if data.diabetes.title()          == "Yes"  else 0
    hb = 1 if data.high_bp.title()           == "Yes"  else 0
    sc = 1 if data.sugar_consumption.title() == "Yes"  else 0
    ex = ord_map.get(data.exercise_habits.title(), 1)
    sl = ord_map.get(data.stress_level.title(), 1)
    al = ord_map.get(data.alcohol.title(), 1)

    chol_bmi = data.cholesterol / (data.bmi + 1e-9)
    age_bp   = data.age * data.blood_pressure

    raw = np.array([[
        data.age, g, data.blood_pressure, data.cholesterol, data.bmi,
        sm, fh, db, hb, ex, sl, al, sc,
        data.crp_level, data.homocysteine, chol_bmi, age_bp
    ]])

    raw_scaled = scaler.transform(raw)
    pred = int(model.predict(raw_scaled)[0])
    prob = model.predict_proba(raw_scaled)[0]

    heart_pct     = round(prob[1] * 100, 1)
    no_disease_pct = round(prob[0] * 100, 1)

    if heart_pct >= 60:
        risk_level = "High"
    elif heart_pct >= 40:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    return {
        "prediction":     pred,
        "label":          "Heart Disease" if pred == 1 else "No Heart Disease",
        "heart_pct":      heart_pct,
        "no_disease_pct": no_disease_pct,
        "risk_level":     risk_level,
    }
