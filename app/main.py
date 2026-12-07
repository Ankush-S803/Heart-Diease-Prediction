"""
FastAPI backend for heart disease risk estimates.
Start:  uvicorn app.main:app --reload
"""
import json
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.predictor import get_predictor

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "static"
REPORTS = ROOT / "reports"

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


@lru_cache(maxsize=1)
def _metrics_summary() -> dict:
    m = json.loads((REPORTS / "metrics.json").read_text())
    meta = get_predictor().meta
    return {
        "generated_at": m["generated_at"],
        "chosen_model": m["selection"]["chosen"],
        "selection": m["selection"],
        "dataset": m["dataset"],
        "base_rate": meta["bands"]["base_rate"],
        "decision_rule_supported": meta.get("decision_rule_supported", False),
        "test": m["test"],
        "cv_results": {k: {kk: v[kk] for kk in ("cv_roc_auc_mean", "cv_roc_auc_std", "cv_pr_auc_mean")}
                       for k, v in m["cv_results"].items()},
        "test_scores_all_models": m["test_scores_all_models"],
        "training_ranges": meta.get("training_ranges", {}),
        "plots": sorted(p.name for p in REPORTS.glob("*.svg")),
    }


@app.get("/metrics-summary")
def metrics_summary():
    return _metrics_summary()


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/performance", include_in_schema=False)
def performance():
    return FileResponse(STATIC / "performance.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.mount("/reports", StaticFiles(directory=REPORTS), name="reports")
