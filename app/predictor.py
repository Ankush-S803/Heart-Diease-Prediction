"""Load the trained pipeline once and turn a patient record into a result."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from app.ml import INPUT_FEATURES, LABELS

log = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


@dataclass
class Predictor:
    pipeline: object
    meta: dict

    @classmethod
    def load(cls, models_dir: Path = MODELS_DIR) -> "Predictor":
        pipeline = joblib.load(models_dir / "model.joblib")
        meta = json.loads((models_dir / "model_meta.json").read_text())
        missing = set(INPUT_FEATURES) - set(meta["input_features"])
        if missing:
            raise RuntimeError(f"Model metadata is missing features: {sorted(missing)}")
        log.info("Loaded model %s trained %s", meta["model_name"], meta["trained_at"])
        return cls(pipeline, meta)

    def _proba(self, rows: list[dict]) -> list[float]:
        frame = pd.DataFrame(rows, columns=INPUT_FEATURES)
        return self.pipeline.predict_proba(frame)[:, 1].tolist()

    def predict(self, record: dict) -> dict:
        """Calibrated probability, plain-language band and the main drivers.

        Drivers: for each input, replace the value with the reference value (the
        median / most common answer in the training data) and see how far the
        probability moves. Positive = this answer raises the estimate compared
        with a typical person in the data.
        """
        ref = self.meta["reference_profile"]
        swapped = []
        for f in INPUT_FEATURES:
            alt = dict(record)
            alt[f] = ref[f]
            swapped.append(alt)
        probs = self._proba([record] + swapped)
        p, rest = probs[0], probs[1:]

        factors = []
        for f, q in zip(INPUT_FEATURES, rest):
            if record[f] == ref[f]:
                continue
            factors.append({
                "feature": f,
                "label": LABELS[f],
                "value": record[f],
                "typical": ref[f],
                "effect_pct_points": round((p - q) * 100, 2),
                "direction": "up" if p > q else "down",
            })
        factors.sort(key=lambda d: -abs(d["effect_pct_points"]))

        bands = self.meta["bands"]
        if p < bands["lower_below"]:
            level = "lower"
        elif p >= bands["higher_from"]:
            level = "higher"
        else:
            level = "average"

        warnings = []
        for f, (lo, hi) in self.meta.get("training_ranges", {}).items():
            if not lo <= record[f] <= hi:
                warnings.append({
                    "feature": f,
                    "label": LABELS[f],
                    "message": f"{LABELS[f]} is outside the range in the training data "
                               f"({lo:g} to {hi:g}), so the estimate is an extrapolation.",
                })

        supported = bool(self.meta.get("decision_rule_supported"))
        return {
            "warnings": warnings,
            "probability": round(p, 4),
            "probability_pct": round(p * 100, 1),
            "risk_level": level,
            "base_rate_pct": round(bands["base_rate"] * 100, 1),
            "flagged": (p >= self.meta["threshold"]) if supported else None,
            "top_factors": [f for f in factors if f["effect_pct_points"] != 0][:3],
            "model": self.meta["model_name"],
            "model_trained_at": self.meta["trained_at"],
        }


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    return Predictor.load()
