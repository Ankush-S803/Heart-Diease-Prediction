"""HTTP behaviour of the service."""
import pytest

from app import main
from app.predictor import get_predictor


def test_predict_valid(client, patient):
    r = client.post("/predict", json=patient)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability"] <= 1
    assert body["probability_pct"] == pytest.approx(body["probability"] * 100, abs=0.06)
    assert body["risk_level"] in {"lower", "average", "higher"}
    assert len(body["top_factors"]) <= 3
    effects = [abs(f["effect_pct_points"]) for f in body["top_factors"]]
    assert effects == sorted(effects, reverse=True)
    assert "not a medical diagnosis" in body["disclaimer"].lower()


def test_predict_matches_model_directly(client, patient):
    body = client.post("/predict", json=patient).json()
    assert body["probability"] == pytest.approx(get_predictor().predict(patient)["probability"])


def test_typical_person_has_no_factors(client):
    ref = get_predictor().meta["reference_profile"]
    person = {k: (round(v) if k in ("age", "blood_pressure") else v) for k, v in ref.items()}
    body = client.post("/predict", json=person).json()
    assert body["top_factors"] == []


@pytest.mark.parametrize("field,value", [("age", 18), ("age", 100), ("bmi", 12), ("crp_level", 0),
                                         ("blood_pressure", 250), ("homocysteine", 100)])
def test_boundaries_accepted(client, patient, field, value):
    assert client.post("/predict", json=patient | {field: value}).status_code == 200


def test_out_of_training_range_warns(client, patient):
    body = client.post("/predict", json=patient | {"blood_pressure": 110}).json()
    assert [w["feature"] for w in body["warnings"]] == ["blood_pressure"]
    assert client.post("/predict", json=patient).json()["warnings"] == []


@pytest.mark.parametrize("field,value", [
    ("age", 17), ("age", 101), ("age", 62.5), ("age", "abc"), ("age", None),
    ("bmi", 5), ("blood_pressure", 400), ("crp_level", -1), ("cholesterol", 9999),
    ("gender", "Other"), ("smoking", "yes"), ("smoking", "Maybe"), ("exercise_habits", "Very high"),
    ("alcohol", ""), ("sugar_consumption", "Yes"),
])
def test_invalid_values_rejected(client, patient, field, value):
    r = client.post("/predict", json=patient | {field: value})
    assert r.status_code == 422
    body = r.json()
    assert field in body["message"]
    assert any(e["loc"][-1] == field for e in body["detail"])
    assert "input" not in body["detail"][0]  # values are not echoed back


def test_missing_field_rejected(client, patient):
    del patient["homocysteine"]
    r = client.post("/predict", json=patient)
    assert r.status_code == 422
    assert "homocysteine" in r.json()["message"]


def test_unknown_field_rejected(client, patient):
    assert client.post("/predict", json=patient | {"weight": 80}).status_code == 422


def test_empty_and_malformed_body(client):
    assert client.post("/predict", json={}).status_code == 422
    r = client.post("/predict", content=b"not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_wrong_method(client):
    assert client.get("/predict").status_code == 405


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["model"] == get_predictor().meta["model_name"]


def test_metrics_summary(client):
    r = client.get("/metrics-summary")
    assert r.status_code == 200
    m = r.json()
    for key in ("test", "cv_results", "chosen_model", "base_rate", "training_ranges", "plots"):
        assert key in m
    assert "roc_curve.svg" in m["plots"]


@pytest.mark.parametrize("path,ctype", [("/", "text/html"), ("/performance", "text/html"),
                                        ("/static/css/site.css", "text/css"),
                                        ("/static/js/check.js", "javascript"),
                                        ("/reports/roc_curve.svg", "image/svg"),
                                        ("/reports/metrics.json", "application/json")])
def test_frontend_served(client, path, ctype):
    r = client.get(path)
    assert r.status_code == 200
    assert ctype in r.headers["content-type"]


def test_frontend_uses_relative_api_urls(client):
    js = client.get("/static/js/check.js").text
    assert "localhost" not in js and "127.0.0.1" not in js
    assert 'fetch("/predict"' in js


def test_security_headers(client):
    h = client.get("/").headers
    assert h["x-content-type-options"] == "nosniff"
    assert "default-src 'self'" in h["content-security-policy"]
    assert h["x-request-id"]


def test_cors_closed_by_default(client, patient):
    r = client.post("/predict", json=patient, headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in r.headers


def test_rate_limit(client, patient, monkeypatch):
    monkeypatch.setattr(main.limiter, "per_minute", 3)
    codes = [client.post("/predict", json=patient).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    r = client.post("/predict", json=patient)
    assert int(r.headers["retry-after"]) > 0
    assert client.get("/health").status_code == 200  # other routes unaffected
