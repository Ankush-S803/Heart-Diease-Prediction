import pytest
from fastapi.testclient import TestClient

from app import main


@pytest.fixture()
def client():
    main.limiter.hits.clear()
    with TestClient(main.app) as c:  # runs the lifespan (model load)
        yield c


@pytest.fixture()
def patient():
    return {
        "age": 62, "gender": "Male", "blood_pressure": 158, "cholesterol": 275, "bmi": 32.0,
        "smoking": "Yes", "family_history": "Yes", "diabetes": "Yes", "high_bp": "Yes",
        "exercise_habits": "Low", "stress_level": "High", "alcohol": "High",
        "sugar_consumption": "High", "crp_level": 10.2, "homocysteine": 16.5,
    }
