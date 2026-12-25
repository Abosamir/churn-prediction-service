import psycopg
import pytest
from fastapi.testclient import TestClient

import churn.api as api

client = TestClient(api.app)

VALID_CUSTOMER = {
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.0,
}

# replace 'log_prediction' function with a fake function to save the input and output data.
@pytest.fixture(autouse=True)
def fake_db(monkeypatch):
    """Replace the real database so tests never write rows."""
    saved = []

    def fake_log(data, probability):
        saved.append((data, probability))

    monkeypatch.setattr(api, "log_prediction", fake_log)
    return saved


def test_valid_customer_returns_probability(fake_db):
    response = client.post("/predict", json=VALID_CUSTOMER)

    assert response.status_code == 200
    assert 0 <= response.json()["churn_probability"] <= 1
    assert len(fake_db) == 1


def test_logs_raw_inputs_not_features(fake_db):
    client.post("/predict", json=VALID_CUSTOMER)

    logged_data, _ = fake_db[0]
    assert logged_data["Partner"] == "Yes"


def test_lowercase_value_accepted():
    customer = {**VALID_CUSTOMER, "Partner": "yes"}

    response = client.post("/predict", json=customer)

    assert response.status_code == 200

# runs one test many times with different inputs.
@pytest.mark.parametrize("field, bad_value", [
    ("tenure", 73),
    ("tenure", -1),
    ("Partner", "maybe"),
    ("MonthlyCharges", 0),
])
def test_invalid_input_rejected(field, bad_value):
    customer = {**VALID_CUSTOMER, field: bad_value}

    response = client.post("/predict", json=customer)

    assert response.status_code == 422


def test_missing_field_rejected():
    customer = {k: v for k, v in VALID_CUSTOMER.items() if k != "tenure"}

    response = client.post("/predict", json=customer)

    assert response.status_code == 422


def test_db_down_still_returns_prediction(monkeypatch):
    def broken_log(data, probability):
        raise psycopg.OperationalError("database is down")

    monkeypatch.setattr(api, "log_prediction", broken_log)

    response = client.post("/predict", json=VALID_CUSTOMER)

    assert response.status_code == 200