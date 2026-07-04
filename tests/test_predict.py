"""
test_predict.py
---------------
Unit tests for FastAPI inference endpoints.
"""

from fastapi.testclient import TestClient

from serving.app import app


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"


def test_metrics_endpoint():
    with TestClient(app) as client:
        response = client.get("/metrics")

    assert response.status_code == 200

    assert "model_accuracy" in response.text


def test_predict_endpoint():
    payload = {
        "feature_0": 1.2,
        "feature_1": 0.8
    }

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    print(response.status_code)
    print(response.json())

    assert response.status_code == 200

    data = response.json()

    assert "prediction" in data