"""Tests des endpoints FastAPI."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    """TestClient avec context manager pour déclencher l'event startup."""
    with TestClient(app) as c:
        yield c


class TestHealth:
    def test_health_ok(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert "model_name" in body

    def test_model_info(self, client):
        r = client.get("/model-info")
        assert r.status_code == 200
        body = r.json()
        assert "model_name" in body
        assert body["task"] == "binary_classification"
        assert body["target"] == "failure_within_24h"
        assert "features" in body
        assert len(body["features"]["numeric"]) == 7


class TestPredict:
    def test_predict_critical(self, client, critical_payload):
        r = client.post("/predict", json=critical_payload)
        assert r.status_code == 200
        body = r.json()
        assert 0 <= body["failure_probability"] <= 1
        assert body["failure_prediction"] in (0, 1)
        assert body["risk_level"] in ("LOW", "MODERATE", "ELEVATED", "CRITICAL")
        # Un scénario critique doit donner une proba élevée
        assert body["failure_probability"] > 0.5

    def test_predict_nominal(self, client, nominal_payload):
        r = client.post("/predict", json=nominal_payload)
        assert r.status_code == 200
        body = r.json()
        # Un scénario nominal doit donner une proba basse
        assert body["failure_probability"] < 0.3
        assert body["failure_prediction"] == 0

    def test_predict_returns_consistent_threshold(self, client, valid_payload):
        r = client.post("/predict", json=valid_payload)
        body = r.json()
        # Le seuil doit séparer correctement
        if body["failure_probability"] >= body["threshold"]:
            assert body["failure_prediction"] == 1
        else:
            assert body["failure_prediction"] == 0


class TestValidation:
    def test_missing_field_returns_422(self, client):
        r = client.post("/predict", json={"vibration_rms": 1.0})
        assert r.status_code == 422

    def test_invalid_machine_type_returns_422(self, client, valid_payload):
        payload = {**valid_payload, "machine_type": "Quantum Lathe"}
        r = client.post("/predict", json=payload)
        assert r.status_code == 422

    def test_invalid_operating_mode_returns_422(self, client, valid_payload):
        payload = {**valid_payload, "operating_mode": "warp9"}
        r = client.post("/predict", json=payload)
        assert r.status_code == 422

    def test_out_of_range_value_returns_422(self, client, valid_payload):
        payload = {**valid_payload, "vibration_rms": -5}  # négatif interdit
        r = client.post("/predict", json=payload)
        assert r.status_code == 422

    def test_string_in_numeric_field_returns_422(self, client, valid_payload):
        payload = {**valid_payload, "rpm": "very fast"}
        r = client.post("/predict", json=payload)
        assert r.status_code == 422


class TestBatch:
    def test_batch_predict(self, client, critical_payload, nominal_payload):
        r = client.post("/predict/batch", json=[critical_payload, nominal_payload])
        assert r.status_code == 200
        body = r.json()
        assert len(body) == 2
        assert body[0]["failure_probability"] > body[1]["failure_probability"]

    def test_batch_empty(self, client):
        r = client.post("/predict/batch", json=[])
        assert r.status_code == 200
        assert r.json() == []


class TestCORS:
    def test_cors_preflight_localhost(self, client):
        r = client.options(
            "/predict",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert r.status_code == 200
        assert "access-control-allow-origin" in {k.lower() for k in r.headers.keys()}
