"""Tests du modèle sérialisé : sanity checks sur l'artefact en production."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.joblib"
META_PATH = ROOT / "models" / "model_metadata.json"


@pytest.fixture(scope="module")
def model():
    assert MODEL_PATH.exists(), "best_model.joblib manquant — lancer `python -m src.train`"
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def metadata():
    assert META_PATH.exists()
    with open(META_PATH) as f:
        return json.load(f)


class TestModelArtifact:
    def test_model_has_predict_proba(self, model):
        assert hasattr(model, "predict_proba")
        assert hasattr(model, "predict")

    def test_model_handles_missing_values(self, model):
        df = pd.DataFrame([{
            "vibration_rms": None,
            "temperature_motor": 70.0,
            "current_phase_avg": None,
            "pressure_level": 40.0,
            "rpm": 2000.0,
            "hours_since_maintenance": 200.0,
            "ambient_temp": 22.0,
            "machine_type": "CNC",
            "operating_mode": "normal",
        }])
        proba = model.predict_proba(df)
        assert proba.shape == (1, 2)
        assert 0 <= proba[0, 1] <= 1

    def test_critical_scenario_predicts_high_risk(self, model):
        df = pd.DataFrame([{
            "vibration_rms": 6.5, "temperature_motor": 110.0,
            "current_phase_avg": 18.0, "pressure_level": 65.0,
            "rpm": 3800.0, "hours_since_maintenance": 700.0,
            "ambient_temp": 28.0, "machine_type": "CNC",
            "operating_mode": "peak",
        }])
        proba = model.predict_proba(df)[0, 1]
        assert proba > 0.7, f"Scénario critique mal classé : proba={proba:.3f}"

    def test_nominal_scenario_predicts_low_risk(self, model):
        df = pd.DataFrame([{
            "vibration_rms": 0.8, "temperature_motor": 45.0,
            "current_phase_avg": 5.0, "pressure_level": 23.0,
            "rpm": 900.0, "hours_since_maintenance": 50.0,
            "ambient_temp": 18.0, "machine_type": "CNC",
            "operating_mode": "idle",
        }])
        proba = model.predict_proba(df)[0, 1]
        assert proba < 0.2, f"Scénario nominal mal classé : proba={proba:.3f}"


class TestMetadata:
    def test_metadata_has_required_fields(self, metadata):
        for field in ("model_name", "task", "target", "features", "best_metrics"):
            assert field in metadata

    def test_metrics_in_valid_range(self, metadata):
        m = metadata["best_metrics"]
        for k in ("f1", "roc_auc", "precision", "recall", "accuracy"):
            assert 0 <= m[k] <= 1, f"{k} hors plage : {m[k]}"

    def test_model_actually_useful(self, metadata):
        """Au minimum un F1 raisonnable (>0.7) pour valider le déploiement."""
        assert metadata["best_metrics"]["f1"] > 0.7
        assert metadata["best_metrics"]["roc_auc"] > 0.85
