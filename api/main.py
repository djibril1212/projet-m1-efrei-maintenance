"""API REST FastAPI pour servir le modèle de maintenance prédictive.

Endpoints :
  GET  /health      → état du service + modèle chargé
  GET  /model-info  → métadonnées du modèle (nom, métriques, features)
  POST /predict     → prédiction sur un échantillon capteur

Lancement : uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
Doc Swagger : http://localhost:8000/docs
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.joblib"
META_PATH = ROOT / "models" / "model_metadata.json"

app = FastAPI(
    title="Industrial Predictive Maintenance API",
    description="Prédit la probabilité de panne dans les 24h à partir de mesures capteurs.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None
_metadata: dict = {}
_threshold: float = 0.5


@app.on_event("startup")
def _load_artifacts():
    global _model, _metadata, _threshold
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Modèle introuvable : {MODEL_PATH}. Lancez d'abord `python -m src.train`.")
    _model = joblib.load(MODEL_PATH)
    if META_PATH.exists():
        with open(META_PATH) as f:
            _metadata = json.load(f)
        _threshold = float(_metadata.get("optimal_threshold", 0.5))


class SensorReading(BaseModel):
    """Mesures capteurs pour une machine à un instant t."""

    vibration_rms: float = Field(..., ge=0, le=20, description="Vibrations RMS (g)")
    temperature_motor: float = Field(..., ge=-10, le=200, description="Température moteur (°C)")
    current_phase_avg: float = Field(..., ge=0, le=50, description="Courant moyen phase (A)")
    pressure_level: float = Field(..., ge=0, le=100, description="Pression (bar)")
    rpm: float = Field(..., ge=0, le=10000, description="Vitesse de rotation")
    hours_since_maintenance: float = Field(..., ge=0, description="Heures depuis dernière maintenance")
    ambient_temp: float = Field(..., ge=-30, le=60, description="Température ambiante (°C)")
    machine_type: Literal["CNC", "Pump", "Compressor", "Robotic Arm"]
    operating_mode: Literal["idle", "normal", "peak"]

    model_config = {
        "json_schema_extra": {
            "example": {
                "vibration_rms": 3.2,
                "temperature_motor": 85.0,
                "current_phase_avg": 12.5,
                "pressure_level": 45.0,
                "rpm": 2400.0,
                "hours_since_maintenance": 350.0,
                "ambient_temp": 22.0,
                "machine_type": "CNC",
                "operating_mode": "normal",
            }
        }
    }


class PredictionResponse(BaseModel):
    failure_probability: float
    failure_prediction: int
    risk_level: str
    threshold: float
    model_name: str


@app.get("/health")
def health():
    return {
        "status": "ok" if _model is not None else "model_not_loaded",
        "model_loaded": _model is not None,
        "model_name": _metadata.get("model_name", "unknown"),
    }


@app.get("/model-info")
def model_info():
    if not _metadata:
        raise HTTPException(status_code=503, detail="Metadata non disponibles.")
    return {
        "model_name": _metadata.get("model_name"),
        "task": _metadata.get("task"),
        "target": _metadata.get("target"),
        "features": _metadata.get("features"),
        "best_metrics": _metadata.get("best_metrics"),
        "optimal_threshold": _metadata.get("optimal_threshold"),
        "metrics_at_optimal_threshold": _metadata.get("metrics_at_optimal_threshold"),
        "tuning": _metadata.get("tuning"),
    }


@app.get("/explain")
def explain():
    """Top features SHAP — explication globale du modèle."""
    if not _metadata:
        raise HTTPException(status_code=503, detail="Metadata non disponibles.")
    return {
        "method": "SHAP TreeExplainer (sample of 500 test rows)",
        "top_features": _metadata.get("shap_top_features", []),
    }


def _risk_label(proba: float) -> str:
    if proba >= 0.7:
        return "CRITICAL"
    if proba >= 0.4:
        return "ELEVATED"
    if proba >= 0.2:
        return "MODERATE"
    return "LOW"


@app.post("/predict", response_model=PredictionResponse)
def predict(reading: SensorReading):
    if _model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé.")
    try:
        df = pd.DataFrame([reading.model_dump()])
        proba = float(_model.predict_proba(df)[0, 1])
        pred = int(proba >= _threshold)
        return PredictionResponse(
            failure_probability=round(proba, 4),
            failure_prediction=pred,
            risk_level=_risk_label(proba),
            threshold=round(_threshold, 4),
            model_name=_metadata.get("model_name", "unknown"),
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur de prédiction : {e}")


@app.post("/predict/batch")
def predict_batch(readings: list[SensorReading]):
    if _model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé.")
    if not readings:
        return []
    df = pd.DataFrame([r.model_dump() for r in readings])
    probas = _model.predict_proba(df)[:, 1]
    return [
        {
            "failure_probability": round(float(p), 4),
            "failure_prediction": int(p >= _threshold),
            "risk_level": _risk_label(float(p)),
        }
        for p in probas
    ]
