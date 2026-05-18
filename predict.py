"""CLI de prédiction — pour tests rapides en ligne de commande.

Exemples :
  python predict.py --vibration 3.2 --temp 85 --current 12.5 --pressure 45 \
      --rpm 2400 --hours 350 --ambient 22 --type CNC --mode normal

  python predict.py --json '{"vibration_rms": 3.2, "temperature_motor": 85, ...}'
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"


def main():
    parser = argparse.ArgumentParser(description="Prédire la panne 24h d'une machine.")
    parser.add_argument("--vibration", type=float, default=1.5)
    parser.add_argument("--temp", type=float, default=60.0, help="température moteur (°C)")
    parser.add_argument("--current", type=float, default=8.0, help="courant phase moyen (A)")
    parser.add_argument("--pressure", type=float, default=30.0, help="pression (bar)")
    parser.add_argument("--rpm", type=float, default=1500.0)
    parser.add_argument("--hours", type=float, default=300.0, help="heures depuis maintenance")
    parser.add_argument("--ambient", type=float, default=22.0, help="température ambiante (°C)")
    parser.add_argument("--type", default="CNC", choices=["CNC", "Pump", "Compressor", "Robotic Arm"])
    parser.add_argument("--mode", default="normal", choices=["idle", "normal", "peak"])
    parser.add_argument("--json", help="Override avec un JSON complet")
    args = parser.parse_args()

    if args.json:
        payload = json.loads(args.json)
    else:
        payload = {
            "vibration_rms": args.vibration,
            "temperature_motor": args.temp,
            "current_phase_avg": args.current,
            "pressure_level": args.pressure,
            "rpm": args.rpm,
            "hours_since_maintenance": args.hours,
            "ambient_temp": args.ambient,
            "machine_type": args.type,
            "operating_mode": args.mode,
        }

    if not MODEL_PATH.exists():
        print(f"[ERREUR] Modèle introuvable : {MODEL_PATH}. Lancez `python -m src.train`.", file=sys.stderr)
        sys.exit(1)
    model = joblib.load(MODEL_PATH)
    df = pd.DataFrame([payload])
    proba = float(model.predict_proba(df)[0, 1])
    pred = int(proba >= 0.5)
    risk = ("CRITICAL" if proba >= 0.7 else
            "ELEVATED" if proba >= 0.4 else
            "MODERATE" if proba >= 0.2 else "LOW")
    print(json.dumps({
        "input": payload,
        "failure_probability": round(proba, 4),
        "failure_prediction": pred,
        "risk_level": risk,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
