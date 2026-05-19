"""Pipeline avancé — exécute TOUS les bonus pédagogiques d'un coup.

Étapes (dans l'ordre, ~5 min total) :
  1. Charger les données et splitter
  2. RandomizedSearch sur GradientBoosting (30 itérations)
  3. Évaluer le modèle tuné sur le test set
  4. Optimiser le seuil de décision (F1 et coût asymétrique)
  5. Analyse d'erreurs : profilage FP/FN
  6. Analyse SHAP (globale + locale)
  7. Re-sauvegarder best_model.joblib + métadonnées enrichies

Lancement : python -m src.run_advanced
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from .config import MODELS_DIR, REPORTS_DIR, TARGET
from .data_preprocessing import load_data, make_features_target, split_data
from .error_analysis import analyze as run_error_analysis
from .explain import run_shap_analysis
from .threshold import plot_threshold_analysis
from .tuning import run_tuning


def main(n_iter_tuning: int = 30, shap_sample: int = 500):
    t0 = time.time()
    print("=" * 70)
    print("PIPELINE AVANCÉ — Tuning + Threshold + Errors + SHAP")
    print("=" * 70)

    # 1. Données
    print("\n[1/6] Chargement et split…")
    df = load_data()
    X, y = make_features_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    # 2. Tuning
    print(f"\n[2/6] RandomizedSearchCV (n_iter={n_iter_tuning}) sur GradientBoosting…")
    t = time.time()
    tuned = run_tuning(X_train, y_train, n_iter=n_iter_tuning)
    best_pipe = tuned["estimator"]
    print(f"  Best CV F1 : {tuned['best_cv_f1']:.4f} ± {tuned['best_cv_f1_std']:.4f}")
    print(f"  Best params: {tuned['best_params']}")
    print(f"  ⏱ {time.time() - t:.1f}s")

    # 3. Évaluation sur test
    print("\n[3/6] Évaluation sur test set…")
    y_proba = best_pipe.predict_proba(X_test)[:, 1]
    y_pred_default = (y_proba >= 0.5).astype(int)
    metrics_default = {
        "f1": float(f1_score(y_test, y_pred_default)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "pr_auc": float(average_precision_score(y_test, y_proba)),
        "precision": float(
            classification_report(y_test, y_pred_default, output_dict=True)["1"]["precision"]
        ),
        "recall": float(
            classification_report(y_test, y_pred_default, output_dict=True)["1"]["recall"]
        ),
        "accuracy": float((y_pred_default == y_test).mean()),
    }
    print(f"  @ threshold 0.5 → F1={metrics_default['f1']:.3f} | "
          f"Precision={metrics_default['precision']:.3f} | Recall={metrics_default['recall']:.3f}")

    # 4. Threshold optimization
    print("\n[4/6] Optimisation du seuil de décision…")
    thr_summary = plot_threshold_analysis(y_test.values, y_proba)
    best_f1_thr = thr_summary["best_f1"]["threshold"]
    best_cost_thr = thr_summary["best_cost"]["threshold"]
    print(f"  Default (0.5)   → F1={thr_summary['default']['f1']:.3f} | "
          f"FN={thr_summary['default']['fn']} | FP={thr_summary['default']['fp']}")
    print(f"  Best F1 t={best_f1_thr:.3f}  → F1={thr_summary['best_f1']['f1']:.3f} | "
          f"FN={thr_summary['best_f1']['fn']} | FP={thr_summary['best_f1']['fp']}")
    print(f"  Min cost t={best_cost_thr:.3f} → F1={thr_summary['best_cost']['f1']:.3f} | "
          f"FN={thr_summary['best_cost']['fn']} | FP={thr_summary['best_cost']['fp']}")

    # On retient le seuil F1-optimal pour la prod (équilibre raisonnable)
    optimal_threshold = float(best_f1_thr)
    y_pred_optimal = (y_proba >= optimal_threshold).astype(int)
    metrics_optimal = {
        "f1": float(f1_score(y_test, y_pred_optimal)),
        "precision": float(
            classification_report(y_test, y_pred_optimal, output_dict=True)["1"]["precision"]
        ),
        "recall": float(
            classification_report(y_test, y_pred_optimal, output_dict=True)["1"]["recall"]
        ),
    }
    cm_optimal = confusion_matrix(y_test, y_pred_optimal).tolist()

    # 5. Error analysis
    print("\n[5/6] Analyse d'erreurs (profilage FP/FN)…")
    err_summary = run_error_analysis(X_test, y_test, y_pred_optimal, y_proba)
    print(err_summary)

    # 6. SHAP
    print(f"\n[6/6] Analyse SHAP (échantillon de {shap_sample})…")
    t = time.time()
    shap_info = run_shap_analysis(best_pipe, X_test, y_test, y_proba, sample_size=shap_sample)
    print(f"  Top 3 features (SHAP) : {[f['feature'] for f in shap_info['top_features'][:3]]}")
    print(f"  ⏱ {time.time() - t:.1f}s")

    # 7. Sauvegarde
    print("\n[7/7] Sauvegarde du modèle tuné…")
    joblib.dump(best_pipe, MODELS_DIR / "best_model.joblib")
    metadata = {
        "model_name": "GradientBoosting (tuned)",
        "task": "binary_classification",
        "target": TARGET,
        "features": {
            "numeric": [
                "vibration_rms", "temperature_motor", "current_phase_avg",
                "pressure_level", "rpm", "hours_since_maintenance", "ambient_temp",
            ],
            "categorical": ["machine_type", "operating_mode"],
        },
        "tuning": {
            "best_params": tuned["best_params"],
            "n_iter": tuned["n_iter"],
            "best_cv_f1": tuned["best_cv_f1"],
            "best_cv_f1_std": tuned["best_cv_f1_std"],
        },
        "best_metrics": metrics_default,
        "optimal_threshold": optimal_threshold,
        "metrics_at_optimal_threshold": metrics_optimal,
        "confusion_matrix_at_optimal": cm_optimal,
        "shap_top_features": shap_info["top_features"][:5],
        "advanced_pipeline_total_seconds": round(time.time() - t0, 1),
    }
    with open(MODELS_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    print(f"\n{'='*70}")
    print(f"✓ Tuning      : best F1 CV = {tuned['best_cv_f1']:.4f}")
    print(f"✓ Threshold   : 0.5 → {optimal_threshold:.3f} (F1: "
          f"{metrics_default['f1']:.3f} → {metrics_optimal['f1']:.3f})")
    print(f"✓ Errors      : profilage TP/FP/TN/FN sauvegardé")
    print(f"✓ SHAP        : 4 figures + top features")
    print(f"✓ Artefact    : models/best_model.joblib + metadata enrichi")
    print(f"⏱ Total       : {time.time() - t0:.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    main(n_iter_tuning=30, shap_sample=500)
