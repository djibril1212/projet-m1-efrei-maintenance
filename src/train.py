"""Entraînement multi-modèles + évaluation comparative + interprétabilité.

Modèles :
  - Logistic Regression (baseline linéaire, interprétable)
  - Random Forest (ensemble par arbres, non linéaire)
  - Gradient Boosting (boosting, souvent top perf)
  - MLP (Deep Learning, bonus pour comparaison)

Pour chaque modèle :
  - Pipeline complet (preprocessing + SMOTE + classifieur) pour éviter la fuite
  - Validation croisée stratifiée (5 folds) sur le train
  - Évaluation finale sur le test set : Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC
  - Matrice de confusion et courbes ROC / PR sauvegardées
  - Le meilleur modèle (F1) est sérialisé dans models/best_model.joblib
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    classification_report,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier

from .config import (
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET,
)
from .data_preprocessing import (
    build_preprocessor,
    get_feature_names,
    load_data,
    make_features_target,
    split_data,
)

warnings.filterwarnings("ignore")


def get_models() -> dict:
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced"
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=4, random_state=RANDOM_STATE
        ),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=200,
            random_state=RANDOM_STATE,
            early_stopping=True,
        ),
    }


def build_full_pipeline(model, use_smote: bool = True) -> ImbPipeline:
    """Pipeline = preprocessing -> SMOTE -> model (SMOTE seulement sur train fold)."""
    steps = [("preprocessor", build_preprocessor())]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
    steps.append(("model", model))
    return ImbPipeline(steps=steps)


def evaluate_on_test(pipe, X_test, y_test) -> dict:
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    return {
        "accuracy": float((y_pred == y_test).mean()),
        "precision": float(classification_report(y_test, y_pred, output_dict=True)["1"]["precision"]),
        "recall": float(classification_report(y_test, y_pred, output_dict=True)["1"]["recall"]),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "pr_auc": float(average_precision_score(y_test, y_proba)),
    }


def plot_roc_pr(results_proba: dict, y_test, out_dir: Path):
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, y_proba in results_proba.items():
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curves")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "06_roc_curves.png", dpi=120)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 6))
    for name, y_proba in results_proba.items():
        prec, rec, _ = precision_recall_curve(y_test, y_proba)
        ap = average_precision_score(y_test, y_proba)
        ax.plot(rec, prec, label=f"{name} (AP={ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall curves")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "07_pr_curves.png", dpi=120)
    plt.close()


def plot_confusion(model_name, y_test, y_pred, out_dir: Path):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No fail", "Failure"])
    ax.set_yticklabels(["No fail", "Failure"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix — {model_name}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black", fontsize=14)
    plt.tight_layout()
    plt.savefig(out_dir / f"08_cm_{model_name}.png", dpi=120)
    plt.close()


def plot_feature_importance(pipe, X_test, y_test, model_name, out_dir: Path):
    """Permutation importance — agnostique au modèle."""
    feat_names = get_feature_names(pipe.named_steps["preprocessor"])
    X_test_t = pipe.named_steps["preprocessor"].transform(X_test)

    classifier = pipe.named_steps["model"]
    result = permutation_importance(
        classifier, X_test_t, y_test, n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1
    )

    imp_df = (
        pd.DataFrame({"feature": feat_names, "importance": result.importances_mean})
        .sort_values("importance", ascending=True)
        .tail(12)
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp_df["feature"], imp_df["importance"], color="#9b59b6")
    ax.set_xlabel("Permutation importance (drop in score)")
    ax.set_title(f"Top features — {model_name}")
    plt.tight_layout()
    plt.savefig(out_dir / f"09_feature_importance_{model_name}.png", dpi=120)
    plt.close()
    return imp_df


def run_training():
    print("→ Chargement des données…")
    df = load_data()
    X, y = make_features_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"  Class balance train: {y_train.value_counts(normalize=True).round(3).to_dict()}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    all_metrics = []
    all_proba = {}
    pipes = {}

    for name, model in get_models().items():
        print(f"\n▶ {name}")
        pipe = build_full_pipeline(model, use_smote=(name != "LogisticRegression"))

        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
        print(f"  CV F1 (5-fold): {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

        pipe.fit(X_train, y_train)
        metrics = evaluate_on_test(pipe, X_test, y_test)
        metrics["cv_f1_mean"] = float(cv_scores.mean())
        metrics["cv_f1_std"] = float(cv_scores.std())
        metrics["model"] = name
        all_metrics.append(metrics)
        all_proba[name] = pipe.predict_proba(X_test)[:, 1]
        pipes[name] = pipe

        y_pred = pipe.predict(X_test)
        plot_confusion(name, y_test, y_pred, FIGURES_DIR)
        print(f"  Test → F1={metrics['f1']:.3f} | ROC-AUC={metrics['roc_auc']:.3f} | "
              f"Recall={metrics['recall']:.3f} | Precision={metrics['precision']:.3f}")

    metrics_df = pd.DataFrame(all_metrics).set_index("model")
    metrics_df = metrics_df[["accuracy", "precision", "recall", "f1", "roc_auc",
                              "pr_auc", "cv_f1_mean", "cv_f1_std"]]
    metrics_df.to_csv(REPORTS_DIR / "model_comparison.csv")
    print("\n=== Comparison table ===")
    print(metrics_df.round(3))

    plot_roc_pr(all_proba, y_test, FIGURES_DIR)

    best_name = metrics_df["f1"].idxmax()
    best_pipe = pipes[best_name]
    print(f"\n★ Best model (F1): {best_name}")

    imp_df = plot_feature_importance(best_pipe, X_test, y_test, best_name, FIGURES_DIR)
    imp_df.to_csv(REPORTS_DIR / f"feature_importance_{best_name}.csv", index=False)

    joblib.dump(best_pipe, MODELS_DIR / "best_model.joblib")
    metadata = {
        "model_name": best_name,
        "metrics": all_metrics,
        "best_metrics": metrics_df.loc[best_name].to_dict(),
        "features": {
            "numeric": [
                "vibration_rms", "temperature_motor", "current_phase_avg",
                "pressure_level", "rpm", "hours_since_maintenance", "ambient_temp",
            ],
            "categorical": ["machine_type", "operating_mode"],
        },
        "target": TARGET,
        "task": "binary_classification",
    }
    with open(MODELS_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    print(f"\n✓ Modèle sauvegardé → models/best_model.joblib")
    print(f"✓ Comparaison      → reports/model_comparison.csv")
    print(f"✓ Figures          → {FIGURES_DIR}")

    return metrics_df, best_name


if __name__ == "__main__":
    run_training()
