"""Optimisation du seuil de décision.

Par défaut, un classifieur binaire utilise le seuil 0.5 pour `predict()`.
En contexte déséquilibré, ce seuil est rarement optimal pour F1 ou pour
le coût métier.

On balaie la courbe précision-rappel et on identifie le seuil qui maximise :
  - F1 (équilibre), ou
  - une fonction de coût asymétrique (FN = panne ratée coûte plus cher que FP).

Sauvegardes :
  - figures/10_threshold_optim.png   (courbes F1/Precision/Recall vs threshold)
  - reports/threshold_analysis.json  (seuils, métriques associées)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score, precision_recall_curve

from .config import FIGURES_DIR, REPORTS_DIR


def find_best_threshold(y_true, y_proba, metric: str = "f1") -> dict:
    """Balaie 200 seuils et retourne les métriques au meilleur point."""
    thresholds = np.linspace(0.05, 0.95, 200)
    rows = []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        # Coût métier asymétrique : FN coûte 10×, FP coûte 1×
        cost = 10 * fn + 1 * fp
        rows.append({
            "threshold": float(t), "precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "cost": cost,
        })

    arr = np.array([(r["threshold"], r["precision"], r["recall"], r["f1"], r["cost"]) for r in rows])
    best_idx_f1 = int(arr[:, 3].argmax())
    best_idx_cost = int(arr[:, 4].argmin())

    return {
        "best_f1": rows[best_idx_f1],
        "best_cost": rows[best_idx_cost],
        "default_0.5": next(r for r in rows if abs(r["threshold"] - 0.5) < 0.005),
        "curve": arr,
    }


def plot_threshold_analysis(y_true, y_proba, out_dir: Path = FIGURES_DIR):
    res = find_best_threshold(y_true, y_proba)
    curve = res["curve"]  # cols: threshold, precision, recall, f1, cost

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(curve[:, 0], curve[:, 1], label="Precision", color="#3498db", linewidth=2)
    ax1.plot(curve[:, 0], curve[:, 2], label="Recall", color="#e67e22", linewidth=2)
    ax1.plot(curve[:, 0], curve[:, 3], label="F1", color="#27ae60", linewidth=2.5)
    best_f1_t = res["best_f1"]["threshold"]
    ax1.axvline(best_f1_t, color="green", linestyle="--", alpha=0.5,
                label=f"Best F1 @ t={best_f1_t:.2f}")
    ax1.axvline(0.5, color="grey", linestyle=":", alpha=0.5, label="Default 0.5")
    ax1.set_xlabel("Seuil de décision")
    ax1.set_ylabel("Score")
    ax1.set_title("Métriques en fonction du seuil")
    ax1.legend(loc="lower center")
    ax1.grid(alpha=0.3)

    ax2.plot(curve[:, 0], curve[:, 4], color="#c0392b", linewidth=2)
    best_cost_t = res["best_cost"]["threshold"]
    ax2.axvline(best_cost_t, color="red", linestyle="--", alpha=0.5,
                label=f"Min cost @ t={best_cost_t:.2f}")
    ax2.axvline(0.5, color="grey", linestyle=":", alpha=0.5, label="Default 0.5")
    ax2.set_xlabel("Seuil de décision")
    ax2.set_ylabel("Coût métier (10×FN + 1×FP)")
    ax2.set_title("Coût asymétrique vs seuil — FN coûte 10× plus que FP")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "10_threshold_optim.png", dpi=120)
    plt.close()

    summary = {
        "default": {k: v for k, v in res["default_0.5"].items()},
        "best_f1": {k: v for k, v in res["best_f1"].items()},
        "best_cost": {k: v for k, v in res["best_cost"].items()},
    }
    with open(REPORTS_DIR / "threshold_analysis.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    return summary
