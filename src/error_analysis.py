"""Analyse d'erreurs : profilage statistique des FN (pannes ratées) et FP (fausses alertes).

Objectif : comprendre QUI sont les cas mal prédits pour formuler des
recommandations métier (capteurs à instrumenter, données à acquérir).

Sauvegardes :
  - figures/11_error_distributions.png  (boxplots des features par catégorie d'erreur)
  - reports/error_profile.csv           (statistiques descriptives par catégorie)
  - reports/worst_misclassified.csv     (top 20 des cas où le modèle est le plus "sûr et faux")
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIGURES_DIR, NUMERIC_FEATURES, REPORTS_DIR


def categorize_predictions(y_true, y_pred) -> np.ndarray:
    """Retourne un tableau de strings : 'TP', 'FP', 'TN', 'FN'."""
    cats = np.empty(len(y_true), dtype=object)
    cats[(y_true == 1) & (y_pred == 1)] = "TP"
    cats[(y_true == 1) & (y_pred == 0)] = "FN"
    cats[(y_true == 0) & (y_pred == 1)] = "FP"
    cats[(y_true == 0) & (y_pred == 0)] = "TN"
    return cats


def analyze(X_test, y_test, y_pred, y_proba) -> pd.DataFrame:
    """Profile chaque catégorie d'erreur et sauvegarde les artefacts."""
    df = X_test.copy().reset_index(drop=True)
    df["y_true"] = y_test.reset_index(drop=True)
    df["y_pred"] = y_pred
    df["y_proba"] = y_proba
    df["category"] = categorize_predictions(df["y_true"].values, df["y_pred"].values)

    counts = df["category"].value_counts().reindex(["TP", "FP", "TN", "FN"]).fillna(0).astype(int)
    total = len(df)
    summary = pd.DataFrame({
        "count": counts,
        "share_%": (counts / total * 100).round(2),
    })

    profile = df.groupby("category")[NUMERIC_FEATURES].median().round(2)
    profile.to_csv(REPORTS_DIR / "error_profile.csv")

    worst_fn = df[df["category"] == "FN"].nsmallest(20, "y_proba")
    worst_fp = df[df["category"] == "FP"].nlargest(20, "y_proba")
    worst = pd.concat([worst_fn.assign(rank="worst_FN"),
                       worst_fp.assign(rank="worst_FP")])
    worst.to_csv(REPORTS_DIR / "worst_misclassified.csv", index=False)

    cols = ["vibration_rms", "temperature_motor", "hours_since_maintenance", "rpm"]
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 5))
    order = ["TP", "FN", "FP", "TN"]
    palette = {"TP": "#27ae60", "FN": "#c0392b", "FP": "#e67e22", "TN": "#bdc3c7"}
    for ax, col in zip(axes, cols):
        data = [df.loc[df["category"] == c, col].dropna().values for c in order]
        bp = ax.boxplot(data, labels=order, patch_artist=True, showfliers=False)
        for patch, cat in zip(bp["boxes"], order):
            patch.set_facecolor(palette[cat])
            patch.set_alpha(0.7)
        ax.set_title(col)
        ax.grid(axis="y", alpha=0.3)
    plt.suptitle("Profil des erreurs — distributions par catégorie", fontsize=13)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "11_error_distributions.png", dpi=120)
    plt.close()

    return summary
