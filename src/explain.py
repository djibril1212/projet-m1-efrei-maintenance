"""Explicabilité du modèle via SHAP — globale et locale.

SHAP (SHapley Additive exPlanations) attribue à chaque feature une contribution
chiffrée à la prédiction. C'est l'état de l'art en explicabilité ML.

- TreeExplainer est utilisé (rapide pour les modèles à base d'arbres).
- L'analyse globale (summary plot) montre l'impact général de chaque feature.
- L'analyse locale (waterfall) explique une prédiction spécifique.

Sauvegardes :
  - figures/12_shap_summary.png      (vision globale)
  - figures/13_shap_top_features.png (top features mean |SHAP|)
  - figures/14_shap_waterfall_*.png  (explications locales : 1 cas TP + 1 cas FN)
  - reports/shap_top_features.csv
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from .config import FIGURES_DIR, REPORTS_DIR
from .data_preprocessing import get_feature_names


def run_shap_analysis(pipe, X_test, y_test, y_proba, sample_size: int = 500):
    """Calcule SHAP sur un échantillon du test, produit figures + CSV."""
    pre = pipe.named_steps["preprocessor"]
    clf = pipe.named_steps["model"]
    feat_names = get_feature_names(pre)

    if len(X_test) > sample_size:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X_test), sample_size, replace=False)
        X_sample = X_test.iloc[idx]
        y_sample = y_test.iloc[idx]
        y_proba_sample = y_proba[idx]
    else:
        X_sample = X_test
        y_sample = y_test
        y_proba_sample = y_proba

    X_transformed = pre.transform(X_sample)

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_transformed)

    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    mean_abs = np.abs(shap_values).mean(axis=0)
    top = (
        pd.DataFrame({"feature": feat_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    top.to_csv(REPORTS_DIR / "shap_top_features.csv", index=False)

    plt.figure(figsize=(9, 7))
    shap.summary_plot(
        shap_values, X_transformed, feature_names=feat_names, show=False, max_display=12
    )
    plt.title("SHAP summary — impact de chaque feature sur la probabilité de panne")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "12_shap_summary.png", dpi=120, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 6))
    top12 = top.head(12).iloc[::-1]
    ax.barh(top12["feature"], top12["mean_abs_shap"], color="#9b59b6")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Top features (importance SHAP globale)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "13_shap_top_features.png", dpi=120)
    plt.close()

    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)) and not np.isscalar(base_value):
        base_value = float(np.array(base_value).flatten()[-1])
    else:
        base_value = float(base_value)

    high_conf_pos = np.argsort(y_proba_sample)[::-1]
    fn_candidates = [i for i in high_conf_pos if y_sample.iloc[i] == 1 and y_proba_sample[i] < 0.4]
    tp_candidates = [i for i in high_conf_pos if y_sample.iloc[i] == 1 and y_proba_sample[i] > 0.7]

    def _waterfall(idx, label, filename):
        sv = shap_values[idx]
        x_row = X_transformed[idx]
        explanation = shap.Explanation(
            values=sv,
            base_values=base_value,
            data=x_row,
            feature_names=feat_names,
        )
        plt.figure(figsize=(9, 6))
        shap.plots.waterfall(explanation, show=False, max_display=10)
        plt.title(f"Explication locale — {label}  (proba={y_proba_sample[idx]:.2f}, true={int(y_sample.iloc[idx])})")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / filename, dpi=120, bbox_inches="tight")
        plt.close()

    if tp_candidates:
        _waterfall(tp_candidates[0], "Vrai positif (panne détectée)", "14_shap_waterfall_TP.png")
    if fn_candidates:
        _waterfall(fn_candidates[0], "Faux négatif (panne ratée)", "14_shap_waterfall_FN.png")

    return {
        "top_features": top.head(10).to_dict("records"),
        "sample_size": int(len(X_sample)),
        "mean_abs_shap_total": float(mean_abs.sum()),
    }
