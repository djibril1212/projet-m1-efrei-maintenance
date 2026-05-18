"""Analyse exploratoire des données - génère les figures du rapport."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import FIGURES_DIR, NUMERIC_FEATURES, TARGET
from .data_preprocessing import load_data


def run_eda():
    df = load_data()
    sns.set_style("whitegrid")

    print(f"Shape: {df.shape}")
    print(f"Missing total: {df.isnull().sum().sum()}")
    print(f"Class balance — failure_within_24h:")
    print(df[TARGET].value_counts(normalize=True).round(3))

    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df[TARGET].value_counts().sort_index()
    ax.bar(["No failure (0)", "Failure (1)"], counts.values, color=["#2ecc71", "#e74c3c"])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f" {v}", ha="center", va="bottom", fontsize=11)
    ax.set_title("Class distribution — failure_within_24h")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_class_distribution.png", dpi=120)
    plt.close()

    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=True)
    if len(missing):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(missing.index, missing.values, color="#3498db")
        ax.set_title("Missing values per column")
        ax.set_xlabel("Missing count")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "02_missing_values.png", dpi=120)
        plt.close()

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, col in zip(axes.flatten(), NUMERIC_FEATURES + [None]):
        if col is None:
            ax.axis("off")
            continue
        for y_val, color, label in [(0, "#2ecc71", "No failure"), (1, "#e74c3c", "Failure")]:
            ax.hist(
                df.loc[df[TARGET] == y_val, col].dropna(),
                bins=40,
                alpha=0.55,
                color=color,
                label=label,
                density=True,
            )
        ax.set_title(col)
        ax.legend(fontsize=8)
    plt.suptitle("Distributions par classe", fontsize=14)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_distributions_by_class.png", dpi=120)
    plt.close()

    corr = df[NUMERIC_FEATURES + [TARGET]].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Matrice de corrélation")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_correlation_matrix.png", dpi=120)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 5))
    counts_cross = pd.crosstab(df["machine_type"], df[TARGET])
    counts_cross.plot(kind="bar", stacked=False, ax=ax, color=["#2ecc71", "#e74c3c"])
    ax.set_title("Pannes par type de machine")
    ax.set_ylabel("Count")
    ax.legend(["No failure", "Failure"])
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_failure_by_machine_type.png", dpi=120)
    plt.close()

    print(f"\n✓ Figures EDA sauvegardées dans {FIGURES_DIR}")


if __name__ == "__main__":
    run_eda()
