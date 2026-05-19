"""Hyperparameter tuning du modèle final via RandomizedSearchCV.

Stratégie justifiée :
- On NE tune QUE le modèle candidat retenu (Gradient Boosting) — pas les 4.
- RandomizedSearch (40 itérations) plutôt que GridSearch exhaustif :
  espace réaliste, temps de calcul borné, évite la sur-recherche.
- Scoring = F1 (cohérent avec la sélection finale).
- StratifiedKFold 5-folds (préserve le ratio de classes par pli).
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from .config import RANDOM_STATE, REPORTS_DIR
from .data_preprocessing import build_preprocessor


def build_pipeline_for_tuning() -> ImbPipeline:
    """Pipeline complet (preprocessing + SMOTE + GB) — paramètres tunés sur le `model`."""
    return ImbPipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("model", GradientBoostingClassifier(random_state=RANDOM_STATE)),
        ]
    )


PARAM_DISTRIBUTIONS: dict[str, Any] = {
    "model__n_estimators": [100, 150, 200, 250, 300],
    "model__max_depth": [3, 4, 5, 6],
    "model__learning_rate": [0.03, 0.05, 0.08, 0.1, 0.15],
    "model__subsample": [0.7, 0.85, 1.0],
    "model__min_samples_split": [2, 5, 10],
}


def run_tuning(X_train, y_train, n_iter: int = 30) -> dict:
    """Lance RandomizedSearch et retourne meilleur estimateur + params + score."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        estimator=build_pipeline_for_tuning(),
        param_distributions=PARAM_DISTRIBUTIONS,
        n_iter=n_iter,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=1,
        return_train_score=False,
    )
    search.fit(X_train, y_train)

    cv_results = pd.DataFrame(search.cv_results_)
    top = cv_results.nlargest(10, "mean_test_score")[
        ["params", "mean_test_score", "std_test_score", "rank_test_score"]
    ]
    top.to_csv(REPORTS_DIR / "tuning_top10.csv", index=False)

    result = {
        "best_params": search.best_params_,
        "best_cv_f1": float(search.best_score_),
        "best_cv_f1_std": float(
            cv_results.loc[cv_results["rank_test_score"] == 1, "std_test_score"].iloc[0]
        ),
        "n_iter": n_iter,
    }
    with open(REPORTS_DIR / "tuning_result.json", "w") as f:
        json.dump(result, f, indent=2, default=str)

    return {**result, "estimator": search.best_estimator_}


if __name__ == "__main__":
    from .data_preprocessing import load_data, make_features_target, split_data

    df = load_data()
    X, y = make_features_target(df)
    X_train, _, y_train, _ = split_data(X, y)
    out = run_tuning(X_train, y_train, n_iter=30)
    print("Best params:", out["best_params"])
    print(f"Best CV F1: {out['best_cv_f1']:.4f} ± {out['best_cv_f1_std']:.4f}")
