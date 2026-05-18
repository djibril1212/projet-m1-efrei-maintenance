"""Chargement et préparation des données.

Construit un Pipeline scikit-learn (ColumnTransformer) qui :
- impute les valeurs manquantes (médiane pour numériques, mode pour catégorielles)
- one-hot encode les catégorielles
- standardise les numériques

Le pipeline est appris uniquement sur le train (anti data-leakage).
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from .config import (
    DATA_PATH,
    TARGET,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    LEAK_COLS,
    RANDOM_STATE,
    TEST_SIZE,
)


def load_data(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def make_features_target(df: pd.DataFrame):
    """Retire les colonnes de fuite et sépare X / y."""
    drop_cols = [c for c in LEAK_COLS if c in df.columns]
    X = df.drop(columns=drop_cols + [TARGET])
    y = df[TARGET].astype(int)
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Pipeline de pré-traitement avec imputation, encoding et scaling."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ]
    )


def split_data(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Récupère les noms de features après fit du préprocesseur."""
    ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
    return list(NUMERIC_FEATURES) + cat_names
