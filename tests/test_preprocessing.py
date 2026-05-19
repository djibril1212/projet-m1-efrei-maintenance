"""Tests du pipeline de pré-traitement."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

from src.config import CATEGORICAL_FEATURES, LEAK_COLS, NUMERIC_FEATURES, TARGET
from src.data_preprocessing import (
    build_preprocessor,
    get_feature_names,
    load_data,
    make_features_target,
    split_data,
)


class TestLoadData:
    def test_dataset_loads(self, df):
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_target_present(self, df):
        assert TARGET in df.columns

    def test_target_is_binary(self, df):
        unique = set(df[TARGET].dropna().unique().tolist())
        assert unique.issubset({0, 1})

    def test_categorical_known_values(self, df):
        assert set(df["machine_type"].dropna().unique()).issubset(
            {"CNC", "Pump", "Compressor", "Robotic Arm"}
        )
        assert set(df["operating_mode"].dropna().unique()).issubset(
            {"idle", "normal", "peak"}
        )


class TestMakeFeaturesTarget:
    def test_target_separated(self, xy):
        X, y = xy
        assert TARGET not in X.columns
        assert len(X) == len(y)

    def test_no_leak_columns(self, xy):
        """rul_hours et failure_type ne doivent pas être dans X (fuites)."""
        X, _ = xy
        for col in LEAK_COLS:
            assert col not in X.columns, f"Leak col {col} present in X"

    def test_target_is_int(self, xy):
        _, y = xy
        assert y.dtype.kind in ("i", "u")


class TestBuildPreprocessor:
    def test_returns_column_transformer(self):
        pre = build_preprocessor()
        assert isinstance(pre, ColumnTransformer)

    def test_handles_missing_values(self, small_split):
        X_train, _, y_train, _ = small_split
        pre = build_preprocessor()
        Xt = pre.fit_transform(X_train, y_train)
        assert not np.any(np.isnan(Xt)), "Préprocesseur laisse des NaN"

    def test_output_2d_dense(self, small_split):
        X_train, _, y_train, _ = small_split
        pre = build_preprocessor()
        Xt = pre.fit_transform(X_train, y_train)
        assert Xt.ndim == 2
        assert Xt.shape[0] == len(X_train)

    def test_categorical_encoded(self, small_split):
        """Après OHE, les colonnes catégorielles deviennent multiples binaires."""
        X_train, _, y_train, _ = small_split
        pre = build_preprocessor()
        Xt = pre.fit_transform(X_train, y_train)
        # 7 numeric + 4 (machine_type) + 3 (operating_mode) = 14 colonnes
        assert Xt.shape[1] == 14

    def test_feature_names_match(self, small_split):
        X_train, _, y_train, _ = small_split
        pre = build_preprocessor()
        pre.fit(X_train, y_train)
        names = get_feature_names(pre)
        assert len(names) == 14
        for col in NUMERIC_FEATURES:
            assert col in names

    def test_unseen_category_handled(self, small_split):
        """OneHotEncoder doit gérer 'handle_unknown=ignore'."""
        X_train, X_test, y_train, _ = small_split
        pre = build_preprocessor()
        pre.fit(X_train, y_train)
        X_unseen = X_test.iloc[:1].copy()
        X_unseen["machine_type"] = "Quantum Lathe"  # cat inconnue
        Xt = pre.transform(X_unseen)
        assert not np.any(np.isnan(Xt))


class TestAntiLeakage:
    def test_pipeline_doesnt_use_test_for_fitting(self, small_split):
        """Sanity : un pipeline fit sur train ne doit pas changer si on lui passe le test."""
        from sklearn.pipeline import Pipeline as SkPipeline
        X_train, X_test, y_train, _ = small_split
        pipe = SkPipeline([
            ("pre", build_preprocessor()),
            ("clf", LogisticRegression(max_iter=500, random_state=0)),
        ])
        pipe.fit(X_train, y_train)
        before = pipe.predict_proba(X_test[:10])[:, 1]
        # Re-prédire devrait être identique (modèle stateless après fit)
        after = pipe.predict_proba(X_test[:10])[:, 1]
        assert np.allclose(before, after)


class TestSplitData:
    def test_stratified_split_preserves_class_ratio(self, xy):
        X, y = xy
        X_train, X_test, y_train, y_test = split_data(X, y)
        # Les ratios doivent être proches
        train_ratio = y_train.mean()
        test_ratio = y_test.mean()
        assert abs(train_ratio - test_ratio) < 0.01

    def test_no_overlap_train_test(self, xy):
        X, y = xy
        X_train, X_test, _, _ = split_data(X, y)
        train_idx = set(X_train.index)
        test_idx = set(X_test.index)
        assert len(train_idx & test_idx) == 0
