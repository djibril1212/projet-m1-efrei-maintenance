"""Fixtures partagées pour pytest."""
from __future__ import annotations

import pytest
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE, TARGET
from src.data_preprocessing import load_data, make_features_target


@pytest.fixture(scope="session")
def df():
    return load_data()


@pytest.fixture(scope="session")
def xy(df):
    return make_features_target(df)


@pytest.fixture(scope="session")
def small_split(xy):
    """Petit split pour tests rapides (10% des données)."""
    X, y = xy
    X_small, _, y_small, _ = train_test_split(
        X, y, train_size=0.1, random_state=RANDOM_STATE, stratify=y
    )
    return train_test_split(
        X_small, y_small, test_size=0.25, random_state=RANDOM_STATE, stratify=y_small
    )


@pytest.fixture
def valid_payload():
    return {
        "vibration_rms": 3.2,
        "temperature_motor": 85.0,
        "current_phase_avg": 12.5,
        "pressure_level": 45.0,
        "rpm": 2400.0,
        "hours_since_maintenance": 350.0,
        "ambient_temp": 22.0,
        "machine_type": "CNC",
        "operating_mode": "normal",
    }


@pytest.fixture
def critical_payload():
    return {
        "vibration_rms": 6.5,
        "temperature_motor": 110.0,
        "current_phase_avg": 18.0,
        "pressure_level": 65.0,
        "rpm": 3800.0,
        "hours_since_maintenance": 700.0,
        "ambient_temp": 28.0,
        "machine_type": "CNC",
        "operating_mode": "peak",
    }


@pytest.fixture
def nominal_payload():
    return {
        "vibration_rms": 0.8,
        "temperature_motor": 45.0,
        "current_phase_avg": 5.0,
        "pressure_level": 23.0,
        "rpm": 900.0,
        "hours_since_maintenance": 50.0,
        "ambient_temp": 18.0,
        "machine_type": "CNC",
        "operating_mode": "idle",
    }
