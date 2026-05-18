"""Configuration centrale du projet."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "figures"
REPORTS_DIR = ROOT / "reports"

DATA_PATH = DATA_DIR / "industrial_machine_maintenance.csv"

TARGET = "failure_within_24h"

NUMERIC_FEATURES = [
    "vibration_rms",
    "temperature_motor",
    "current_phase_avg",
    "pressure_level",
    "rpm",
    "hours_since_maintenance",
    "ambient_temp",
]
CATEGORICAL_FEATURES = ["machine_type", "operating_mode"]

LEAK_COLS = ["timestamp", "machine_id", "rul_hours", "failure_type", "estimated_repair_cost"]

RANDOM_STATE = 42
TEST_SIZE = 0.2

for _d in (MODELS_DIR, FIGURES_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
