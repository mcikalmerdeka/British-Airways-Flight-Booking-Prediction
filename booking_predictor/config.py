"""Filesystem paths used by the booking-prediction app."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"

RAW_DATA_PATH = DATA_DIR / "customer_booking.csv"
TEST_DATA_PATH = DATA_DIR / "test_data_raw.csv"
TEST_PREPROCESSED_PATH = DATA_DIR / "test_data_preprocessed.csv"
BATCH_EXAMPLE_PATH = DATA_DIR / "batch_example.csv"

MODEL_PATH = MODELS_DIR / "booking_model.joblib"
BASE_MODEL_PATH = MODELS_DIR / "booking_base_model.joblib"
ENCODERS_PATH = MODELS_DIR / "encoders.joblib"
SCALERS_PATH = MODELS_DIR / "scalers.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
HEADER_IMAGE_PATH = ASSETS_DIR / "Project Header.jpg"
