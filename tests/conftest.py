import json
from types import SimpleNamespace

import joblib
import pandas as pd
import pytest

from booking_predictor.config import (
    BASE_MODEL_PATH,
    ENCODERS_PATH,
    METADATA_PATH,
    MODEL_PATH,
    RAW_DATA_PATH,
    SCALERS_PATH,
    TEST_DATA_PATH,
)
from booking_predictor.pipeline import BookingPipeline


@pytest.fixture(scope="session")
def artifacts():
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    pipeline = BookingPipeline.from_artifacts(
        joblib.load(ENCODERS_PATH),
        joblib.load(SCALERS_PATH),
        metadata["model"]["feature_columns"],
    )
    return SimpleNamespace(
        model=joblib.load(MODEL_PATH),
        base_model=joblib.load(BASE_MODEL_PATH),
        pipeline=pipeline,
        metadata=metadata,
        test_raw=pd.read_csv(TEST_DATA_PATH),
        training=pd.read_csv(RAW_DATA_PATH, encoding="Latin1").drop_duplicates(),
    )
