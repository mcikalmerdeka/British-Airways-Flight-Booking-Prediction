"""British Airways Booking Intelligence — Streamlit entry point."""

from __future__ import annotations

import json
from types import SimpleNamespace

import joblib
import pandas as pd
import streamlit as st

from booking_predictor import analytics, ui
from booking_predictor.config import (
    BASE_MODEL_PATH,
    BATCH_EXAMPLE_PATH,
    ENCODERS_PATH,
    METADATA_PATH,
    MODEL_PATH,
    RAW_DATA_PATH,
    SCALERS_PATH,
    TEST_DATA_PATH,
)
from booking_predictor.pipeline import BookingPipeline
from booking_predictor.schema import TARGET_COLUMN
from booking_predictor.views import (
    render_about_tab,
    render_batch_tab,
    render_insights_tab,
    render_predict_tab,
)

st.set_page_config(
    page_title="British Airways Booking Intelligence",
    page_icon=":material/flight_takeoff:",
    layout="wide",
)


@st.cache_resource
def load_artifacts() -> SimpleNamespace:
    """Load models, data, metadata, and precomputed test analytics once."""
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    model = joblib.load(MODEL_PATH)
    base_model = joblib.load(BASE_MODEL_PATH)
    encoders = joblib.load(ENCODERS_PATH)
    scalers = joblib.load(SCALERS_PATH)

    pipeline = BookingPipeline.from_artifacts(
        encoders,
        scalers,
        metadata["model"]["feature_columns"],
    )
    training = pd.read_csv(RAW_DATA_PATH, encoding="Latin1").drop_duplicates()
    test_raw = pd.read_csv(TEST_DATA_PATH)

    threshold = float(metadata["model"]["threshold"])
    features = test_raw.drop(columns=[TARGET_COLUMN])
    _, test_probabilities, test_model_input = pipeline.predict(
        features, model, threshold
    )
    test_metrics = analytics.model_metrics(
        test_raw[TARGET_COLUMN],
        test_probabilities,
        threshold,
    )
    threshold_df = analytics.threshold_table(
        test_raw[TARGET_COLUMN],
        test_probabilities,
    )
    gains = analytics.cumulative_gains(
        test_raw[TARGET_COLUMN],
        test_probabilities,
    )
    examples = analytics.example_bookings(
        model,
        pipeline,
        test_raw,
        threshold,
    )
    gain_table = analytics.gain_importance(
        base_model, metadata["model"]["feature_columns"]
    )
    permutation_table = analytics.permutation_importance(
        base_model,
        test_model_input,
        test_raw[TARGET_COLUMN],
        metadata["model"]["feature_columns"],
    )

    return SimpleNamespace(
        model=model,
        base_model=base_model,
        pipeline=pipeline,
        metadata=metadata,
        training=training,
        test_raw=test_raw,
        test_metrics=test_metrics,
        threshold_df=threshold_df,
        gains=gains,
        examples=examples,
        gain_table=gain_table,
        permutation_table=permutation_table,
    )


REQUIRED_PATHS = [
    MODEL_PATH,
    BASE_MODEL_PATH,
    ENCODERS_PATH,
    SCALERS_PATH,
    METADATA_PATH,
    RAW_DATA_PATH,
    TEST_DATA_PATH,
    BATCH_EXAMPLE_PATH,
]
missing_paths = [path for path in REQUIRED_PATHS if not path.exists()]
if missing_paths:
    st.error(
        "The app is missing required artifacts: "
        + ", ".join(str(path) for path in missing_paths)
        + ". Run the notebook first."
    )
    st.stop()

artifacts = load_artifacts()
metadata = artifacts.metadata

ui.hero(
    metadata["model"]["name"],
    len(metadata["model"]["feature_columns"]),
    len(artifacts.test_raw),
    float(metadata["model"]["threshold"]),
)

tab_predict, tab_batch, tab_insights, tab_about = st.tabs(
    ["Predict", "Batch", "Insights", "About"]
)

with tab_predict:
    render_predict_tab(
        artifacts.model,
        artifacts.pipeline,
        artifacts.training,
        artifacts.base_model,
        metadata,
        artifacts.examples,
        artifacts.gain_table,
        artifacts.permutation_table,
    )

with tab_batch:
    render_batch_tab(
        artifacts.model,
        artifacts.pipeline,
        artifacts.training,
        metadata,
    )

with tab_insights:
    render_insights_tab(
        artifacts.training,
        artifacts.test_raw,
        metadata,
        artifacts.test_metrics,
        artifacts.threshold_df,
        artifacts.gains,
        artifacts.gain_table,
        artifacts.permutation_table,
    )

with tab_about:
    render_about_tab(artifacts.training, artifacts.test_raw, metadata)
