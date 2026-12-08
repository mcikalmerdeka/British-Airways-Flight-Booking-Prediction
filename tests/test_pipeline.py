import numpy as np
import pandas as pd
import pytest

from booking_predictor.config import TEST_PREPROCESSED_PATH
from booking_predictor.schema import PREFERENCE_COLUMNS, TARGET_COLUMN


def test_transform_matches_notebook_preprocessed(artifacts):
    expected = pd.read_csv(TEST_PREPROCESSED_PATH)
    actual = artifacts.pipeline.transform(
        artifacts.test_raw.drop(columns=[TARGET_COLUMN])
    )
    assert list(actual.columns) == artifacts.metadata["model"]["feature_columns"]
    pd.testing.assert_frame_equal(
        actual,
        expected[artifacts.metadata["model"]["feature_columns"]],
        check_dtype=False,
        atol=1e-9,
    )


def test_missing_columns_raise(artifacts):
    raw = artifacts.test_raw.drop(columns=["route"]).head(1)
    with pytest.raises(ValueError, match="route"):
        artifacts.pipeline.transform(raw)


def test_preference_values_are_normalized(artifacts):
    row = artifacts.test_raw.head(1).copy()
    numeric = row.copy()
    for column in PREFERENCE_COLUMNS:
        numeric[column] = 1

    text = row.copy()
    boolean = row.copy()
    zero = row.copy()
    no = row.copy()
    false = row.copy()
    for column in PREFERENCE_COLUMNS:
        text[column] = "Yes"
        boolean[column] = True
        zero[column] = 0
        no[column] = "No"
        false[column] = False

    expected = artifacts.pipeline.transform(numeric)
    pd.testing.assert_frame_equal(
        expected, artifacts.pipeline.transform(text), check_dtype=False
    )
    pd.testing.assert_frame_equal(
        expected, artifacts.pipeline.transform(boolean), check_dtype=False
    )
    expected_zero = artifacts.pipeline.transform(zero)
    pd.testing.assert_frame_equal(
        expected_zero, artifacts.pipeline.transform(no), check_dtype=False
    )
    pd.testing.assert_frame_equal(
        expected_zero, artifacts.pipeline.transform(false), check_dtype=False
    )


def test_known_booking_origin_is_case_insensitive(artifacts):
    known = artifacts.training["booking_origin"].value_counts().index[0]
    row = artifacts.test_raw.head(1).copy()
    row["booking_origin"] = known
    canonical = artifacts.pipeline.transform(row)

    for variant in [known.lower(), known.upper()]:
        lower = row.copy()
        lower["booking_origin"] = variant
        pd.testing.assert_frame_equal(
            canonical,
            artifacts.pipeline.transform(lower),
            check_dtype=False,
        )


def test_nan_required_values_raise(artifacts):
    row = artifacts.test_raw.head(1).copy()
    row["purchase_lead"] = np.nan
    with pytest.raises(ValueError, match="purchase_lead"):
        artifacts.pipeline.transform(row)


def test_blank_route_raises(artifacts):
    row = artifacts.test_raw.head(1).copy()
    row["route"] = ""
    with pytest.raises(ValueError, match="route"):
        artifacts.pipeline.transform(row)


def test_unknown_categories_score(artifacts):
    row = artifacts.test_raw.head(1).copy()
    row["route"] = "ZZZZZZ"
    row["booking_origin"] = "Atlantis"
    row["sales_channel"] = "internet"
    row["trip_type"] = "OneWay"
    predictions, probabilities, model_input = artifacts.pipeline.predict(
        row, artifacts.model, artifacts.metadata["model"]["threshold"]
    )
    assert len(predictions) == len(probabilities) == 1
    assert 0.0 <= float(probabilities[0]) <= 1.0


def test_extreme_values_score(artifacts):
    row = artifacts.test_raw.head(1).copy()
    row["purchase_lead"] = 10000
    row["length_of_stay"] = 10000
    predictions, probabilities, _ = artifacts.pipeline.predict(
        row, artifacts.model, artifacts.metadata["model"]["threshold"]
    )
    assert predictions.shape == probabilities.shape == (1,)


def test_predict_returns_binary_predictions(artifacts):
    raw = artifacts.test_raw.head(20)
    predictions, probabilities, model_input = artifacts.pipeline.predict(
        raw, artifacts.model, artifacts.metadata["model"]["threshold"]
    )
    assert set(np.unique(predictions)).issubset({0, 1})
    assert probabilities.shape == (20,)
    assert list(model_input.columns) == artifacts.metadata["model"]["feature_columns"]
