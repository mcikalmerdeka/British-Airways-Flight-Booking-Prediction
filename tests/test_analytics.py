import numpy as np
import pandas as pd
import pytest

from booking_predictor import analytics
from booking_predictor.schema import RAW_INPUT_COLUMNS, TARGET_COLUMN


def test_model_metrics_match_metadata(artifacts):
    y = artifacts.test_raw[TARGET_COLUMN]
    X = artifacts.pipeline.transform(
        artifacts.test_raw.drop(columns=[TARGET_COLUMN])
    )
    probabilities = artifacts.model.predict_proba(X)[:, 1]
    metrics = analytics.model_metrics(
        y, probabilities, artifacts.metadata["model"]["threshold"]
    )
    stored = artifacts.metadata["metrics"]["test"]
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "brier", "log_loss"]:
        assert metrics[key] == pytest.approx(stored[key], abs=1e-6)
    assert metrics["n"] == len(y)


def test_confusion_matrix_sums(artifacts):
    y = artifacts.test_raw[TARGET_COLUMN]
    X = artifacts.pipeline.transform(
        artifacts.test_raw.drop(columns=[TARGET_COLUMN])
    )
    probabilities = artifacts.model.predict_proba(X)[:, 1]
    metrics = analytics.model_metrics(
        y, probabilities, artifacts.metadata["model"]["threshold"]
    )
    assert metrics["confusion_matrix"].shape == (2, 2)
    assert metrics["confusion_matrix"].sum() == len(y)


def test_threshold_table_contains_operating_threshold(artifacts):
    y = artifacts.test_raw[TARGET_COLUMN]
    X = artifacts.pipeline.transform(
        artifacts.test_raw.drop(columns=[TARGET_COLUMN])
    )
    probabilities = artifacts.model.predict_proba(X)[:, 1]
    table = analytics.threshold_table(y, probabilities)
    assert not table.empty
    assert table["threshold"].min() == pytest.approx(0.05)
    assert table["threshold"].max() == pytest.approx(0.95)
    assert artifacts.metadata["model"]["threshold"] in set(
        table["threshold"].round(2)
    )


def test_cumulative_gains_monotonic(artifacts):
    y = artifacts.test_raw[TARGET_COLUMN]
    X = artifacts.pipeline.transform(
        artifacts.test_raw.drop(columns=[TARGET_COLUMN])
    )
    probabilities = artifacts.model.predict_proba(X)[:, 1]
    gains = analytics.cumulative_gains(y, probabilities)
    assert gains["fraction_targeted"].is_monotonic_increasing
    assert gains["fraction_bookers_captured"].is_monotonic_increasing
    assert gains["fraction_bookers_captured"].iloc[-1] == pytest.approx(1.0)


def test_local_contributions_sum_to_margin(artifacts):
    X = artifacts.pipeline.transform(
        artifacts.test_raw.head(1).drop(columns=[TARGET_COLUMN])
    )
    result = analytics.local_contributions(
        artifacts.base_model, X, artifacts.metadata["model"]["feature_columns"]
    )
    if result is None:
        pytest.skip("base model does not expose XGBoost contributions")
    table = result["table"]
    assert table["contribution"].sum() + result["bias"] == pytest.approx(
        result["margin"], abs=1e-5
    )


def test_local_contributions_return_none_without_booster():
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression().fit(np.zeros((4, 2)), [0, 1, 0, 1])
    result = analytics.local_contributions(
        model, pd.DataFrame({"a": [0.0], "b": [0.0]}), ["a", "b"]
    )
    assert result is None


def test_coerce_target_handles_numeric_strings_and_labels():
    assert analytics.coerce_target(pd.Series([0, 1, 0])).tolist() == [0, 1, 0]
    assert analytics.coerce_target(pd.Series(["0", "1", "1"])).tolist() == [0, 1, 1]
    assert analytics.coerce_target(pd.Series(["Yes", "No", "Yes"])).tolist() == [1, 0, 1]
    assert analytics.coerce_target(pd.Series([True, False, True])).tolist() == [1, 0, 1]


def test_coerce_target_returns_none_for_non_binary():
    assert analytics.coerce_target(pd.Series(["maybe", "no"])) is None
    assert analytics.coerce_target(None) is None


def test_importance_fallback_uses_permutation_when_gain_empty():
    gain = pd.DataFrame(columns=["feature", "display", "importance"])
    permutation = pd.DataFrame(
        {
            "feature": ["route"],
            "display": ["Route"],
            "importance_mean": [0.1],
            "importance_std": [0.01],
        }
    )
    table, label = analytics.importance_fallback(gain, permutation)
    assert label == "Permutation importance"
    assert table["importance"].iloc[0] == pytest.approx(0.1)


def test_importance_fallback_returns_empty_when_both_empty():
    empty = pd.DataFrame(columns=["feature", "display", "importance"])
    table, label = analytics.importance_fallback(empty, empty)
    assert table.empty
    assert label == "Feature importance"


def test_unknown_values_detect_new_categories(artifacts):
    data = artifacts.test_raw.head(3).copy()
    data.loc[0, "sales_channel"] = "Carrier Pigeon"
    data.loc[1, "route"] = "ZZZZZZ"
    assert "Carrier Pigeon" in analytics.unknown_values(
        data, "sales_channel", artifacts.training["sales_channel"].unique()
    )
    assert "ZZZZZZ" in analytics.unknown_values(
        data, "route", artifacts.training["route"].unique()
    )


def test_example_bookings_order(artifacts):
    examples = analytics.example_bookings(
        artifacts.model,
        artifacts.pipeline,
        artifacts.test_raw,
        artifacts.metadata["model"]["threshold"],
    )
    assert examples["likely_probability"] >= examples["unlikely_probability"]
    assert set(examples["likely"]).issuperset(set(RAW_INPUT_COLUMNS))
