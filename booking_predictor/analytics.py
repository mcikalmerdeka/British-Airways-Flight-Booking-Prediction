"""Model and dataset analytics for the booking app.

Pure functions with no Streamlit dependency so they stay testable and reusable
by both the views and any future report.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.inspection import permutation_importance as sklearn_permutation_importance
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from booking_predictor.schema import (
    FEATURE_DISPLAY_NAMES,
    OUTCOME_LABELS,
    PREFERENCE_COLUMNS,
    RAW_INPUT_COLUMNS,
    TARGET_COLUMN,
)


def feature_display_name(feature: str) -> str:
    return FEATURE_DISPLAY_NAMES.get(feature, feature.replace("_", " ").title())


def model_metrics(
    y_true: Iterable[int],
    probabilities: Iterable[float],
    threshold: float,
) -> Dict[str, Any]:
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= float(threshold)).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])

    return {
        "n": int(len(y_true)),
        "base_rate": float(np.mean(y_true)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "brier": float(brier_score_loss(y_true, probabilities)),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "confusion_matrix": matrix,
    }


def threshold_table(
    y_true: Iterable[int],
    probabilities: Iterable[float],
    thresholds: Optional[Iterable[float]] = None,
) -> pd.DataFrame:
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities, dtype=float)
    if thresholds is None:
        thresholds = np.arange(0.05, 0.96, 0.01)

    rows = []
    for threshold in thresholds:
        predictions = (probabilities >= float(threshold)).astype(int)
        rows.append(
            {
                "threshold": round(float(threshold), 2),
                "precision": float(
                    precision_score(y_true, predictions, zero_division=0)
                ),
                "recall": float(recall_score(y_true, predictions, zero_division=0)),
                "f1": float(f1_score(y_true, predictions, zero_division=0)),
                "predicted_positives": int(predictions.sum()),
            }
        )
    return pd.DataFrame(rows)


def cumulative_gains(
    y_true: Iterable[int],
    probabilities: Iterable[float],
) -> pd.DataFrame:
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities, dtype=float)
    order = np.argsort(probabilities)[::-1]
    sorted_outcomes = y_true[order]

    captured = np.cumsum(sorted_outcomes) / sorted_outcomes.sum()
    targeted = np.arange(1, len(sorted_outcomes) + 1) / len(sorted_outcomes)

    frame = pd.DataFrame(
        {
            "fraction_targeted": np.concatenate([[0.0], targeted]),
            "fraction_bookers_captured": np.concatenate([[0.0], captured]),
        }
    )
    frame["lift"] = np.where(
        frame["fraction_targeted"] > 0,
        frame["fraction_bookers_captured"] / frame["fraction_targeted"],
        1.0,
    )
    return frame


def gain_importance(
    base_model: Any,
    feature_columns: List[str],
) -> pd.DataFrame:
    if hasattr(base_model, "feature_importances_"):
        values = np.asarray(base_model.feature_importances_, dtype=float)
    elif hasattr(base_model, "coef_"):
        values = np.abs(np.asarray(base_model.coef_, dtype=float)[0])
    else:
        return pd.DataFrame(columns=["feature", "display", "importance"])

    table = pd.DataFrame({"feature": feature_columns, "importance": values})
    table["display"] = table["feature"].map(feature_display_name)
    return table.sort_values("importance", ascending=False).reset_index(drop=True)


def permutation_importance(
    base_model: Any,
    X: pd.DataFrame,
    y: Iterable[int],
    feature_columns: List[str],
    n_repeats: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    result = sklearn_permutation_importance(
        base_model,
        X,
        np.asarray(y),
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    table = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    table["display"] = table["feature"].map(feature_display_name)
    return table.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def local_contributions(
    base_model: Any,
    model_input: pd.DataFrame,
    feature_columns: List[str],
    top_n: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    if not hasattr(base_model, "get_booster"):
        return None

    matrix = xgb.DMatrix(model_input, feature_names=feature_columns)
    booster = base_model.get_booster()
    contributions = booster.predict(matrix, pred_contribs=True)[0]
    margin = float(booster.predict(matrix, output_margin=True)[0])

    table = pd.DataFrame(
        {
            "feature": feature_columns,
            "contribution": contributions[:-1],
        }
    )
    table["display"] = table["feature"].map(feature_display_name)
    table["direction"] = np.where(
        table["contribution"] >= 0,
        "Increases booking odds",
        "Decreases booking odds",
    )
    table = table.reindex(
        table["contribution"].abs().sort_values(ascending=False).index
    ).reset_index(drop=True)
    if top_n is not None:
        table = table.head(top_n)

    return {
        "table": table,
        "bias": float(contributions[-1]),
        "margin": margin,
    }


def coerce_target(series: Optional[pd.Series]) -> Optional[pd.Series]:
    """Return a 0/1 target series when the labels are unambiguously binary."""
    if series is None:
        return None

    numeric = pd.to_numeric(series, errors="coerce")
    unique_numeric = set(numeric.dropna().unique().tolist())
    if numeric.notna().all() and unique_numeric.issubset({0, 1}):
        return numeric.astype(int)

    labels = (
        series.astype("string")
        .str.strip()
        .str.lower()
        .map(
            {
                "1": 1,
                "1.0": 1,
                "true": 1,
                "yes": 1,
                "y": 1,
                "0": 0,
                "0.0": 0,
                "false": 0,
                "no": 0,
                "n": 0,
            }
        )
    )
    if labels.notna().all():
        return labels.astype(int)
    return None


def importance_fallback(
    gain_table: pd.DataFrame,
    permutation_table: pd.DataFrame,
) -> tuple[pd.DataFrame, str]:
    """Choose a usable global-importance table for display."""
    if gain_table is not None and not gain_table.empty:
        return gain_table.copy(), "Gain importance"
    if permutation_table is not None and not permutation_table.empty:
        table = permutation_table.rename(
            columns={"importance_mean": "importance"}
        ).copy()
        return table, "Permutation importance"
    return (
        pd.DataFrame(columns=["feature", "display", "importance"]),
        "Feature importance",
    )


def unknown_values(
    data: pd.DataFrame,
    column: str,
    known_values: Iterable[Any],
) -> List[str]:
    known = {str(value).strip().lower() for value in known_values}
    values = data[column].dropna().astype(str).str.strip()
    return sorted(
        {
            value
            for value in values.unique().tolist()
            if value.lower() not in known
        }
    )


def target_balance(training: pd.DataFrame) -> pd.DataFrame:
    counts = training[TARGET_COLUMN].map(OUTCOME_LABELS).value_counts()
    return counts.rename_axis("Outcome").reset_index(name="Bookings")


def category_counts(
    training: pd.DataFrame,
    column: str,
    top_n: int = 10,
) -> pd.DataFrame:
    counts = training[column].value_counts().head(top_n)
    return counts.rename_axis("Category").reset_index(name="Bookings")


def preference_rates(training: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in PREFERENCE_COLUMNS:
        label = feature_display_name(column)
        rows.append(
            {
                "Preference": label,
                "Share": float((training[column] == 1).mean()),
            }
        )
    return pd.DataFrame(rows)


def _python_scalar(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def example_bookings(
    model: Any,
    pipeline: Any,
    test_raw: pd.DataFrame,
    threshold: float,
) -> Dict[str, Any]:
    features = test_raw.drop(columns=[TARGET_COLUMN])
    predictions, probabilities, _ = pipeline.predict(features, model, threshold)
    del predictions

    likely_index = int(np.argmax(probabilities))
    unlikely_index = int(np.argmin(probabilities))

    likely = {
        column: _python_scalar(value)
        for column, value in test_raw.iloc[likely_index][RAW_INPUT_COLUMNS].items()
    }
    unlikely = {
        column: _python_scalar(value)
        for column, value in test_raw.iloc[unlikely_index][RAW_INPUT_COLUMNS].items()
    }

    return {
        "likely": likely,
        "unlikely": unlikely,
        "likely_probability": float(probabilities[likely_index]),
        "unlikely_probability": float(probabilities[unlikely_index]),
    }
