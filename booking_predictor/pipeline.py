"""Runtime preprocessing adapter for the deployed booking model.

The notebook owns model training and artifact creation. This module only
replays the fitted encoding and scaling steps so the app cannot drift from
the training contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from booking_predictor.schema import (
    ENCODING_CONFIG,
    PREFERENCE_COLUMNS,
    RAW_INPUT_COLUMNS,
    SALES_CHANNELS,
    SCALING_CONFIG,
    TRIP_TYPES,
)
from utils import feature_encoding, feature_scaling

_PREFERENCE_MAP = {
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


def _normalize_text(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip()


def _normalize_known_categories(
    series: pd.Series,
    known_values: List[str],
) -> pd.Series:
    mapping = {value.lower(): value for value in known_values}
    normalized = series.astype("string").str.strip().str.lower().map(mapping)
    return normalized.where(normalized.notna(), series)


def _known_frequency_categories(
    encoders: Dict[str, Any],
    column: str,
) -> List[str]:
    """Recover the fitted frequency encoder's known category labels."""
    encoder = encoders.get(f"frequency_{column}")
    mapping = getattr(encoder, "mapping", None)
    if isinstance(mapping, dict) and column in mapping:
        return mapping[column].index.tolist()
    return []


@dataclass(frozen=True)
class BookingPipeline:
    """Turns raw booking rows into the exact matrix the deployed model expects."""

    encoders: Dict[str, Any]
    scalers: Dict[str, Any]
    feature_columns: List[str]

    @classmethod
    def from_artifacts(
        cls,
        encoders: Dict[str, Any],
        scalers: Dict[str, Any],
        feature_columns: List[str],
    ) -> "BookingPipeline":
        return cls(
            encoders=encoders,
            scalers=scalers,
            feature_columns=list(feature_columns),
        )

    def normalize(self, data: pd.DataFrame) -> pd.DataFrame:
        """Validate columns, clean text categories, and coerce preferences."""
        missing = [column for column in RAW_INPUT_COLUMNS if column not in data.columns]
        if missing:
            raise ValueError(
                "Missing required columns: " + ", ".join(sorted(missing))
            )

        frame = data[RAW_INPUT_COLUMNS].copy()

        for column in ["sales_channel", "trip_type", "route", "booking_origin"]:
            frame[column] = _normalize_text(frame[column])

        frame["sales_channel"] = _normalize_known_categories(
            frame["sales_channel"], SALES_CHANNELS
        )
        frame["trip_type"] = _normalize_known_categories(
            frame["trip_type"], TRIP_TYPES
        )
        known_origins = _known_frequency_categories(self.encoders, "booking_origin")
        if known_origins:
            frame["booking_origin"] = _normalize_known_categories(
                frame["booking_origin"], known_origins
            )
        frame["route"] = frame["route"].str.upper()

        for column in ["sales_channel", "trip_type", "route", "booking_origin"]:
            blank = frame[column].astype("string").str.strip().eq("")
            if blank.any():
                raise ValueError(
                    f"Blank values in required column '{column}'."
                )

        for column in PREFERENCE_COLUMNS:
            if pd.api.types.is_bool_dtype(frame[column]):
                frame[column] = frame[column].astype(int)
                continue
            normalized = (
                frame[column]
                .astype("string")
                .str.strip()
                .str.lower()
                .map(_PREFERENCE_MAP)
            )
            if normalized.isna().any():
                invalid = frame.loc[normalized.isna(), column].unique().tolist()
                raise ValueError(
                    f"Invalid values in '{column}': {invalid}. "
                    "Use Yes/No, True/False, or 1/0."
                )
            frame[column] = normalized.astype(int)

        for column in ["num_passengers", "purchase_lead", "length_of_stay", "flight_duration"]:
            try:
                frame[column] = pd.to_numeric(frame[column], errors="raise")
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid numeric value in required column '{column}'."
                ) from exc

        incomplete = [
            column for column in RAW_INPUT_COLUMNS if frame[column].isna().any()
        ]
        if incomplete:
            raise ValueError(
                "Missing values in required columns: " + ", ".join(sorted(incomplete))
            )

        return frame

    def encode(self, data: pd.DataFrame) -> pd.DataFrame:
        encoded, _ = feature_encoding(
            data,
            **ENCODING_CONFIG,
            encoders=self.encoders,
        )
        return encoded

    def scale(self, data: pd.DataFrame) -> pd.DataFrame:
        scaled, _ = feature_scaling(
            data,
            scaling_config=SCALING_CONFIG,
            scaler=self.scalers,
        )
        return scaled

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Run normalize -> encode -> scale and align to the model columns."""
        model_input = self.scale(self.encode(self.normalize(data)))
        return model_input.reindex(
            columns=self.feature_columns, fill_value=0.0
        ).astype(float)

    def predict(
        self,
        data: pd.DataFrame,
        model: Any,
        threshold: float,
    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        model_input = self.transform(data)
        probabilities = model.predict_proba(model_input)[:, 1]
        predictions = (probabilities >= float(threshold)).astype(int)
        return predictions, probabilities, model_input
