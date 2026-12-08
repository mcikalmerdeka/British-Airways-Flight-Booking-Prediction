"""Single source of truth for the booking dataset and deployed model schema."""

from __future__ import annotations

from typing import Dict

PROJECT_NAME = "British Airways Booking Intelligence"

TARGET_COLUMN = "booking_complete"
OUTCOME_LABELS = {0: "Not completed", 1: "Completed"}

# Raw fields the deployed model consumes, in form order.
RAW_INPUT_COLUMNS = [
    "num_passengers",
    "sales_channel",
    "trip_type",
    "purchase_lead",
    "length_of_stay",
    "route",
    "booking_origin",
    "wants_extra_baggage",
    "wants_preferred_seat",
    "wants_in_flight_meals",
    "flight_duration",
]

# Encoded model features, in model order.
FEATURE_COLUMNS = [
    "booking_origin",
    "route",
    "flight_duration",
    "length_of_stay",
    "sales_channel",
    "purchase_lead",
    "wants_extra_baggage",
    "wants_preferred_seat",
    "wants_in_flight_meals",
    "num_passengers",
    "trip_type_OneWay",
    "trip_type_RoundTrip",
]

# EDA schema: all source columns, including fields that are not deployed.
NUMERIC_COLUMNS = [
    "num_passengers",
    "purchase_lead",
    "length_of_stay",
    "flight_hour",
    "flight_duration",
]
CATEGORICAL_COLUMNS = [
    "sales_channel",
    "trip_type",
    "flight_day",
    "route",
    "booking_origin",
]
PREFERENCE_COLUMNS = [
    "wants_extra_baggage",
    "wants_preferred_seat",
    "wants_in_flight_meals",
]
MODEL_NUMERIC_COLUMNS = [
    "num_passengers",
    "purchase_lead",
    "length_of_stay",
    "flight_duration",
]
MODEL_CATEGORICAL_COLUMNS = [
    "sales_channel",
    "trip_type",
    "route",
    "booking_origin",
]

# Encoding and scaling contracts shared by the notebook and app.
BINARY_COLUMNS = ["sales_channel"]
FREQUENCY_COLUMNS = ["route", "booking_origin"]
NOMINAL_COLUMNS = ["trip_type"]

ENCODING_CONFIG = {
    "binary_columns": BINARY_COLUMNS,
    "frequency_columns": FREQUENCY_COLUMNS,
    "nominal_columns": NOMINAL_COLUMNS,
    "drop_first": True,
    "handle_unknown": "ignore",
}

SCALING_CONFIG = {
    "robust": {
        "columns": [
            "booking_origin",
            "route",
            "flight_duration",
            "length_of_stay",
            "purchase_lead",
        ]
    },
    "minmax": {
        "columns": ["sales_channel", "num_passengers"]
    },
}

SALES_CHANNELS = ["Internet", "Mobile"]
TRIP_TYPES = ["RoundTrip", "OneWay", "CircleTrip"]

FEATURE_DISPLAY_NAMES = {
    "booking_origin": "Booking origin",
    "route": "Route",
    "flight_duration": "Flight duration",
    "length_of_stay": "Length of stay",
    "sales_channel": "Sales channel",
    "purchase_lead": "Purchase lead",
    "wants_extra_baggage": "Extra baggage",
    "wants_preferred_seat": "Preferred seat",
    "wants_in_flight_meals": "In-flight meals",
    "num_passengers": "Passengers",
    "trip_type_OneWay": "One-way trip",
    "trip_type_RoundTrip": "Round trip",
    "trip_type": "Trip type",
    "flight_hour": "Flight hour",
    "flight_day": "Flight day",
    "booking_complete": "Booking complete",
    "origin_airport": "Origin airport",
    "destination_airport": "Destination airport",
}

_FEATURE_DEFINITIONS: Dict[str, Dict[str, str]] = {
    "num_passengers": {
        "description": "Number of passengers travelling",
        "data_type": "Numerical",
        "specific_type": "Discrete",
        "used_by_model": "Yes",
    },
    "sales_channel": {
        "description": "Sales channel used for the booking",
        "data_type": "Categorical",
        "specific_type": "Nominal (Binary)",
        "used_by_model": "Yes",
    },
    "trip_type": {
        "description": "Trip type: round trip, one way, or circle trip",
        "data_type": "Categorical",
        "specific_type": "Nominal",
        "used_by_model": "Yes",
    },
    "purchase_lead": {
        "description": "Days between the booking and the travel date",
        "data_type": "Numerical",
        "specific_type": "Discrete",
        "used_by_model": "Yes",
    },
    "length_of_stay": {
        "description": "Days spent at the destination",
        "data_type": "Numerical",
        "specific_type": "Discrete",
        "used_by_model": "Yes",
    },
    "flight_hour": {
        "description": "Hour of flight departure",
        "data_type": "Numerical",
        "specific_type": "Discrete",
        "used_by_model": "No",
    },
    "flight_day": {
        "description": "Day of week of flight departure",
        "data_type": "Categorical",
        "specific_type": "Nominal",
        "used_by_model": "No",
    },
    "route": {
        "description": "Origin-to-destination route code",
        "data_type": "Categorical",
        "specific_type": "Nominal (High cardinality)",
        "used_by_model": "Yes",
    },
    "booking_origin": {
        "description": "Country where the booking was made",
        "data_type": "Categorical",
        "specific_type": "Nominal (High cardinality)",
        "used_by_model": "Yes",
    },
    "wants_extra_baggage": {
        "description": "Whether the customer wanted extra baggage",
        "data_type": "Categorical",
        "specific_type": "Binary",
        "used_by_model": "Yes",
    },
    "wants_preferred_seat": {
        "description": "Whether the customer wanted a preferred seat",
        "data_type": "Categorical",
        "specific_type": "Binary",
        "used_by_model": "Yes",
    },
    "wants_in_flight_meals": {
        "description": "Whether the customer wanted in-flight meals",
        "data_type": "Categorical",
        "specific_type": "Binary",
        "used_by_model": "Yes",
    },
    "flight_duration": {
        "description": "Total flight duration in hours",
        "data_type": "Numerical",
        "specific_type": "Continuous",
        "used_by_model": "Yes",
    },
    "booking_complete": {
        "description": "Whether the customer completed the booking (target variable)",
        "data_type": "Categorical",
        "specific_type": "Nominal (Binary)",
        "used_by_model": "Target",
    },
    "origin_airport": {
        "description": "Departure airport code derived from the route (EDA only)",
        "data_type": "Categorical",
        "specific_type": "Nominal",
        "used_by_model": "No",
    },
    "destination_airport": {
        "description": "Arrival airport code derived from the route (EDA only)",
        "data_type": "Categorical",
        "specific_type": "Nominal",
        "used_by_model": "No",
    },
}


def intent_segment(probability: float, threshold: float, base_rate: float) -> str:
    """Bucket a calibrated probability into a business-friendly intent label."""
    if probability >= max(0.5, 2 * threshold):
        return "High intent"
    if probability >= threshold:
        return "Moderate intent"
    if probability >= base_rate:
        return "Low intent"
    return "Very low intent"


def get_feature_definitions() -> Dict[str, Dict[str, str]]:
    """Return a copy of the dataset dictionary used by the app and notebook."""
    return {column: dict(metadata) for column, metadata in _FEATURE_DEFINITIONS.items()}
