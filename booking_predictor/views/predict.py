"""Individual booking prediction view."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from booking_predictor import analytics, ui
from booking_predictor.schema import (
    OUTCOME_LABELS,
    PREFERENCE_COLUMNS,
    SALES_CHANNELS,
    TRIP_TYPES,
)

RESULT_KEY = "predict_result"

WIDGET_KEYS = {
    "num_passengers": "predict_num_passengers",
    "sales_channel": "predict_sales_channel",
    "trip_type": "predict_trip_type",
    "purchase_lead": "predict_purchase_lead",
    "length_of_stay": "predict_length_of_stay",
    "route": "predict_route",
    "booking_origin": "predict_booking_origin",
    "wants_extra_baggage": "predict_wants_extra_baggage",
    "wants_preferred_seat": "predict_wants_preferred_seat",
    "wants_in_flight_meals": "predict_wants_in_flight_meals",
    "flight_duration": "predict_flight_duration",
}


def _load_example(example: dict) -> None:
    for column, key in WIDGET_KEYS.items():
        value = example[column]
        if column in PREFERENCE_COLUMNS:
            value = bool(value)
        st.session_state[key] = value
    st.session_state.pop(RESULT_KEY, None)


def _defaults(training: pd.DataFrame, examples: dict) -> dict:
    route_options = sorted(
        set(training["route"].astype(str))
        | {str(examples["likely"]["route"]), str(examples["unlikely"]["route"])}
    )
    origin_options = sorted(
        set(training["booking_origin"].astype(str))
        | {
            str(examples["likely"]["booking_origin"]),
            str(examples["unlikely"]["booking_origin"]),
        }
    )

    return {
        "predict_route_options": route_options,
        "predict_origin_options": origin_options,
        "predict_num_passengers": int(training["num_passengers"].median()),
        "predict_sales_channel": training["sales_channel"].mode().iloc[0],
        "predict_trip_type": training["trip_type"].mode().iloc[0],
        "predict_purchase_lead": int(training["purchase_lead"].median()),
        "predict_length_of_stay": int(training["length_of_stay"].median()),
        "predict_route": training["route"].mode().iloc[0],
        "predict_booking_origin": training["booking_origin"].mode().iloc[0],
        "predict_wants_extra_baggage": bool(
            int(training["wants_extra_baggage"].mode().iloc[0])
        ),
        "predict_wants_preferred_seat": bool(
            int(training["wants_preferred_seat"].mode().iloc[0])
        ),
        "predict_wants_in_flight_meals": bool(
            int(training["wants_in_flight_meals"].mode().iloc[0])
        ),
        "predict_flight_duration": round(float(training["flight_duration"].median()), 2),
    }


def _render_global_importance(
    gain_table: pd.DataFrame,
    permutation_table: pd.DataFrame,
) -> None:
    table, label = analytics.importance_fallback(gain_table, permutation_table)
    if table.empty:
        st.caption("Feature importance is unavailable for this model.")
        return
    table = table.head(8).copy()
    if "display" not in table.columns:
        table["display"] = table["feature"].map(analytics.feature_display_name)
    st.markdown(f"**{label}**")
    st.altair_chart(ui.importance_chart(table), width="stretch")
    st.caption(
        "Global feature importance is shown because local contributions are "
        "not available for this model."
    )


def _render_result(
    base_model,
    metadata: dict,
    result: dict,
    gain_table: pd.DataFrame,
    permutation_table: pd.DataFrame,
) -> None:
    threshold = float(metadata["model"]["threshold"])
    base_rate = float(metadata["metrics"]["test"]["base_rate"])
    probability = float(result["probability"])
    prediction = int(result["prediction"])
    lift = probability / base_rate if base_rate else 0.0

    ui.result_metrics(OUTCOME_LABELS[prediction], probability, lift, threshold)
    st.progress(
        min(max(probability, 0.0), 1.0),
        text=f"Calibrated booking probability · {ui.fmt_probability(probability)}",
    )
    st.altair_chart(
        ui.probability_bullet_chart(probability, base_rate, threshold),
        width="stretch",
    )
    st.caption(
        f"Test base rate {base_rate:.1%}; operating threshold {threshold:.0%}. "
        "The bar is the calibrated probability, not the raw model margin."
    )

    with st.container(border=True):
        st.markdown("**Why this booking scored this way**")
        explanation_method = metadata["model"].get("explanation_method")
        explanation = None
        if explanation_method == "xgb_pred_contribs":
            try:
                explanation = analytics.local_contributions(
                    base_model,
                    result["model_input"],
                    metadata["model"]["feature_columns"],
                    top_n=6,
                )
            except Exception:
                explanation = None

        if explanation is not None:
            st.altair_chart(
                ui.contribution_chart(explanation["table"]),
                width="stretch",
            )
            st.caption(
                "Bars are each feature's contribution to the base model's "
                "log-odds. Positive values push toward a completed booking; "
                "negative values push away."
            )
        else:
            _render_global_importance(gain_table, permutation_table)

    with st.expander("Model input (12 features)"):
        st.dataframe(result["model_input"], hide_index=True)


def render_predict_tab(
    model,
    pipeline,
    training: pd.DataFrame,
    base_model,
    metadata: dict,
    examples: dict,
    gain_table: pd.DataFrame,
    permutation_table: pd.DataFrame,
) -> None:
    st.markdown(
        "Score one booking from the fields the deployed model actually uses. "
        "Flight schedule fields and airport codes were explored but are not "
        "part of the final schema."
    )

    with st.container(horizontal=True):
        st.button(
            "Load likely booker",
            icon=":material/check_circle:",
            type="tertiary",
            on_click=_load_example,
            args=(examples["likely"],),
            key="predict_load_likely",
        )
        st.button(
            "Load unlikely booker",
            icon=":material/cancel:",
            type="tertiary",
            on_click=_load_example,
            args=(examples["unlikely"],),
            key="predict_load_unlikely",
        )

    defaults = _defaults(training, examples)
    route_options = defaults.pop("predict_route_options")
    origin_options = defaults.pop("predict_origin_options")
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)

    threshold = float(metadata["model"]["threshold"])

    with st.form("predict_form", border=True):
        st.markdown("**Trip details**")
        left, right = st.columns(2, gap="large")

        with left:
            num_passengers = st.number_input(
                "Passengers",
                min_value=1,
                max_value=int(training["num_passengers"].max()),
                step=1,
                key="predict_num_passengers",
                help="Number of passengers travelling.",
            )
            trip_type = st.selectbox(
                "Trip type",
                TRIP_TYPES,
                key="predict_trip_type",
                help="Round trip, one way, or circle trip.",
            )
            route = st.selectbox(
                "Route",
                route_options,
                key="predict_route",
                help="Origin-to-destination IATA route code.",
            )
            flight_duration = st.number_input(
                "Flight duration (hours)",
                min_value=float(training["flight_duration"].min()),
                max_value=float(training["flight_duration"].max()),
                step=0.01,
                format="%.2f",
                key="predict_flight_duration",
                help="Total scheduled flight duration.",
            )

        with right:
            st.markdown("**Booking details**")
            sales_channel = st.selectbox(
                "Sales channel",
                SALES_CHANNELS,
                key="predict_sales_channel",
                help="Channel used for the booking.",
            )
            booking_origin = st.selectbox(
                "Booking origin",
                origin_options,
                key="predict_booking_origin",
                help="Country where the booking was made.",
            )
            purchase_lead = st.number_input(
                "Purchase lead (days)",
                min_value=0,
                max_value=int(training["purchase_lead"].max()),
                step=1,
                key="predict_purchase_lead",
                help="Days between the booking and the travel date.",
            )
            length_of_stay = st.number_input(
                "Length of stay (days)",
                min_value=0,
                max_value=int(training["length_of_stay"].max()),
                step=1,
                key="predict_length_of_stay",
                help="Days spent at the destination.",
            )

        st.markdown("**Preferences**")
        with st.container(horizontal=True):
            wants_extra_baggage = st.toggle(
                "Extra baggage",
                key="predict_wants_extra_baggage",
            )
            wants_preferred_seat = st.toggle(
                "Preferred seat",
                key="predict_wants_preferred_seat",
            )
            wants_in_flight_meals = st.toggle(
                "In-flight meals",
                key="predict_wants_in_flight_meals",
            )

        submitted = st.form_submit_button(
            "Score booking",
            type="primary",
            icon=":material/bolt:",
            key="predict_submit",
        )

    if submitted:
        raw = pd.DataFrame(
            [
                {
                    "num_passengers": int(num_passengers),
                    "sales_channel": sales_channel,
                    "trip_type": trip_type,
                    "purchase_lead": int(purchase_lead),
                    "length_of_stay": int(length_of_stay),
                    "route": route,
                    "booking_origin": booking_origin,
                    "wants_extra_baggage": int(wants_extra_baggage),
                    "wants_preferred_seat": int(wants_preferred_seat),
                    "wants_in_flight_meals": int(wants_in_flight_meals),
                    "flight_duration": float(flight_duration),
                }
            ]
        )
        try:
            predictions, probabilities, model_input = pipeline.predict(
                raw, model, threshold
            )
        except Exception as exc:
            st.error(f"Could not score this booking: {exc}")
        else:
            st.session_state[RESULT_KEY] = {
                "prediction": int(predictions[0]),
                "probability": float(probabilities[0]),
                "model_input": model_input,
            }

    result = st.session_state.get(RESULT_KEY)
    if result is None:
        st.caption("Submit the form to score this booking.")
        return

    _render_result(
        base_model,
        metadata,
        result,
        gain_table,
        permutation_table,
    )
