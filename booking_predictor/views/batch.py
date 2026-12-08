"""Batch scoring view."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from booking_predictor import analytics, ui
from booking_predictor.config import BATCH_EXAMPLE_PATH
from booking_predictor.schema import (
    OUTCOME_LABELS,
    RAW_INPUT_COLUMNS,
    TARGET_COLUMN,
    intent_segment,
)

DISPLAY_COLUMNS = [
    "Source row",
    "sales_channel",
    "trip_type",
    "route",
    "booking_origin",
    "num_passengers",
    "purchase_lead",
    "length_of_stay",
    "flight_duration",
    "Predicted outcome",
    "Booking probability (%)",
    "Lift",
    "Intent",
]


def _drop_unnamed(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[
        :,
        [
            column
            for column in frame.columns
            if not str(column).startswith("Unnamed:")
        ],
    ]


def _render_results(
    raw: pd.DataFrame,
    predictions,
    probabilities,
    metadata: dict,
) -> None:
    threshold = float(metadata["model"]["threshold"])
    base_rate = float(metadata["metrics"]["test"]["base_rate"])
    actual_target = (
        analytics.coerce_target(raw[TARGET_COLUMN])
        if TARGET_COLUMN in raw.columns
        else None
    )
    if TARGET_COLUMN in raw.columns and actual_target is None:
        st.warning(
            "The target column could not be interpreted as binary. "
            "Observed metrics are skipped."
        )

    with st.container(horizontal=True):
        st.metric("Rows scored", f"{len(raw):,}", border=True)
        st.metric("Predicted bookers", f"{int(predictions.sum()):,}", border=True)
        st.metric(
            "Average probability",
            ui.fmt_percent(probabilities.mean()),
            border=True,
        )
        if actual_target is not None:
            st.metric(
                "Observed bookers",
                f"{int(actual_target.sum()):,}",
                border=True,
            )

    results = raw[RAW_INPUT_COLUMNS].copy()
    results.insert(0, "Source row", range(1, len(results) + 1))
    results["Predicted outcome"] = [
        OUTCOME_LABELS[int(value)] for value in predictions
    ]
    results["Booking probability (%)"] = probabilities * 100
    results["Lift"] = probabilities / base_rate if base_rate else 0.0
    results["Intent"] = [
        intent_segment(float(value), threshold, base_rate)
        for value in probabilities
    ]
    if actual_target is not None:
        results["Actual outcome"] = actual_target.map(OUTCOME_LABELS)

    st.dataframe(
        results[DISPLAY_COLUMNS],
        hide_index=True,
        column_config={
            "Source row": st.column_config.NumberColumn("Row", format="%d"),
            "Booking probability (%)": st.column_config.ProgressColumn(
                "Booking probability",
                format="%.1f%%",
                min_value=0,
                max_value=100,
            ),
            "Lift": st.column_config.NumberColumn("Lift", format="%.2f×"),
        },
    )

    st.download_button(
        "Download predictions as CSV",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="booking_predictions.csv",
        mime="text/csv",
        icon=":material/download:",
        key="batch_download",
    )

    if actual_target is not None:
        metrics = analytics.model_metrics(actual_target, probabilities, threshold)
        st.markdown("**Observed performance at the operating threshold**")
        with st.container(horizontal=True):
            st.metric("Accuracy", f"{metrics['accuracy']:.1%}", border=True)
            st.metric("Precision", f"{metrics['precision']:.1%}", border=True)
            st.metric("Recall", f"{metrics['recall']:.1%}", border=True)
            st.metric("F1", f"{metrics['f1']:.1%}", border=True)
        with st.container(border=True):
            st.altair_chart(
                ui.confusion_chart(metrics["confusion_matrix"]),
                width="stretch",
            )

    with st.expander("Input preview"):
        st.dataframe(raw.head(20), hide_index=True)


def render_batch_tab(
    model,
    pipeline,
    training: pd.DataFrame,
    metadata: dict,
) -> None:
    st.markdown(
        "Upload a booking CSV and score every row in one pass. The target column "
        "is optional; if it is present, the view also shows observed performance."
    )

    source = st.segmented_control(
        "Data source",
        ["Upload CSV", "Example data"],
        default="Upload CSV",
        key="batch_source",
    )
    if source is None:
        source = "Upload CSV"

    raw = None
    if source == "Upload CSV":
        uploaded = st.file_uploader(
            "Booking CSV",
            type="csv",
            key="batch_upload",
            help="Same columns as the training data. The target column is optional.",
        )
        if uploaded is not None:
            try:
                raw = _drop_unnamed(pd.read_csv(uploaded)).reset_index(drop=True)
            except Exception as exc:
                st.error(f"Could not read the CSV: {exc}")
                return
    else:
        try:
            raw = _drop_unnamed(pd.read_csv(BATCH_EXAMPLE_PATH)).reset_index(drop=True)
        except Exception as exc:
            st.error(f"Could not load the example data: {exc}")
            return
        st.caption("Using the 25-row example from data/batch_example.csv.")

    if raw is None:
        with st.expander("Expected columns"):
            st.markdown(
                "- `num_passengers`\n"
                "- `sales_channel`\n"
                "- `trip_type`\n"
                "- `purchase_lead`\n"
                "- `length_of_stay`\n"
                "- `route`\n"
                "- `booking_origin`\n"
                "- `wants_extra_baggage`\n"
                "- `wants_preferred_seat`\n"
                "- `wants_in_flight_meals`\n"
                "- `flight_duration`\n\n"
                "`booking_complete` is optional. `flight_hour`, `flight_day`, and "
                "airport codes are accepted but ignored by the deployed model."
            )
        return

    if raw.empty:
        st.error("The uploaded file has no rows.")
        return

    missing = [column for column in RAW_INPUT_COLUMNS if column not in raw.columns]
    if missing:
        st.error("Missing required columns: " + ", ".join(missing))
        return

    for column in ["sales_channel", "trip_type", "route", "booking_origin"]:
        unknown = analytics.unknown_values(raw, column, training[column].unique())
        if unknown:
            st.warning(
                f"Unrecognized values in `{column}`: "
                + ", ".join(map(str, unknown[:10]))
                + (". They use the baseline/zero encoding." if len(unknown) <= 10 else " …")
            )

    threshold = float(metadata["model"]["threshold"])
    try:
        predictions, probabilities, _ = pipeline.predict(raw, model, threshold)
    except Exception as exc:
        st.error(f"Could not score the batch: {exc}")
        return

    _render_results(raw, predictions, probabilities, metadata)
