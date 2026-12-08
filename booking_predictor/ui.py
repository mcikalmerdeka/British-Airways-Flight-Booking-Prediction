"""Shared presentation helpers for the British Airways booking app."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from booking_predictor.config import HEADER_IMAGE_PATH

ACCENT = "#075AAA"
POSITIVE = "#1B7F5A"
NEGATIVE = "#C8102E"
NEUTRAL = "#64748B"
INK = "#0B1F3A"


def fmt_percent(value: float, digits: int = 1) -> str:
    """Format a probability as a percentage."""
    return f"{value:.{digits}%}"


def fmt_probability(value: float) -> str:
    """Format a probability without rounding extremes to 0% or 100%."""
    if value >= 0.9995:
        return ">99.9%"
    if value <= 0.0005:
        return "<0.1%"
    return f"{value:.1%}"


def fmt_lift(value: float) -> str:
    """Format a lift multiplier."""
    return f"{value:.1f}×"


def probability_bullet_chart(
    probability: float,
    base_rate: float,
    threshold: float,
) -> alt.TopLevelMixin:
    """Horizontal bullet chart with base-rate and threshold markers."""
    domain = alt.Scale(domain=[0, 1])
    x = alt.X("value:Q", scale=domain, title="Calibrated booking probability")
    background = (
        alt.Chart(pd.DataFrame({"value": [1.0]}))
        .mark_bar(size=24, color="#E2E8F0", cornerRadius=4)
        .encode(x=x)
    )
    value = (
        alt.Chart(pd.DataFrame({"value": [float(probability)]}))
        .mark_bar(size=24, color=ACCENT, cornerRadius=4)
        .encode(x=x, tooltip=[alt.Tooltip("value:Q", title="Probability", format=".1%")])
    )
    base_rule = (
        alt.Chart(pd.DataFrame({"value": [float(base_rate)]}))
        .mark_rule(color=NEUTRAL, strokeDash=[5, 4], strokeWidth=2)
        .encode(x="value:Q")
    )
    threshold_rule = (
        alt.Chart(pd.DataFrame({"value": [float(threshold)]}))
        .mark_rule(color=NEGATIVE, strokeDash=[2, 2], strokeWidth=2)
        .encode(x="value:Q")
    )
    return (background + value + base_rule + threshold_rule).properties(height=90)


def contribution_chart(table: pd.DataFrame) -> alt.TopLevelMixin:
    """Horizontal bars showing one prediction's top drivers."""
    order = table["display"].tolist()
    bars = (
        alt.Chart(table)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("contribution:Q", title="Effect on booking log-odds"),
            y=alt.Y("display:N", title=None, sort=order),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(
                    domain=["Increases booking odds", "Decreases booking odds"],
                    range=[POSITIVE, NEGATIVE],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("display:N", title="Feature"),
                alt.Tooltip("contribution:Q", title="Contribution", format="+.3f"),
            ],
        )
    )
    zero = (
        alt.Chart(pd.DataFrame({"zero": [0]}))
        .mark_rule(color="#94A3B8", strokeWidth=1)
        .encode(x="zero:Q")
    )
    return (bars + zero).properties(height=alt.Step(32))


def importance_chart(table: pd.DataFrame) -> alt.TopLevelMixin:
    """Global feature importance as horizontal bars."""
    order = table["display"].tolist()
    return (
        alt.Chart(table)
        .mark_bar(cornerRadius=3, color=ACCENT)
        .encode(
            x=alt.X("importance:Q", title="Importance"),
            y=alt.Y("display:N", title=None, sort=order),
            tooltip=[
                alt.Tooltip("display:N", title="Feature"),
                alt.Tooltip("importance:Q", title="Importance", format=".4f"),
            ],
        )
        .properties(height=alt.Step(26))
    )


def threshold_chart(table: pd.DataFrame, selected_threshold: float) -> alt.TopLevelMixin:
    """Precision, recall, and F1 across decision thresholds."""
    long = table.melt(
        id_vars="threshold",
        value_vars=["precision", "recall", "f1"],
        var_name="Metric",
        value_name="Score",
    )
    long["Metric"] = long["Metric"].str.title()

    lines = (
        alt.Chart(long)
        .mark_line(point=True)
        .encode(
            x=alt.X("threshold:Q", title="Decision threshold"),
            y=alt.Y("Score:Q", title="Score", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(
                    domain=["Precision", "Recall", "F1"],
                    range=[NEUTRAL, ACCENT, POSITIVE],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("threshold:Q", title="Threshold", format=".2f"),
                alt.Tooltip("Metric:N", title="Metric"),
                alt.Tooltip("Score:Q", title="Score", format=".3f"),
            ],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"threshold": [float(selected_threshold)]}))
        .mark_rule(color=INK, strokeDash=[5, 4], strokeWidth=2)
        .encode(x="threshold:Q")
    )
    return (lines + rule).properties(height=320)


def confusion_chart(matrix: np.ndarray) -> alt.TopLevelMixin:
    """2x2 confusion matrix with booking counts."""
    rows = ["Actual · Not completed", "Actual · Completed"]
    columns = ["Predicted · Not completed", "Predicted · Completed"]
    frame = (
        pd.DataFrame(matrix, index=rows, columns=columns)
        .rename_axis("actual")
        .reset_index()
        .melt(id_vars="actual", var_name="predicted", value_name="bookings")
    )
    base = (
        alt.Chart(frame)
        .mark_rect(cornerRadius=4)
        .encode(
            x=alt.X("predicted:N", title=None, sort=columns),
            y=alt.Y("actual:N", title=None, sort=rows),
            color=alt.Color(
                "bookings:Q",
                scale=alt.Scale(scheme="blues"),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("actual:N", title="Actual"),
                alt.Tooltip("predicted:N", title="Predicted"),
                alt.Tooltip("bookings:Q", title="Bookings"),
            ],
        )
    )
    text = base.mark_text(fontSize=18, fontWeight="bold", color=INK).encode(
        text="bookings:Q"
    )
    return (base + text).properties(height=240)


def cumulative_gains_chart(gains: pd.DataFrame) -> alt.TopLevelMixin:
    """Cumulative gains curve against random targeting."""
    line = (
        alt.Chart(gains)
        .mark_line(color=ACCENT, strokeWidth=3)
        .encode(
            x=alt.X(
                "fraction_targeted:Q",
                title="Fraction of customers targeted",
                scale=alt.Scale(domain=[0, 1]),
            ),
            y=alt.Y(
                "fraction_bookers_captured:Q",
                title="Fraction of bookers captured",
                scale=alt.Scale(domain=[0, 1]),
            ),
            tooltip=[
                alt.Tooltip("fraction_targeted:Q", title="Targeted", format=".1%"),
                alt.Tooltip(
                    "fraction_bookers_captured:Q", title="Captured", format=".1%"
                ),
            ],
        )
    )
    random = (
        alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]}))
        .mark_line(color=NEUTRAL, strokeDash=[5, 4])
        .encode(x="x:Q", y="y:Q")
    )
    return (line + random).properties(height=320)


def distribution_chart(
    data: pd.DataFrame,
    column: str,
    target_column: str,
) -> alt.TopLevelMixin:
    """Histogram of one feature split by the booking outcome."""
    return (
        alt.Chart(data)
        .mark_bar(opacity=0.85)
        .encode(
            x=alt.X(
                f"{column}:Q",
                bin=alt.Bin(maxbins=30),
                title=column.replace("_", " ").title(),
            ),
            y=alt.Y("count():Q", title="Bookings", stack=None),
            color=alt.Color(
                f"{target_column}:N",
                scale=alt.Scale(domain=[0, 1], range=[NEUTRAL, ACCENT]),
                legend=alt.Legend(title="Completed"),
            ),
            tooltip=[alt.Tooltip("count():Q", title="Bookings")],
        )
        .properties(height=280)
    )


def target_chart(table: pd.DataFrame) -> alt.TopLevelMixin:
    """Booking counts by outcome."""
    return (
        alt.Chart(table)
        .mark_bar(cornerRadius=3, color=ACCENT)
        .encode(
            x=alt.X("Outcome:N", title=None),
            y=alt.Y("Bookings:Q", title="Bookings"),
            tooltip=["Outcome:N", "Bookings:Q"],
        )
        .properties(height=260)
    )


def categorical_chart(
    table: pd.DataFrame,
    category_col: str,
    value_col: str,
    title: str,
) -> alt.TopLevelMixin:
    """Horizontal bar chart for a categorical summary."""
    return (
        alt.Chart(table)
        .mark_bar(cornerRadius=3, color=ACCENT)
        .encode(
            x=alt.X(f"{value_col}:Q", title=title),
            y=alt.Y(f"{category_col}:N", title=None, sort="-x"),
            tooltip=[f"{category_col}:N", f"{value_col}:Q"],
        )
        .properties(height=alt.Step(24))
    )


def hero(model_name: str, feature_count: int, test_rows: int, threshold: float) -> None:
    """Render the branded header using native Streamlit elements."""
    if HEADER_IMAGE_PATH.exists():
        st.image(str(HEADER_IMAGE_PATH), width="stretch")

    st.title("British Airways Booking Intelligence")
    st.caption(
        "Score booking propensity, explore the drivers, and target the right customers."
    )

    with st.container(horizontal=True):
        st.badge(model_name, icon=":material/model_training:", color="blue")
        st.badge(f"{feature_count} features", icon=":material/tune:", color="gray")
        st.badge(f"{test_rows:,} test bookings", icon=":material/database:", color="gray")
        st.badge(f"{threshold:.0%} threshold", icon=":material/flag:", color="orange")


def result_metrics(
    outcome: str,
    probability: float,
    lift: float,
    threshold: float,
) -> None:
    """Headline metrics for one prediction."""
    with st.container(horizontal=True):
        st.metric("Predicted outcome", outcome, border=True)
        st.metric("Booking probability", fmt_probability(probability), border=True)
        st.metric("Lift vs base rate", fmt_lift(lift), border=True)
        st.metric("Operating threshold", f"{threshold:.0%}", border=True)
