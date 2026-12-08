"""Model and dataset insights view."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from booking_predictor import analytics, ui
from booking_predictor.schema import MODEL_NUMERIC_COLUMNS, TARGET_COLUMN


def render_insights_tab(
    training: pd.DataFrame,
    test_raw: pd.DataFrame,
    metadata: dict,
    metrics: dict,
    threshold_df: pd.DataFrame,
    gains: pd.DataFrame,
    gain_table: pd.DataFrame,
    permutation_table: pd.DataFrame,
) -> None:
    st.markdown(
        "How the model performs on held-out data, what drives its decisions, "
        "and what the training population looks like."
    )

    threshold = float(metadata["model"]["threshold"])
    with st.container(horizontal=True):
        st.metric("Accuracy", f"{metrics['accuracy']:.1%}", border=True)
        st.metric("Precision", f"{metrics['precision']:.1%}", border=True)
        st.metric("Recall", f"{metrics['recall']:.1%}", border=True)
        st.metric("F1", f"{metrics['f1']:.1%}", border=True)
        st.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}", border=True)

    st.caption(
        f"Evaluated on {len(test_raw):,} held-out test bookings at the "
        f"{threshold:.0%} operating threshold. Base rate: "
        f"{metrics['base_rate']:.1%}."
    )

    left, right = st.columns([1, 1.2], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("**Confusion matrix**")
            st.altair_chart(
                ui.confusion_chart(metrics["confusion_matrix"]),
                width="stretch",
            )
            st.caption("Rows are actual outcomes; columns are predictions.")

    with right:
        with st.container(border=True):
            st.markdown("**Precision, recall, and F1 vs threshold**")
            st.altair_chart(
                ui.threshold_chart(threshold_df, threshold),
                width="stretch",
            )
            st.caption(
                f"The dashed line marks the {threshold:.0%} operating threshold. "
                "Lower thresholds capture more bookers but reduce precision."
            )

    st.subheader("What drives the model")
    st.caption(
        "Gain importance is built into XGBoost; permutation importance measures "
        "the drop in test ROC-AUC when a feature is shuffled."
    )

    gain = gain_table.head(10).copy()
    if not gain.empty:
        gain["display"] = gain["feature"].map(analytics.feature_display_name)
    permutation = permutation_table.head(10).copy()
    if not permutation.empty:
        permutation["display"] = permutation["feature"].map(
            analytics.feature_display_name
        )
        permutation["importance"] = permutation["importance_mean"]

    if not gain.empty:
        left, right = st.columns(2, gap="large")
        with left:
            with st.container(border=True):
                st.markdown("**Gain importance**")
                st.altair_chart(ui.importance_chart(gain), width="stretch")
        with right:
            with st.container(border=True):
                st.markdown("**Permutation importance**")
                if permutation.empty:
                    st.caption("Permutation importance is unavailable for this model.")
                else:
                    st.altair_chart(ui.importance_chart(permutation), width="stretch")
    elif not permutation.empty:
        with st.container(border=True):
            st.markdown("**Permutation importance**")
            st.altair_chart(ui.importance_chart(permutation), width="stretch")
    else:
        st.caption("Feature importance is unavailable for this model.")

    st.subheader("Dataset overview")
    st.caption(
        f"Raw training data: {len(training):,} unique enquiries. "
        "The target is imbalanced, so the model is evaluated with recall, F1, "
        "and lift rather than accuracy alone."
    )

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.markdown("**Booking outcome**")
            st.altair_chart(
                ui.target_chart(analytics.target_balance(training)),
                width="stretch",
            )
    with right:
        with st.container(border=True):
            st.markdown("**Top booking origins**")
            st.altair_chart(
                ui.categorical_chart(
                    analytics.category_counts(training, "booking_origin", 10),
                    "Category",
                    "Bookings",
                    "Bookings",
                ),
                width="stretch",
            )

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.markdown("**Top routes**")
            st.altair_chart(
                ui.categorical_chart(
                    analytics.category_counts(training, "route", 10),
                    "Category",
                    "Bookings",
                    "Bookings",
                ),
                width="stretch",
            )
    with right:
        with st.container(border=True):
            st.markdown("**Trip type**")
            st.altair_chart(
                ui.categorical_chart(
                    analytics.category_counts(training, "trip_type"),
                    "Category",
                    "Bookings",
                    "Bookings",
                ),
                width="stretch",
            )

    with st.container(border=True):
        st.markdown("**Preference rates**")
        st.altair_chart(
            ui.categorical_chart(
                analytics.preference_rates(training),
                "Preference",
                "Share",
                "Share of bookings",
            ),
            width="stretch",
        )

    feature = st.segmented_control(
        "Feature distribution",
        MODEL_NUMERIC_COLUMNS,
        default=MODEL_NUMERIC_COLUMNS[0],
        key="insights_feature",
    )
    if feature is None:
        feature = MODEL_NUMERIC_COLUMNS[0]
    with st.container(border=True):
        st.markdown(f"**Distribution · {feature.replace('_', ' ').title()}**")
        st.altair_chart(
            ui.distribution_chart(training, feature, TARGET_COLUMN),
            width="stretch",
        )
        st.caption("Bars show booking counts split by completed versus not completed.")

    with st.container(border=True):
        st.markdown("**Targeting impact**")
        st.altair_chart(ui.cumulative_gains_chart(gains), width="stretch")
        simulation = metadata["business_simulation"]
        st.caption(
            f"Targeting the top {simulation['target_fraction']:.0%} of test "
            f"customers captures {simulation['captured_bookers_fraction']:.1%} "
            f"of actual bookers — a {simulation['lift']:.2f}× lift over random "
            "targeting. The diagonal is the no-model baseline."
        )

    st.caption(
        "Correlation is not causation. The model ranks booking propensity; it "
        "does not prove that changing a feature will change a customer's behaviour."
    )
