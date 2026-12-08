"""About and model-card view."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from booking_predictor.schema import get_feature_definitions


def _feature_table() -> pd.DataFrame:
    rows = []
    for column, metadata in get_feature_definitions().items():
        rows.append(
            {
                "Feature": column.replace("_", " ").title(),
                "Description": metadata["description"],
                "Type": f"{metadata['data_type']} · {metadata['specific_type']}",
                "Used by model": metadata["used_by_model"],
            }
        )
    return pd.DataFrame(rows)


def render_about_tab(
    training: pd.DataFrame,
    test_raw: pd.DataFrame,
    metadata: dict,
) -> None:
    st.markdown(
        "British Airways wants to identify customers who are likely to complete "
        "a booking before they finish their travel decisions. This app ranks "
        "enquiries by calibrated booking propensity, scores batches, and shows "
        "what drives the model."
    )

    model_info = metadata["model"]
    test_metrics = metadata["metrics"]["test"]

    with st.container(horizontal=True):
        st.metric("Model", model_info["name"], border=True)
        st.metric("ROC-AUC", f"{test_metrics['roc_auc']:.3f}", border=True)
        st.metric("Recall", f"{test_metrics['recall']:.1%}", border=True)
        st.metric("Operating threshold", f"{model_info['threshold']:.0%}", border=True)

    with st.container(border=True):
        st.markdown("**Model card**")
        st.markdown(
            f"- **Algorithm** · {model_info['name']} (binary classification)\n"
            f"- **Calibration** · {model_info['calibration_method']} on the validation split\n"
            f"- **Threshold rule** · {model_info['threshold_rule']}\n"
            f"- **Features** · {len(model_info['feature_columns'])} encoded features\n"
            f"- **Training rows** · {len(training):,} raw; "
            f"{metadata['split']['post_filter_counts']['train']:,} after outlier filtering\n"
            f"- **Test rows** · {len(test_raw):,}\n"
            f"- **Artifact** · `models/booking_model.joblib`\n"
            f"- **Metadata** · `models/model_metadata.json`"
        )

    st.subheader("Data dictionary")
    st.caption(
        "The target is `booking_complete`. `flight_hour`, `flight_day`, and the "
        "derived airport columns are explored in the notebook but are not used by "
        "the deployed model."
    )
    st.dataframe(
        _feature_table(),
        hide_index=True,
        column_config={
            "Description": st.column_config.TextColumn(width="large"),
            "Used by model": st.column_config.TextColumn(width="small"),
        },
    )

    with st.expander("Training data preview"):
        st.dataframe(training.head(10), hide_index=True)

    st.subheader("Limitations")
    st.markdown(
        f"- The held-out test ROC-AUC is **{test_metrics['roc_auc']:.3f}**, not the "
        "0.95 figure from the stale README. The dataset has limited signal.\n"
        "- Calibration and the operating threshold were selected on the validation "
        "split; the test split is the only fully held-out estimate.\n"
        "- The model is trained on historical observational data. It supports "
        "prioritisation, not causal claims about individual features.\n"
        "- Scores should not be used for pricing, eligibility, or other high-stakes "
        "decisions without human review and a fairness assessment.\n"
        "- Retrain when the booking rate, route mix, pricing, or seasonality shifts.\n"
        f"- The target is imbalanced: {test_metrics['base_rate']:.1%} of test "
        "bookings completed."
    )

    st.subheader("Author")
    st.markdown(
        "Developed by **Muhammad Cikal Merdeka** · Data Analyst / Data Scientist\n\n"
        "[Email](mailto:mcikalmerdeka@gmail.com) · "
        "[GitHub](https://github.com/mcikalmerdeka) · "
        "[LinkedIn](https://www.linkedin.com/in/mcikalmerdeka)"
    )

    st.caption(
        "Light and dark themes are available from the app menu "
        "(⋮ → Settings → Theme)."
    )
