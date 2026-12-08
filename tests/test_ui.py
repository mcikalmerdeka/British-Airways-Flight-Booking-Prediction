import altair as alt
import numpy as np
import pandas as pd

from booking_predictor import ui


def test_fmt_probability_handles_extremes():
    assert ui.fmt_probability(0.99999) == ">99.9%"
    assert ui.fmt_probability(0.00001) == "<0.1%"
    assert ui.fmt_probability(0.42) == "42.0%"


def test_probability_bullet_chart_is_chart():
    chart = ui.probability_bullet_chart(0.32, base_rate=0.15, threshold=0.19)
    assert isinstance(chart, alt.TopLevelMixin)
    assert chart.to_dict()


def test_contribution_and_importance_charts_serialize():
    contributions = pd.DataFrame(
        {
            "feature": ["route", "length_of_stay"],
            "display": ["Route", "Length of stay"],
            "contribution": [0.4, -0.2],
            "direction": ["Increases booking odds", "Decreases booking odds"],
        }
    )
    assert ui.contribution_chart(contributions).to_dict()
    importance = pd.DataFrame({"display": ["Route"], "importance": [0.5]})
    assert ui.importance_chart(importance).to_dict()


def test_threshold_and_gains_charts_serialize():
    table = pd.DataFrame(
        {
            "threshold": [0.1, 0.2, 0.3],
            "precision": [0.2, 0.3, 0.25],
            "recall": [0.8, 0.6, 0.4],
            "f1": [0.32, 0.4, 0.31],
        }
    )
    assert ui.threshold_chart(table, 0.2).to_dict()
    gains = pd.DataFrame(
        {
            "fraction_targeted": [0.0, 0.5, 1.0],
            "fraction_bookers_captured": [0.0, 0.7, 1.0],
            "lift": [1.0, 1.4, 1.0],
        }
    )
    assert ui.cumulative_gains_chart(gains).to_dict()


def test_confusion_chart_serializes():
    chart = ui.confusion_chart(np.array([[100, 20], [30, 10]]))
    assert chart.to_dict()
