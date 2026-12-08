from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_app_renders_all_tabs():
    app = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "main.py",
        default_timeout=120,
    ).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Predict", "Batch", "Insights", "About"]
    assert len(app.metric) > 0


def test_predict_example_submits_and_renders_result():
    app = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "main.py",
        default_timeout=120,
    ).run()
    app.button(key="predict_load_likely").click().run()
    app.form_submit_button(key="predict_submit").click().run()
    assert not app.exception
    assert not app.error
    labels = {metric.label for metric in app.metric}
    assert "Predicted outcome" in labels
    assert "Booking probability" in labels


def test_batch_example_scores_rows():
    app = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "main.py",
        default_timeout=120,
    ).run()
    app.segmented_control(key="batch_source").set_value("Example data").run()
    assert not app.exception
    assert not app.error
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics.get("Rows scored") == "25"
    assert any(button.key == "batch_download" for button in app.download_button)
