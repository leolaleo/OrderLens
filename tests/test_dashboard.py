"""Integration checks run after training."""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (ROOT / "reports/artifacts/model.joblib").exists(), reason="Run training first"
)


def dashboard():
    app = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=45).run()
    assert not app.exception and not app.error
    return app


def test_tabs_and_capacity():
    app = dashboard()
    assert len(app.tabs) == 6
    old = int(app.metric[5].value)
    app.slider[0].set_value(20).run()
    assert not app.exception and int(app.metric[5].value) >= old
    app.selectbox[0].select(app.selectbox[0].options[0]).run()
    assert not app.exception


def test_submit_order():
    app = dashboard()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert any(m.label == "Change in score" for m in app.metric)


def test_saved_metrics_match_queue():
    import pandas as pd

    from src.metrics import summarize, weekly

    report = json.loads((ROOT / "reports/results.json").read_text())
    pred = pd.read_parquet(ROOT / "reports/artifacts/test_predictions.parquet")
    actual = summarize(weekly(pred))
    for key, value in actual.items():
        assert report["test"][report["selected"]][key] == pytest.approx(value)
