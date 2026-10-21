"""Headless UI test of the Streamlit app (streamlit.testing.AppTest).

Uses the real trained model when models/malaria_cnn.keras exists; skipped otherwise.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "malaria_cnn.keras"
SAMPLES = ROOT / "assets" / "samples"

pytestmark = pytest.mark.skipif(not MODEL.is_file(), reason="trained model not present")


def _run_sample(name: str, threshold: float = 0.5):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    at.sidebar.slider[0].set_value(threshold).run()
    at.selectbox[0].select(name).run()
    at.button[0].click().run()
    assert not at.exception, at.exception
    return "\n".join(m.value for m in at.markdown)


@pytest.mark.parametrize("name,expected", [("parasitized_1.png", "Parasitized"), ("uninfected_1.png", "Uninfected")])
def test_app_classifies_samples(name, expected):
    html = _run_sample(name)
    assert f">{expected}</span>" in html
    assert "Where the model looked" in html


def test_threshold_changes_call_on_hard_case():
    # recorded test-set probability for this cell is 0.496: uninfected at 0.5, parasitized at 0.45
    assert ">Uninfected</span>" in _run_sample("parasitized_hard_case.png", 0.5)
    assert ">Parasitized</span>" in _run_sample("parasitized_hard_case.png", 0.45)
