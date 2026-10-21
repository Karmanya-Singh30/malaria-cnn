"""Headless UI tests of the Streamlit app (streamlit.testing.AppTest).

They use the real trained model when models/malaria_cnn.keras exists and are skipped otherwise.
Cell numbers follow SAMPLE_ORDER in app.py:
1 parasitized_1, 2 uninfected_1, 3 parasitized_2, 4 uninfected_2, 5 parasitized_hard_case, 6 uninfected_hard_case.
File-upload paths (own image, unreadable file) are not supported by AppTest and are checked in a browser instead.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "malaria_cnn.keras"

pytestmark = pytest.mark.skipif(not MODEL.is_file(), reason="trained model not present")


def _app():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    return at


def _html(at) -> str:
    return "\n".join(m.value for m in at.markdown)


def _read(cell: int, threshold: float = 0.5) -> str:
    at = _app()
    at.slider(key="threshold").set_value(threshold).run()
    at.button(key=f"cell_{cell}").click().run()
    assert not at.exception, at.exception
    return _html(at)


@pytest.mark.parametrize("cell,expected", [(1, "Parasitized"), (2, "Uninfected")])
def test_app_classifies_samples(cell, expected):
    html = _read(cell)
    assert f'class="bs-call">{expected}</p>' in html
    assert "Where the model looked" in html
    assert "The model agrees." in html


def test_threshold_changes_call_on_hard_case():
    # recorded test-set probability for this infected cell is 0.496: uninfected at 0.50, parasitized at 0.45
    low = _read(5, 0.5)
    assert 'class="bs-call">Uninfected</p>' in low and "The model is wrong here" in low
    assert 'class="bs-call">Parasitized</p>' in _read(5, 0.45)


def test_threshold_is_clamped_to_allowed_range():
    html = _read(1, 0.0)
    assert "threshold of 0.05 (the lowest allowed cut-off)" in html


def test_selected_tile_is_marked():
    at = _app()
    at.button(key="cell_3").click().run()
    assert at.button(key="cell_3").proto.type == "primary"
    assert at.button(key="cell_1").proto.type == "secondary"


def test_empty_state_without_specimen():
    html = _html(_app())
    assert "No reading yet" in html and "No cell selected" in html


def test_missing_model_shows_recovery_steps():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.session_state["model_path"] = str(ROOT / "models" / "does_not_exist.keras")
    at.run()
    assert not at.exception, at.exception
    html = _html(at)
    assert "The trained model isn't there yet." in html and "RUN_ME.ps1" in html


def test_no_footer_disclaimer():
    # The "educational prototype / not a diagnostic device" footer was removed on purpose; keep it out of the app and web reader.
    from pathlib import Path

    from src import ui

    web = (Path(__file__).resolve().parents[1] / "web" / "malaria-cell-reader.html").read_text(encoding="utf-8")
    for text in (ui.fine_print(), web):
        assert "Educational prototype" not in text and "diagnostic device" not in text
