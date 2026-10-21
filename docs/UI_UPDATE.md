# UI update: "bench sheet" redesign (21 Oct 2026)

Copy every file in this folder into your `malaria-cnn` project, keeping the same paths, and replace the files that are already there.

| File | What it is |
|---|---|
| `app.py` | Rebuilt Streamlit page: test-cell tiles, upload, specimen, verdict, probability scale with the threshold handle on it, Grad-CAM, model facts. Inference code is unchanged. |
| `src/ui.py` | New. HTML building blocks used by `app.py` (escapes file names). |
| `assets/ui/tokens.css` | New. Colours, type sizes, spacing, motion (light + dark). |
| `assets/ui/app.css` | New. Component styles. |
| `.streamlit/config.toml` | Streamlit theme in the same colours (light + dark), self-hosted font, static file serving, localhost only. |
| `static/atkinson-hyperlegible-next-*.woff2` + licence | Atkinson Hyperlegible Next (Braille Institute, SIL OFL 1.1), so the app looks the same offline and calls no third-party server. |
| `tests/test_app.py` | 7 app tests: classification, threshold flip, threshold clamping, selected tile, empty state, missing model. |

No new Python packages are needed.

## Then check it

```powershell
python -m pytest -q          # expect 38 passed
.\.venv\Scripts\python -m pytest -q
START_APP.bat                # open http://localhost:8501
```

Verified in a cloud copy (not yet on your laptop): 38 tests pass on Streamlit 1.66 / TensorFlow 2.20 (your `.venv`) and on
Streamlit 1.51 (your system Python's version); browser checks at 375, 390, 768 and 1440 px, light and dark, keyboard only,
reduced motion; no horizontal scrolling and no console errors.

The report screenshots (Figs 4-5) still show the earlier design. Retake them after installing if you want them to match.
