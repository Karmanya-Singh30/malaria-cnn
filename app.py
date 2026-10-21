"""Streamlit demo:  streamlit run app.py   (or double-click START_APP.bat)

Loads the saved trained model and runs real inference + Grad-CAM. No hard-coded or random predictions.
Design: "bench sheet" - choose a cell, see it on a dark microscope field, read the call off one probability scale.
Markup helpers live in src/ui.py; styles in assets/ui/ (tokens.css, app.css); theme and font in .streamlit/config.toml.
"""
from __future__ import annotations

import html
import json
import os
import traceback
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import streamlit as st

from config import default_run_name, load_config, model_path
from src import ui

ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = ROOT / "assets" / "samples"
# Order shown to the user; the ground truth comes from the file name (see assets/samples/README.md).
SAMPLE_ORDER = ["parasitized_1.png", "uninfected_1.png", "parasitized_2.png", "uninfected_2.png",
                "parasitized_hard_case.png", "uninfected_hard_case.png"]
MIN_T, MAX_T = 0.05, 0.95

st.set_page_config(page_title="Malaria cell reader", page_icon="🔬", layout="wide", initial_sidebar_state="collapsed")
st.markdown(ui.css(), unsafe_allow_html=True)

samples = [SAMPLE_DIR / n for n in SAMPLE_ORDER if (SAMPLE_DIR / n).is_file()]
if samples:
    st.markdown(ui.tile_css(samples), unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("source", None)      # None | ("sample", index) | ("upload",)
ss.setdefault("upload_key", 0)
ss.setdefault("threshold", 0.5)


def pick_sample(i: int) -> None:
    ss["source"] = ("sample", i)
    ss["upload_key"] += 1           # clears an uploaded file


def uploaded() -> None:
    ss["source"] = ("upload",)


# ------------------------------------------------------------------ header + source row
st.markdown(ui.header(), unsafe_allow_html=True)

source = st.container(key="source")
src_left, src_right = source.columns([3, 2], gap="large", vertical_alignment="bottom")
with src_left:
    st.markdown('<div class="bs-source-head"><div class="bs-h2" role="heading" aria-level="2">Test cells</div>'
                '<p class="bs-note">Six Giemsa-stained cells from patients the model never saw during training.</p></div>',
                unsafe_allow_html=True)
    with st.container(key="tiles"):
        cols = st.columns(len(samples) or 1, gap="small")
        for i, (col, _) in enumerate(zip(cols, samples), 1):
            with col:
                selected = ss["source"] == ("sample", i)
                st.button(f"Test cell {i}", key=f"cell_{i}", type="primary" if selected else "secondary",
                          on_click=pick_sample, args=(i,), use_container_width=True)
    st.markdown('<div class="bs-tile-nums" aria-hidden="true">' + "".join(f"<span>{i}</span>" for i in range(1, len(samples) + 1))
                + "</div>", unsafe_allow_html=True)
with src_right:
    upload = st.file_uploader("Or upload your own image", type=["png", "jpg", "jpeg"],
                              key=f"upload_{ss['upload_key']}", on_change=uploaded,
                              help="A PNG or JPG of one red blood cell, up to 10 MB. It is read on this computer and not sent anywhere.")

# ------------------------------------------------------------------ model (skeleton while loading)
cfg = load_config()
default_model = model_path(cfg, os.environ.get("MALARIA_RUN_NAME", default_run_name("cnn")))
ss.setdefault("model_path", str(default_model))
model_file = Path(ss["model_path"] or default_model)


@st.cache_resource(show_spinner=False)
def get_model(path: str, mtime: float):
    from src.predict import load_trained_model

    return load_trained_model(path)


@st.cache_data(show_spinner=False)
def test_metrics() -> dict | None:
    f = ROOT / "outputs" / "reports" / f"{default_run_name('cnn')}_test_metrics.json"
    try:
        return json.loads(f.read_text(encoding="utf-8"))["test_metrics"]
    except (OSError, KeyError, ValueError):
        return None


def show_error(title: str, step: str, details: str | None = None) -> None:
    st.markdown(f'<div class="bs-error" role="alert"><b>{html.escape(title, quote=False)}</b><p>{html.escape(step, quote=False)}</p></div>',
                unsafe_allow_html=True)
    if details:
        with st.expander("Error details for support"):
            st.code(details, language=None)   # the code block has a copy button


model = None
loading = st.empty()
if not model_file.is_file():
    show_error("The trained model isn't there yet.",
               f"Expected it at {model_file}. Run RUN_ME.ps1 (or python run_all.py) to train it, then reload this page. "
               "If it is somewhere else, set the path under Model file below.")
else:
    loading.markdown(ui.skeleton(), unsafe_allow_html=True)
    try:
        model = get_model(str(model_file), model_file.stat().st_mtime)
    except Exception:  # noqa: BLE001 - shown to the user with details behind an expander
        show_error("The model file couldn't be loaded.",
                   "Check that it is a .keras file trained with this project and that the packages match requirements.txt, "
                   "then reload this page.", traceback.format_exc(limit=3))
    loading.empty()

from src.gradcam import GradCAMError, explain_image  # noqa: E402
from src.predict import InvalidImageError, model_image_size, to_pil  # noqa: E402

# ------------------------------------------------------------------ resolve the selected image
name, raw, known = None, None, None
if ss["source"] == ("upload",) and upload is not None:
    name, raw = upload.name, upload.getvalue()
elif ss["source"] and ss["source"][0] == "sample" and samples:
    i = ss["source"][1]
    p = samples[i - 1]
    name, raw = f"Test cell {i}", p.read_bytes()
    known = "Parasitized" if p.name.startswith("parasitized") else "Uninfected"

image, image_error = None, False
if raw is not None:
    try:
        image = to_pil(raw)
    except InvalidImageError:
        image_error = True


@st.cache_data(show_spinner=False, max_entries=64)
def read_cell(_model, model_key: str, data: bytes, threshold: float):
    return explain_image(_model, to_pil(data), threshold=threshold)


# ------------------------------------------------------------------ bench: specimen | reading
left, right = st.container(key="bench").columns([5, 7], gap="large")
with left:
    src = ui.data_uri(image.convert("RGB")) if image is not None else None
    st.markdown(ui.specimen(src, name, image.size if image is not None else None,
                            empty_text="Couldn't read this file" if image_error else "No cell selected"), unsafe_allow_html=True)

with right:
    raw_t = float(ss["threshold"])
    threshold = min(MAX_T, max(MIN_T, raw_t))
    clamped = threshold != raw_t
    explanation = None
    if image is not None and model is not None:
        try:
            explanation = read_cell(model, f"{model_file}:{model_file.stat().st_mtime}", raw, threshold)
        except (GradCAMError, InvalidImageError, RuntimeError, ValueError):
            show_error("The model couldn't read this image.", "Try another image of a single cell.",
                       traceback.format_exc(limit=3))

    if explanation is None:
        if image_error:
            show_error("This file couldn't be read as an image.",
                       f"{name} isn't a PNG or JPG the app can open. Choose a PNG or JPG of a single cell, or pick a test cell above.")
        elif model is not None:
            st.markdown(ui.empty_reading(), unsafe_allow_html=True)
        st.markdown(ui.scale(None, threshold, False), unsafe_allow_html=True)
    else:
        res = explanation["result"]
        label = "Parasitized" if res.predicted_class == 1 else "Uninfected"
        p_inf = float(res.probability_parasitized)
        st.markdown(ui.verdict(label, p_inf, threshold, clamped) + ui.scale(p_inf, threshold, label == "Parasitized"),
                    unsafe_allow_html=True)
    st.slider("Decision threshold", 0.0, 1.0, step=0.05, key="threshold", label_visibility="collapsed",
              help="A cell is called parasitized when its probability is at or above this value. "
                   "Lower values catch more infections and raise more false alarms. Allowed range 0.05 to 0.95.")
    st.markdown(ui.ticks(), unsafe_allow_html=True)
    if explanation is not None:
        if known:
            st.markdown(ui.truth(known, label), unsafe_allow_html=True)
        st.markdown(ui.cams(explanation["original"], explanation["heatmap_rgb"], explanation["overlay"], label, res.is_flat),
                    unsafe_allow_html=True)

# ------------------------------------------------------------------ about
st.markdown('<hr class="bs-rule">', unsafe_allow_html=True)
tm = test_metrics()
rows = []
if tm:
    rows += [("Test cells (unseen patients)", f"{tm['n_samples']:,}"), ("Accuracy", f"{tm['accuracy']:.1%}"),
             ("Infected cells found (sensitivity)", f"{tm['recall_sensitivity_parasitized']:.1%}"),
             ("Healthy cells cleared (specificity)", f"{tm['specificity_uninfected']:.1%}"), ("ROC-AUC", f"{tm['roc_auc']:.3f}")]
if model is not None:
    size = model_image_size(model)
    rows += [("Parameters", f"{model.count_params():,}"), ("Input size", f"{size} × {size} pixels"),
             ("Model size on disk", f"{model_file.stat().st_size / 1024:,.0f} KiB")]
if rows:
    st.markdown(ui.facts(rows), unsafe_allow_html=True)

with st.expander("How the network reads a cell"):
    st.markdown(
        """
1. **Convolutions** slide 3×3 filters across the image and respond to edges, stain dots and ring shapes.
2. **Pooling** halves the resolution three times, keeping the strongest responses.
3. **Global average pooling** turns 128 feature maps into 128 numbers, which keeps the model small.
4. **A sigmoid output** converts those numbers into the probability that the cell is parasitized.
5. **Grad-CAM** weights the last feature maps by how much each raised that score, giving the heat map.
   It shows what influenced the model, not proof that it is right.
"""
    )
with st.expander("Model file"):
    st.text_input("Path to the trained model", key="model_path",
                  help="A .keras model trained with this project. The page reloads it when the path changes.")
st.markdown(ui.fine_print(), unsafe_allow_html=True)
