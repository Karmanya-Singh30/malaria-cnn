"""Streamlit demo:  streamlit run app.py

Loads the saved trained model and runs real inference + Grad-CAM. No hard-coded or random predictions.
"""
from __future__ import annotations

import base64
import io
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import streamlit as st
from PIL import Image

from config import default_run_name, load_config, model_path

SAMPLE_DIR = Path(__file__).resolve().parent / "assets" / "samples"

st.set_page_config(page_title="Malaria cell classifier", page_icon="🔬", layout="wide")

# --------------------------------------------------------------------------- styling
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700&family=IBM+Plex+Sans:wght@400;500&display=swap');
:root{
  --ink:#1E1536; --muted:#6B6483; --violet:#5B3A9E; --violet-soft:#EFEAF8; --line:#E1DAEE;
  --field:#14102A; --bad:#B3261E; --bad-soft:#FDECEA; --good:#1F7A5A; --good-soft:#E6F4EE;
}
html, body, [class*="css"], .stMarkdown, .stButton, .stFileUploader{font-family:'IBM Plex Sans',system-ui,sans-serif;}
#MainMenu, footer, header[data-testid="stHeader"]{visibility:hidden;height:0;}
.block-container{padding-top:2.2rem; padding-bottom:3rem; max-width:1180px;}
h1.title{font-family:'Bricolage Grotesque',system-ui,sans-serif; font-weight:700; font-size:2.35rem; line-height:1.1;
  letter-spacing:-0.02em; color:var(--ink); margin:0 0 .35rem 0;}
p.subtitle{color:var(--muted); font-size:1.05rem; max-width:62ch; margin:0 0 1.6rem 0;}
h3.section{font-family:'Bricolage Grotesque',system-ui,sans-serif; font-weight:500; font-size:1.25rem; color:var(--ink); margin:1.8rem 0 .2rem 0;}
p.section-note{color:var(--muted); font-size:.95rem; max-width:70ch; margin:0 0 1rem 0;}

/* the microscope field: the one memorable element */
.field{width:100%; max-width:300px; aspect-ratio:1/1; margin:.4rem auto 1rem auto; border-radius:50%;
  background:var(--field); overflow:hidden; box-shadow:0 0 0 5px #FFFFFF, 0 0 0 7px var(--ink), 0 14px 30px rgba(30,21,54,.18);}
.field img{width:100%; height:100%; object-fit:contain; display:block;}
.field-caption{text-align:center; color:var(--muted); font-size:.9rem; margin-bottom:.4rem;}

.panel{background:#FFFFFF; border:1px solid var(--line); border-radius:14px; padding:1.4rem 1.5rem;}
.verdict{display:flex; align-items:center; gap:.7rem; margin:.1rem 0 .15rem 0;}
.dot{width:.9rem; height:.9rem; border-radius:50%; flex:none;}
.verdict-text{font-family:'Bricolage Grotesque',system-ui,sans-serif; font-weight:700; font-size:2.1rem; letter-spacing:-0.02em;}
.verdict-sub{color:var(--muted); margin:0 0 1.2rem 0;}
.meter{position:relative; height:12px; border-radius:6px; background:var(--violet-soft); margin:1.4rem 0 .4rem 0;}
.meter .fill{position:absolute; left:0; top:0; bottom:0; border-radius:6px;}
.meter .tick{position:absolute; top:-6px; bottom:-6px; width:2px; background:var(--ink);}
.meter-scale{display:flex; justify-content:space-between; color:var(--muted); font-size:.82rem;}
.tick-note{color:var(--muted); font-size:.82rem; margin-top:.2rem;}
.stats{display:grid; grid-template-columns:repeat(3,1fr); gap:1rem; margin-top:1.4rem; padding-top:1.1rem; border-top:1px solid var(--line);}
.stat-value{font-family:'Bricolage Grotesque',system-ui,sans-serif; font-weight:500; font-size:1.5rem; color:var(--ink);}
.stat-label{color:var(--muted); font-size:.85rem;}
.empty{color:var(--muted); padding:2.2rem 0.4rem; text-align:left;}
.empty b{color:var(--ink); font-family:'Bricolage Grotesque',system-ui,sans-serif; font-size:1.25rem; font-weight:500; display:block; margin-bottom:.4rem;}
.cam-caption{text-align:center; color:var(--ink); font-weight:500; margin-top:.2rem;}
.cam-sub{text-align:center; color:var(--muted); font-size:.85rem;}
div.stButton > button{background:var(--violet); color:#fff; border:0; border-radius:10px; padding:.65rem 1.4rem; font-weight:500;}
div.stButton > button:hover{background:#4A2D86; color:#fff;}
div.stButton > button:focus-visible{outline:3px solid #B9A5E6; outline-offset:2px;}
@media (max-width: 720px){ .stats{grid-template-columns:1fr;} h1.title{font-size:1.8rem;} }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def to_data_uri(array: np.ndarray) -> str:
    """Encode an RGB uint8 array as a PNG data URI for inline HTML."""
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def field_html(array: np.ndarray, alt: str) -> str:
    return f'<div class="field"><img src="{to_data_uri(array)}" alt="{alt}"></div>'


# ----------------------------------------------------------------------------- header
st.markdown('<h1 class="title">Malaria parasite detection from a single blood cell</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Upload a microscope image of one red blood cell. A small convolutional neural network '
    "classifies it as parasitized or uninfected, and Grad-CAM highlights the regions that influenced its decision.</p>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------- sidebar
cfg = load_config()
default_path = model_path(cfg, os.environ.get("MALARIA_RUN_NAME", default_run_name("cnn")))
with st.sidebar:
    st.markdown("### Settings")
    path_str = st.text_input("Trained model file", str(default_path))
    threshold = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.05,
                          help="A cell is called parasitized when its infection probability is at or above this value. "
                               "Lower values catch more infections but raise false alarms.")

with st.expander("How the network works"):
    st.markdown(
        """
1. **Convolution layers** slide small 3x3 filters over the image and respond to local patterns such as edges, stain blobs and ring shapes.
2. **Batch normalisation and ReLU** stabilise training and add non-linearity.
3. **Max pooling** halves the resolution and keeps the strongest responses.
4. **Global average pooling** reduces each final feature map to one number, which keeps the model small.
5. **A sigmoid output** turns those numbers into the probability that the cell is parasitized.
6. **Grad-CAM** uses gradients flowing into the last convolutional layer to show which regions influenced the prediction.
   It shows what influenced the model, not what is biologically correct.
"""
    )

model_file = Path(path_str)
if not model_file.is_file():
    st.error(f"No trained model found at `{model_file}`.")
    st.markdown("Train a model first (see the README), then reload this page:")
    st.code("powershell -ExecutionPolicy Bypass -File .\\RUN_ME.ps1\n# or: python -m src.train --data-dir data/cell_images", language="bash")
    st.stop()


@st.cache_resource(show_spinner="Loading model...")
def get_model(path: str, mtime: float):
    from src.predict import load_trained_model

    return load_trained_model(path)


try:
    model = get_model(str(model_file), model_file.stat().st_mtime)
except Exception as exc:  # noqa: BLE001 - shown to the user
    st.error(f"The model file could not be loaded: {exc}")
    st.markdown("Check that the file is a `.keras` model trained with this project and that the installed TensorFlow/Keras versions match `requirements.txt`.")
    st.stop()

with st.sidebar:
    try:
        from src.predict import model_image_size

        st.markdown(
            f"**Model facts**  \nInput: {model_image_size(model)} x {model_image_size(model)} RGB  \n"
            f"Parameters: {model.count_params():,}  \nFile size: {model_file.stat().st_size / 1024:.0f} KiB"
        )
    except Exception:  # noqa: BLE001 - facts are optional
        pass

from src.gradcam import GradCAMError, explain_image  # noqa: E402
from src.predict import InvalidImageError, to_pil  # noqa: E402

# ------------------------------------------------------------------------ main layout
left, right = st.columns([5, 6], gap="large")

with left:
    upload = st.file_uploader("Cell image (PNG, JPG or JPEG)", type=["png", "jpg", "jpeg"])
    samples = sorted(SAMPLE_DIR.glob("*.png")) if SAMPLE_DIR.is_dir() else []
    sample_choice = None
    if upload is None and samples:
        names = ["(none)"] + [p.name for p in samples]
        picked = st.selectbox("...or try a sample cell from the held-out test set", names)
        if picked != "(none)":
            sample_choice = SAMPLE_DIR / picked
    image, image_name, image_bytes = None, None, None
    if upload is not None:
        image_name, image_bytes = upload.name, upload.getvalue()
    elif sample_choice is not None:
        image_name, image_bytes = sample_choice.name, sample_choice.read_bytes()
    if image_bytes is not None:
        try:
            image = to_pil(image_bytes)
        except InvalidImageError as exc:
            st.error(f"{exc} Choose a different PNG, JPG or JPEG file.")
    file_key = f"{image_name}:{len(image_bytes) if image_bytes else 0}"
    if image is not None:
        if st.button("Analyse cell", type="primary"):
            st.session_state["analysed"] = file_key
        st.markdown(field_html(np.asarray(image.convert("RGB")), "Selected cell"), unsafe_allow_html=True)
        st.markdown(f'<div class="field-caption">{image_name}</div>', unsafe_allow_html=True)

with right:
    explanation = None
    if image is not None and st.session_state.get("analysed") == file_key:
        try:
            with st.spinner("Running the model and Grad-CAM..."):
                explanation = explain_image(model, image, threshold=threshold)
        except (GradCAMError, InvalidImageError, RuntimeError) as exc:
            st.error(f"The analysis failed: {exc}")

    if explanation is None:
        hint = "Upload a cell image (or pick a sample) on the left, then choose Analyse cell." if image is None else "Choose Analyse cell to run the model."
        st.markdown(f'<div class="panel"><div class="empty"><b>No result yet</b>{hint}</div></div>', unsafe_allow_html=True)
    else:
        res = explanation["result"]
        infected = res.predicted_class == 1
        p_inf = float(res.probability_parasitized)
        confidence = p_inf if infected else 1.0 - p_inf
        colour, label = ("var(--bad)", "Parasitized") if infected else ("var(--good)", "Uninfected")
        sub = (f"The model puts the chance of infection at {p_inf:.1%}, above your threshold of {threshold:.0%}."
               if infected else
               f"The model puts the chance of infection at {p_inf:.1%}, below your threshold of {threshold:.0%}.")
        st.markdown(
            f"""
<div class="panel">
  <div class="verdict"><span class="dot" style="background:{colour}"></span><span class="verdict-text" style="color:{colour}">{label}</span></div>
  <p class="verdict-sub">{sub}</p>
  <div class="meter"><div class="fill" style="width:{p_inf * 100:.1f}%; background:{colour}"></div><div class="tick" style="left:{threshold * 100:.1f}%"></div></div>
  <div class="meter-scale"><span>0% uninfected</span><span>100% parasitized</span></div>
  <div class="tick-note">The dark line marks your decision threshold.</div>
  <div class="stats">
    <div><div class="stat-value">{p_inf:.1%}</div><div class="stat-label">Chance of infection</div></div>
    <div><div class="stat-value">{confidence:.1%}</div><div class="stat-label">Confidence in this call</div></div>
    <div><div class="stat-value">{threshold:.0%}</div><div class="stat-label">Decision threshold</div></div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.caption("These are the model's own probabilities, not calibrated clinical risk.")

# ------------------------------------------------------------------------ Grad-CAM
if explanation is not None:
    st.markdown('<h3 class="section">Where the model looked</h3>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-note">Warm colours mark regions that raised the model\'s score for the predicted class. '
        "This shows what influenced the model, not proof that the model is reasoning correctly.</p>",
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3, gap="large")
    for column, key, title, sub in (
        (c1, "original", "Original", "The selected cell"),
        (c2, "heatmap_rgb", "Heat map", "Grad-CAM importance"),
        (c3, "overlay", "Overlay", "Heat map over the cell"),
    ):
        with column:
            st.markdown(field_html(explanation[key], title), unsafe_allow_html=True)
            st.markdown(f'<div class="cam-caption">{title}</div><div class="cam-sub">{sub}</div>', unsafe_allow_html=True)
    if explanation["result"].is_flat:
        st.info("The heat map is empty: the last convolutional layer found no positive evidence for the explained class.")
