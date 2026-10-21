"""HTML building blocks for the Streamlit app ("bench sheet" design).

Every function returns an HTML string for ``st.markdown(..., unsafe_allow_html=True)``. Styling lives in
assets/ui/tokens.css (design tokens) and assets/ui/app.css (components); nothing here hardcodes colours.
User-provided text (file names) is escaped before it is placed in HTML.
"""
from __future__ import annotations

import base64
import html
import io
from pathlib import Path

import numpy as np
from PIL import Image

UI_DIR = Path(__file__).resolve().parents[1] / "assets" / "ui"


def css() -> str:
    """Tokens + component styles as one <style> block."""
    parts = [(UI_DIR / name).read_text(encoding="utf-8") for name in ("tokens.css", "app.css")]
    return "<style>\n" + "\n".join(parts) + "\n</style>"


def data_uri(image) -> str:
    """PNG data URI from raw bytes, a PIL image or an RGB uint8 array."""
    if isinstance(image, (bytes, bytearray)):
        raw = bytes(image)
    else:
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image, dtype=np.uint8))
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        raw = buf.getvalue()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def header() -> str:
    return (
        '<header class="bs-header"><h1>Malaria cell reader</h1>'
        "<p>Checks a microscope image of one red blood cell for malaria parasites and shows which part of the cell "
        "drove the answer.</p></header>"
    )


def plate(src: str | None, alt: str, settle: bool = False) -> str:
    """Square dark microscope field with the image contained inside."""
    cls = "bs-plate settle" if settle else "bs-plate"
    inner = f'<img src="{src}" alt="{html.escape(alt)}">' if src else ""
    return f'<div class="{cls}">{inner}</div>'


def specimen(src: str | None, name: str | None, size: tuple[int, int] | None, empty_text: str = "No cell selected") -> str:
    if not src:
        return (f'<div class="bs-plate bs-plate-empty"><p>{html.escape(empty_text)}</p></div>'
                '<p class="bs-caption">&nbsp;</p>')
    w, h = size or (0, 0)
    return (plate(src, f"Selected cell: {name}", settle=True)
            + f'<p class="bs-caption"><b>{html.escape(name or "")}</b>, {w} &times; {h} px</p>')


def verdict(label: str, prob: float, threshold: float, clamped: bool) -> str:
    positive = label == "Parasitized"
    side = "at or above" if positive else "below"
    note = " (the lowest allowed cut-off)" if clamped and threshold <= 0.05 else (
        " (the highest allowed cut-off)" if clamped else "")
    return (
        f'<div class="bs-verdict{" positive" if positive else ""}">'
        f'<p class="bs-call">{label}</p>'
        f'<p class="bs-explain"><b>{prob:.1%}</b> chance of infection, {side} the threshold of {threshold:.2f}{note}.</p>'
        "</div>"
    )


def scale_head(threshold: float) -> str:
    return f'<div class="bs-scale-head" aria-hidden="true"><span>Decision threshold</span><b>{threshold:.2f}</b></div>'


def scale(prob: float | None, threshold: float, positive: bool) -> str:
    """Probability bar with the threshold marked. The Streamlit slider that follows is pulled up onto this bar."""
    fill = f'<div class="bs-prob" style="width:{prob * 100:.1f}%"></div>' if prob is not None else ""
    label = (f'aria-label="Probability of infection {prob:.1%}; threshold {threshold:.2f}"' if prob is not None
             else 'aria-label="No reading yet"')
    return (scale_head(threshold)
            + f'<div class="bs-scale{" positive" if positive else ""}" role="img" {label}>'
            f'<div class="bs-track">{fill}<div class="bs-mark" style="left:{threshold * 100:.1f}%"></div></div></div>')


def ticks() -> str:
    return ('<div class="bs-ticks" aria-hidden="true"><span style="left:0">0</span><span style="left:25%">0.25</span>'
            '<span style="left:50%">0.50</span><span style="left:75%">0.75</span><span style="left:100%">1</span></div>')


def truth(known: str, label: str) -> str:
    if known == label:
        return f'<p class="bs-truth">Known label for this cell: <b>{known}</b>. The model agrees.</p>'
    return (f'<p class="bs-truth miss">Known label for this cell: <b>{known}</b>. '
            "<b>The model is wrong here at this threshold.</b> Try moving the threshold.</p>")


def empty_reading() -> str:
    return ('<div class="bs-verdict"><p class="bs-call bs-muted">No reading yet</p>'
            '<p class="bs-explain">Pick one of the six test cells above, or upload your own image of a single cell.</p></div>')


def cams(original, heat, overlay, label: str, flat: bool) -> str:
    note = (f"The map is empty: the last layer found no evidence for “{label}”."
            if flat else f"Warm areas pushed the model toward “{label}”. "
            "This shows what influenced the model, not proof that it is right.")
    figs = "".join(
        f'<figure>{plate(data_uri(img), alt)}<figcaption><b>{title}</b> <span>{sub}</span></figcaption></figure>'
        for img, title, sub, alt in ((original, "Cell", "as the model sees it", "Cell"),
                                     (heat, "Heat map", "Grad-CAM", "Grad-CAM heat map"),
                                     (overlay, "Overlay", "heat on the cell", "Heat map over the cell")))
    return (f'<div class="bs-cams"><div class="bs-h2" role="heading" aria-level="2">Where the model looked</div><p class="bs-note">{note}</p>'
            f'<div class="bs-cam-row">{figs}</div></div>')


def skeleton() -> str:
    """Layout-shaped placeholder while the model loads (no spinner)."""
    return ('<div class="bs-skeleton" aria-busy="true" aria-label="Loading the model">'
            '<div class="bs-sk-plate"></div><div class="bs-sk-lines"><span style="width:55%"></span>'
            '<span style="width:80%"></span><span style="width:100%;height:14px"></span><span style="width:70%"></span></div>'
            '<p class="bs-note">Loading the model. This takes a few seconds the first time.</p></div>')


def facts(rows: list[tuple[str, str]]) -> str:
    items = "".join(f"<div><dt>{html.escape(k)}</dt><dd>{html.escape(v)}</dd></div>" for k, v in rows)
    return f'<div class="bs-h2" role="heading" aria-level="2">About the model</div><dl class="bs-facts">{items}</dl>'


def fine_print() -> str:
    return ('<p class="bs-fine">Probabilities are the model\'s own and are not calibrated clinical risk. '
            "Educational prototype from a deep learning lab project by Karmanya Singh, Symbiosis Institute of "
            "Technology, Pune. It is not a diagnostic device.</p>")


def tile_css(samples: list[Path]) -> str:
    """Background image for each test-cell button (keyed containers get the class st-key-<key>)."""
    rules = [f".st-key-cell_{i} button{{background-image:url('{data_uri(p.read_bytes())}');}}"
             for i, p in enumerate(samples, 1)]
    return "<style>" + "\n".join(rules) + "</style>"
