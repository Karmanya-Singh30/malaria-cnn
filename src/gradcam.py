"""Grad-CAM (Selvaraju et al., 2017) for binary sigmoid CNNs, implemented with TensorFlow/Keras ops.

For a predicted class, the gradient of that class's score w.r.t. the last convolutional feature maps
is global-average-pooled into one weight per channel; the weighted sum of the maps, passed through
ReLU and normalised to [0, 1], is the heat-map. The class score is the pre-sigmoid logit (positive
class: +logit, negative class: -logit), which avoids vanishing gradients when the sigmoid saturates.

IMPORTANT: a Grad-CAM map shows which regions influenced the model's output. It does not prove the
model is medically correct or that highlighted regions are biologically meaningful.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import keras
import matplotlib
import numpy as np
import tensorflow as tf
from PIL import Image

from src.data_loader import CLASS_NAMES
from src.predict import model_image_size, pil_to_array, to_pil

logger = logging.getLogger(__name__)


class GradCAMError(RuntimeError):
    """Grad-CAM could not be computed (bad layer, missing gradients, invalid input)."""


@dataclass
class GradCAMResult:
    heatmap: np.ndarray           # (h, w) float32 in [0, 1], feature-map resolution
    probability_parasitized: float
    predicted_class: int          # 1 = Parasitized, 0 = Uninfected
    explained_class: int
    layer_name: str
    is_flat: bool                 # True if the map is all zeros (no positive evidence)


def find_last_conv_layer(model: keras.Model) -> str:
    """Name of the last layer that outputs a 4-D (batch, h, w, channels) feature map."""
    for layer in reversed(model.layers):
        try:
            shape = layer.output.shape
        except (AttributeError, RuntimeError):
            continue
        if len(shape) == 4:
            return layer.name
    raise GradCAMError("No convolutional (4-D) layer found in the model.")


def _validate_input(image: np.ndarray, size: int) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.ndim != 4 or arr.shape[0] != 1 or arr.shape[1:3] != (size, size) or arr.shape[3] != 3:
        raise GradCAMError(f"Expected one image of shape ({size}, {size}, 3) or (1, {size}, {size}, 3); got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise GradCAMError("Input image contains NaN or infinite values.")
    return arr


def make_gradcam_heatmap(
    model: keras.Model,
    image: np.ndarray,
    layer_name: str | None = None,
    class_index: int | None = None,
    threshold: float = 0.5,
) -> GradCAMResult:
    """Compute a Grad-CAM heat-map for a preprocessed image (float32, [0, 255], model input size).

    ``class_index=None`` explains the predicted class; pass 0 or 1 to explain a specific class.
    """
    arr = _validate_input(image, model_image_size(model))
    layer_name = layer_name or find_last_conv_layer(model)
    try:
        conv_layer = model.get_layer(layer_name)
    except ValueError as exc:
        raise GradCAMError(f"Layer {layer_name!r} not found in the model.") from exc
    if len(conv_layer.output.shape) != 4:
        raise GradCAMError(f"Layer {layer_name!r} does not output a 4-D feature map.")
    # model.outputs[0] (not model.output): newer Keras versions return model.output as a one-element list for
    # models saved by older versions, which made prob[0, 0] fail with a TypeError.
    prob_tensor = model.outputs[0]
    try:
        score_tensor = model.get_layer("logits").output
    except ValueError:
        score_tensor = prob_tensor  # fall back to the output itself
    inputs = model.inputs[0] if len(model.inputs) == 1 else model.inputs
    grad_model = keras.Model(inputs, [conv_layer.output, score_tensor, prob_tensor])

    x = tf.convert_to_tensor(arr)
    with tf.GradientTape() as tape:
        conv_out, score, prob = grad_model(x, training=False)
        p = float(prob[0, 0])
        predicted = int(p >= threshold)
        target = predicted if class_index is None else int(class_index)
        if target not in (0, 1):
            raise GradCAMError("class_index must be 0 (Uninfected) or 1 (Parasitized).")
        class_score = score[:, 0] if target == 1 else -score[:, 0]
    grads = tape.gradient(class_score, conv_out)
    if grads is None:
        raise GradCAMError("No gradients flowed to the selected layer (is it connected to the output?).")
    weights = tf.reduce_mean(grads, axis=(1, 2))                       # (1, C)
    cam = tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1)[0]
    cam = tf.nn.relu(cam).numpy().astype(np.float32)
    if not np.all(np.isfinite(cam)):
        raise GradCAMError("Grad-CAM produced non-finite values.")
    peak = float(cam.max())
    flat = peak <= 1e-12
    if flat:
        logger.warning("Grad-CAM map is all zeros: no positive evidence for the explained class at layer %s.", layer_name)
    else:
        cam = cam / peak
    return GradCAMResult(cam, p, predicted, target, layer_name, flat)


def heatmap_to_rgb(heatmap: np.ndarray, size: tuple[int, int], cmap: str = "jet") -> np.ndarray:
    """Upsample a [0,1] heat-map to ``size`` = (width, height) and colourise it (uint8 RGB)."""
    hm = Image.fromarray((np.clip(heatmap, 0, 1) * 255).astype(np.uint8)).resize(size, Image.Resampling.BICUBIC)
    hm_arr = np.asarray(hm, dtype=np.float32) / 255.0
    return (matplotlib.colormaps[cmap](hm_arr)[..., :3] * 255).astype(np.uint8)


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend the coloured heat-map onto an RGB uint8 image of any size."""
    h, w = image.shape[:2]
    colored = heatmap_to_rgb(heatmap, (w, h)).astype(np.float32)
    out = (1 - alpha) * image.astype(np.float32) + alpha * colored
    return np.clip(out, 0, 255).astype(np.uint8)


def explain_image(model: keras.Model, source, layer_name: str | None = None, class_index: int | None = None, threshold: float = 0.5, alpha: float = 0.4) -> dict:
    """Full pipeline for one image: preprocess, predict, Grad-CAM, overlay. Returns arrays and metadata."""
    pil = to_pil(source)
    arr = pil_to_array(pil, model_image_size(model))
    result = make_gradcam_heatmap(model, arr, layer_name, class_index, threshold)
    original = np.asarray(pil, dtype=np.uint8)
    return {
        "original": original,
        "heatmap_rgb": heatmap_to_rgb(result.heatmap, (original.shape[1], original.shape[0])),
        "overlay": overlay_heatmap(original, result.heatmap, alpha),
        "result": result,
        "label": CLASS_NAMES[result.predicted_class],
    }


def plot_gradcam_triplet(explanation: dict, title: str | None = None):
    """Matplotlib figure: original | heat-map | overlay."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    for ax, key, name in zip(axes, ("original", "heatmap_rgb", "overlay"), ("Original", "Grad-CAM heat-map", "Overlay")):
        ax.imshow(explanation[key])
        ax.set_title(name, fontsize=10)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig
