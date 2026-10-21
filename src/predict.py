"""Loading a trained model and predicting on a single image."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.data_loader import CLASS_NAMES

logger = logging.getLogger(__name__)

MAX_IMAGE_SIDE = 4096   # dataset cells are under 400 px; this only stops oversized/hostile uploads


class ModelNotFoundError(FileNotFoundError):
    """The trained model file does not exist."""


class ModelLoadError(RuntimeError):
    """The model file exists but could not be deserialised."""


class InvalidImageError(ValueError):
    """The input could not be interpreted as an RGB image."""


@dataclass(frozen=True)
class Prediction:
    label: str                    # "Parasitized" or "Uninfected"
    probability_parasitized: float
    confidence: float             # probability of the *predicted* class
    threshold: float


def load_trained_model(path: str | Path):
    """Load a saved Keras model (inference only) with clear error messages."""
    import keras

    path = Path(path)
    if not path.is_file():
        raise ModelNotFoundError(
            f"Trained model not found: {path}\nTrain one first: python -m src.train --data-dir <dataset folder>"
        )
    if path.suffix.lower() != ".keras":
        # Only the native Keras format is accepted (the app lets the user type a path).
        raise ModelLoadError(f"Not a .keras model file: {path.name}. Choose the .keras file trained with this project.")
    try:
        return keras.saving.load_model(path, compile=False, safe_mode=True)
    except Exception as exc:  # noqa: BLE001 - re-raised with context
        raise ModelLoadError(
            f"Could not load {path}: {exc}\nThe file may be corrupted or saved with an incompatible Keras version "
            "(see requirements.txt). Re-train or restore the file."
        ) from exc


def model_image_size(model) -> int:
    shape = model.input_shape
    return int(shape[1])


def to_pil(source: str | Path | Image.Image | bytes) -> Image.Image:
    """Open a path / bytes-like upload / PIL image as RGB, raising InvalidImageError on failure."""
    try:
        if isinstance(source, Image.Image):
            img = source
        elif isinstance(source, (str, Path)):
            if not Path(source).is_file():
                raise InvalidImageError(f"Image file not found: {source}")
            img = Image.open(source)
        else:
            import io

            img = Image.open(io.BytesIO(source))
        # Checked before decoding (Image.open is lazy), so a small file that expands to a huge image is refused cheaply.
        if max(img.size) > MAX_IMAGE_SIDE:
            raise InvalidImageError(f"Image is too large ({img.size[0]} x {img.size[1]} px); "
                                    f"the limit is {MAX_IMAGE_SIDE} px a side. Use an image of one cell.")
        return img.convert("RGB")
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise InvalidImageError(f"Not a valid image: {exc}") from exc


def pil_to_array(image: Image.Image, image_size: int) -> np.ndarray:
    """Resize exactly like the training/evaluation pipeline -> float32 array in [0, 255], shape (H, W, 3).

    Uses the same operations as ``src.preprocessing._decode_and_resize`` (TensorFlow bilinear resize with
    antialiasing, then rounding to uint8), so the app reproduces the recorded test-set predictions.
    (An earlier version used PIL's bilinear resize, which differed by up to 0.013 in probability.)
    """
    import tensorflow as tf

    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    img = tf.image.resize(arr, (image_size, image_size), method="bilinear", antialias=True)
    img = tf.cast(tf.round(tf.clip_by_value(img, 0.0, 255.0)), tf.uint8)
    return np.asarray(img, dtype=np.float32)


def predict_image(model, source, threshold: float = 0.5) -> Prediction:
    """Predict Parasitized/Uninfected for one image using the trained model."""
    image = to_pil(source)
    x = pil_to_array(image, model_image_size(model))[None, ...]
    prob = float(np.asarray(model(x, training=False)).reshape(-1)[0])
    if not np.isfinite(prob):
        raise RuntimeError("Model produced a non-finite probability.")
    index = int(prob >= threshold)
    return Prediction(
        label=CLASS_NAMES[index],
        probability_parasitized=prob,
        confidence=prob if index == 1 else 1.0 - prob,
        threshold=threshold,
    )
