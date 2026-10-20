"""tf.data input pipeline: decoding, resizing, training-only augmentation, batching, prefetching.

Design decisions
----------------
* Images are decoded as RGB and resized (bilinear, antialiased) to ``image_size`` x ``image_size``.
  Cell crops have varying sizes/aspect ratios; resizing to a square is the simplest consistent choice.
* Pixel values leave the pipeline as float32 in [0, 255]. **Normalisation happens inside the model**
  (Rescaling layer) so training, evaluation, the Streamlit app, Grad-CAM and TFLite all share
  exactly the same preprocessing.
* Augmentation (training only): random horizontal/vertical flips, small rotation, modest zoom and
  brightness change. Stain colour/hue shifts and heavy distortions are deliberately NOT used because
  colour and morphology carry the diagnostic signal.
"""
from __future__ import annotations

from typing import Any

import keras
import numpy as np
import pandas as pd
import tensorflow as tf


def build_augmenter(aug_cfg: dict[str, Any]) -> keras.Sequential:
    layers: list[keras.layers.Layer] = []
    if aug_cfg.get("flip", True):
        layers.append(keras.layers.RandomFlip("horizontal_and_vertical"))
    if aug_cfg.get("rotation_factor", 0) > 0:
        layers.append(keras.layers.RandomRotation(aug_cfg["rotation_factor"], fill_mode="reflect"))
    if aug_cfg.get("zoom_factor", 0) > 0:
        layers.append(keras.layers.RandomZoom(aug_cfg["zoom_factor"], fill_mode="reflect"))
    if aug_cfg.get("brightness_factor", 0) > 0:
        layers.append(keras.layers.RandomBrightness(aug_cfg["brightness_factor"], value_range=(0.0, 255.0)))
    return keras.Sequential(layers, name="augmentation")


def _decode_and_resize(path: tf.Tensor, label: tf.Tensor, image_size: int) -> tuple[tf.Tensor, tf.Tensor]:
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, (image_size, image_size), method="bilinear", antialias=True)
    img = tf.cast(tf.round(tf.clip_by_value(img, 0.0, 255.0)), tf.uint8)  # uint8 keeps the cache small
    return img, tf.cast(label, tf.float32)


def make_dataset(
    df: pd.DataFrame,
    image_size: int,
    batch_size: int,
    training: bool,
    aug_cfg: dict[str, Any] | None = None,
    seed: int = 42,
    cache: bool = True,
) -> tf.data.Dataset:
    """Build a batched, prefetched dataset from a DataFrame with ``path`` and ``label`` columns.

    Augmentation is applied only when ``training`` is True. Validation/test datasets are deterministic.
    """
    if df.empty:
        raise ValueError("Cannot build a dataset from an empty DataFrame.")
    paths = df["path"].astype(str).to_numpy()
    labels = df["label"].astype(np.float32).to_numpy()
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(lambda p, y: _decode_and_resize(p, y, image_size), num_parallel_calls=tf.data.AUTOTUNE)
    if cache:
        ds = ds.cache()
    if training:
        ds = ds.shuffle(min(len(df), 10_000), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=tf.data.AUTOTUNE)
    if training and aug_cfg:
        augmenter = build_augmenter(aug_cfg)
        ds = ds.map(lambda x, y: (augmenter(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)
