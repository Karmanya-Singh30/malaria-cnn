"""Model definitions: the lightweight CNN (primary) and a MobileNetV2 transfer-learning baseline.

Both models take float32 images in [0, 255] and normalise internally, and both end with
``Dense(1) -> sigmoid`` where the output is P(Parasitized). The pre-sigmoid layer is named
``logits`` (used by Grad-CAM to avoid vanishing gradients when the sigmoid saturates).
"""
from __future__ import annotations

from typing import Any, Sequence

import keras
from keras import layers


def build_cnn(
    image_size: int = 64,
    filters: Sequence[int] = (16, 32, 64, 128),
    convs_per_block: int = 2,
    dropout: float = 0.3,
    l2: float = 1e-4,
) -> keras.Model:
    """Compact CNN: [Conv3x3 - BatchNorm - ReLU] x convs_per_block, MaxPool, repeated per block.

    The last block has no pooling so the final feature map keeps spatial resolution for Grad-CAM.
    Global average pooling replaces a large dense layer, keeping the parameter count small.
    """
    if image_size < 16:
        raise ValueError("image_size must be at least 16.")
    reg = keras.regularizers.l2(l2) if l2 else None
    inputs = keras.Input(shape=(image_size, image_size, 3), name="image")
    x = layers.Rescaling(1.0 / 255.0, name="rescale")(inputs)
    for b, n_filters in enumerate(filters, start=1):
        for c in range(1, convs_per_block + 1):
            is_last = b == len(filters) and c == convs_per_block
            name = "last_conv" if is_last else f"block{b}_conv{c}"
            x = layers.Conv2D(n_filters, 3, padding="same", use_bias=False, kernel_regularizer=reg, name=name)(x)
            x = layers.BatchNormalization(name=f"{name}_bn")(x)
            x = layers.ReLU(name=f"{name}_relu")(x)
        if b < len(filters):
            x = layers.MaxPooling2D(2, name=f"block{b}_pool")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    logits = layers.Dense(1, name="logits")(x)
    outputs = layers.Activation("sigmoid", name="probability")(logits)
    return keras.Model(inputs, outputs, name="lightweight_cnn")


def build_mobilenetv2(
    image_size: int = 64,
    weights: str | None = "imagenet",
    dropout: float = 0.3,
    trainable_base: bool = False,
) -> keras.Model:
    """MobileNetV2 baseline built as a *flat* graph (so Grad-CAM can reach its last conv layer)."""
    inputs = keras.Input(shape=(image_size, image_size, 3), name="image")
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="rescale")(inputs)  # MobileNetV2 expects [-1, 1]
    base = keras.applications.MobileNetV2(include_top=False, weights=weights, input_tensor=x)
    for layer in base.layers:
        layer.trainable = trainable_base
    x = layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = layers.Dropout(dropout, name="dropout")(x)
    logits = layers.Dense(1, name="logits")(x)
    outputs = layers.Activation("sigmoid", name="probability")(logits)
    return keras.Model(inputs, outputs, name="mobilenetv2_baseline")


def build_model(cfg: dict[str, Any]) -> keras.Model:
    m, image_size = cfg["model"], cfg["data"]["image_size"]
    if m["name"] == "cnn":
        return build_cnn(image_size, m["filters"], m["convs_per_block"], m["dropout"], m["l2"])
    if m["name"] == "mobilenetv2":
        weights = None if str(m["mobilenet_weights"]).lower() == "none" else m["mobilenet_weights"]
        return build_mobilenetv2(image_size, weights, m["dropout"], m["mobilenet_trainable_base"])
    raise ValueError(f"Unknown model name: {m['name']!r} (use 'cnn' or 'mobilenetv2')")


def compile_model(model: keras.Model, learning_rate: float) -> keras.Model:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def count_parameters(model: keras.Model) -> dict[str, int]:
    trainable = int(sum(int(keras.ops.prod(w.shape)) for w in model.trainable_weights))
    total = int(model.count_params())
    return {"total": total, "trainable": trainable, "non_trainable": total - trainable}
