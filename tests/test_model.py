import numpy as np
import pytest
from PIL import Image

from src.model import build_cnn, build_mobilenetv2, compile_model, count_parameters
from src.predict import (InvalidImageError, ModelLoadError, ModelNotFoundError, load_trained_model, predict_image, to_pil)


def test_output_shape_and_probability_range(small_model):
    x = np.random.default_rng(0).uniform(0, 255, (5, 32, 32, 3)).astype("float32")
    p = np.asarray(small_model(x, training=False))
    assert small_model.output_shape == (None, 1) and p.shape == (5, 1)
    assert np.all((p >= 0) & (p <= 1)) and np.all(np.isfinite(p))


def test_default_cnn_is_lightweight():
    model = build_cnn()
    params = count_parameters(model)
    assert params["total"] < 500_000 and params["trainable"] > 0


def test_invalid_image_size_rejected():
    with pytest.raises(ValueError):
        build_cnn(image_size=8)


def test_compile_runs_one_step(small_model):
    model = compile_model(build_cnn(32, (4, 8), 1), 1e-3)
    x = np.random.default_rng(1).uniform(0, 255, (8, 32, 32, 3)).astype("float32")
    y = np.array([0, 1] * 4, dtype="float32")
    hist = model.fit(x, y, epochs=1, verbose=0)
    assert np.isfinite(hist.history["loss"][0])


def test_mobilenet_structure_is_flat_without_pretrained_weights():
    model = build_mobilenetv2(image_size=64, weights=None)
    assert model.output_shape == (None, 1)
    assert any(layer.name == "out_relu" for layer in model.layers)  # reachable for Grad-CAM


def test_predict_sample_image(small_model, sample_image_path):
    pred = predict_image(small_model, sample_image_path)
    assert pred.label in ("Parasitized", "Uninfected")
    assert 0 <= pred.probability_parasitized <= 1 and 0.5 <= pred.confidence <= 1


def test_predict_accepts_bytes_and_pil(small_model, sample_image_path):
    pred_a = predict_image(small_model, sample_image_path.read_bytes())
    pred_b = predict_image(small_model, Image.open(sample_image_path))
    assert pred_a.probability_parasitized == pytest.approx(pred_b.probability_parasitized, abs=1e-5)


def test_missing_and_invalid_images(small_model, tmp_path):
    with pytest.raises(InvalidImageError):
        predict_image(small_model, tmp_path / "missing.png")
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(InvalidImageError):
        predict_image(small_model, bad)
    with pytest.raises(InvalidImageError):
        to_pil(b"\x00\x01")


def test_model_save_load_roundtrip_and_errors(small_model, tmp_path, sample_image_path):
    path = tmp_path / "m.keras"
    small_model.save(path)
    loaded = load_trained_model(path)
    assert predict_image(loaded, sample_image_path).probability_parasitized == pytest.approx(
        predict_image(small_model, sample_image_path).probability_parasitized, abs=1e-5)
    with pytest.raises(ModelNotFoundError):
        load_trained_model(tmp_path / "none.keras")
    corrupt = tmp_path / "corrupt.keras"
    corrupt.write_bytes(b"corrupt")
    with pytest.raises(ModelLoadError):
        load_trained_model(corrupt)


def test_load_rejects_non_keras_files(tmp_path):
    # The app's "Model file" box takes any path; only native .keras files (loaded in Keras safe mode) are accepted.
    for name in ("model.h5", "model.pkl", "notes.txt"):
        f = tmp_path / name
        f.write_bytes(b"x")
        with pytest.raises(ModelLoadError, match=r"\.keras"):
            load_trained_model(f)


def test_oversized_upload_rejected_before_decoding():
    # A 10 MB PNG can decode to hundreds of megapixels; uploads above 4096 px a side are refused.
    import io

    buf = io.BytesIO()
    Image.new("RGB", (5000, 8), "white").save(buf, format="PNG")
    with pytest.raises(InvalidImageError, match="too large"):
        to_pil(buf.getvalue())
    assert to_pil(Image.new("RGB", (400, 380))).size == (400, 380)   # normal cell sizes still work
