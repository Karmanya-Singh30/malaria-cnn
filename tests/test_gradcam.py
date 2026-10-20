import numpy as np
import pytest

from src.gradcam import (GradCAMError, explain_image, find_last_conv_layer, make_gradcam_heatmap, overlay_heatmap)
from src.model import build_cnn


def _img(seed=0, size=32):
    return np.random.default_rng(seed).uniform(0, 255, (size, size, 3)).astype("float32")


def test_last_conv_layer_detected(small_model):
    assert find_last_conv_layer(small_model) == "last_conv_relu"


def test_heatmap_is_valid(small_model):
    res = make_gradcam_heatmap(small_model, _img())
    assert res.heatmap.ndim == 2 and res.heatmap.shape == (16, 16)
    assert np.all(np.isfinite(res.heatmap)) and res.heatmap.min() >= 0 and res.heatmap.max() <= 1 + 1e-6
    assert res.predicted_class in (0, 1) and 0 <= res.probability_parasitized <= 1


def test_both_classes_supported(small_model):
    for cls in (0, 1):
        res = make_gradcam_heatmap(small_model, _img(3), class_index=cls)
        assert res.explained_class == cls and np.all(np.isfinite(res.heatmap))


def test_batch_dimension_accepted(small_model):
    assert make_gradcam_heatmap(small_model, _img()[None]).heatmap.shape == (16, 16)


def test_invalid_inputs_raise(small_model):
    with pytest.raises(GradCAMError):
        make_gradcam_heatmap(small_model, np.zeros((10, 10, 3), "float32"))
    bad = _img()
    bad[0, 0, 0] = np.nan
    with pytest.raises(GradCAMError):
        make_gradcam_heatmap(small_model, bad)
    with pytest.raises(GradCAMError):
        make_gradcam_heatmap(small_model, _img(), layer_name="does_not_exist")
    with pytest.raises(GradCAMError):
        make_gradcam_heatmap(small_model, _img(), layer_name="gap")  # not a 4-D feature map
    with pytest.raises(GradCAMError):
        make_gradcam_heatmap(small_model, _img(), class_index=5)


def test_explain_image_outputs_match_original_size(small_model, sample_image_path):
    ex = explain_image(small_model, sample_image_path)
    h, w = ex["original"].shape[:2]
    assert ex["heatmap_rgb"].shape == ex["overlay"].shape == (h, w, 3) and ex["overlay"].dtype == np.uint8
    assert ex["label"] in ("Parasitized", "Uninfected")


def test_overlay_alpha_bounds():
    img = np.full((20, 20, 3), 100, np.uint8)
    hm = np.random.default_rng(0).random((5, 5)).astype("float32")
    assert np.array_equal(overlay_heatmap(img, hm, alpha=0.0), img)


def test_works_on_mobilenet_graph_without_weights():
    model = build_mobilenetv2_small()
    res = make_gradcam_heatmap(model, _img(size=64))
    assert res.layer_name == "out_relu" and np.all(np.isfinite(res.heatmap))


def build_mobilenetv2_small():
    from src.model import build_mobilenetv2
    return build_mobilenetv2(image_size=64, weights=None)
