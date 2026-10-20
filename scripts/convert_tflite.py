"""Convert a trained Keras model to TensorFlow Lite and evaluate each variant on the real test split.

Variants attempted: float32, dynamic-range int8 weights, float16, and full-integer int8 (calibrated with
training images). Any conversion/evaluation failure is recorded, not hidden.

Usage:  python scripts/convert_tflite.py --run-name malaria_cnn --data-dir data/cell_images
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tensorflow as tf  # noqa: E402

from config import load_config, resolve_path  # noqa: E402
from src import data_loader as dl  # noqa: E402
from src.evaluate import compute_metrics  # noqa: E402
from src.predict import load_trained_model, model_image_size, pil_to_array, to_pil  # noqa: E402
from src.utils import hardware_info, load_json, save_json, setup_logging  # noqa: E402

N_CALIBRATION = 200


def _images(df, size, limit=None):
    for path in (df["path"].iloc[:limit] if limit else df["path"]):
        yield pil_to_array(to_pil(path), size)


def convert(model, variant: str, size: int, calib_df) -> bytes:
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if variant == "dynamic_range_int8":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    elif variant == "float16":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.target_spec.supported_types = [tf.float16]
    elif variant == "full_integer_int8":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = lambda: ([x[None, ...]] for x in _images(calib_df, size, N_CALIBRATION))
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.float32  # keep float I/O so the same preprocessing is used
        conv.inference_output_type = tf.float32
    elif variant != "float32":
        raise ValueError(variant)
    return conv.convert()


def evaluate_tflite(blob: bytes, test_df, size: int, runs: int = 100) -> dict:
    interp = tf.lite.Interpreter(model_content=blob)
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    probs, times = [], []
    for i, img in enumerate(_images(test_df, size)):
        interp.set_tensor(inp["index"], img[None, ...].astype(inp["dtype"]))
        t0 = time.perf_counter()
        interp.invoke()
        dt = (time.perf_counter() - t0) * 1000
        if i < runs:
            times.append(dt)
        probs.append(float(interp.get_tensor(out["index"]).reshape(-1)[0]))
    m = compute_metrics(test_df["label"].to_numpy(), np.array(probs))
    return {"metrics": {k: m[k] for k in ("accuracy", "precision_parasitized", "recall_sensitivity_parasitized", "specificity_uninfected", "f1_parasitized", "roc_auc")}, "latency_median_ms": float(np.median(times)), "latency_runs": len(times)}


def main() -> int:
    setup_logging()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=None)
    p.add_argument("--run-name", default="malaria_cnn")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config, {"data": {"dir": a.data_dir}})
    outputs = resolve_path(cfg["paths"]["outputs_dir"]) / ("smoke" if a.smoke else "")
    run = f"smoke_{a.run_name}" if a.smoke else a.run_name
    info = load_json(outputs / "reports" / f"{run}_run_info.json")
    model = load_trained_model(info["model_path"])
    size = model_image_size(model)
    split_file = info["split"].get("split_file") or info["split"]["reused_split_file"]
    df = dl.load_splits(split_file, cfg["data"]["dir"])
    test_df, calib_df = df[df.split == "test"].reset_index(drop=True), df[df.split == "train"].reset_index(drop=True)
    tfl_dir = resolve_path(cfg["paths"]["models_dir"]) / ("smoke" if a.smoke else "")
    tfl_dir.mkdir(parents=True, exist_ok=True)
    keras_size = Path(info["model_path"]).stat().st_size
    results = {"run_name": run, "keras_file_size_bytes": keras_size, "hardware": hardware_info(), "variants": {}}
    for variant in ("float32", "dynamic_range_int8", "float16", "full_integer_int8"):
        try:
            blob = convert(model, variant, size, calib_df)
            path = tfl_dir / f"{run}_{variant}.tflite"
            path.write_bytes(blob)
            ev = evaluate_tflite(blob, test_df, size)
            results["variants"][variant] = {"file_size_bytes": len(blob), "path": str(path), **ev}
            print(f"[ok] {variant}: {len(blob)/1024:.1f} KiB, acc={ev['metrics']['accuracy']}")
        except Exception as exc:  # noqa: BLE001 - recorded honestly
            results["variants"][variant] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"[failed] {variant}: {type(exc).__name__}: {str(exc)[:200]}")
    save_json(results, outputs / "reports" / f"{run}_tflite_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
