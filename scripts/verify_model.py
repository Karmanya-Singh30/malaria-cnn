"""Check that the saved model reproduces the recorded test-set predictions in the current environment.

Read-only: it re-predicts the test split from outputs/reports/splits_seed42.csv and compares with
outputs/reports/<run>_test_predictions.csv. It never writes metrics, so the one-time test evaluation is untouched.
Usage:  python scripts/verify_model.py [--run-name malaria_cnn] [--data-dir data/cell_images]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import load_config, model_path, resolve_path  # noqa: E402
from src.predict import load_trained_model, model_image_size, pil_to_array, to_pil  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name", default="malaria_cnn")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--tolerance", type=float, default=0.01, help="max allowed |probability difference|")
    a = p.parse_args()
    cfg = load_config(None, {"data": {"dir": a.data_dir}})
    rep = resolve_path(cfg["paths"]["outputs_dir"]) / "reports"
    recorded = pd.read_csv(rep / f"{a.run_name}_test_predictions.csv")
    from src.data_loader import resolve_dataset_root

    root = resolve_dataset_root(cfg["data"]["dir"])
    model = load_trained_model(model_path(cfg, a.run_name))
    size = model_image_size(model)
    probs = []
    for start in range(0, len(recorded), 256):
        batch = np.stack([pil_to_array(to_pil(str(root / r)), size) for r in recorded["rel_path"][start:start + 256]])
        probs.append(np.asarray(model(batch, training=False)).reshape(-1))
    new = np.concatenate(probs)
    diff = np.abs(new - recorded["prob"].to_numpy())
    same = int(((new >= 0.5).astype(int) == recorded["pred"].to_numpy()).sum())
    import tensorflow as tf
    import keras

    print(f"TensorFlow {tf.__version__}, Keras {keras.__version__}")
    print(f"images: {len(recorded)} | same predicted class: {same} | max |prob diff|: {diff.max():.5f} | mean: {diff.mean():.6f}")
    ok = diff.max() <= a.tolerance
    print("OK: the model reproduces the recorded test predictions." if ok else "WARNING: predictions differ more than the tolerance.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
