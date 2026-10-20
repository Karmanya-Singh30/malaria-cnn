"""Held-out test-set evaluation.  Usage:  python -m src.evaluate --run-name malaria_cnn --data-dir data/cell_images

The test split is evaluated exactly once per run: if metrics already exist, pass --force to overwrite.
Everything reported here is computed from real model predictions on the saved test partition.
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve  # noqa: E402

from config import load_config, model_path, resolve_path  # noqa: E402
from src import data_loader as dl  # noqa: E402
from src.gradcam import explain_image, plot_gradcam_triplet  # noqa: E402
from src.model import count_parameters  # noqa: E402
from src.predict import load_trained_model, model_image_size, pil_to_array, to_pil  # noqa: E402
from src.preprocessing import make_dataset  # noqa: E402
from src.utils import hardware_info, load_json, save_json, setup_logging  # noqa: E402

logger = logging.getLogger("evaluate")


def _div(num: float, den: float) -> float | None:
    return float(num / den) if den else None


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """Binary metrics with Parasitized (1) as the positive class. Undefined metrics are None, never invented."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    if len(y_true) != len(y_prob) or len(y_true) == 0:
        raise ValueError("y_true and y_prob must be non-empty and of equal length.")
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision, recall = _div(tp, tp + fp), _div(tp, tp + fn)
    f1 = _div(2 * precision * recall, precision + recall) if precision is not None and recall is not None else None
    both_classes = len(np.unique(y_true)) == 2
    report = classification_report(y_true, y_pred, labels=[0, 1], target_names=list(dl.CLASS_NAMES), output_dict=True, zero_division=0)
    return {
        "threshold": threshold,
        "n_samples": int(len(y_true)),
        "accuracy": _div(tp + tn, len(y_true)),
        "precision_parasitized": precision,
        "recall_sensitivity_parasitized": recall,
        "specificity_uninfected": _div(tn, tn + fp),
        "f1_parasitized": f1,
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if both_classes else None,
        "roc_auc_note": None if both_classes else "Undefined: test set contains a single class.",
        "confusion_matrix": {"labels": list(dl.CLASS_NAMES), "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]], "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "classification_report": report,
    }


def measure_latency(model, image: np.ndarray, warmup: int, runs: int) -> dict[str, Any]:
    """Single-image (batch size 1) forward-pass latency in ms: ``model(x, training=False)``, wall-clock."""
    x = image[None, ...].astype(np.float32)
    for _ in range(warmup):
        model(x, training=False)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        np.asarray(model(x, training=False))  # force materialisation
        times.append((time.perf_counter() - t0) * 1000)
    t = np.array(times)
    return {"batch_size": 1, "warmup_runs": warmup, "timed_runs": runs, "mean_ms": float(t.mean()), "median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)), "hardware": hardware_info(), "procedure": "model(x, training=False) on one preprocessed test image; time.perf_counter around each call"}


def plot_training_curves(history_csv: Path, out_dir: Path, run: str) -> list[Path]:
    hist = pd.read_csv(history_csv)
    paths = []
    for metric, title in (("loss", "Loss"), ("accuracy", "Accuracy")):
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        ax.plot(hist.index + 1, hist[metric], label=f"train {metric}")
        ax.plot(hist.index + 1, hist[f"val_{metric}"], label=f"validation {metric}")
        ax.set(xlabel="Epoch", ylabel=title, title=f"Training vs validation {metric}")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p = out_dir / f"{run}_{metric}_curve.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)
    return paths


def plot_confusion(cm: list[list[int]], out_path: Path, run: str) -> None:
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    sns.heatmap(np.array(cm), annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=dl.CLASS_NAMES, yticklabels=dl.CLASS_NAMES, ax=ax)
    ax.set(xlabel="Predicted", ylabel="True", title=f"Test confusion matrix ({run})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_roc(y_true: np.ndarray, y_prob: np.ndarray, auc: float, out_path: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(4.4, 4))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set(xlabel="False positive rate", ylabel="True positive rate (sensitivity)", title="Test ROC curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def pick_sample_rows(test_df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Up to n/4 each of TP, TN, FP, FN (where they exist), topped up randomly."""
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    per = max(1, n // 4)
    for true, pred in ((1, 1), (0, 0), (0, 1), (1, 0)):
        idx = test_df.index[(test_df.label == true) & (test_df.pred == pred)].to_numpy()
        chosen += list(rng.permutation(idx)[:per])
    rest = test_df.index.difference(chosen).to_numpy()
    chosen += list(rng.permutation(rest)[: max(0, n - len(chosen))])
    return test_df.loc[chosen[:n]]


def plot_sample_grid(model, rows: pd.DataFrame, out_path: Path, threshold: float) -> None:
    """Real test images with ground truth, prediction, confidence and Grad-CAM overlay."""
    n = len(rows)
    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 5.0), squeeze=False)
    for j, (_, r) in enumerate(rows.iterrows()):
        ex = explain_image(model, r["path"], threshold=threshold)
        pred_name = dl.CLASS_NAMES[int(r["pred"])]
        ok = int(r["pred"]) == int(r["label"])
        axes[0, j].imshow(ex["original"])
        axes[0, j].set_title(f"true: {r['class_name']}\npred: {pred_name}\np(Para)={r['prob']:.3f}", fontsize=8, color="green" if ok else "red")
        axes[1, j].imshow(ex["overlay"])
        axes[0, j].axis("off")
        axes[1, j].axis("off")
    axes[0, 0].text(-0.1, 0.5, "image", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right")
    axes[1, 0].text(-0.1, 0.5, "Grad-CAM", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_evaluation(cfg: dict[str, Any], run_name: str, splits_csv: Path | None = None, force: bool = False) -> dict[str, Any]:
    outputs = resolve_path(cfg["paths"]["outputs_dir"])
    info_path = outputs / "reports" / f"{run_name}_run_info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Run info not found: {info_path}. Train first: python -m src.train")
    info = load_json(info_path)
    metrics_path = outputs / "reports" / f"{run_name}_test_metrics.json"
    if metrics_path.is_file() and not force:
        raise FileExistsError(f"{metrics_path} already exists. The test set should be evaluated once per run; pass --force to overwrite.")
    mpath = Path(info["model_path"]) if Path(info["model_path"]).is_file() else model_path(cfg, run_name)
    model = load_trained_model(mpath)
    splits_csv = Path(splits_csv or info["split"].get("split_file") or info["split"]["reused_split_file"])
    df = dl.load_splits(splits_csv, cfg["data"]["dir"])
    test_df = df[df.split == "test"].reset_index(drop=True)
    size = model_image_size(model)
    ds = make_dataset(test_df, size, cfg["training"]["batch_size"], False, None, cfg["seed"], cache=False)
    y_prob = np.asarray(model.predict(ds, verbose=0)).ravel()
    thr = cfg["evaluation"]["threshold"]
    metrics = compute_metrics(test_df["label"].to_numpy(), y_prob, thr)

    fig_dir = outputs / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_training_curves(Path(info["history_csv"]), fig_dir, run_name)
    plot_confusion(metrics["confusion_matrix"]["matrix"], fig_dir / f"{run_name}_confusion_matrix.png", run_name)
    if metrics["roc_auc"] is not None:
        plot_roc(test_df["label"].to_numpy(), y_prob, metrics["roc_auc"], fig_dir / f"{run_name}_roc_curve.png")
    test_df["prob"], test_df["pred"] = y_prob, (y_prob >= thr).astype(int)
    test_df[["rel_path", "class_name", "label", "prob", "pred"]].to_csv(outputs / "reports" / f"{run_name}_test_predictions.csv", index=False)
    plot_sample_grid(model, pick_sample_rows(test_df, cfg["evaluation"]["gradcam_samples"], cfg["seed"]), fig_dir / f"{run_name}_gradcam_samples.png", thr)

    first_img = pil_to_array(to_pil(test_df["path"].iloc[0]), size)
    result = {
        "run_name": run_name,
        "model_file": str(mpath),
        "split_file": str(splits_csv),
        "split_file_sha256": info["split"].get("split_file_sha256"),
        "test_metrics": metrics,
        "parameters": count_parameters(model),
        "model_file_size_bytes": mpath.stat().st_size,
        "latency": measure_latency(model, first_img, cfg["evaluation"]["latency_warmup"], cfg["evaluation"]["latency_runs"]),
        "smoke_run": bool(info.get("smoke_run")),
    }
    save_json(result, metrics_path)
    (outputs / "reports" / f"{run_name}_classification_report.txt").write_text(
        classification_report(test_df["label"], test_df["pred"], labels=[0, 1], target_names=list(dl.CLASS_NAMES), zero_division=0), encoding="utf-8"
    )
    logger.info("Saved test metrics to %s", metrics_path)
    return result


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    p = argparse.ArgumentParser(description="Evaluate a trained model on the held-out test split.")
    p.add_argument("--config", default=None)
    p.add_argument("--run-name", default="malaria_cnn")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--smoke", action="store_true", help="Evaluate a --smoke training run")
    p.add_argument("--force", action="store_true", help="Overwrite existing test metrics")
    a = p.parse_args(argv)
    try:
        cfg = load_config(a.config, {"data": {"dir": a.data_dir}})
        if a.smoke:
            cfg["paths"]["outputs_dir"] = str(Path(cfg["paths"]["outputs_dir"]) / "smoke")
            a.run_name = f"smoke_{a.run_name}"
        res = run_evaluation(cfg, a.run_name, force=a.force)
        m = res["test_metrics"]
        print({k: m[k] for k in ("accuracy", "precision_parasitized", "recall_sensitivity_parasitized", "specificity_uninfected", "f1_parasitized", "roc_auc")})
    except (dl.DatasetError, FileNotFoundError, FileExistsError) as exc:
        logger.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
