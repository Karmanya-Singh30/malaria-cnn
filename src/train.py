"""Training pipeline.  Usage:  python -m src.train --data-dir data/cell_images

Modes
-----
--smoke           tiny subset, 2 epochs; only verifies that the pipeline runs (outputs go to outputs/smoke, models/smoke_*)
--dev-fraction F  use fraction F of every split for fast development (e.g. 0.1)
(default)         full training on the 70/15/15 split
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any

import keras
import numpy as np
import pandas as pd

from config import default_run_name, load_config, resolve_path
from src import data_loader as dl
from src.model import build_model, compile_model, count_parameters
from src.preprocessing import make_dataset
from src.utils import describe_device, hardware_info, save_json, set_seed, setup_logging, sha256_file

logger = logging.getLogger("train")

SMOKE_SIZES = {"train": 64, "val": 32, "test": 32}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the malaria-cell classifier.")
    p.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--model", choices=["cnn", "mobilenetv2"], default=None)
    p.add_argument("--run-name", default=None, help="Name used for output files (default: malaria_<model>)")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--learning-rate", type=float, default=None)
    p.add_argument("--image-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--mobilenet-weights", choices=["imagenet", "none"], default=None)
    p.add_argument("--dev-fraction", type=float, default=None, help="Use this fraction of each split (development mode)")
    p.add_argument("--smoke", action="store_true", help="Tiny, fast pipeline check (not a real training run)")
    p.add_argument("--rebuild-splits", action="store_true", help="Ignore an existing split file and recompute it")
    return p.parse_args(argv)


def overrides_from_args(a: argparse.Namespace) -> dict[str, Any]:
    return {
        "seed": a.seed,
        "data": {"dir": a.data_dir, "image_size": a.image_size},
        "model": {"name": a.model, "mobilenet_weights": a.mobilenet_weights},
        "training": {"epochs": a.epochs, "batch_size": a.batch_size, "learning_rate": a.learning_rate},
    }


def prepare_splits(cfg: dict[str, Any], out_dir: Path, tag: str, rebuild: bool, smoke: bool, dev_fraction: float | None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Discover, split, (optionally subsample), verify, de-duplicate and persist the partition."""
    seed, data_cfg = cfg["seed"], cfg["data"]
    split_file = out_dir / "reports" / f"splits_{tag}.csv"
    if split_file.is_file() and not rebuild:
        logger.info("Re-using existing split file %s (use --rebuild-splits to recompute).", split_file)
        df = dl.load_splits(split_file, data_cfg["dir"])
        return df, {"reused_split_file": str(split_file), "split_file_sha256": sha256_file(split_file)}

    df = dl.discover_images(data_cfg["dir"], data_cfg["group_regex"])
    logger.info("Discovered %d images: %s", len(df), df["class_name"].value_counts().to_dict())
    df, split_info = dl.make_splits(df, data_cfg["split_ratios"], seed, data_cfg["min_group_coverage"])
    if smoke:
        df = dl.subsample_splits(df, per_split=SMOKE_SIZES, seed=seed)
    elif dev_fraction:
        df = dl.subsample_splits(df, fraction=dev_fraction, seed=seed)
    df, unreadable = dl.verify_images(df)
    if len(unreadable):
        logger.warning("%d unreadable images were excluded.", len(unreadable))
    df = dl.add_md5(df)
    n_dups = 0
    if data_cfg.get("drop_cross_split_duplicates", True):
        df, n_dups = dl.remove_cross_split_duplicates(df)
    dl.assert_no_leakage(df, grouped=split_info["method"] == "grouped_stratified")
    dl.save_splits(df, split_file)
    split_info.update(
        {
            "unreadable_excluded": int(len(unreadable)),
            "cross_split_duplicates_removed": n_dups,
            "final_counts": {s: int((df.split == s).sum()) for s in dl.SPLIT_NAMES},
            "split_file": str(split_file),
            "split_file_sha256": sha256_file(split_file),
            "mode": "smoke" if smoke else (f"dev_fraction={dev_fraction}" if dev_fraction else "full"),
        }
    )
    return df, split_info


def run_training(cfg: dict[str, Any], run_name: str | None = None, smoke: bool = False, dev_fraction: float | None = None, rebuild_splits: bool = False) -> dict[str, Any]:
    """Train, save the best model + history + run info. Returns the run-info dict."""
    seed = cfg["seed"]
    set_seed(seed)
    tcfg = cfg["training"]
    run_name = run_name or default_run_name(cfg["model"]["name"])
    outputs = resolve_path(cfg["paths"]["outputs_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    if smoke:
        outputs, run_name = outputs / "smoke", f"smoke_{run_name}"
        tcfg = {**tcfg, "epochs": 2, "batch_size": 16}
    tag = "smoke" if smoke else (f"seed{seed}_dev{dev_fraction}" if dev_fraction else f"seed{seed}")
    logger.info("Device: %s", describe_device())

    df, split_info = prepare_splits(cfg, outputs, tag, rebuild_splits, smoke, dev_fraction)
    size, cache = cfg["data"]["image_size"], cfg["data"]["cache_in_memory"]
    train_df, val_df = df[df.split == "train"], df[df.split == "val"]
    for name in ("train", "val", "test"):
        part = df[df.split == name]
        logger.info("%-5s n=%d class_counts=%s", name, len(part), part["class_name"].value_counts().to_dict())
    train_ds = make_dataset(train_df, size, tcfg["batch_size"], True, cfg["augmentation"], seed, cache)
    val_ds = make_dataset(val_df, size, tcfg["batch_size"], False, None, seed, cache)

    model = compile_model(build_model(cfg), tcfg["learning_rate"])
    params = count_parameters(model)
    logger.info("Model %s: %s parameters", model.name, params)

    counts = train_df["label"].value_counts()
    class_weight = None
    if len(counts) == 2 and counts.max() / counts.min() > 1.2:
        class_weight = {int(k): float(len(train_df) / (2 * v)) for k, v in counts.items()}
        logger.info("Class imbalance detected; using class weights %s", class_weight)

    models_dir.mkdir(parents=True, exist_ok=True)
    (outputs / "reports").mkdir(parents=True, exist_ok=True)
    ckpt_path = models_dir / f"{run_name}.keras"
    history_path = outputs / "reports" / f"{run_name}_history.csv"
    callbacks = [
        keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_loss", save_best_only=True, verbose=0),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=tcfg["early_stopping_patience"], restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=tcfg["reduce_lr_factor"], patience=tcfg["reduce_lr_patience"], min_lr=tcfg["min_learning_rate"], verbose=1),
        keras.callbacks.CSVLogger(history_path),
    ]
    start = time.time()
    history = model.fit(train_ds, validation_data=val_ds, epochs=tcfg["epochs"], callbacks=callbacks, class_weight=class_weight, verbose=2)
    elapsed = time.time() - start

    val_loss = history.history["val_loss"]
    best_epoch = int(np.argmin(val_loss)) + 1
    info = {
        "run_name": run_name,
        "model": model.name,
        "model_path": str(ckpt_path),
        "history_csv": str(history_path),
        "seed": seed,
        "config": cfg,
        "parameters": params,
        "epochs_requested": tcfg["epochs"],
        "epochs_run": len(val_loss),
        "best_epoch_by_val_loss": best_epoch,
        "best_val_metrics": {k: float(v[best_epoch - 1]) for k, v in history.history.items() if k.startswith("val_")},
        "training_seconds": round(elapsed, 1),
        "class_weight": class_weight,
        "split": split_info,
        "hardware": hardware_info(),
        "smoke_run": smoke,
    }
    save_json(info, outputs / "reports" / f"{run_name}_run_info.json")
    logger.info("Saved best model to %s (best epoch %d by validation loss).", ckpt_path, best_epoch)
    if smoke:
        logger.warning("SMOKE RUN: this only checks that the pipeline executes. Its numbers are meaningless.")
    return info


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    args = parse_args(argv)
    try:
        cfg = load_config(args.config, overrides_from_args(args))
        run_training(cfg, args.run_name, args.smoke, args.dev_fraction, args.rebuild_splits)
    except (dl.DatasetError, FileNotFoundError) as exc:
        logger.error("%s", exc)
        return 2
    except Exception:  # noqa: BLE001
        logger.exception("Training failed. Try --smoke to isolate the problem, or reduce --batch-size if memory ran out.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
