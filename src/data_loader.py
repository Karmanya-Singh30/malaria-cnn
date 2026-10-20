"""Dataset discovery, validation, leakage-aware splitting and duplicate detection.

Label convention (used everywhere in the project): Uninfected = 0, Parasitized = 1.
The positive class for sensitivity/recall is therefore *Parasitized*.
"""
from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

logger = logging.getLogger(__name__)

CLASS_NAMES: tuple[str, str] = ("Uninfected", "Parasitized")
CLASS_TO_INDEX: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
SPLIT_NAMES = ("train", "val", "test")


class DatasetError(RuntimeError):
    """Raised for missing/invalid dataset folders or detected data leakage."""


# --------------------------------------------------------------------------- discovery
def _find_class_dir(parent: Path, class_name: str) -> Path | None:
    for child in parent.iterdir():
        if child.is_dir() and child.name.lower() == class_name.lower():
            return child
    return None


def resolve_dataset_root(data_dir: str | Path, max_depth: int = 2) -> Path:
    """Return the folder that directly contains ``Parasitized/`` and ``Uninfected/``.

    Handles the common extra nesting produced by unzipping (``cell_images/cell_images/...``).
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise DatasetError(
            f"Dataset folder not found: {root}\n"
            "Download cell_images.zip from the NLM page and extract it, see data/README.md. "
            "Then pass --data-dir <folder containing Parasitized/ and Uninfected/>."
        )
    level = [root]
    for _ in range(max_depth + 1):
        for candidate in level:
            if all(_find_class_dir(candidate, n) for n in CLASS_NAMES):
                return candidate
        level = [c for parent in level for c in parent.iterdir() if c.is_dir()]
    raise DatasetError(
        f"Could not find both 'Parasitized' and 'Uninfected' sub-folders under {root}. "
        "Expected layout: <data-dir>/Parasitized/*.png and <data-dir>/Uninfected/*.png"
    )


def extract_group(filename: str, pattern: re.Pattern[str]) -> str | None:
    match = pattern.match(filename)
    return match.group(1) if match else None


def discover_images(data_dir: str | Path, group_regex: str | None = r"^(C\d+)") -> pd.DataFrame:
    """List all images with labels.

    Returns a DataFrame with columns: rel_path, path, label, class_name, group, group_matched.
    ``group`` is the filename-derived patient/slide key, or the file itself when no key can be
    extracted (so ungrouped files never merge into one big group).
    """
    root = resolve_dataset_root(data_dir)
    pattern = re.compile(group_regex, re.IGNORECASE) if group_regex else None
    rows: list[dict[str, Any]] = []
    ignored = 0
    for class_name in CLASS_NAMES:
        class_dir = _find_class_dir(root, class_name)
        assert class_dir is not None
        for file in sorted(class_dir.iterdir()):
            if not file.is_file():
                continue
            if file.suffix.lower() not in IMAGE_EXTENSIONS:
                ignored += 1
                continue
            key = extract_group(file.name, pattern) if pattern else None
            rel = file.relative_to(root).as_posix()
            rows.append(
                {
                    "rel_path": rel,
                    "path": str(file),
                    "label": CLASS_TO_INDEX[class_name],
                    "class_name": class_name,
                    "group": key.upper() if key else rel,
                    "group_matched": key is not None,
                }
            )
    if ignored:
        logger.info("Ignored %d non-image files (e.g. Thumbs.db).", ignored)
    df = pd.DataFrame(rows)
    if df.empty:
        raise DatasetError(f"No PNG/JPG images found under {root}.")
    return df


# ------------------------------------------------------------------------ validation
def verify_images(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fully decode every image. Returns (readable_df with width/height, unreadable_df)."""
    widths: list[int] = []
    heights: list[int] = []
    good: list[bool] = []
    errors: list[str] = []
    for path in df["path"]:
        try:
            with Image.open(path) as img:
                widths.append(img.width)
                heights.append(img.height)
                img.convert("RGB").load()
            good.append(True)
            errors.append("")
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
            logger.warning("Unreadable image skipped: %s (%s)", path, exc)
            widths.append(0)
            heights.append(0)
            good.append(False)
            errors.append(str(exc))
    out = df.copy()
    out["width"], out["height"], out["error"] = widths, heights, errors
    mask = np.array(good, dtype=bool)
    return out[mask].reset_index(drop=True), out[~mask].reset_index(drop=True)


def md5_file(path: str | Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_md5(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["md5"] = [md5_file(p) for p in out["path"]]
    return out


def dhash(path: str | Path, hash_size: int = 8) -> int:
    """64-bit difference hash. Equal hashes indicate *possible* near-duplicates (report only)."""
    with Image.open(path) as img:
        small = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(small, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def find_cross_split_near_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Rows whose dHash occurs in more than one split. Report-only; may include false positives."""
    tmp = df.copy()
    tmp["dhash"] = [dhash(p) for p in tmp["path"]]
    n_splits = tmp.groupby("dhash")["split"].nunique()
    return tmp[tmp["dhash"].isin(n_splits[n_splits > 1].index)]


def summarize_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Statistics computed from the actual data (nothing is assumed)."""
    summary: dict[str, Any] = {
        "n_images": int(len(df)),
        "class_counts": {n: int((df["class_name"] == n).sum()) for n in CLASS_NAMES},
        "n_groups": int(df["group"].nunique()),
        "group_match_fraction": float(df["group_matched"].mean()),
    }
    if "md5" in df:
        dup = df.duplicated("md5", keep=False)
        summary["exact_duplicate_files"] = int(dup.sum())
        summary["exact_duplicate_distinct_hashes"] = int(df.loc[dup, "md5"].nunique())
    if "width" in df:
        summary["width_min_mean_max"] = [int(df.width.min()), float(df.width.mean()), int(df.width.max())]
        summary["height_min_mean_max"] = [int(df.height.min()), float(df.height.mean()), int(df.height.max())]
    return summary


# ----------------------------------------------------------------------------- splits
def _group_split(df: pd.DataFrame, held_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    n_splits = max(2, int(round(1.0 / held_fraction)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rest, held = next(sgkf.split(df, df["label"], groups=df["group"]))
    return rest, held


def make_splits(
    df: pd.DataFrame,
    ratios: dict[str, float] | None = None,
    seed: int = 42,
    min_group_coverage: float = 0.9,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stratified train/val/test split that keeps each patient/slide group in a single split.

    Falls back to a plain stratified image-level split (with a loud warning) when too few filenames
    yield a group key. Actual achieved ratios are reported because group splitting is approximate.
    """
    ratios = ratios or {"train": 0.70, "val": 0.15, "test": 0.15}
    if not np.isclose(sum(ratios.values()), 1.0):
        raise ValueError(f"Split ratios must sum to 1, got {ratios}")
    df = df.reset_index(drop=True).copy()
    coverage = float(df["group_matched"].mean())
    method = "grouped_stratified"
    split = np.empty(len(df), dtype=object)

    def _by_groups() -> None:
        """Assign whole groups to splits with StratifiedGroupKFold.

        When every ratio is a multiple of 5% the data is cut into 20 group-disjoint folds and folds are
        handed out (test, val, train), which gives ratios close to the target (e.g. 70/15/15). Otherwise a
        coarser two-stage split is used.
        """
        unit = 0.05
        units = {k: ratios[k] / unit for k in ("train", "val", "test")}
        if all(np.isclose(u, round(u)) for u in units.values()) and df["group"].nunique() >= 2 * int(round(1 / unit)):
            n_folds = int(round(1 / unit))
            sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
            folds = [held for _, held in sgkf.split(df, df["label"], groups=df["group"])]
            n_test, n_val = int(round(units["test"])), int(round(units["val"]))
            for i, idx in enumerate(folds):
                split[idx] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
            return
        rest_idx, test_idx = _group_split(df, ratios["test"], seed)
        rest = df.iloc[rest_idx].reset_index(drop=True)
        val_frac = ratios["val"] / (ratios["train"] + ratios["val"])
        tr_local, va_local = _group_split(rest, val_frac, seed)
        split[test_idx] = "test"
        split[rest_idx[tr_local]] = "train"
        split[rest_idx[va_local]] = "val"

    def _by_images() -> None:
        idx = np.arange(len(df))
        rest_idx, test_idx = train_test_split(idx, test_size=ratios["test"], stratify=df["label"], random_state=seed)
        val_frac = ratios["val"] / (ratios["train"] + ratios["val"])
        tr_idx, va_idx = train_test_split(rest_idx, test_size=val_frac, stratify=df["label"].iloc[rest_idx], random_state=seed)
        split[test_idx], split[tr_idx], split[va_idx] = "test", "train", "val"

    if coverage < min_group_coverage:
        logger.warning(
            "Only %.1f%% of filenames matched the group pattern (< %.0f%%). Falling back to an "
            "IMAGE-LEVEL split: images from the same patient may appear in several splits and "
            "test results can be optimistic.", 100 * coverage, 100 * min_group_coverage,
        )
        method = "image_level_stratified"
        _by_images()
    else:
        try:
            _by_groups()
        except ValueError as exc:
            logger.warning("Group split failed (%s); falling back to image-level split.", exc)
            method = "image_level_stratified"
            _by_images()

    df["split"] = split
    info = {
        "method": method,
        "seed": seed,
        "target_ratios": ratios,
        "group_match_fraction": coverage,
        "per_split": {
            s: {
                "n_images": int((df.split == s).sum()),
                "ratio": float((df.split == s).mean()),
                "n_groups": int(df.loc[df.split == s, "group"].nunique()),
                "class_counts": {n: int(((df.split == s) & (df.class_name == n)).sum()) for n in CLASS_NAMES},
            }
            for s in SPLIT_NAMES
        },
    }
    assert_no_leakage(df, grouped=(method == "grouped_stratified"))
    return df, info


def assert_no_leakage(df: pd.DataFrame, grouped: bool = True) -> None:
    """Raise if any file (or any group, when grouped) appears in more than one split."""
    if df.groupby("rel_path")["split"].nunique().max() > 1:
        raise DatasetError("Data leakage: the same file appears in several splits.")
    if grouped and df.groupby("group")["split"].nunique().max() > 1:
        raise DatasetError("Data leakage: a patient/slide group appears in several splits.")


def remove_cross_split_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop val/test files whose bytes (MD5) also occur in a higher-priority split (train > val > test)."""
    if "md5" not in df:
        raise ValueError("Call add_md5() first.")
    drop = pd.Series(False, index=df.index)
    train_hashes = set(df.loc[df.split == "train", "md5"])
    val_hashes = set(df.loc[df.split == "val", "md5"])
    drop |= (df.split == "val") & df.md5.isin(train_hashes)
    drop |= (df.split == "test") & df.md5.isin(train_hashes | val_hashes)
    n = int(drop.sum())
    if n:
        logger.warning("Removed %d val/test images that are exact byte-duplicates of images in earlier splits.", n)
    return df[~drop].reset_index(drop=True), n


def subsample_splits(df: pd.DataFrame, per_split: dict[str, int] | None = None, fraction: float | None = None, seed: int = 42) -> pd.DataFrame:
    """Class-balanced-as-possible subsample of each split for smoke/dev runs (never used for final results)."""
    parts = []
    for s in SPLIT_NAMES:
        part = df[df.split == s]
        n = per_split[s] if per_split else max(2, int(len(part) * fraction))
        n = min(n, len(part))
        sampled = part.groupby("label", group_keys=False).apply(
            lambda g: g.sample(min(len(g), max(1, n // 2)), random_state=seed), include_groups=False
        )
        sampled = part.loc[sampled.index]
        parts.append(sampled)
    return pd.concat(parts).reset_index(drop=True)


# ------------------------------------------------------------------------ persistence
SPLIT_COLUMNS = ["rel_path", "label", "class_name", "group", "split", "md5"]


def save_splits(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [c for c in SPLIT_COLUMNS if c in df.columns]
    df[cols].to_csv(path, index=False)
    return path


def load_splits(csv_path: str | Path, data_dir: str | Path) -> pd.DataFrame:
    """Reload a saved partition and re-attach absolute paths for the given data directory."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Split file not found: {csv_path}. Run training first (python -m src.train).")
    df = pd.read_csv(csv_path)
    root = resolve_dataset_root(data_dir)
    df["path"] = [str(root / p) for p in df["rel_path"]]
    missing = [p for p in df["path"] if not Path(p).is_file()]
    if missing:
        raise DatasetError(f"{len(missing)} files listed in {csv_path} are missing, e.g. {missing[0]}")
    return df
