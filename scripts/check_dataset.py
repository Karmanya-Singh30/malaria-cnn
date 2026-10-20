"""Validate the downloaded dataset and print/save a report computed from the actual files.

Usage:  python scripts/check_dataset.py --data-dir data/cell_images [--near-duplicates]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import load_config, resolve_path  # noqa: E402
from src import data_loader as dl  # noqa: E402
from src.utils import save_json, setup_logging  # noqa: E402


def main() -> int:
    setup_logging()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=None)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--near-duplicates", action="store_true", help="Also run the (slower) dHash near-duplicate check across splits")
    a = p.parse_args()
    cfg = load_config(a.config, {"data": {"dir": a.data_dir}})
    try:
        df = dl.discover_images(cfg["data"]["dir"], cfg["data"]["group_regex"])
        df, bad = dl.verify_images(df)
        df = dl.add_md5(df)
        report = {"dataset_root": str(dl.resolve_dataset_root(cfg["data"]["dir"])), "summary": dl.summarize_dataset(df), "unreadable_files": bad["path"].tolist()}
        df, split_info = dl.make_splits(df, cfg["data"]["split_ratios"], cfg["seed"], cfg["data"]["min_group_coverage"])
        report["split_preview"] = split_info
        _, n_cross = dl.remove_cross_split_duplicates(df)
        report["cross_split_exact_duplicates_that_would_be_removed"] = n_cross
        if a.near_duplicates:
            near = dl.find_cross_split_near_duplicates(df)
            report["cross_split_possible_near_duplicates(dhash)"] = int(len(near))
    except dl.DatasetError as exc:
        print(f"ERROR: {exc}")
        return 2
    out = resolve_path(cfg["paths"]["outputs_dir"]) / "reports" / "dataset_report.json"
    save_json(report, out)
    print(f"Report saved to {out}\n")
    for k, v in report["summary"].items():
        print(f"{k}: {v}")
    print(f"split method: {split_info['method']}")
    for s, d in split_info["per_split"].items():
        print(f"  {s}: n={d['n_images']} ({d['ratio']:.1%}) groups={d['n_groups']} classes={d['class_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
