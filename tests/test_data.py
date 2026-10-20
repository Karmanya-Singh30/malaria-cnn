import numpy as np
import pandas as pd
import pytest

from src import data_loader as dl
from src.preprocessing import make_dataset

AUG = {"flip": True, "rotation_factor": 0.04, "zoom_factor": 0.1, "brightness_factor": 0.1}


def test_discovery_and_label_mapping(synthetic_dataset):
    df = dl.discover_images(synthetic_dataset)
    assert len(df) == 72  # Thumbs.db ignored
    assert (df.loc[df.class_name == "Parasitized", "label"] == 1).all()
    assert (df.loc[df.class_name == "Uninfected", "label"] == 0).all()
    assert df["group_matched"].all() and df["group"].nunique() == 12


def test_nested_folder_is_resolved(synthetic_dataset):
    assert dl.resolve_dataset_root(synthetic_dataset.parent) == synthetic_dataset


def test_missing_directory_raises(tmp_path):
    with pytest.raises(dl.DatasetError, match="not found"):
        dl.discover_images(tmp_path / "nope")


def test_missing_class_folder_raises(tmp_path):
    (tmp_path / "Parasitized").mkdir()
    with pytest.raises(dl.DatasetError):
        dl.discover_images(tmp_path)


def test_corrupt_image_is_reported_and_dropped(tmp_path):
    for cls in dl.CLASS_NAMES:
        (tmp_path / cls).mkdir()
    (tmp_path / "Parasitized" / "C1P1thinF_bad.png").write_bytes(b"garbage")
    from PIL import Image
    Image.new("RGB", (20, 20)).save(tmp_path / "Uninfected" / "C2_thinF_ok.png")
    df = dl.discover_images(tmp_path)
    good, bad = dl.verify_images(df)
    assert len(good) == 1 and len(bad) == 1


def test_grouped_split_has_no_leakage_and_is_reproducible(synthetic_dataset):
    df = dl.discover_images(synthetic_dataset)
    a, info = dl.make_splits(df, seed=7)
    b, _ = dl.make_splits(df, seed=7)
    assert info["method"] == "grouped_stratified"
    assert a["split"].tolist() == b["split"].tolist()
    assert a.groupby("group")["split"].nunique().max() == 1
    assert set(a.split) == {"train", "val", "test"}
    for s in ("train", "val", "test"):  # both classes present in every split
        assert a.loc[a.split == s, "label"].nunique() == 2


def test_fallback_to_image_level_when_groups_missing(synthetic_dataset):
    df = dl.discover_images(synthetic_dataset, group_regex=r"^(ZZZ)")
    out, info = dl.make_splits(df, seed=1)
    assert info["method"] == "image_level_stratified"
    assert abs((out.split == "test").mean() - 0.15) < 0.05


def test_leakage_detection_raises(synthetic_dataset):
    df, _ = dl.make_splits(dl.discover_images(synthetic_dataset), seed=3)
    dl.assert_no_leakage(df)  # a clean split passes
    first = df.index[df.group == df.group.iloc[0]][0]
    df.loc[first, "split"] = "test" if df.loc[first, "split"] != "test" else "train"  # move one image of a group
    with pytest.raises(dl.DatasetError, match="group"):
        dl.assert_no_leakage(df)


def test_cross_split_duplicate_removal(synthetic_dataset):
    df, _ = dl.make_splits(dl.discover_images(synthetic_dataset), seed=3)
    df = dl.add_md5(df)
    train_row = df[df.split == "train"].iloc[0]
    df.loc[df.split == "test", "md5"] = df.loc[df.split == "test", "md5"].astype(object)
    df.loc[df[df.split == "test"].index[0], "md5"] = train_row.md5  # simulate a duplicate
    cleaned, n = dl.remove_cross_split_duplicates(df)
    assert n == 1 and len(cleaned) == len(df) - 1


def test_split_csv_roundtrip(synthetic_dataset, tmp_path):
    df, _ = dl.make_splits(dl.discover_images(synthetic_dataset), seed=3)
    csv = dl.save_splits(df, tmp_path / "s.csv")
    back = dl.load_splits(csv, synthetic_dataset)
    assert back["split"].tolist() == df["split"].tolist()
    with pytest.raises(FileNotFoundError):
        dl.load_splits(tmp_path / "missing.csv", synthetic_dataset)


def test_dataset_tensor_shapes_and_range(synthetic_dataset):
    df, _ = dl.make_splits(dl.discover_images(synthetic_dataset), seed=3)
    ds = make_dataset(df[df.split == "train"], 32, 8, training=True, aug_cfg=AUG)
    x, y = next(iter(ds))
    assert x.shape[1:] == (32, 32, 3) and x.dtype.name == "float32"
    assert x.shape[0] == y.shape[0] <= 8
    assert 0.0 <= float(x.numpy().min()) and float(x.numpy().max()) <= 255.0 + 1e-3


def test_eval_dataset_is_deterministic_and_unaugmented(synthetic_dataset):
    df, _ = dl.make_splits(dl.discover_images(synthetic_dataset), seed=3)
    val = df[df.split == "val"]
    ds = make_dataset(val, 32, 64, training=False, aug_cfg=AUG)  # aug_cfg must be ignored
    a = np.concatenate([x.numpy() for x, _ in ds])
    b = np.concatenate([x.numpy() for x, _ in ds])
    assert np.array_equal(a, b)


def test_empty_dataframe_raises():
    with pytest.raises(ValueError):
        make_dataset(pd.DataFrame(columns=["path", "label"]), 32, 8, False)


def test_many_groups_give_ratios_close_to_target():
    """With enough patients the fold-based group split should land close to 70/15/15 and never leak."""
    import numpy as np
    import pandas as pd

    from src.data_loader import make_splits

    rng = np.random.default_rng(0)
    rows = []
    for g in range(150):
        n = int(rng.integers(100, 300))
        label = int(g % 2)
        rows += [{"rel_path": f"{label}/C{g}_{i}.png", "label": label, "class_name": "Parasitized" if label else "Uninfected",
                  "group": f"C{g}", "group_matched": True} for i in range(n)]
    out, info = make_splits(pd.DataFrame(rows), seed=42)
    assert info["method"] == "grouped_stratified"
    ratios = {s: info["per_split"][s]["ratio"] for s in ("train", "val", "test")}
    assert abs(ratios["train"] - 0.70) < 0.04 and abs(ratios["val"] - 0.15) < 0.04 and abs(ratios["test"] - 0.15) < 0.04
    assert out.groupby("group")["split"].nunique().max() == 1
