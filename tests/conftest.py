"""Fixtures. Images here are SYNTHETIC noise used only to test code paths; they are never used for reported results."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from src.model import build_cnn


def _noise_image(seed: int, size: tuple[int, int]) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (*size[::-1], 3), dtype=np.uint8))


@pytest.fixture(scope="session")
def synthetic_dataset(tmp_path_factory):
    """12 patient groups x 3 images per class, in <root>/cell_images/{Parasitized,Uninfected}."""
    root = tmp_path_factory.mktemp("data") / "cell_images"
    seed = 0
    for cls, fmt in (("Parasitized", "C{g}P1thinF_IMG_2015_{k}_cell_{k}.png"), ("Uninfected", "C{g}_thinF_IMG_2015_{k}_cell_{k}.png")):
        (root / cls).mkdir(parents=True)
        for g in range(1, 13):
            for k in range(3):
                seed += 1
                _noise_image(seed, (60 + seed % 40, 70 + seed % 30)).save(root / cls / fmt.format(g=g, k=k))
    (root / "Parasitized" / "Thumbs.db").write_bytes(b"not an image")
    return root


@pytest.fixture(scope="session")
def small_model():
    return build_cnn(image_size=32, filters=(4, 8), convs_per_block=1)


@pytest.fixture()
def sample_image_path(synthetic_dataset):
    return next((synthetic_dataset / "Parasitized").glob("*.png"))
