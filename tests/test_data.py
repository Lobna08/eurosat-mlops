from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torchvision import transforms

from src.data.dataset import (
    build_augmentation,
    build_transforms,
    check_no_duplicates,
    stratified_split,
)

PROCESSED = Path("data/processed")


def fake_dataframe(n_classes=10, per_class=20):
    return pd.DataFrame(
        [
            {"path": f"{c}/{i}.jpg", "label": f"class{c}"}
            for c in range(n_classes)
            for i in range(per_class)
        ]
    )


def test_split_is_disjoint_and_stratified():
    df = fake_dataframe()
    splits = stratified_split(df, val_size=0.15, test_size=0.15, seed=42)
    paths = [set(part["path"]) for part in splits.values()]
    assert not (paths[0] & paths[1] or paths[0] & paths[2] or paths[1] & paths[2])
    assert sum(len(p) for p in paths) == len(df)
    assert splits["test"]["label"].nunique() == 10


def test_split_is_reproducible():
    df = fake_dataframe()
    a = stratified_split(df, 0.15, 0.15, seed=42)["test"]["path"].tolist()
    b = stratified_split(df, 0.15, 0.15, seed=42)["test"]["path"].tolist()
    assert a == b


def test_cross_split_duplicates_stop_pipeline():
    check_no_duplicates({"train-val": 0, "train-test": 0, "val-test": 0})
    with pytest.raises(ValueError):
        check_no_duplicates({"train-val": 0, "train-test": 2, "val-test": 0})


def test_transforms_output_shape():
    image = Image.new("RGB", (64, 64))
    tensor = build_transforms(224, train=False)(image)
    assert tensor.shape == (3, 224, 224)


def test_train_transforms_output_shape():
    image = Image.new("RGB", (64, 64))
    tensor = build_transforms(224, train=True, augmentation="d4")(image)
    assert tensor.shape == (3, 224, 224)


def test_d4_augmentation_only_permutes_pixels():
    """Flips + rotations de 90 deg : aucun pixel invente, aucune couleur modifiee."""
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    augment = transforms.Compose(build_augmentation("d4"))
    torch.manual_seed(0)
    for _ in range(20):
        out = np.asarray(augment(Image.fromarray(pixels)))
        assert out.shape == pixels.shape
        assert np.array_equal(np.sort(out, axis=None), np.sort(pixels, axis=None))


def test_d4_augmentation_reaches_the_8_transforms():
    rng = np.random.default_rng(1)
    pixels = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
    augment = transforms.Compose(build_augmentation("d4"))
    torch.manual_seed(0)
    seen = {np.asarray(augment(Image.fromarray(pixels))).tobytes() for _ in range(400)}
    assert len(seen) == 8


def test_unknown_augmentation_is_rejected():
    with pytest.raises(ValueError):
        build_augmentation("mixup")


@pytest.mark.skipif(
    not (PROCESSED / "test.csv").exists(),
    reason="Split absent (data/processed) : lancer `dvc pull`",
)
def test_generated_splits_have_no_leakage():
    parts = {
        n: set(pd.read_csv(PROCESSED / f"{n}.csv")["path"])
        for n in ("train", "val", "test")
    }
    assert not (parts["train"] & parts["test"])
    assert not (parts["val"] & parts["test"])
    assert not (parts["train"] & parts["val"])
