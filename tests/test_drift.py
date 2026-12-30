import json

import mlflow
import numpy as np
import pytest
from PIL import Image

from src.monitoring import drift


def test_psi_is_zero_for_identical_samples():
    values = np.random.default_rng(0).normal(size=5000)
    assert drift.psi(values, values) == pytest.approx(0.0, abs=1e-12)


def test_psi_matches_hand_computation():
    # 2 classes, mediane 0.5 : reference 50/50, lot 80/20.
    reference, current = [0] * 50 + [1] * 50, [0] * 80 + [1] * 20
    expected = 0.3 * np.log(0.8 / 0.5) + (-0.3) * np.log(0.2 / 0.5)
    assert drift.psi(reference, current, n_bins=2) == pytest.approx(expected)


def test_psi_same_distribution_is_stable_and_shift_is_drift():
    rng = np.random.default_rng(0)
    reference = rng.normal(size=10000)
    same = drift.psi(reference, rng.normal(size=500))
    shifted = drift.psi(reference, rng.normal(loc=1.5, size=500))
    assert drift.psi_status(same) == "stable"
    assert drift.psi_status(shifted) == "drift"


def test_psi_is_finite_when_all_values_are_unseen():
    value = drift.psi(np.arange(100.0), np.full(50, 1000.0))
    assert np.isfinite(value) and value > drift.DRIFT_THRESHOLD


@pytest.mark.parametrize(
    "value, status",
    [
        (0.0999, "stable"),
        (0.10, "a_surveiller"),
        (0.25, "a_surveiller"),
        (0.2501, "drift"),
    ],
)
def test_thresholds(value, status):
    assert drift.psi_status(value) == status


def test_image_features_and_darkening():
    image = Image.new("RGB", (8, 8), (100, 50, 200))
    brightness, contrast, *channels = drift.image_features(image)
    assert channels == [100, 50, 200] and contrast == 0
    assert drift.image_features(image, 0.6)[2:] == (60, 30, 120)
    assert drift.image_features(image, 0.6)[0] < brightness


def test_lots_are_disjoint_and_reproducible():
    paths = [f"{i}.jpg" for i in range(1200)]
    first, second = drift.draw_lots(paths)
    assert len(first) == len(second) == 500 and not set(first) & set(second)
    assert drift.draw_lots(paths[::-1]) == (first, second)


def test_report_and_mlflow_never_read_the_test_split(tmp_path, monkeypatch):
    """Bout en bout sur de petites images ; test.csv n'existe meme pas."""
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    (tmp_path / "params.yaml").write_text(json.dumps({"mlflow": {"tracking_uri": uri}}))
    drift.PROCESSED_DIR.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for split, count in (("train", 300), ("val", 1000)):
        rows = ["path"]
        for i in range(count):
            pixels = rng.normal(rng.normal(120, 15), 10, (4, 4, 3)).clip(0, 255)
            path = tmp_path / f"{split}_{i}.png"
            Image.fromarray(pixels.astype("uint8")).save(path)
            rows.append(str(path))
        (drift.PROCESSED_DIR / f"{split}.csv").write_text("\n".join(rows))
    previous = mlflow.get_tracking_uri()
    try:
        report = drift.run_drift_check()
        runs = mlflow.search_runs(experiment_names=[drift.EXPERIMENT])
    finally:
        mlflow.set_tracking_uri(previous)
    assert json.loads(drift.REPORT.read_text()) == report
    assert report["lots"][drift.NORMAL_LOT]["simulated"] is False
    simulated = report["lots"][drift.SIMULATED_LOT]
    assert simulated["simulated"] is True and simulated["status"] == "drift"
    assert sorted(runs["tags.lot"]) == sorted(report["lots"])
    assert set(runs["tags.simulated"]) == {"True", "False"}
