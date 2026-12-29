"""Recherche d'hyperparametres : regle de choix, scheduler, fit inchange, test isole."""

import hashlib
from pathlib import Path

import pytest
import torch
import yaml
from torch.optim import optimizer as optim_module
from torch.utils.data import DataLoader, TensorDataset

from src.models import train, tune
from src.models.architecture import build_model

CFG = {
    "optimizer": "adamw",
    "lr_head": 1e-3,
    "lr_backbone": 1e-5,
    "weight_decay": 1e-4,
    "max_epochs": 2,
    "patience": 3,
    "warmup_batches": 1,
    "batch_size": 4,
}


def tiny_loader(split, cfg=None, train=False, seed=0):
    generator = torch.Generator().manual_seed(1)
    data = TensorDataset(
        torch.randn(8, 3, 32, 32, generator=generator), torch.arange(8) % 4
    )
    return DataLoader(
        data,
        batch_size=4,
        shuffle=split == "train",
        generator=torch.Generator().manual_seed(seed),
    )


def tiny_model(arch="resnet50", strategy="partial", num_classes=4):
    return build_model(arch, strategy, num_classes, pretrained=False)


@pytest.fixture
def no_mlflow_metrics(monkeypatch):
    monkeypatch.setattr(train.mlflow, "log_metrics", lambda *a, **k: None)


def run_fit(context):
    train.set_seed(42)
    model = tiny_model()
    loaders = {s: tiny_loader(s) for s in ("train", "val")}
    device = torch.device("cpu")
    with context:
        history, _ = train.fit(
            model, "resnet50", "partial", loaders, CFG, device, train.PeakMemory(device)
        )
    return history, model.state_dict()


# --- Regle de choix -------------------------------------------------------------


@pytest.mark.parametrize(
    "gain, expected",
    [(-0.01, "reference"), (0.0022, "reference"), (0.0024, "lr_3e-5")],
)
def test_reference_kept_below_min_gain(gain, expected):
    trials = {"lr_3e-6": 0.90, "lr_3e-5": 0.97 + gain, "warmup_cosine": 0.91}
    choice, best, measured = tune.decide(0.97, trials)
    assert (choice, best) == (expected, "lr_3e-5")
    assert measured == pytest.approx(gain)


def test_min_gain_is_0_23_point():
    assert tune.MIN_GAIN == 0.0023


def test_phase_b_uses_best_validation_lr():
    assert tune.best_lr({1e-5: 0.977, 3e-6: 0.970, 3e-5: 0.9771}) == 3e-5
    assert tune.best_lr({1e-5: 0.977, 3e-6: 0.970, 3e-5: 0.977}) == 1e-5  # egalite


# --- fit sans scheduler ---------------------------------------------------------


def test_train_py_is_the_file_that_trained_the_reference():
    """fit identique : train.py a le MD5 enregistre par DVC pour la reference."""
    lock = yaml.safe_load(Path("dvc.lock").read_text(encoding="utf-8"))
    md5 = hashlib.md5(Path("src/models/train.py").read_bytes()).hexdigest()
    for arch in ("resnet50", "vit_b_16"):
        deps = lock["stages"][f"train@{arch}-partial"]["deps"]
        assert {d["path"]: d["md5"] for d in deps}["src/models/train.py"] == md5


def test_fit_without_scheduler_unchanged(no_mlflow_metrics):
    """Apres un essai avec scheduler, fit seul redonne exactement les memes poids."""
    columns = ["train_loss", "val_loss", "val_f1_macro"]
    history, state = run_fit(tune.nullcontext())
    schedule = tune.WarmupCosine(steps_per_epoch=2, max_epochs=2)
    _, scheduled = run_fit(schedule)
    assert not optim_module._global_optimizer_pre_hooks  # hook retire
    history2, state2 = run_fit(tune.nullcontext())

    assert history[columns].equals(history2[columns])
    assert all(torch.equal(state[k], state2[k]) for k in state)
    assert not torch.equal(state["fc.weight"], scheduled["fc.weight"])
    assert len(schedule.factors) == 4


# --- Scheduler ------------------------------------------------------------------


def test_warmup_then_cosine():
    factors = [tune.warmup_cosine(i, 10, 150) for i in range(150)]
    assert factors[0] == pytest.approx(0.1)
    assert factors[9] == factors[10] == 1.0
    assert factors[80] == pytest.approx(0.5)  # milieu de la decroissance
    assert 0 < factors[-1] < 0.001
    assert factors[:10] == sorted(factors[:10])
    assert factors[10:] == sorted(factors[10:], reverse=True)


def test_scheduler_scales_both_lr_groups():
    a, b = (torch.nn.Parameter(torch.ones(1)) for _ in range(2))
    optimizer = torch.optim.AdamW(
        [{"params": [a], "lr": 1e-3}, {"params": [b], "lr": 1e-5}]
    )
    (a + b).sum().backward()
    with tune.WarmupCosine(steps_per_epoch=2, max_epochs=3):
        for expected in (0.5, 1.0, 1.0):
            optimizer.step()
            lrs = [group["lr"] for group in optimizer.param_groups]
            assert lrs == pytest.approx([1e-3 * expected, 1e-5 * expected])


# --- Essai complet, sur donnees factices ----------------------------------------


@pytest.fixture
def fake_run(monkeypatch, tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "split_report.json").write_text('{"classes": ["a", "b", "c", "d"]}')
    for split in ("train", "val"):  # pas de test.csv : le lire ferait echouer
        (processed / f"{split}.csv").write_text(split)
    params = {
        "seed": 42,
        "train": CFG,
        "mlflow": {"tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}"},
    }
    splits = []

    def spy_loader(split, cfg, train, seed):
        splits.append(split)
        return tiny_loader(split, cfg, train, seed)

    previous_uri = tune.mlflow.get_tracking_uri()
    monkeypatch.chdir(tmp_path)  # ./mlruns du test hors du depot
    monkeypatch.setattr(tune, "PROCESSED_DIR", processed)
    monkeypatch.setattr(tune, "load_params", lambda: params)
    monkeypatch.setattr(tune, "dataset_version", lambda: "dvc-md5")
    monkeypatch.setattr(tune, "git", lambda *a: "commit" if a[0] == "rev-parse" else "")
    monkeypatch.setattr(tune, "make_loader", spy_loader)
    monkeypatch.setattr(tune, "build_model", tiny_model)
    monkeypatch.setattr(
        tune, "detect_device", lambda: (torch.device("cpu"), "cpu (test)")
    )
    reference = {"val_f1_macro": 2.0, "lr_backbone": 1e-5}
    monkeypatch.setattr(tune, "load_reference", lambda arch, cfg: reference)
    yield tmp_path / "out", splits
    tune.mlflow.set_tracking_uri(previous_uri)


def test_full_search_never_loads_test_and_resumes(fake_run):
    out, splits = fake_run
    with pytest.raises(RuntimeError, match="Phase B impossible"):
        tune.run_step("resnet50", "warmup_cosine", out)

    interrupted = out / "resnet50" / "lr_3e-6"
    interrupted.mkdir(parents=True)
    (interrupted / "model.pt").write_text("partiel")
    results = {step: tune.run_step("resnet50", step, out) for step in tune.STEPS}

    assert set(splits) == {"train", "val"}
    assert results["lr_3e-6"]["lr_backbone"] == 3e-6
    assert results["warmup_cosine"]["lr_backbone"] == 1e-5  # reference la meilleure
    assert results["warmup_cosine"]["scheduler"] == "warmup_cosine"
    aside = list((out / "resnet50").glob("lr_3e-6_interrompu_*"))
    assert [(p / "model.pt").read_text() for p in aside] == ["partiel"]

    n_loaders = len(splits)
    assert tune.run_step("resnet50", "lr_3e-6", out) == results["lr_3e-6"]
    assert len(splits) == n_loaders  # reprise : rien n'est relance
    assert tune.write_decision("resnet50", out)["choice"] == "reference"

    client = tune.mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name("EuroSAT-Tuning")
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 3
    for run in runs:
        assert run.data.tags["git_commit"] == "commit"
        assert run.data.tags["dataset_dvc_md5"] == "dvc-md5"
        assert not [k for k in run.data.metrics if "test" in k]
    assert not client.search_registered_models()
