from pathlib import Path

import yaml


def load_params():
    with open("params.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_params_validity():
    params = load_params()
    assert {"seed", "prepare", "train", "mlflow"} <= set(params)
    prep = params["prepare"]
    assert 0 < prep["val_size"] < 1 and 0 < prep["test_size"] < 1
    assert prep["val_size"] + prep["test_size"] < 1
    train = params["train"]
    assert train["max_epochs"] >= 1 and train["patience"] >= 1
    assert train["optimizer"] == "adamw"
    assert train["augmentation"] == "d4"
    assert isinstance(params["seed"], int)


def test_grid_is_the_4_validated_configs():
    grid = load_params()["grid"]
    assert grid["arch"] == ["resnet50", "vit_b_16"]
    assert grid["strategy"] == ["linear_probe", "partial"]


def test_registry_is_a_single_model():
    assert load_params()["mlflow"]["registered_model"] == "EuroSAT-Classifier"


def test_mlflow_uses_sql_backend():
    # Le Model Registry exige un backend SQL (convention TP3).
    assert load_params()["mlflow"]["tracking_uri"].startswith("sqlite:///")


def test_dvc_files_exist():
    assert Path("dvc.yaml").exists()
    assert Path("data/raw.dvc").exists(), "data/raw doit etre suivi par DVC"
