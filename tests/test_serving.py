"""
Contrat de service : backend/serving.json vs sorties du pipeline, et parite de
bout en bout entre l'API et le stage export.

- Coherence du manifeste (CI comprise : metrics/ est versionne dans Git) :
  les metriques et la version servies sont exactement celles du stage export
  et du Registry.
- Parite (apres `dvc pull`) : pretraitement NumPy de l'API + modele INT8 sur
  les 4 050 images du test -> memes F1 macro, accuracy et accord avec les
  predictions PyTorch que ceux mesures par le stage export (qui, lui, utilise
  build_transforms de torchvision). C'est la preuve que la reimplementation
  du pretraitement ne change pas le modele servi.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import accuracy_score, f1_score

from backend.app.inference import InferenceService, load_image, load_manifest

SERVING = load_manifest(Path("backend/serving.json"))
CONFIG = SERVING["config"]
FMT = SERVING["model_format"].removeprefix("onnx-")
METRICS = Path("metrics") / CONFIG
MODEL = Path("models") / SERVING["onnx_file"]
TEST_CSV = Path("data/processed/test.csv")


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def test_manifest_matches_export_and_registry():
    export = read_json(METRICS / "export.json")
    registry = read_json(METRICS / "registry.json")
    with open("params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    assert export["retained_format"] == FMT
    assert Path(SERVING["onnx_file"]).name == f"model_{FMT}.onnx"
    assert Path(SERVING["serving_artifact"]).name == Path(SERVING["onnx_file"]).name
    assert SERVING["registry_version"] == registry["model_version"]
    assert SERVING["run_id"] == registry["run_id"]
    assert SERVING["registry_stage"] == "Production"
    assert SERVING["test_metrics"] == {
        "test_f1_macro": export[f"{FMT}_eval_f1_macro"],
        "test_accuracy": export[f"{FMT}_eval_accuracy"],
        "test_images": int(export[f"{FMT}_eval_images"]),
        "eval_batch_size": params["export"]["eval_batch_size"],
    }
    assert SERVING["latency_ms_cpu_b1"] == export[f"{FMT}_latency_ms_b1"]
    served = SERVING["served_metrics"]
    assert served["eval_batch_size"] == 1
    assert served["test_images"] == SERVING["test_metrics"]["test_images"]


def test_manifest_validation_matches_training_history():
    """La mesure PyTorch est celle du meilleur epoch du run servi."""
    history = pd.read_csv(METRICS / "train_history.csv")
    best = history.loc[history["val_f1_macro"].idxmax()]
    metrics = {m["measured_format"]: m for m in SERVING["validation_metrics"]}
    pytorch = metrics["pytorch"]
    assert pytorch["val_f1_macro"] == pytest.approx(best["val_f1_macro"], abs=1e-6)
    assert pytorch["val_accuracy"] == pytest.approx(best["val_acc"], abs=1e-6)
    # Controle post hoc du format servi : regle INT8 respectee aussi sur val.
    served = metrics[SERVING["model_format"]]
    assert pytorch["val_f1_macro"] - served["val_f1_macro"] < 0.01


@pytest.fixture(scope="module")
def served_test_set():
    """Tenseurs du test produits par le pretraitement de l'API (load_image +
    preprocess NumPy), et le service charge (MD5 verifie)."""
    if not (MODEL.exists() and TEST_CSV.exists()):
        pytest.skip("Modele ou donnees absents (models/, data/) : `dvc pull`")
    reference = pd.read_csv(METRICS / "test_predictions.csv")  # PyTorch, MPS
    assert len(reference) == 4050
    service = InferenceService(MODEL, SERVING)
    x = np.concatenate(
        [service.to_tensor(load_image(Path(p).read_bytes())) for p in reference["path"]]
    )
    return service, x, reference


def predict(service, x, batch_size):
    return np.concatenate(
        [
            service.logits(x[i : i + batch_size]).argmax(axis=1)
            for i in range(0, len(x), batch_size)
        ]
    )


def test_api_pipeline_reproduces_export_metrics(served_test_set):
    """Lent (~1 min). Meme taille de batch que le stage export : resultats
    identiques, donc le pretraitement de l'API ne change pas le modele."""
    service, x, reference = served_test_set
    export = read_json(METRICS / "export.json")
    pred = predict(service, x, SERVING["test_metrics"]["eval_batch_size"])
    y_true = reference["label_idx"].to_numpy()

    assert f1_score(y_true, pred, average="macro") == pytest.approx(
        export[f"{FMT}_eval_f1_macro"], abs=1e-6
    )
    assert accuracy_score(y_true, pred) == pytest.approx(
        export[f"{FMT}_eval_accuracy"], abs=1e-6
    )
    # ONNX FP32 = PyTorch MPS sur 100 % du test (equiv_agreement_evaluate_mps),
    # donc l'accord INT8 / PyTorch doit egaler l'accord INT8 / FP32 du stage.
    assert export["equiv_agreement_evaluate_mps"] == 1.0
    assert (pred == reference["pred_idx"].to_numpy()).mean() == pytest.approx(
        export[f"{FMT}_fp32_agreement"], abs=1e-6
    )


def test_batch1_serving_still_meets_int8_rule(served_test_set):
    """Lent (~1 min). L'API predit image par image (batch 1). Avec la
    quantification dynamique, l'echelle des activations depend du batch : la F1
    en batch 1 differe un peu de celle du stage export (batch 8). On verifie
    que la regle INT8 (perte < 1 pt de F1 macro vs FP32) reste respectee."""
    service, x, reference = served_test_set
    export = read_json(METRICS / "export.json")
    with open("params.yaml", "r", encoding="utf-8") as f:
        max_drop = yaml.safe_load(f)["export"]["int8_max_f1_drop"]
    y_true = reference["label_idx"].to_numpy()
    pred = predict(service, x, 1)
    f1_b1 = f1_score(y_true, pred, average="macro")
    # Valeurs loggees dans MLflow (measure_serving.py) et exposees par l'API
    served = SERVING["served_metrics"]
    assert f1_b1 == pytest.approx(served["test_f1_macro"], abs=1e-6)
    assert accuracy_score(y_true, pred) == pytest.approx(
        served["test_accuracy"], abs=1e-6
    )
    assert export["fp32_eval_f1_macro"] - f1_b1 < max_drop
