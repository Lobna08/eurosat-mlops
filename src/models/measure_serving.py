"""
Mesure du modele servi dans les conditions de l'API (batch 1) et log MLflow.

Le stage DVC export evalue l'ONNX INT8 par batch de 8. Or la quantification
dynamique calcule l'echelle des activations sur tout le batch : la prediction
d'une image depend (un peu) des autres images du batch. L'API predisant image
par image, ce script mesure F1 macro et accuracy en batch 1 sur les 4 050
images du test, avec le pretraitement et le service de l'API (MD5 verifie),
et les loggue dans le run du modele en Production :
    test_f1_macro_<fmt>_b1, test_accuracy_<fmt>_b1

Ce n'est PAS un stage DVC (rien n'est relance dans le pipeline). A lancer apres
une promotion, avant src/models/serving_manifest.py.

    python src/models/measure_serving.py
"""

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.metrics import accuracy_score, f1_score

from backend.app.inference import InferenceService, load_image

SERVING = Path("backend/serving.json")


def predict_b1(service, path):
    """Une image, comme une requete /predict : classe predite (batch 1)."""
    x = service.to_tensor(load_image(path.read_bytes()))
    return int(service.logits(x)[0].argmax())


def main():
    with open("params.yaml", "r", encoding="utf-8") as f:
        ml_cfg = yaml.safe_load(f)["mlflow"]
    with open(SERVING, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    fmt = manifest["model_format"].removeprefix("onnx-")
    run_id = manifest["run_id"]

    service = InferenceService(Path("models") / manifest["onnx_file"], manifest)
    reference = pd.read_csv(
        Path("metrics") / manifest["config"] / "test_predictions.csv"
    )
    y_true = reference["label_idx"].to_numpy()
    pred = np.array([predict_b1(service, Path(p)) for p in reference["path"]])
    metrics = {
        f"test_f1_macro_{fmt}_b1": round(f1_score(y_true, pred, average="macro"), 6),
        f"test_accuracy_{fmt}_b1": round(accuracy_score(y_true, pred), 6),
        f"test_images_{fmt}_b1": float(len(y_true)),
    }

    mlflow.set_tracking_uri(ml_cfg["tracking_uri"])
    MlflowClient().log_batch(
        run_id,
        metrics=[
            mlflow.entities.Metric(k, v, int(pd.Timestamp.now().timestamp() * 1000), 0)
            for k, v in metrics.items()
        ],
    )
    print(f"[serving] run {run_id} : {metrics}")


if __name__ == "__main__":
    main()
