"""
Stage DVC 'evaluate' (matrix arch x strategy) : metriques sur le TEST isole,
predictions par image, puis enregistrement d'une version dans le Model Registry.

    python src/models/evaluate.py --arch ... --strategy ...

Premier endroit ou la partition test est lue (la selection du modele s'est
faite sur la validation, dans train.py). Les resultats sont ecrits dans
metrics/<config>/ et ajoutes au meme run MLflow que l'entrainement.

Model Registry (convention TP3) : chaque configuration devient une version du
modele unique `EuroSAT-Classifier`, en Staging. Aucune promotion en Production
ici : le choix du meilleur modele (sur la validation) est fait par compare.py
et la promotion est une action manuelle (promote.py), apres validation humaine.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import matplotlib
import mlflow
import numpy as np
import pandas as pd
import torch
import yaml
from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

from src.data.dataset import PROCESSED_DIR, EuroSATDataset, build_transforms
from src.models.architecture import (
    ARCHS,
    STRATEGIES,
    config_name,
    count_parameters,
    load_trained_model,
)
from src.models.train import detect_device

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODEL_DIR = Path("models")
METRICS_DIR = Path("metrics")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Evaluation sur le test isole")
    parser.add_argument("--arch", required=True, choices=ARCHS)
    parser.add_argument("--strategy", required=True, choices=STRATEGIES)
    return parser.parse_args(argv)


@torch.no_grad()
def predict(model, loader, device):
    """Retourne (labels, predictions, confiance de la classe predite)."""
    model = model.to(device).eval()
    labels, preds, confidences = [], [], []
    for images, targets in loader:
        probs = torch.softmax(model(images.to(device)), dim=1).cpu()
        confidence, pred = probs.max(dim=1)
        labels.append(targets)
        preds.append(pred)
        confidences.append(confidence)
    model.cpu()
    return (
        torch.cat(labels).numpy(),
        torch.cat(preds).numpy(),
        torch.cat(confidences).numpy(),
    )


@torch.no_grad()
def measure_latency_ms(model, img_size, warmup=5, runs=30):
    """Latence PyTorch CPU, batch 1, mediane en ms (reference avant ONNX Runtime)."""
    model = model.cpu().eval()
    x = torch.randn(1, 3, img_size, img_size)
    for _ in range(warmup):
        model(x)
    timings = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(x)
        timings.append((time.perf_counter() - t0) * 1000)
    return statistics.median(timings)


def compute_scores(y_true, y_pred):
    return {
        "test_accuracy": accuracy_score(y_true, y_pred),
        "test_f1_macro": f1_score(y_true, y_pred, average="macro"),
        "test_f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "test_precision_macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "test_recall_macro": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
    }


def plot_confusion(y_true, y_pred, classes, title, path):
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=range(len(classes)),
        display_labels=classes,
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        colorbar=False,
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def register_staging(run_id, model_name, name, run_info, scores):
    """Nouvelle version de `model_name` -> Staging, metriques citees en description."""
    client = MlflowClient()
    version = mlflow.register_model(f"runs:/{run_id}/model", model_name).version
    client.transition_model_version_stage(model_name, version, stage="Staging")
    client.update_model_version(
        model_name,
        version,
        description=(
            f"{name} : F1 macro val {run_info['best_val_f1_macro']:.4f} "
            f"(best_epoch {run_info['best_epoch']}), F1 macro test "
            f"{scores['test_f1_macro']:.4f} sur {int(scores['test_samples'])} images. "
            "Candidat Staging ; selection sur la validation par compare.py."
        ),
    )
    client.set_model_version_tag(model_name, version, "config", name)
    return int(version)


def main(argv=None):
    args = parse_args(argv)
    with open("params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    cfg, ml_cfg = params["train"], params["mlflow"]
    name = config_name(args.arch, args.strategy)
    model_dir, metrics_dir = MODEL_DIR / name, METRICS_DIR / name
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(model_dir / "run_info.json", "r", encoding="utf-8") as f:
        run_info = json.load(f)
    classes = run_info["classes"]

    model = load_trained_model(
        args.arch, args.strategy, len(classes), model_dir / "model.pt"
    )
    test_set = EuroSATDataset(
        PROCESSED_DIR / "test.csv", build_transforms(cfg["img_size"], train=False)
    )
    loader = DataLoader(
        test_set, batch_size=cfg["batch_size"], num_workers=cfg["num_workers"]
    )
    device, _ = detect_device()
    y_true, y_pred, confidence = predict(model, loader, device)

    total, _ = count_parameters(model)
    scores = compute_scores(y_true, y_pred)
    scores.update(
        {
            "latency_ms_cpu_torch_b1": measure_latency_ms(model, cfg["img_size"]),
            "model_size_mb": (model_dir / "model.pt").stat().st_size / 1e6,
            "params_total": total,
            "test_samples": len(y_true),
        }
    )
    scores = {k: round(float(v), 4) for k, v in scores.items()}
    with open(metrics_dir / "scores.json", "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)

    # Predictions par image : analyse d'erreurs et test de McNemar (compare.py)
    pd.DataFrame(
        {
            "path": test_set.df["path"],
            "label_idx": y_true,
            "pred_idx": y_pred,
            "confidence": np.round(confidence, 6),
            "correct": (y_true == y_pred).astype(int),
        }
    ).to_csv(metrics_dir / "test_predictions.csv", index=False)

    report = classification_report(
        y_true,
        y_pred,
        labels=range(len(classes)),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    with open(metrics_dir / "classification_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    matrix = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    with open(metrics_dir / "confusion_matrix.json", "w", encoding="utf-8") as f:
        json.dump({"labels": classes, "matrix": matrix.tolist()}, f, indent=2)
    plot_confusion(
        y_true,
        y_pred,
        classes,
        f"Matrice de confusion - test ({name})",
        metrics_dir / "confusion_matrix.png",
    )

    mlflow.set_tracking_uri(ml_cfg["tracking_uri"])
    with mlflow.start_run(run_id=run_info["run_id"]):
        mlflow.log_metrics(scores)
        mlflow.log_metrics({f"test_f1_{c}": report[c]["f1-score"] for c in classes})
        for artifact in (
            "confusion_matrix.png",
            "confusion_matrix.json",
            "classification_report.json",
            "test_predictions.csv",
        ):
            mlflow.log_artifact(str(metrics_dir / artifact), "evaluation")

    model_name = ml_cfg["registered_model"]
    version = register_staging(run_info["run_id"], model_name, name, run_info, scores)
    registry = {
        "registered_model": model_name,
        "model_version": version,
        "stage": "Staging",
        "run_id": run_info["run_id"],
        "config": name,
    }
    with open(metrics_dir / "registry.json", "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)

    for k, v in scores.items():
        print(f"[evaluate] {name} {k}: {v}")
    print(f"[evaluate] {model_name} v{version} ({name}) -> Staging")


if __name__ == "__main__":
    main()
