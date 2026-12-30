"""
Genere backend/serving.json : le contrat entre le Model Registry et l'API.

Ce n'est PAS un stage DVC : on le relance a la main apres chaque promotion en
Production (src/models/promote.py), puis on commite le fichier. Aucune valeur
n'est saisie a la main, tout est relu a la source :
  - MLflow Model Registry : version en Production, stage, run_id, config ;
  - tags du run : serving_artifact (ONNX loggue) et serving_md5 (empreinte) ;
  - metrics/<config>/export.json : F1 (batch 8) et latence du format servi ;
  - metriques du run test_*_<fmt>_b1 : F1 en batch 1, mode de l'API
    (src/models/measure_serving.py, a lancer avant ce script) ;
  - metriques du run sur la validation : best_val_* (PyTorch, entrainement) et
    <fmt>_*_val_b1 (format servi, src/models/check_int8_val.py) ;
  - models/<config>/onnx/model_metadata.json : classes et pretraitement.

L'API ne lit que ce fichier (versionne dans Git) et le .onnx (DVC). Le MD5 de
reference vit donc dans Git, separe du modele : remplacer le .onnx sans
regenerer ce manifeste empeche l'API de demarrer.

    python src/models/serving_manifest.py
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import yaml
from mlflow.tracking import MlflowClient

MODEL_DIR = Path("models")
METRICS_DIR = Path("metrics")
OUTPUT = Path("backend/serving.json")

# Libelles affiches par l'API et le frontend. model_metadata.json (sortie du
# stage DVC export) les ecrit sans accents ; on les corrige ici plutot que dans
# export_onnx.py, pour ne pas invalider le stage export (dvc.lock).
DISPLAY_LABELS = {
    "degel partiel (dernier quart + tete)": "dégel partiel (dernier quart + tête)",
}


def display_label(text):
    for ascii_text, accented in DISPLAY_LABELS.items():
        text = text.replace(ascii_text, accented)
    return text


def file_md5(path, chunk_size=1 << 20):
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def production_version(client, name):
    versions = client.get_latest_versions(name, stages=["Production"])
    if len(versions) != 1:
        raise RuntimeError(f"{name} : {len(versions)} version(s) en Production")
    return versions[0]


def metric_timestamp(client, run_id, key):
    """Date (UTC, ISO 8601) a laquelle la metrique a ete logguee dans MLflow."""
    history = client.get_metric_history(run_id, key)
    if not history:
        raise RuntimeError(f"Metrique {key} absente du run {run_id}")
    ms = max(m.timestamp for m in history)
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat()


def build_manifest(client, registered_model, eval_batch_size):
    version = production_version(client, registered_model)
    run = client.get_run(version.run_id)
    tags, run_metrics = run.data.tags, run.data.metrics
    config = version.tags["config"]
    onnx_dir = MODEL_DIR / config / "onnx"

    with open(METRICS_DIR / config / "export.json", "r", encoding="utf-8") as f:
        export = json.load(f)
    with open(onnx_dir / "model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    fmt = export["retained_format"]
    onnx_name = "model.onnx" if fmt == "fp32" else f"model_{fmt}.onnx"
    if Path(tags["serving_artifact"]).name != onnx_name:
        raise RuntimeError(
            f"Tag serving_artifact={tags['serving_artifact']} != format retenu "
            f"{onnx_name}"
        )
    local_md5 = file_md5(onnx_dir / onnx_name)
    if local_md5 != tags["serving_md5"]:
        raise RuntimeError(
            f"MD5 local {local_md5} != tag serving_md5 {tags['serving_md5']}"
        )

    return {
        "model_name": registered_model,
        "registry_version": int(version.version),
        "registry_stage": version.current_stage,
        "run_id": version.run_id,
        "config": config,
        "architecture": display_label(metadata["architecture"]),
        "model_format": f"onnx-{fmt}",
        "onnx_file": f"{config}/onnx/{onnx_name}",
        "serving_artifact": tags["serving_artifact"],
        "serving_md5": tags["serving_md5"],
        "classes": metadata["classes"],
        "img_size": metadata["img_size"],
        "mean": metadata["mean"],
        "std": metadata["std"],
        "test_metrics": {
            "test_f1_macro": export[f"{fmt}_eval_f1_macro"],
            "test_accuracy": export[f"{fmt}_eval_accuracy"],
            "test_images": int(export[f"{fmt}_eval_images"]),
            # Quantification dynamique : l'echelle des activations est calculee
            # sur tout le batch, la F1 depend donc (un peu) de sa taille.
            "eval_batch_size": eval_batch_size,
        },
        # Mode servi (batch 1, comme /predict) : src/models/measure_serving.py
        "served_metrics": {
            "test_f1_macro": run_metrics[f"test_f1_macro_{fmt}_b1"],
            "test_accuracy": run_metrics[f"test_accuracy_{fmt}_b1"],
            "test_images": int(run_metrics[f"test_images_{fmt}_b1"]),
            "eval_batch_size": 1,
        },
        "served_metrics_logged_at": metric_timestamp(
            client, version.run_id, f"test_f1_macro_{fmt}_b1"
        ),
        # Validation : meme modele, deux formats. PyTorch est la mesure qui a servi
        # a choisir l'epoch et la configuration ; le format servi est un controle
        # fait apres coup.
        "validation_metrics": [
            {
                "measured_format": "pytorch",
                "val_f1_macro": round(run_metrics["best_val_f1_macro"], 6),
                "val_accuracy": round(run_metrics["best_val_acc"], 6),
                "val_images": int(run.data.params["val_images"]),
                "eval_batch_size": int(run.data.params["batch_size"]),
                "logged_at": metric_timestamp(
                    client, version.run_id, "best_val_f1_macro"
                ),
            },
            {
                "measured_format": f"onnx-{fmt}",
                "val_f1_macro": run_metrics[f"{fmt}_f1_macro_val_b1"],
                "val_accuracy": run_metrics[f"{fmt}_accuracy_val_b1"],
                "val_images": int(run.data.params["val_images"]),
                "eval_batch_size": 1,
                "logged_at": metric_timestamp(
                    client, version.run_id, f"{fmt}_f1_macro_val_b1"
                ),
            },
        ],
        "latency_ms_cpu_b1": export[f"{fmt}_latency_ms_b1"],
        "metrics_source": (
            f"stage DVC export ({METRICS_DIR / config / 'export.json'}), "
            f"ONNX Runtime CPU, Apple M5 (macOS) : F1 et accuracy en batch "
            f"{eval_batch_size}, latence en batch 1"
        ),
        "metrics_logged_at": metric_timestamp(
            client, version.run_id, f"onnx_{fmt}_latency_ms_b1"
        ),
    }


def main():
    with open("params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    ml_cfg = params["mlflow"]
    mlflow.set_tracking_uri(ml_cfg["tracking_uri"])
    manifest = build_manifest(
        MlflowClient(), ml_cfg["registered_model"], params["export"]["eval_batch_size"]
    )
    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(
        f"[serving] {OUTPUT} : {manifest['model_name']} v"
        f"{manifest['registry_version']} ({manifest['registry_stage']}), "
        f"{manifest['onnx_file']}, md5 {manifest['serving_md5']}"
    )


if __name__ == "__main__":
    main()
