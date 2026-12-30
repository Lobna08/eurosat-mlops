"""
Orchestration Prefect 3 (conventions du chapitre 6 : @task, @flow, quality gate).

    python src/pipeline.py                    # controles seulement
    python src/pipeline.py --allow-training   # autorise dvc repro si besoin

DAG : donnees (DVC) -> stages DVC -> quality gate -> drift.

DVC reste le moteur du pipeline ML : Prefect n'entraine rien lui-meme, il enchaine les
controles, relance en cas de panne passagere et trace chaque run. Le flow ne promeut
jamais de modele : une alerte de drift est ecrite dans les logs, la decision de
reentrainer reste humaine.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from prefect import flow, get_run_logger, task

from src.monitoring.drift import run_drift_check

SERVING_MANIFEST = Path("backend/serving.json")
F1_THRESHOLD = 0.95


def dvc(*args):
    """Lance une commande DVC et retourne sa sortie ; erreur si elle echoue."""
    result = subprocess.run(
        [sys.executable, "-m", "dvc", *args], capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"dvc {' '.join(args)} a echoue : {result.stderr.strip()}")
    return result.stdout


# Retries : DVC peut etre verrouille un instant par une autre commande.
@task(name="Verification des donnees", retries=3, retry_delay_seconds=10)
def check_data():
    """Les images de data/raw sont exactement celles versionnees par DVC."""
    changes = json.loads(dvc("status", "--json", "data/raw.dvc"))
    if changes:
        raise RuntimeError(
            f"data/raw differe de data/raw.dvc : {changes}. Lancer dvc pull."
        )
    print("[Donnees] data/raw conforme a data/raw.dvc")


@task(name="Etat des stages DVC")
def changed_stages():
    changes = json.loads(dvc("status", "--json"))
    print(f"[DVC] {len(changes)} stage(s) modifie(s)")
    return sorted(changes)


@task(name="Reentrainement (dvc repro)")
def reproduce():
    subprocess.run([sys.executable, "-m", "dvc", "repro"], check=True)


@task(name="Lecture des metriques")
def served_val_f1(path=SERVING_MANIFEST):
    """F1 macro de VALIDATION du format servi (ONNX INT8), lu dans serving.json."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    for metrics in manifest["validation_metrics"]:
        if metrics["measured_format"] == manifest["model_format"]:
            return metrics["val_f1_macro"]
    raise RuntimeError(f"Pas de F1 de validation pour {manifest['model_format']}")


@task(name="Quality gate")
def quality_gate(val_f1, threshold=F1_THRESHOLD):
    """Coupe-circuit : une exception arrete le flow si le F1 est insuffisant."""
    if not val_f1 >= threshold:
        raise ValueError(
            f"Modele rejete : F1 macro validation={val_f1} < seuil={threshold}"
        )
    print(f"[Quality gate] Modele accepte : F1 macro {val_f1} >= {threshold}")
    return True


@task(name="Controle du drift")
def check_drift():
    """Alerte dans les logs, sans arreter le flow ni declencher d'action."""
    logger = get_run_logger()
    report = run_drift_check()
    for name, lot in report["lots"].items():
        text = f"{name} : {lot['status']}, PSI max {lot['psi_max']:.3f}"
        text += f" ({lot['psi_max_feature']})"
        if lot["status"] == "stable":
            logger.info("[Drift] %s", text)
        else:
            logger.warning("[ALERTE DRIFT] %s. Aucune action automatique.", text)
    return {name: lot["status"] for name, lot in report["lots"].items()}


def alert_on_failure(flow, flow_run, state):
    print(f"[ALERTE CRITIQUE] {flow.name} / {flow_run.name} : {state.message}")


@flow(name="Pipeline EuroSAT", log_prints=True, on_failure=[alert_on_failure])
def ml_pipeline(allow_training: bool = False):
    check_data()
    stages = changed_stages()
    if stages and not allow_training:
        raise RuntimeError(
            f"Flow arrete : stages DVC modifies {stages}. Aucun entrainement lance ; "
            "relancer avec allow_training=True pour autoriser dvc repro."
        )
    if stages:
        reproduce()
    val_f1 = served_val_f1()
    quality_gate(val_f1)
    return {"val_f1_macro": val_f1, "drift": check_drift()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--allow-training", action="store_true")
    ml_pipeline(allow_training=parser.parse_args().allow_training)
