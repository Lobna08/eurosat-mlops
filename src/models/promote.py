"""
Promotion manuelle du modele selectionne en Production (Model Registry, TP3).

Ce n'est PAS un stage DVC : la mise en Production est une decision humaine,
prise apres lecture de metrics/comparison.json. Sans --confirm, le script
affiche seulement ce qu'il ferait.

    python src/models/promote.py            # simulation
    python src/models/promote.py --confirm  # transition -> Production
"""

import argparse
import json

import mlflow
import yaml
from mlflow.tracking import MlflowClient


def main(argv=None):
    parser = argparse.ArgumentParser(description="Promotion en Production")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args(argv)

    with open("params.yaml", "r", encoding="utf-8") as f:
        ml_cfg = yaml.safe_load(f)["mlflow"]
    with open("metrics/comparison.json", "r", encoding="utf-8") as f:
        comparison = json.load(f)
    name = ml_cfg["registered_model"]
    version = comparison["selected_registry_version"]
    config = comparison["selected_config"]

    if not args.confirm:
        print(f"[promote] Simulation : {name} v{version} ({config}) -> Production")
        print("[promote] Relancer avec --confirm pour appliquer.")
        return

    mlflow.set_tracking_uri(ml_cfg["tracking_uri"])
    client = MlflowClient()
    client.transition_model_version_stage(
        name, version, stage="Production", archive_existing_versions=True
    )
    print(f"[promote] {name} v{version} ({config}) -> Production")


if __name__ == "__main__":
    main()
