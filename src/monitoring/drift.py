"""
Detection de drift sur les images d'entree : PSI par rapport au train.

    python src/monitoring/drift.py

1. Cinq statistiques par image (pixels 0-255) : luminosite et contraste (moyenne et
   ecart-type du niveau de gris), moyenne de chaque canal R, V, B.
2. Pour chacune, PSI entre un lot et le train, sur 10 classes delimitees par les
   deciles du train.
3. Deux lots disjoints de 500 images de VALIDATION, seed fixe : un lot normal, et un
   lot SIMULE dont les pixels sont multiplies par DARKEN_FACTOR. Ce second lot n'est
   pas un vrai drift observe : il sert a verifier que l'alerte se declenche.

Lots, facteur et seuils ont ete fixes avant le premier calcul. Le test n'est jamais
lu et aucun modele n'est charge. Le PSI compare les images, pas les predictions : un
drift signale un changement des entrees, pas une baisse mesuree du F1.
"""

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from PIL import Image

PROCESSED_DIR = Path("data/processed")
REPORT = Path("metrics/monitoring/drift_report.json")
EXPERIMENT = "EuroSAT-Monitoring"
FEATURES = ("luminosite", "contraste", "moyenne_r", "moyenne_v", "moyenne_b")

N_BINS = 10
# Usage courant du PSI : < 0,1 stable ; 0,1 a 0,25 a surveiller ; > 0,25 drift.
WATCH_THRESHOLD, DRIFT_THRESHOLD = 0.10, 0.25
# Plancher des proportions : une classe vide donnerait un logarithme infini.
MIN_SHARE = 1e-4

LOT_SIZE, LOT_SEED = 500, 42
DARKEN_FACTOR = 0.6
NORMAL_LOT, SIMULATED_LOT = "validation_normal", "validation_assombri_simule"


def image_features(image, factor=1.0):
    """Les cinq statistiques d'une image PIL ; factor < 1 l'assombrit avant calcul."""
    image = image.convert("RGB")
    if factor != 1.0:
        image = image.point(lambda value: round(value * factor))
    gray = np.asarray(image.convert("L"), dtype=np.float64)
    red, green, blue = np.asarray(image, dtype=np.float64).mean(axis=(0, 1))
    return gray.mean(), gray.std(), red, green, blue


def compute_features(paths, factor=1.0):
    rows = []
    for path in paths:
        with Image.open(path) as image:
            rows.append(image_features(image, factor))
    return pd.DataFrame(rows, columns=FEATURES)


def psi(reference, current, n_bins=N_BINS):
    """Population Stability Index, classes = quantiles de la reference.

    Somme de (p_lot - p_ref) * ln(p_lot / p_ref). Les classes extremes sont ouvertes :
    une valeur jamais vue dans la reference est comptee, pas ignoree."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1)[1:-1]))

    def shares(values):
        bins = np.searchsorted(edges, values, side="right")
        counts = np.bincount(bins, minlength=len(edges) + 1)
        return np.clip(counts / len(values), MIN_SHARE, None)

    p_ref, p_cur = shares(np.asarray(reference)), shares(np.asarray(current))
    return float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))


def psi_status(value):
    if value > DRIFT_THRESHOLD:
        return "drift"
    return "a_surveiller" if value >= WATCH_THRESHOLD else "stable"


def compare_lot(reference, current):
    """PSI et statut par variable ; le statut du lot est celui du pire PSI."""
    values = {name: psi(reference[name], current[name]) for name in FEATURES}
    worst = max(values, key=values.get)
    return {
        "n_images": len(current),
        "status": psi_status(values[worst]),
        "psi_max": round(values[worst], 6),
        "psi_max_feature": worst,
        "features": {
            name: {
                "psi": round(value, 6),
                "status": psi_status(value),
                "mean_reference": round(float(reference[name].mean()), 3),
                "mean_lot": round(float(current[name].mean()), 3),
            }
            for name, value in values.items()
        },
    }


def draw_lots(val_paths, size=LOT_SIZE, seed=LOT_SEED):
    """Deux lots disjoints, tires au hasard dans la validation."""
    drawn = pd.Series(sorted(val_paths)).sample(2 * size, random_state=seed)
    return list(drawn.iloc[:size]), list(drawn.iloc[size:])


def build_report(train_paths, val_paths, size=LOT_SIZE):
    reference = compute_features(train_paths)
    normal, darkened = draw_lots(val_paths, size)
    lots = {
        NORMAL_LOT: {
            "simulated": False,
            **compare_lot(reference, compute_features(normal)),
        },
        SIMULATED_LOT: {
            "simulated": True,
            "darken_factor": DARKEN_FACTOR,
            **compare_lot(reference, compute_features(darkened, DARKEN_FACTOR)),
        },
    }
    return {
        "reference": {"split": "train", "n_images": len(reference)},
        "n_bins": N_BINS,
        "thresholds": {"watch": WATCH_THRESHOLD, "drift": DRIFT_THRESHOLD},
        "lot_seed": LOT_SEED,
        "lots": lots,
    }


def log_to_mlflow(report, tracking_uri):
    """Un run par lot : memes noms de metriques, donc comparables dans l'interface."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    for name, lot in report["lots"].items():
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({"lot": name, "simulated": lot["simulated"]})
            mlflow.set_tag("drift_status", lot["status"])
            mlflow.log_params(
                {
                    "reference": report["reference"]["split"],
                    "n_reference": report["reference"]["n_images"],
                    "n_images": lot["n_images"],
                    "n_bins": report["n_bins"],
                    "lot_seed": report["lot_seed"],
                    "darken_factor": lot.get("darken_factor", 1.0),
                }
            )
            mlflow.log_metrics(
                {f"psi_{key}": value["psi"] for key, value in lot["features"].items()}
            )
            mlflow.log_metric("psi_max", lot["psi_max"])
            mlflow.log_dict(report, "drift_report.json")


def run_drift_check():
    """Calcule le rapport, l'ecrit en JSON et le logue dans MLflow."""
    with open("params.yaml", "r", encoding="utf-8") as f:
        tracking_uri = yaml.safe_load(f)["mlflow"]["tracking_uri"]
    train = pd.read_csv(PROCESSED_DIR / "train.csv")["path"]
    val = pd.read_csv(PROCESSED_DIR / "val.csv")["path"]
    report = build_report(train, val)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log_to_mlflow(report, tracking_uri)
    return report


def main():
    for name, lot in run_drift_check()["lots"].items():
        print(f"[drift] {name} : {lot['status']}")
        for feature, value in lot["features"].items():
            print(f"[drift]   {feature:<11} PSI {value['psi']:.4f} {value['status']}")
    print(f"[drift] Rapport : {REPORT}")


if __name__ == "__main__":
    main()
