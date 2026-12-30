"""
Test final des reglages retenus par la recherche d'hyperparametres (HORS DVC).

    PYTHONPATH=. python experiments/tuning/final_test.py

Le choix est fige avant ce script (commit d075c6b) : ResNet50 a 3e-5 et ViT-B/16 a
1e-5 + warm-up/cosine. Chaque fichier de poids (seeds 42 et 43) est evalue UNE SEULE
FOIS sur le test ; un poids deja evalue n'est jamais relance. Avant toute lecture du
test, les 4 poids doivent redonner exactement leur F1 macro de validation.

Ce test n'est pas vierge : il a deja servi a evaluer les modeles de reference.

McNemar exact, pour chaque seed : ViT regle / ResNet50 regle, ViT regle / ViT
reference, ResNet50 regle / ResNet50 reference. 6 tests, correction de Bonferroni.
Sorties : metrics/tuning/test/ et un run `final-test` dans EuroSAT-Tuning. Aucun ajout
au Model Registry : le modele servi (v4) ne change pas, quel que soit le resultat.
"""

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from src.data.dataset import PROCESSED_DIR
from src.models.architecture import config_name, load_trained_model
from src.models.compare import mcnemar_exact
from src.models.evaluate import compute_scores, predict
from src.models.train import dataset_version, detect_device, load_params, make_loader
from src.models.tune import EXPERIMENT, STRATEGY, git, write_json

WEIGHTS_DIR = Path("experiments/tuning")
METRICS_DIR = Path("metrics")
TUNING_DIR = METRICS_DIR / "tuning"
OUT_DIR = TUNING_DIR / "test"
RETAINED = {"resnet50": "lr_3e-5", "vit_b_16": "warmup_cosine"}
SEEDS = (42, 43)
ALPHA = 0.05


def tuned_name(arch, seed):
    return f"{arch}_{RETAINED[arch]}_seed{seed}"


def reference_dir(arch, seed):
    name = config_name(arch, STRATEGY)
    return METRICS_DIR / name if seed == 42 else METRICS_DIR / f"seeds/{name}_seed43"


def load_model(arch, seed, classes):
    path = WEIGHTS_DIR / f"{tuned_name(arch, seed)}.pt"
    return load_trained_model(arch, STRATEGY, len(classes), path)


def check_validation(arch, seed, classes, loader, device):
    """Les poids versionnes sont bien ceux du run : meme F1 de validation."""
    path = TUNING_DIR / f"seed{seed}" / arch / RETAINED[arch] / "results.json"
    expected = json.loads(path.read_text(encoding="utf-8"))
    y_true, y_pred, _ = predict(load_model(arch, seed, classes), loader, device)
    f1 = compute_scores(y_true, y_pred)["test_f1_macro"]  # nom generique de evaluate
    if abs(f1 - expected["val_f1_macro"]) > 1e-9:
        raise RuntimeError(f"{path} : F1 val {f1} != {expected['val_f1_macro']}")
    print(f"[final] {tuned_name(arch, seed)} : F1 val retrouve ({f1:.6f})")
    return expected["run_id"]


def evaluate_test(arch, seed, classes, loader, device):
    """Une seule evaluation par poids : le resultat existant est relu."""
    out = OUT_DIR / tuned_name(arch, seed)
    if (out / "scores.json").exists():
        print(f"[final] {out.name} deja evalue, non relance")
        return
    y_true, y_pred, confidence = predict(
        load_model(arch, seed, classes), loader, device
    )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "path": loader.dataset.df["path"],
            "label_idx": y_true,
            "pred_idx": y_pred,
            "confidence": np.round(confidence, 6),
            "correct": (y_true == y_pred).astype(int),
        }
    ).to_csv(out / "test_predictions.csv", index=False)
    scores = {k: float(v) for k, v in compute_scores(y_true, y_pred).items()}
    scores["test_images"] = len(y_true)
    scores["test_errors"] = int((y_true != y_pred).sum())
    write_json(out / "scores.json", scores)


def run_mcnemar(predictions):
    """`predictions` : {(arch, 'tuned' | 'reference', seed): DataFrame}."""
    pairs = []
    for seed in SEEDS:
        pairs += [
            (("vit_b_16", "tuned", seed), ("resnet50", "tuned", seed)),
            (("vit_b_16", "tuned", seed), ("vit_b_16", "reference", seed)),
            (("resnet50", "tuned", seed), ("resnet50", "reference", seed)),
        ]
    results = []
    for a, b in pairs:
        left, right = predictions[a], predictions[b]
        if not left[["path", "label_idx"]].equals(right[["path", "label_idx"]]):
            raise ValueError(f"Images de test differentes : {a} / {b}")
        result = mcnemar_exact(left["correct"], right["correct"])
        corrected = min(1.0, result["p_value"] * len(pairs))
        results.append(
            {
                "seed": a[2],
                "a": f"{a[0]} {a[1]}",
                "b": f"{b[0]} {b[1]}",
                **result,
                "p_value_bonferroni": corrected,
                "significant": corrected < ALPHA,
            }
        )
    return results


def main():
    params = load_params()
    cfg, seed = params["train"], params["seed"]
    with open(PROCESSED_DIR / "split_report.json", "r", encoding="utf-8") as f:
        classes = json.load(f)["classes"]
    device, device_name = detect_device()
    models = [(arch, s) for arch in RETAINED for s in SEEDS]

    val_loader = make_loader("val", cfg, train=False, seed=seed)
    run_ids = {
        tuned_name(*m): check_validation(*m, classes, val_loader, device)
        for m in models
    }
    test_loader = make_loader("test", cfg, train=False, seed=seed)
    for m in models:
        evaluate_test(*m, classes, test_loader, device)

    predictions, scores = {}, {}
    for arch, s in models:
        out = OUT_DIR / tuned_name(arch, s)
        reference = pd.read_csv(reference_dir(arch, s) / "test_predictions.csv")
        predictions[arch, "tuned", s] = pd.read_csv(out / "test_predictions.csv")
        predictions[arch, "reference", s] = reference
        tuned = json.loads((out / "scores.json").read_text(encoding="utf-8"))
        ref = compute_scores(reference["label_idx"], reference["pred_idx"])
        scores[tuned_name(arch, s)] = {
            "training_run_id": run_ids[tuned_name(arch, s)],
            "tuned": tuned,
            "reference": {
                "test_f1_macro": float(ref["test_f1_macro"]),
                "test_accuracy": float(ref["test_accuracy"]),
                "test_errors": int((reference["correct"] == 0).sum()),
            },
        }
    commit = git("rev-parse", "HEAD")
    summary = {
        "frozen_choice_commit": "d075c6b",
        "git_commit": commit,
        "note": "test deja utilise pour evaluer les modeles de reference",
        "scores": scores,
        "mcnemar": run_mcnemar(predictions),
    }
    write_json(OUT_DIR / "final_test.json", summary)

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="final-test") as run:
        mlflow.log_params({f"run_{k}": v for k, v in run_ids.items()})
        mlflow.set_tags(
            {
                "purpose": "test final des reglages retenus",
                "test_status": summary["note"],
                "git_commit": commit,
                "dataset_dvc_md5": dataset_version(),
                "device_name": device_name,
            }
        )
        for name, values in scores.items():
            mlflow.log_metrics({f"{name}_{k}": v for k, v in values["tuned"].items()})
        mlflow.log_artifacts(str(OUT_DIR), "final_test")
        print(f"[final] run MLflow {run.info.run_id}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
