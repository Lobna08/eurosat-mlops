"""
Effet de la seed d'entrainement (mesure HORS pipeline DVC), strategie partial.

    PYTHONPATH=. python src/models/train_seed.py --arch {resnet50,vit_b_16} --seed 43

Le split reste FIXE (data/processed/*.csv, seed 42). La seed passee ici ne change
que l'initialisation de la tete, l'ordre des batchs et l'augmentation. Boucle,
modele, loaders et reglages sont ceux de train.py / params.yaml.

Le meilleur epoch (F1 macro de validation) est evalue sur val et sur test.
Sorties dans <out-dir>/<arch>_partial_seed<seed>/ (hors du depot) : model.pt,
train_history.csv, val_predictions.csv, test_predictions.csv, results.json.
Un dossier existant n'est jamais ecrase. MLflow : experience EuroSAT-Seeds, aucun
ajout au Model Registry ; le modele servi n'est pas concerne.

--smoke-batches N : essai sur N batchs et 2 epochs, avec sa propre base MLflow dans
le dossier de sortie (les resultats ne valent rien, seul le deroulement compte).
"""

import argparse
import json
import subprocess
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch

from src.data.dataset import PROCESSED_DIR
from src.models.architecture import (
    ARCHS,
    build_model,
    config_name,
    count_parameters,
    load_trained_model,
)
from src.models.evaluate import compute_scores, predict
from src.models.train import (
    PeakMemory,
    dataset_version,
    detect_device,
    fit,
    load_params,
    make_loader,
    set_seed,
)

STRATEGY = "partial"
EXPERIMENT = "EuroSAT-Seeds"
OUT_DIR = Path.home() / "eurosat-measures" / "seeds"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Effet de la seed d'entrainement")
    parser.add_argument("--arch", required=True, choices=ARCHS)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--smoke-batches", type=int, default=None)
    return parser.parse_args(argv)


def shrink(loader, n_batches):
    """Essai rapide : garde n_batches batchs tires au hasard (CSV tries par classe)."""
    dataset = loader.dataset
    dataset.df = dataset.df.sample(n_batches * loader.batch_size, random_state=0)


def evaluate_split(model, loader, device, path):
    """Predictions par image ecrites dans `path` ; retourne F1 macro et accuracy."""
    y_true, y_pred, confidence = predict(model, loader, device)
    pd.DataFrame(
        {
            "path": loader.dataset.df["path"].to_numpy(),
            "label_idx": y_true,
            "pred_idx": y_pred,
            "confidence": np.round(confidence, 6),
            "correct": (y_true == y_pred).astype(int),
        }
    ).to_csv(path, index=False)
    scores = compute_scores(y_true, y_pred)
    return float(scores["test_f1_macro"]), float(scores["test_accuracy"])


def main(argv=None):
    args = parse_args(argv)
    params = load_params()
    cfg, smoke = dict(params["train"]), args.smoke_batches
    name = f"{config_name(args.arch, STRATEGY)}_seed{args.seed}"
    out = args.out_dir.expanduser() / (f"smoke_{name}" if smoke else name)
    out.mkdir(parents=True, exist_ok=False)  # n'ecrase jamais un run precedent
    if smoke:
        cfg["max_epochs"] = 2
        mlflow.set_tracking_uri(f"sqlite:///{out / 'mlflow.db'}")
        mlflow.create_experiment(EXPERIMENT, (out / "mlruns").as_uri())
    else:
        mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(EXPERIMENT)

    with open(PROCESSED_DIR / "split_report.json", "r", encoding="utf-8") as f:
        classes = json.load(f)["classes"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    set_seed(args.seed)
    device, device_name = detect_device()

    with mlflow.start_run(run_name=name) as run:
        print(f"[seed] {name} -> {out} (run {run.info.run_id})")
        model = build_model(args.arch, STRATEGY, len(classes)).to(device)
        total, trainable = count_parameters(model)
        loaders = {
            split: make_loader(split, cfg, train=split == "train", seed=args.seed)
            for split in ("train", "val", "test")
        }
        if smoke:
            for loader in loaders.values():
                shrink(loader, smoke)
        mlflow.log_params(
            {
                **cfg,
                "arch": args.arch,
                "strategy": STRATEGY,
                "seed": args.seed,
                "split_seed": params["seed"],
                "params_total": total,
                "params_trainable": trainable,
                **{f"{k}_images": len(v.dataset) for k, v in loaders.items()},
            }
        )
        mlflow.set_tags(
            {
                "purpose": "effet de la seed d'entrainement, split fixe",
                "dataset_dvc_md5": dataset_version(),
                "git_commit": commit,
                "device_name": device_name,
                "torch_version": torch.__version__,
            }
        )

        history, summary = fit(
            model, args.arch, STRATEGY, loaders, cfg, device, PeakMemory(device)
        )
        torch.save(model.cpu().state_dict(), out / "model.pt")
        history.to_csv(out / "train_history.csv", index=False)

        # Relit le fichier sauvegarde : ce sont ces poids-la qui sont evalues.
        best = load_trained_model(args.arch, STRATEGY, len(classes), out / "model.pt")
        scores = {}
        for split in ("val", "test"):
            f1, acc = evaluate_split(
                best, loaders[split], device, out / f"{split}_predictions.csv"
            )
            scores[f"{split}_f1_macro"] = f1
            scores[f"{split}_accuracy"] = acc
        # La relecture doit redonner la validation mesuree pendant l'entrainement.
        gap = abs(scores["val_f1_macro"] - summary["best_val_f1_macro"])
        results = {
            "arch": args.arch,
            "strategy": STRATEGY,
            "seed": args.seed,
            "split_seed": params["seed"],
            "smoke": bool(smoke),
            "run_id": run.info.run_id,
            "git_commit": commit,
            **{k: float(v) for k, v in summary.items()},
            "best_epoch": summary["best_epoch"],
            "stopped_epoch": summary["stopped_epoch"],
            **scores,
            "val_f1_reload_gap": gap,
        }
        with open(out / "results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        # Prefixe final_ : val_f1_macro est deja la courbe par epoch loggee par fit.
        mlflow.log_metrics(summary)
        mlflow.log_metrics({f"final_{k}": v for k, v in scores.items()})
        for artifact in (
            "results.json",
            "train_history.csv",
            "val_predictions.csv",
            "test_predictions.csv",
        ):
            mlflow.log_artifact(str(out / artifact), "seed_results")
        print(
            f"[seed] {name} termine : best_epoch={summary['best_epoch']} "
            f"stopped_epoch={summary['stopped_epoch']} "
            + " ".join(f"{k}={v:.4f}" for k, v in scores.items())
            + f" ecart_relecture_val={gap:.1e}"
        )


if __name__ == "__main__":
    main()
