"""
Stage DVC 'train' (matrix arch x strategy) : transfert ImageNet + tracking MLflow.

    python src/models/train.py --arch {resnet50,vit_b_16} \
                               --strategy {linear_probe,partial}

Protocole commun aux 4 configurations (params.yaml, section train) :
  - split stratifie du stage prepare (seed globale), test jamais lu ici ;
  - normalisation ImageNet, augmentation D4 en train seulement ;
  - AdamW, 2 groupes de LR (tete / backbone degele), sans scheduler ;
  - meme budget : max_epochs commun + early stopping de meme patience sur le
    F1 macro de VALIDATION ; best_epoch et stopped_epoch sont loggés.

Le modele retenu (meilleur epoch sur la validation) est sauvegarde et loggé dans
le run MLflow ; il n'est PAS enregistre dans le Model Registry ici :
l'enregistrement est fait par evaluate.py, une fois les metriques test connues.

Temps : chaque epoch est chronometree (train et validation separement, device
synchronise). Le debit "stabilise" exclut les `warmup_batches` premiers batchs
de chaque epoch (compilation des kernels MPS a la premiere epoch) ; le temps
moyen par epoch est calcule hors epoch 1, rapportee a part.
Memoire (MPS) : torch.mps.driver_allocated_memory(), memoire reservee par
l'allocateur Metal (cache compris), echantillonnee apres chaque batch ; son
maximum sert de proxy du pic (memoire unifiee : pas de compteur de pic natif).
"""

import os

# Doit etre defini AVANT `import torch` : PyTorch lit la variable au chargement du
# backend MPS. Les operations absentes de MPS retombent alors sur le CPU au lieu de
# lever NotImplementedError. setdefault : une valeur fournie par l'environnement
# (ex. PYTORCH_ENABLE_MPS_FALLBACK=0 pour reperer ces operations) reste prioritaire.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import copy
import json
import platform
import random
import statistics
import time
from pathlib import Path

import matplotlib
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
import yaml
from mlflow.models.signature import infer_signature
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from src.data.dataset import PROCESSED_DIR, EuroSATDataset, build_transforms
from src.models.architecture import (
    ARCHS,
    STRATEGIES,
    build_model,
    config_name,
    count_parameters,
    param_groups,
    set_train_mode,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODEL_DIR = Path("models")
METRICS_DIR = Path("metrics")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--arch", required=True, choices=ARCHS)
    parser.add_argument("--strategy", required=True, choices=STRATEGIES)
    return parser.parse_args(argv)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # tous les devices, MPS compris


def load_params():
    with open("params.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dataset_version():
    """Hash DVC de data/raw : relie le run MLflow a la version exacte des donnees."""
    with open("data/raw.dvc", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["outs"][0]["md5"]


def detect_device():
    """Device reellement disponible a l'execution, par ordre de preference.

    mps (GPU Apple, machine de dev) -> cuda (GPU NVIDIA) -> cpu (CI, Docker).
    Retourne (torch.device, nom lisible) et affiche le choix.
    """
    if torch.backends.mps.is_available():
        device, name = torch.device("mps"), f"Apple {platform.machine()} (MPS)"
    elif torch.cuda.is_available():
        device, name = torch.device("cuda"), torch.cuda.get_device_name(0)
    else:
        device, name = torch.device("cpu"), platform.processor() or platform.machine()
    fallback = os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    suffix = f", PYTORCH_ENABLE_MPS_FALLBACK={fallback}" if device.type == "mps" else ""
    print(f"[train] device : {device.type} ({name}{suffix})")
    return device, name


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


class PeakMemory:
    """Maximum de la memoire device observee apres chaque batch (en octets)."""

    def __init__(self, device):
        self.device = device
        self.peak = 0

    def sample(self):
        if self.device.type == "mps":
            self.peak = max(self.peak, torch.mps.driver_allocated_memory())
        elif self.device.type == "cuda":
            self.peak = max(self.peak, torch.cuda.max_memory_allocated())

    @property
    def gb(self):
        return self.peak / 1e9


class EarlyStopping:
    """Arret quand la metrique de validation ne s'ameliore plus pendant `patience`
    epochs consecutives. Amelioration = strictement superieure au meilleur."""

    def __init__(self, patience):
        self.patience = patience
        self.best = -float("inf")
        self.best_epoch = 0
        self.bad_epochs = 0

    def step(self, value, epoch):
        """Retourne True si `value` est le nouveau meilleur."""
        if value > self.best:
            self.best, self.best_epoch, self.bad_epochs = value, epoch, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self):
        return self.bad_epochs >= self.patience


def make_loader(split, cfg, train, seed):
    dataset = EuroSATDataset(
        PROCESSED_DIR / f"{split}.csv",
        build_transforms(
            cfg["img_size"], train=train, augmentation=cfg["augmentation"]
        ),
    )
    workers = cfg["num_workers"]
    return DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=train,
        num_workers=workers,
        persistent_workers=workers > 0,
        generator=torch.Generator().manual_seed(seed) if train else None,
    )


def train_one_epoch(model, loader, optimizer, criterion, device, memory, warmup):
    """Une passe sur le train. Pertes/accuracy calculees sur les batchs augmentes."""
    loss_sum, correct, seen = 0.0, 0, 0
    synchronize(device)
    t0 = time.perf_counter()
    t_steady, n_steady = None, 0
    for i, (images, targets) in enumerate(loader):
        if i == warmup:
            synchronize(device)
            t_steady, n_steady = time.perf_counter(), seen
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(targets)
        correct += (logits.argmax(1) == targets).sum().item()
        seen += len(targets)
        memory.sample()
    synchronize(device)
    end = time.perf_counter()
    steady = (seen - n_steady) / (end - t_steady) if t_steady else seen / (end - t0)
    return {
        "train_loss": loss_sum / seen,
        "train_acc": correct / seen,
        "train_s": end - t0,
        "train_img_per_s_steady": steady,
    }


@torch.no_grad()
def validate(model, loader, criterion, device, memory):
    model.eval()
    loss_sum, preds, labels = 0.0, [], []
    synchronize(device)
    t0 = time.perf_counter()
    for images, targets in loader:
        logits = model(images.to(device))
        loss_sum += criterion(logits, targets.to(device)).item() * len(targets)
        preds.append(logits.argmax(1).cpu())
        labels.append(targets)
        memory.sample()
    synchronize(device)
    y_pred, y_true = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    return {
        "val_loss": loss_sum / len(y_true),
        "val_acc": float((y_pred == y_true).mean()),
        "val_f1_macro": f1_score(y_true, y_pred, average="macro"),
        "val_s": time.perf_counter() - t0,
    }


def fit(model, arch, strategy, loaders, cfg, device, memory):
    """Boucle d'entrainement avec early stopping. Retourne (historique, resume)."""
    if cfg["optimizer"] != "adamw":
        raise ValueError(f"Optimiseur non supporte : {cfg['optimizer']} (adamw)")
    optimizer = torch.optim.AdamW(
        param_groups(model, arch, strategy, cfg["lr_head"], cfg["lr_backbone"]),
        weight_decay=cfg["weight_decay"],
    )
    criterion = nn.CrossEntropyLoss()
    stopper = EarlyStopping(cfg["patience"])
    history, best_state = [], None

    for epoch in range(1, cfg["max_epochs"] + 1):
        set_train_mode(model, arch, strategy)
        row = {"epoch": epoch}
        row.update(
            train_one_epoch(
                model,
                loaders["train"],
                optimizer,
                criterion,
                device,
                memory,
                cfg["warmup_batches"],
            )
        )
        row.update(validate(model, loaders["val"], criterion, device, memory))
        row["epoch_s"] = row["train_s"] + row["val_s"]
        row["peak_memory_gb"] = memory.gb
        history.append(row)
        mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)

        improved = stopper.step(row["val_f1_macro"], epoch)
        if improved:
            best_state = copy.deepcopy(
                {k: v.cpu() for k, v in model.state_dict().items()}
            )
        print(
            f"[train] epoch {epoch:02d} loss={row['train_loss']:.4f} "
            f"val_loss={row['val_loss']:.4f} val_f1={row['val_f1_macro']:.4f} "
            f"({row['epoch_s']:.0f} s){' *' if improved else ''}"
        )
        if stopper.should_stop:
            print(
                f"[train] early stopping : pas de progres depuis {cfg['patience']} ep."
            )
            break

    model.load_state_dict(best_state)
    later = [r["epoch_s"] for r in history[1:]]
    summary = {
        "best_epoch": stopper.best_epoch,
        "stopped_epoch": len(history),
        "best_val_f1_macro": stopper.best,
        "best_val_acc": history[stopper.best_epoch - 1]["val_acc"],
        "epoch1_s_raw": history[0]["epoch_s"],
        "mean_epoch_s_excl_epoch1": statistics.mean(later) if later else float("nan"),
        "train_img_per_s_steady_mean": statistics.mean(
            r["train_img_per_s_steady"] for r in history
        ),
        "total_fit_s": sum(r["epoch_s"] for r in history),
        "peak_memory_gb": memory.gb,
    }
    return pd.DataFrame(history), summary


def plot_history(history, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history["epoch"], history["train_loss"], label="train (augmente)")
    axes[0].plot(history["epoch"], history["val_loss"], label="val")
    axes[0].set_title("Cross-entropy loss")
    axes[1].plot(history["epoch"], history["train_acc"], label="train acc")
    axes[1].plot(history["epoch"], history["val_acc"], label="val acc")
    axes[1].plot(history["epoch"], history["val_f1_macro"], label="val F1 macro")
    axes[1].set_title("Accuracy / F1")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    params = load_params()
    seed, cfg, ml_cfg = params["seed"], params["train"], params["mlflow"]
    name = config_name(args.arch, args.strategy)
    set_seed(seed)
    device, device_name = detect_device()

    with open(PROCESSED_DIR / "split_report.json", "r", encoding="utf-8") as f:
        classes = json.load(f)["classes"]
    model_dir, metrics_dir = MODEL_DIR / name, METRICS_DIR / name
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(ml_cfg["tracking_uri"])
    mlflow.set_experiment(ml_cfg["experiment"])
    with mlflow.start_run(run_name=f"{args.arch}-{args.strategy}") as run:
        model = build_model(args.arch, args.strategy, len(classes)).to(device)
        total, trainable = count_parameters(model)
        loaders = {
            "train": make_loader("train", cfg, train=True, seed=seed),
            "val": make_loader("val", cfg, train=False, seed=seed),
        }

        mlflow.log_params({**cfg, "arch": args.arch, "strategy": args.strategy})
        mlflow.log_params(
            {
                "seed": seed,
                "num_classes": len(classes),
                "params_total": total,
                "params_trainable": trainable,
                "train_images": len(loaders["train"].dataset),
                "val_images": len(loaders["val"].dataset),
            }
        )
        mlflow.log_params(
            {f"subset_{k}": v for k, v in params["prepare"]["subset_per_class"].items()}
        )
        mlflow.set_tags(
            {
                "config": name,
                "dataset": "EuroSAT RGB",
                "dataset_dvc_md5": dataset_version(),
                "device": device.type,
                "device_name": device_name,
                "torch_version": torch.__version__,
                "memory_measure": "mps driver_allocated_memory, max apres chaque batch",
            }
        )

        memory = PeakMemory(device)
        history, summary = fit(
            model, args.arch, args.strategy, loaders, cfg, device, memory
        )
        mlflow.log_metrics(summary)

        history.to_csv(metrics_dir / "train_history.csv", index=False)
        plot_history(history, name, metrics_dir / "learning_curves.png")
        mlflow.log_artifact(
            str(metrics_dir / "learning_curves.png"), "diagnostic_plots"
        )
        mlflow.log_artifact(str(metrics_dir / "train_history.csv"), "diagnostic_plots")

        model = model.cpu().eval()
        torch.save(model.state_dict(), model_dir / "model.pt")
        example = torch.zeros(1, 3, cfg["img_size"], cfg["img_size"])
        with torch.no_grad():
            signature = infer_signature(example.numpy(), model(example).numpy())
        mlflow.pytorch.log_model(model, "model", signature=signature)

        run_info = {
            "run_id": run.info.run_id,
            "arch": args.arch,
            "strategy": args.strategy,
            "best_epoch": summary["best_epoch"],
            "stopped_epoch": summary["stopped_epoch"],
            "best_val_f1_macro": summary["best_val_f1_macro"],
            "classes": classes,
        }
        with open(model_dir / "run_info.json", "w", encoding="utf-8") as f:
            json.dump(run_info, f, indent=2)
        print(
            f"[train] {name} : best_epoch={summary['best_epoch']} "
            f"stopped_epoch={summary['stopped_epoch']} "
            f"best_val_f1={summary['best_val_f1_macro']:.4f} "
            f"(run {run.info.run_id}, modele logge, non enregistre)"
        )


if __name__ == "__main__":
    main()
