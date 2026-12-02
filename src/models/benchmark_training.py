"""
Benchmark du temps d'entrainement (hors pipeline DVC), SANS reentrainer les modeles.

    python src/models/benchmark_training.py                    # 4 configs, 2 epochs
    python src/models/benchmark_training.py --configs vit_b_16_partial --epochs 1

Pourquoi : les temps/epoch du ViT-B/16 loggés par le stage train ont ete mesures
dans des conditions non controlees (alimentation, throttling). Ce script les
re-mesure dans des conditions documentees (Mac sur secteur), avec exactement la
meme boucle que train.py (train_one_epoch / validate, memes loaders, meme
augmentation, meme batch, memes groupes de LR, meme warm-up exclu).

Ce que le script NE fait PAS :
  - il n'ecrit rien dans models/ (model.pt, run_info.json intacts) ;
  - il n'utilise pas MLflow, ni le Model Registry, ni dvc.lock ;
  - les poids obtenus apres 1-2 epochs sont jetes : seuls les temps comptent.

Mesures, par configuration (metrics/benchmark_training/<config>.json) :
  - par epoch : temps train, temps validation, debit train "stabilise"
    (img/s hors `warmup_batches` premiers batchs), memoire MPS max ;
  - epoch 1 brute rapportee a part (compilation des kernels MPS, demarrage des
    workers) ; moyenne calculee sur les epochs 2+ si --epochs >= 2 ;
  - contexte : device, version torch, source d'alimentation (pmset), date.
Le telechargement des poids ImageNet a lieu avant le chronometrage.
"""

import os

# Comme train.py : doit etre defini avant `import torch`.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import datetime
import json
import platform
import statistics
import subprocess
from pathlib import Path

import torch
from torch import nn

from src.data.dataset import PROCESSED_DIR
from src.models.architecture import (
    ARCHS,
    STRATEGIES,
    build_model,
    config_name,
    param_groups,
    set_train_mode,
)
from src.models.train import (
    PeakMemory,
    detect_device,
    load_params,
    make_loader,
    set_seed,
    train_one_epoch,
    validate,
)

OUT_DIR = Path("metrics/benchmark_training")
ALL_CONFIGS = [config_name(a, s) for a in ARCHS for s in STRATEGIES]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark temps d'entrainement")
    parser.add_argument("--configs", nargs="+", default=ALL_CONFIGS)
    parser.add_argument("--epochs", type=int, default=2, choices=[1, 2, 3])
    parser.add_argument(
        "--allow-battery",
        action="store_true",
        help="mesurer meme sur batterie (sinon le script refuse)",
    )
    return parser.parse_args(argv)


def power_source():
    """Source d'alimentation macOS ('AC Power', 'Battery Power') ou 'unknown'."""
    try:
        out = subprocess.run(
            ["pmset", "-g", "batt"], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    first = out.splitlines()[0] if out else ""
    return first.split("'")[1] if first.count("'") >= 2 else "unknown"


def split_config(name):
    for arch in ARCHS:
        for strategy in STRATEGIES:
            if config_name(arch, strategy) == name:
                return arch, strategy
    raise ValueError(f"Configuration inconnue : {name} (attendu : {ALL_CONFIGS})")


def benchmark(arch, strategy, cfg, seed, epochs, device, num_classes):
    set_seed(seed)
    # Poids ImageNet charges (et telecharges si besoin) avant tout chronometrage
    model = build_model(arch, strategy, num_classes).to(device)
    loaders = {
        "train": make_loader("train", cfg, train=True, seed=seed),
        "val": make_loader("val", cfg, train=False, seed=seed),
    }
    optimizer = torch.optim.AdamW(
        param_groups(model, arch, strategy, cfg["lr_head"], cfg["lr_backbone"]),
        weight_decay=cfg["weight_decay"],
    )
    criterion = nn.CrossEntropyLoss()
    memory = PeakMemory(device)
    rows = []
    for epoch in range(1, epochs + 1):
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
        val = validate(model, loaders["val"], criterion, device, memory)
        row["val_s"] = val["val_s"]
        row["epoch_s"] = row["train_s"] + row["val_s"]
        row["peak_memory_gb"] = memory.gb
        rows.append(
            {k: v for k, v in row.items() if k not in ("train_loss", "train_acc")}
        )
        print(
            f"[bench] {config_name(arch, strategy)} epoch {epoch} : "
            f"{row['epoch_s']:.1f} s, {row['train_img_per_s_steady']:.1f} img/s"
        )
    later = rows[1:]
    return {
        "epochs": rows,
        "epoch1_s_raw": rows[0]["epoch_s"],
        "mean_epoch_s_excl_epoch1": (
            statistics.mean(r["epoch_s"] for r in later) if later else None
        ),
        "train_img_per_s_steady_excl_epoch1": (
            statistics.mean(r["train_img_per_s_steady"] for r in later)
            if later
            else None
        ),
        "peak_memory_gb": memory.gb,
    }


def main(argv=None):
    args = parse_args(argv)
    source = power_source()
    if source != "AC Power" and not args.allow_battery:
        raise SystemExit(
            f"Alimentation : {source}. Brancher le Mac sur secteur "
            "(ou --allow-battery pour mesurer quand meme)."
        )
    params = load_params()
    cfg, seed = params["train"], params["seed"]
    with open(PROCESSED_DIR / "split_report.json", "r", encoding="utf-8") as f:
        classes = json.load(f)["classes"]
    device, device_name = detect_device()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for name in args.configs:
        arch, strategy = split_config(name)
        result = {
            "config": name,
            "date": datetime.datetime.now().isoformat(timespec="seconds"),
            "power_source": source,
            "device": device.type,
            "device_name": device_name,
            "machine": platform.platform(),
            "torch_version": torch.__version__,
            "batch_size": cfg["batch_size"],
            "num_workers": cfg["num_workers"],
            "warmup_batches": cfg["warmup_batches"],
            "augmentation": cfg["augmentation"],
            **benchmark(arch, strategy, cfg, seed, args.epochs, device, len(classes)),
        }
        path = OUT_DIR / f"{name}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"[bench] {name} -> {path}")
        if device.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
