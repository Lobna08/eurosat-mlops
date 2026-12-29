"""
Recherche d'hyperparametres (HORS pipeline DVC) : lr_backbone, puis scheduler.

    PYTHONPATH=. python src/models/tune.py            # tout, avec reprise
    PYTHONPATH=. python src/models/tune.py --arch resnet50 --step lr_3e-6

ResNet50 partial et ViT-B/16 partial, seed 42, split fixe, meme budget pour les deux
(max_epochs et patience de params.yaml). Reference : le run DVC existant
(lr_backbone 1e-5, sans scheduler), relu dans metrics/, jamais relance.

REGLE, ecrite avant le lancement (29/12/2026) :
  - Phase A : lr_backbone 3e-6 et 3e-5, le reste inchange.
  - Phase B : lr_backbone au meilleur F1 macro de VALIDATION parmi 3e-6, 1e-5
    (reference) et 3e-5, meme si l'ecart est petit ; avec warm-up lineaire d'1 epoch
    puis cosine decay jusqu'a max_epochs (15). Le facteur s'applique aux deux groupes
    de LR (tete et backbone).
  - Choix final, par modele : meilleur F1 macro de validation des 3 essais. On GARDE
    LA REFERENCE si son gain est inferieur a 0,23 point (MIN_GAIN), ecart maximal
    observe entre les seeds 42 et 43. Meme seuil pour les deux modeles.
  - Le test n'est JAMAIS lu ici. Aucun ajout au Model Registry, modele servi inchange.

`fit` (train.py) n'est pas modifie : c'est une dependance DVC des entrainements. Le
scheduler agit par le hook PyTorch execute avant chaque pas d'optimiseur.

Sorties : <out-dir>/<arch>/<step>/ (model.pt, train_history.csv, results.json) et
<out-dir>/<arch>/decision.json. results.json, ecrit en dernier, marque un essai fini :
a la reprise, il n'est pas relance. Un essai interrompu est mis de cote (renomme) et
recommence depuis l'epoch 1.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import mlflow
import pandas as pd
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook

from src.data.dataset import PROCESSED_DIR
from src.models.architecture import ARCHS, build_model, config_name, count_parameters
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
EXPERIMENT = "EuroSAT-Tuning"
OUT_DIR = Path.home() / "eurosat-measures" / "tuning"
METRICS_DIR = Path("metrics")
SPLITS = ("train", "val")  # le test n'est jamais charge

REFERENCE = "reference"
PHASE_A = {"lr_3e-6": 3e-6, "lr_3e-5": 3e-5}
PHASE_B = "warmup_cosine"
STEPS = (*PHASE_A, PHASE_B)
WARMUP_EPOCHS = 1
MIN_GAIN = 0.0023  # 0,23 point de F1 macro de validation


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Recherche d'hyperparametres")
    parser.add_argument("--arch", choices=ARCHS)
    parser.add_argument("--step", choices=STEPS)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--smoke-batches", type=int, default=None)
    args = parser.parse_args(argv)
    if (args.arch is None) != (args.step is None):
        parser.error("--arch et --step vont ensemble")
    return args


def best_lr(val_f1):
    """Phase B : {lr: F1 macro val} -> meilleur lr."""
    return max(val_f1, key=val_f1.get)


def decide(reference_f1, trials):
    """Choix final : {essai: F1 macro val} -> (choix, meilleur essai, gain)."""
    best = max(trials, key=trials.get)
    gain = trials[best] - reference_f1
    return (best if gain >= MIN_GAIN else REFERENCE), best, gain


def warmup_cosine(step, warmup_steps, total_steps):
    """Facteur du LR au pas `step` (0 = premier) : lineaire, puis cosine vers 0."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


class WarmupCosine:
    """Regle le LR de tous les groupes avant chaque pas, le temps du bloc `with`."""

    def __init__(self, steps_per_epoch, max_epochs):
        self.warmup_steps = WARMUP_EPOCHS * steps_per_epoch
        self.total_steps = max_epochs * steps_per_epoch
        self.factors = []  # facteurs reellement appliques, un par pas

    def __enter__(self):
        self.handle = register_optimizer_step_pre_hook(self._before_step)
        return self

    def __exit__(self, *exc):
        self.handle.remove()

    def _before_step(self, optimizer, args, kwargs):
        factor = warmup_cosine(len(self.factors), self.warmup_steps, self.total_steps)
        for group in optimizer.param_groups:
            group.setdefault("base_lr", group["lr"])
            group["lr"] = group["base_lr"] * factor
        self.factors.append(factor)


def load_reference(arch, cfg):
    """Validation du run DVC existant (lr_backbone de params.yaml)."""
    folder = METRICS_DIR / config_name(arch, STRATEGY)
    history = pd.read_csv(folder / "train_history.csv")
    best = history.loc[history["val_f1_macro"].idxmax()]
    with open(folder / "registry.json", "r", encoding="utf-8") as f:
        run_id = json.load(f)["run_id"]
    return {
        "lr_backbone": cfg["lr_backbone"],
        "scheduler": "none",
        "val_f1_macro": float(best["val_f1_macro"]),
        "val_accuracy": float(best["val_acc"]),
        "best_epoch": int(best["epoch"]),
        "stopped_epoch": len(history),
        "run_id": run_id,
    }


def load_result(out_dir, arch, step):
    path = out_dir / arch / step / "results.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def write_json(path, content):
    """Ecriture atomique : le fichier est complet ou absent."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def step_settings(out_dir, arch, step, cfg):
    """(lr_backbone, scheduler) d'un essai. La phase B exige les deux essais A."""
    if step in PHASE_A:
        return PHASE_A[step], "none"
    val_f1 = {cfg["lr_backbone"]: load_reference(arch, cfg)["val_f1_macro"]}
    for name, lr in PHASE_A.items():
        result = load_result(out_dir, arch, name)
        if result is None:
            raise RuntimeError(f"Phase B impossible : {arch}/{name} n'est pas termine")
        val_f1[lr] = result["val_f1_macro"]
    return best_lr(val_f1), "warmup_cosine"


def git(*command):
    return subprocess.check_output(["git", *command], text=True).strip()


def file_md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def setup_mlflow(params, out_dir, smoke):
    if smoke:  # base separee : un essai ne pollue pas la vraie experience
        mlflow.set_tracking_uri(f"sqlite:///{out_dir / 'mlflow.db'}")
        if mlflow.get_experiment_by_name(EXPERIMENT) is None:
            mlflow.create_experiment(EXPERIMENT, (out_dir / "mlruns").as_uri())
    else:
        mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(EXPERIMENT)


def run_step(arch, step, out_dir, smoke=None):
    """Un entrainement. Retourne son resultat, relu s'il est deja termine."""
    done = load_result(out_dir, arch, step)
    if done:
        print(f"[tune] {arch}/{step} deja termine, non relance")
        return done
    params = load_params()
    cfg, seed = dict(params["train"]), params["seed"]
    cfg["lr_backbone"], scheduler = step_settings(out_dir, arch, step, cfg)
    if smoke:
        cfg["max_epochs"] = 2

    out = out_dir / arch / step
    if out.exists():
        aside = out.with_name(f"{step}_interrompu_{time.strftime('%Y%m%d-%H%M%S')}")
        out.rename(aside)
        print(f"[tune] essai interrompu mis de cote : {aside}")
    out.mkdir(parents=True)
    setup_mlflow(params, out_dir, smoke)
    with open(PROCESSED_DIR / "split_report.json", "r", encoding="utf-8") as f:
        classes = json.load(f)["classes"]
    commit = git("rev-parse", "HEAD")
    set_seed(seed)
    device, device_name = detect_device()

    with mlflow.start_run(run_name=f"{arch}-{step}") as run:
        print(
            f"[tune] {arch}/{step} : lr_backbone={cfg['lr_backbone']:.0e} "
            f"scheduler={scheduler} (run {run.info.run_id})"
        )
        model = build_model(arch, STRATEGY, len(classes)).to(device)
        total, trainable = count_parameters(model)
        loaders = {
            s: make_loader(s, cfg, train=s == "train", seed=seed) for s in SPLITS
        }
        if smoke:
            for loader in loaders.values():
                data = loader.dataset
                data.df = data.df.sample(smoke * loader.batch_size, random_state=0)
        mlflow.log_params(
            {
                **cfg,
                "arch": arch,
                "strategy": STRATEGY,
                "seed": seed,
                "step": step,
                "scheduler": scheduler,
                "warmup_epochs": WARMUP_EPOCHS if scheduler != "none" else 0,
                "params_total": total,
                "params_trainable": trainable,
                **{f"{k}_images": len(v.dataset) for k, v in loaders.items()},
            }
        )
        mlflow.set_tags(
            {
                "git_commit": commit,
                "git_dirty": bool(git("status", "--porcelain", "-uno")),
                "dataset_dvc_md5": dataset_version(),
                **{
                    f"{s}_csv_md5": file_md5(PROCESSED_DIR / f"{s}.csv") for s in SPLITS
                },
                "test_read": "never",
                "device_name": device_name,
                "torch_version": torch.__version__,
            }
        )

        schedule = (
            WarmupCosine(len(loaders["train"]), cfg["max_epochs"])
            if scheduler != "none"
            else nullcontext()
        )
        with schedule:
            history, summary = fit(
                model, arch, STRATEGY, loaders, cfg, device, PeakMemory(device)
            )
        if scheduler != "none":
            n = len(loaders["train"])
            history["lr_factor_end"] = schedule.factors[n - 1 :: n]

        torch.save(model.cpu().state_dict(), out / "model.pt")
        history.to_csv(out / "train_history.csv", index=False)
        result = {
            "arch": arch,
            "strategy": STRATEGY,
            "step": step,
            "seed": seed,
            "lr_backbone": cfg["lr_backbone"],
            "scheduler": scheduler,
            "val_f1_macro": float(summary["best_val_f1_macro"]),
            "val_accuracy": float(summary["best_val_acc"]),
            "best_epoch": summary["best_epoch"],
            "stopped_epoch": summary["stopped_epoch"],
            "total_fit_s": float(summary["total_fit_s"]),
            "run_id": run.info.run_id,
            "git_commit": commit,
            "smoke": bool(smoke),
        }
        write_json(out / "results.json", result)
        mlflow.log_metrics(summary)
        for name in ("results.json", "train_history.csv"):
            mlflow.log_artifact(str(out / name), "tuning")
    print(
        f"[tune] {arch}/{step} termine : val_f1={result['val_f1_macro']:.4f} "
        f"best_epoch={result['best_epoch']} stopped_epoch={result['stopped_epoch']}"
    )
    return result


def write_decision(arch, out_dir):
    """Applique la regle aux 3 essais d'un modele et enregistre la decision."""
    reference = load_reference(arch, load_params()["train"])
    trials = {step: load_result(out_dir, arch, step) for step in STEPS}
    choice, best, gain = decide(
        reference["val_f1_macro"], {k: v["val_f1_macro"] for k, v in trials.items()}
    )
    decision = {
        "arch": arch,
        "rule": f"F1 macro val ; reference gardee si gain < {MIN_GAIN}",
        "choice": choice,
        "best_trial": best,
        "gain": gain,
        "reference": reference,
        "trials": trials,
    }
    write_json(out_dir / arch / "decision.json", decision)
    print(f"[tune] DECISION {arch} : {choice} (meilleur : {best}, gain {gain:+.4f})")
    return decision


def main(argv=None):
    args = parse_args(argv)
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.arch:
        run_step(args.arch, args.step, out_dir, args.smoke_batches)
        return 0

    # Un processus par essai : memoire MPS rendue, un echec n'arrete pas la suite.
    failed = []
    for arch in ARCHS:
        for step in STEPS:
            if load_result(out_dir, arch, step):
                print(f"[tune] {arch}/{step} deja termine, non relance")
                continue
            print(f"[tune] {time.strftime('%F %T')} debut {arch}/{step}")
            command = [sys.executable, "-u", __file__, "--arch", arch, "--step", step]
            command += ["--out-dir", str(out_dir)]
            if args.smoke_batches:
                command += ["--smoke-batches", str(args.smoke_batches)]
            if subprocess.run(command).returncode:
                failed.append(f"{arch}/{step}")
                print(f"[tune] ECHEC {arch}/{step}")
        if all(load_result(out_dir, arch, step) for step in STEPS):
            write_decision(arch, out_dir)
    print(f"[tune] {time.strftime('%F %T')} TOUT TERMINE, echecs : {failed or 'aucun'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
