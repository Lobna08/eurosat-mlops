"""
Confirmation, avec la seed 43, des deux reglages retenus par tune.py (HORS DVC).

    PYTHONPATH=. python experiments/tuning/confirm_seed43.py

  - ResNet50 partial : lr_backbone 3e-5, sans scheduler ;
  - ViT-B/16 partial : lr_backbone 1e-5, warm-up lineaire d'1 epoch puis cosine.

REGLE, fixee avant le calcul (30/12/2026) : chaque run est compare, en F1 macro de
VALIDATION, a la reference de la MEME seed (lr_backbone 1e-5, sans scheduler). Le gain
est confirme s'il est positif sur les deux seeds ET si sa moyenne depasse 0,23 point.
Le test n'est jamais lu ; le modele servi (v4) ne change pas, quel que soit le resultat.

L'entrainement est celui de tune.run_step, sans modification : seuls la seed (43 au lieu
de params.yaml) et le reglage a rejouer sont fournis d'ici. Le split reste fixe.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from src.models import tune
from src.models.architecture import config_name

SEED = 43
MIN_MEAN_GAIN = 0.0023
SETTINGS = {
    "resnet50": ("lr_3e-5", 3e-5, "none"),
    "vit_b_16": ("warmup_cosine", 1e-5, "warmup_cosine"),
}


def confirmed(gains):
    """Gain positif sur chaque seed et moyenne au-dessus du seuil."""
    return min(gains) > 0 and sum(gains) / len(gains) > MIN_MEAN_GAIN


def best_val_f1(folder):
    return float(pd.read_csv(folder / "train_history.csv")["val_f1_macro"].max())


def run_one(arch, out_dir, smoke):
    step, lr, scheduler = SETTINGS[arch]
    params = {**tune.load_params(), "seed": SEED}
    tune.load_params = lambda: params
    tune.step_settings = lambda *args: (lr, scheduler)
    result = tune.run_step(arch, step, out_dir, smoke)
    # Distingue le run de celui de la seed 42 dans l'interface MLflow.
    client = tune.mlflow.tracking.MlflowClient()
    client.set_tag(result["run_id"], "mlflow.runName", f"{arch}-{step}-seed{SEED}")
    client.set_tag(result["run_id"], "purpose", "confirmation seed 43")


def write_decision(arch, out_dir):
    step, _, _ = SETTINGS[arch]
    name = config_name(arch, tune.STRATEGY)
    reference = {
        "42": best_val_f1(tune.METRICS_DIR / name),
        "43": best_val_f1(tune.METRICS_DIR / "seeds" / f"{name}_seed{SEED}"),
    }
    tuned = {
        "42": tune.load_result(tune.OUT_DIR, arch, step)["val_f1_macro"],
        "43": tune.load_result(out_dir, arch, step)["val_f1_macro"],
    }
    gains = {seed: tuned[seed] - reference[seed] for seed in reference}
    decision = {
        "arch": arch,
        "step": step,
        "rule": "gain val > 0 sur les seeds 42 et 43 ET gain moyen > 0.0023",
        "reference_val_f1_macro": reference,
        "tuned_val_f1_macro": tuned,
        "gain": gains,
        "mean_gain": sum(gains.values()) / len(gains),
        "confirmed": confirmed(list(gains.values())),
    }
    tune.write_json(out_dir / arch / "confirmation.json", decision)
    print(f"[confirm] DECISION {arch} : {decision}")


def main():
    parser = argparse.ArgumentParser(description="Confirmation avec la seed 43")
    parser.add_argument("--arch", choices=SETTINGS)
    parser.add_argument("--out-dir", type=Path, default=tune.OUT_DIR / "seed43")
    parser.add_argument("--smoke-batches", type=int, default=None)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.arch:
        run_one(args.arch, args.out_dir, args.smoke_batches)
        return 0

    failed = []
    for arch in SETTINGS:
        print(f"[confirm] {time.strftime('%F %T')} debut {arch}")
        command = [sys.executable, "-u", __file__, "--arch", arch]
        command += ["--out-dir", str(args.out_dir)]
        if args.smoke_batches:
            command += ["--smoke-batches", str(args.smoke_batches)]
        if subprocess.run(command).returncode:
            failed.append(arch)
            print(f"[confirm] ECHEC {arch}")
        else:
            write_decision(arch, args.out_dir)
    print(f"[confirm] {time.strftime('%F %T')} TOUT TERMINE, echecs : {failed or 0}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
