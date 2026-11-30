"""
Stage DVC 'export' (matrix arch x strategy) : PyTorch -> ONNX (FP32), quantification
dynamique INT8, puis mesures comparatives sous ONNX Runtime (CPU).

    python src/models/export_onnx.py --arch ... --strategy ...

Le graphe ONNX a deux sorties, la seconde servant au XAI cote API (NumPy) :
  - ResNet50 : logits (N, 10) + features (N, 2048, 7, 7) de layer4 -> CAM
               (= Grad-CAM pour cette tete, voir src/utils/gradcam.py) ;
  - ViT-B/16 : logits (N, 10) + attentions (N, 12, 197, 197), moyennees sur les
               tetes -> Attention Rollout (src/utils/attention_rollout.py).

Controles et mesures (resultats dans metrics/<config>/export.json) :
  1. Equivalence PyTorch vs ONNX Runtime FP32 sur des images reelles du test :
     logits a export.atol_logits pres (absolu), sortie auxiliaire a
     export.rtol_aux pres (relatif a son max), meme classe predite ; sinon le
     stage echoue.
  2. FP32 et INT8 : accuracy et F1 macro sur le test (complet si
     export.int8_eval_subset est null), latence mediane batch 1 sur ce CPU.
  3. Regle INT8 : retenu seulement si la perte de F1 macro est < int8_max_f1_drop
     ET le gain de latence relatif >= int8_min_latency_gain. Sinon FP32.
Les chiffres sont rapportes tels quels, sans hypothese de gain.
"""

import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import mlflow
import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.data.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    PROCESSED_DIR,
    EuroSATDataset,
    build_transforms,
)
from src.models.architecture import ARCHS, STRATEGIES, config_name, load_trained_model
from src.utils.attention_rollout import ViTWithAttentions

MODEL_DIR = Path("models")
METRICS_DIR = Path("metrics")
ARCH_LABELS = {
    "resnet50": "ResNet50 (ImageNet IMAGENET1K_V2)",
    "vit_b_16": "ViT-B/16 (ImageNet IMAGENET1K_V1)",
}
STRATEGY_LABELS = {
    "linear_probe": "linear probe",
    "partial": "degel partiel (dernier quart + tete)",
}


class LogitsAndFeatures(nn.Module):
    """ResNet50 qui renvoie aussi les feature maps de layer4 (entree de la CAM)."""

    def __init__(self, model):
        super().__init__()
        self.backbone = nn.Sequential(*list(model.children())[:-2])
        self.avgpool = model.avgpool
        self.fc = model.fc

    def forward(self, x):
        features = self.backbone(x)
        logits = self.fc(torch.flatten(self.avgpool(features), 1))
        return logits, features


def export_spec(arch, model):
    """(module a exporter, nom de la sortie auxiliaire, methode XAI)."""
    if arch == "resnet50":
        return LogitsAndFeatures(model).eval(), "features", "cam"
    return ViTWithAttentions(model).eval(), "attentions", "attention_rollout"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Export ONNX + quantification")
    parser.add_argument("--arch", required=True, choices=ARCHS)
    parser.add_argument("--strategy", required=True, choices=STRATEGIES)
    return parser.parse_args(argv)


def export_fp32(wrapper, aux_name, img_size, opset, path):
    """Export dynamo (torch.export) avec un batch dynamique, poids dans le fichier.

    Exemple de batch 2 (et non 1) : torch.export specialise les dimensions de
    taille 1, et sur le chemin MultiheadAttention(need_weights=True) du ViT le
    batch restait alors fige a 1 dans le graphe ONNX."""
    dummy = torch.randn(2, 3, img_size, img_size)
    batch = torch.export.Dim("batch", min=1, max=256)
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(path),
        input_names=["image"],
        output_names=["logits", aux_name],
        dynamic_shapes={"x": {0: batch}},
        opset_version=opset,
        dynamo=True,
        external_data=False,
    )
    onnx.checker.check_model(str(path))


def make_session(path):
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


@torch.no_grad()
def check_equivalence(wrapper, session, loader, atol_logits, rtol_aux):
    """Ecart max PyTorch vs ONNX Runtime sur les memes tenseurs d'entree."""
    max_logits, max_aux, max_value, same_class, n = 0.0, 0.0, 0.0, 0, 0
    for images, _ in loader:
        t_logits, t_aux = wrapper(images)
        o_logits, o_aux = session.run(None, {"image": images.numpy()})
        max_logits = max(max_logits, float(np.abs(t_logits.numpy() - o_logits).max()))
        max_aux = max(max_aux, float(np.abs(t_aux.numpy() - o_aux).max()))
        max_value = max(max_value, float(t_aux.abs().max()))
        same_class += int((t_logits.argmax(1).numpy() == o_logits.argmax(1)).sum())
        n += len(images)
    result = {
        "equiv_images": n,
        "equiv_max_abs_diff_logits": max_logits,
        "equiv_max_abs_diff_aux": max_aux,
        "equiv_max_rel_diff_aux": max_aux / max_value,
        "equiv_same_class_rate": same_class / n,
        "equiv_atol_logits": atol_logits,
        "equiv_rtol_aux": rtol_aux,
    }
    if max_logits > atol_logits or max_aux / max_value > rtol_aux or same_class != n:
        raise ValueError(f"Export ONNX non equivalent a PyTorch : {result}")
    return result


def predict_session(session, loader):
    preds, labels = [], []
    for images, targets in loader:
        logits = session.run(["logits"], {"image": images.numpy()})[0]
        preds.append(logits.argmax(1))
        labels.append(targets.numpy())
    return np.concatenate(labels), np.concatenate(preds)


def scores(prefix, y_true, y_pred):
    return {
        f"{prefix}_accuracy": accuracy_score(y_true, y_pred),
        f"{prefix}_f1_macro": f1_score(y_true, y_pred, average="macro"),
    }


def measure_latency_ms(session, x, warmup=5, runs=50):
    """Latence ONNX Runtime CPU, batch 1, mediane en ms."""
    for _ in range(warmup):
        session.run(None, {"image": x})
    timings = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, {"image": x})
        timings.append((time.perf_counter() - t0) * 1000)
    return statistics.median(timings)


def int8_decision(f1_fp32, f1_int8, latency_fp32, latency_int8, max_drop, min_gain):
    """Regle INT8 : perte de F1 macro < max_drop ET gain de latence >= min_gain."""
    f1_drop = f1_fp32 - f1_int8
    latency_gain = (latency_fp32 - latency_int8) / latency_fp32
    return {
        "int8_f1_drop": f1_drop,
        "int8_latency_gain": latency_gain,
        "int8_accepted": int(f1_drop < max_drop and latency_gain >= min_gain),
    }


def eval_indices(y_true, subset, seed):
    """Indices du test pour comparer FP32 et INT8 (tout le test si subset=None)."""
    if subset is None or subset >= len(y_true):
        return np.arange(len(y_true))
    idx, _ = train_test_split(
        np.arange(len(y_true)), train_size=subset, stratify=y_true, random_state=seed
    )
    return np.sort(idx)


def main(argv=None):
    args = parse_args(argv)
    with open("params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    cfg, exp_cfg, ml_cfg = params["train"], params["export"], params["mlflow"]
    name = config_name(args.arch, args.strategy)
    model_dir, metrics_dir = MODEL_DIR / name, METRICS_DIR / name
    onnx_dir = model_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    fp32_path, int8_path = onnx_dir / "model.onnx", onnx_dir / "model_int8.onnx"
    with open(model_dir / "run_info.json", "r", encoding="utf-8") as f:
        run_info = json.load(f)
    with open(metrics_dir / "scores.json", "r", encoding="utf-8") as f:
        test_scores = json.load(f)
    with open(metrics_dir / "registry.json", "r", encoding="utf-8") as f:
        registry = json.load(f)
    classes = run_info["classes"]

    model = load_trained_model(
        args.arch, args.strategy, len(classes), model_dir / "model.pt"
    )
    wrapper, aux_name, xai = export_spec(args.arch, model)

    t0 = time.perf_counter()
    export_fp32(wrapper, aux_name, cfg["img_size"], exp_cfg["opset"], fp32_path)
    export_s = time.perf_counter() - t0
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
    print(f"[export] {fp32_path} et {int8_path} ecrits ({export_s:.1f} s)")

    if args.arch == "resnet50":
        np.savez(
            onnx_dir / "fc_weights.npz",
            weight=model.fc.weight.detach().numpy(),
            bias=model.fc.bias.detach().numpy(),
        )

    test_set = EuroSATDataset(
        PROCESSED_DIR / "test.csv", build_transforms(cfg["img_size"], train=False)
    )
    batch_size = exp_cfg["eval_batch_size"]
    # Images reparties sur tout le manifeste trie (donc sur toutes les classes)
    n_check = min(exp_cfg["n_check"], len(test_set))
    check_idx = np.linspace(0, len(test_set) - 1, n_check).astype(int)
    check_loader = DataLoader(Subset(test_set, check_idx.tolist()), batch_size)

    fp32 = make_session(fp32_path)
    results = check_equivalence(
        wrapper, fp32, check_loader, exp_cfg["atol_logits"], exp_cfg["rtol_aux"]
    )
    print(f"[export] Equivalence PyTorch / ONNX FP32 : {results}")
    del wrapper, model  # PyTorch n'est plus utile
    gc.collect()

    x = test_set[0][0].unsqueeze(0).numpy()
    runs = exp_cfg["latency_runs"]

    # FP32 (modele servable) : test complet
    t0 = time.perf_counter()
    y_true, fp32_pred = predict_session(fp32, DataLoader(test_set, batch_size))
    results["fp32_eval_s"] = time.perf_counter() - t0
    results["fp32_eval_images"] = len(y_true)
    results.update(scores("fp32_test", y_true, fp32_pred))
    results["fp32_latency_ms_b1"] = measure_latency_ms(fp32, x, runs=runs)
    results["fp32_size_mb"] = fp32_path.stat().st_size / 1e6
    del fp32
    gc.collect()

    # INT8 : memes images que la reference FP32 ci-dessous
    idx = eval_indices(y_true, exp_cfg["int8_eval_subset"], params["seed"])
    int8 = make_session(int8_path)
    t0 = time.perf_counter()
    y_sub, int8_pred = predict_session(
        int8, DataLoader(Subset(test_set, idx.tolist()), batch_size)
    )
    results["int8_eval_s"] = time.perf_counter() - t0
    results["int8_eval_images"] = len(y_sub)
    results.update(scores("int8_eval", y_sub, int8_pred))
    results.update(scores("fp32_eval", y_sub, fp32_pred[idx]))
    results["int8_fp32_agreement"] = float((int8_pred == fp32_pred[idx]).mean())
    results["int8_latency_ms_b1"] = measure_latency_ms(int8, x, runs=runs)
    results["int8_size_mb"] = int8_path.stat().st_size / 1e6
    del int8
    gc.collect()

    results.update(
        int8_decision(
            results["fp32_eval_f1_macro"],
            results["int8_eval_f1_macro"],
            results["fp32_latency_ms_b1"],
            results["int8_latency_ms_b1"],
            exp_cfg["int8_max_f1_drop"],
            exp_cfg["int8_min_latency_gain"],
        )
    )
    results["export_s"] = export_s
    results = {k: round(float(v), 6) for k, v in results.items()}
    with open(metrics_dir / "export.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    metadata = {
        "model_name": registry["registered_model"],
        "config": name,
        "architecture": f"{ARCH_LABELS[args.arch]}, {STRATEGY_LABELS[args.strategy]}",
        "registry_version": registry["model_version"],
        "registry_stage": registry["stage"],
        "run_id": run_info["run_id"],
        "classes": classes,
        "img_size": cfg["img_size"],
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "test_metrics": {
            k: test_scores[k]
            for k in (
                "test_accuracy",
                "test_f1_macro",
                "test_f1_weighted",
                "test_precision_macro",
                "test_recall_macro",
                "test_samples",
            )
        },
        "onnx_outputs": ["logits", aux_name],
        "xai_method": xai,
        "onnx_opset": exp_cfg["opset"],
        "int8_accepted": bool(results["int8_accepted"]),
    }
    with open(onnx_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    mlflow.set_tracking_uri(ml_cfg["tracking_uri"])
    with mlflow.start_run(run_id=run_info["run_id"]):
        mlflow.log_metrics({f"onnx_{k}": v for k, v in results.items()})
        mlflow.set_tags(
            {"onnx_opset": exp_cfg["opset"], "onnxruntime_version": ort.__version__}
        )
        mlflow.log_artifact(str(metrics_dir / "export.json"), "export")
        mlflow.log_artifact(str(onnx_dir / "model_metadata.json"), "export")

    for k, v in results.items():
        print(f"[export] {name} {k}: {v}")
    verdict = "retenu" if results["int8_accepted"] else "rejete (FP32 conserve)"
    print(f"[export] {name} : INT8 {verdict}")


if __name__ == "__main__":
    main()
