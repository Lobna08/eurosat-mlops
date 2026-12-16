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
  1. Equivalence PyTorch (CPU) vs ONNX Runtime FP32 sur TOUT le test, memes
     tenseurs d'entree. Le stage echoue si l'une des conditions est fausse :
       a. logits, element par element, style np.allclose (reference = PyTorch) :
          |onnx - torch| <= atol_logits + rtol_logits * |torch|
          (atol = rtol = 1e-4) ;
       b. 100 % d'accord de classe predite sur le test ;
       c. F1 macro ONNX == F1 macro PyTorch (exactement) ;
       d. sortie auxiliaire (XAI) a rtol_aux pres, relatif a son max.
     Pourquoi ce critere (decision du 02/12) : l'ancien critere etait une
     tolerance ABSOLUE seule (max |diff| <= 1e-4) sur 100 images, qui faisait
     echouer export@vit_b_16-partial. Elle ignore l'echelle des logits (jusqu'a
     ~36 ici), alors que l'erreur d'arrondi float32 (ordre des additions
     different entre PyTorch et ONNX Runtime) croit avec cette echelle. Sur tout
     le test, 3 configs sur 4 depassent 1e-4 en absolu (max 1.5e-4) sans
     qu'aucune prediction ne change. atol + rtol * |ref| est le critere standard
     (np.allclose, torch.testing) ; il est complete par les criteres qui
     comptent pour le service : meme classe et meme F1 sur tout le
     test. A titre informatif, l'accord avec les predictions du stage evaluate
     (PyTorch sur MPS) est aussi rapporte.
  2. FP32 et INT8 : accuracy et F1 macro sur le test (complet si
     export.int8_eval_subset est null), latence mediane batch 1 sur ce CPU.
     Variantes INT8 (quantification dynamique, pas de statique) :
       - int8 : tous les operateurs supportes (pour ResNet50 : Conv -> ConvInteger) ;
       - int8_matmul (ResNet50 seulement) : op_types_to_quantize=[MatMul, Gemm],
         les convolutions restent en FP32.
  3. Regle INT8, appliquee a chaque variante : retenue seulement si la perte de
     F1 macro est < int8_max_f1_drop (1 pt) ET le gain de latence relatif est
     >= int8_min_latency_gain (10 %). Si plusieurs variantes passent, la plus
     rapide ; si aucune, FP32 (retained_format = fp32).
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
import pandas as pd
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
def check_equivalence(wrapper, session, loader, atol_logits, rtol_logits, rtol_aux):
    """Equivalence PyTorch (CPU) vs ONNX Runtime FP32 sur tout le loader.

    Renvoie (resultats, labels, predictions ONNX) : les predictions ONNX servent
    ensuite de reference FP32 (pas de second passage sur le test)."""
    max_abs, max_ref, max_ratio = 0.0, 0.0, 0.0
    max_aux, max_value, onnx_s = 0.0, 0.0, 0.0
    labels, t_preds, o_preds = [], [], []
    for images, targets in loader:
        t_logits, t_aux = (t.numpy() for t in wrapper(images))
        t0 = time.perf_counter()
        o_logits, o_aux = session.run(None, {"image": images.numpy()})
        onnx_s += time.perf_counter() - t0
        diff = np.abs(o_logits - t_logits)
        max_abs = max(max_abs, float(diff.max()))
        max_ref = max(max_ref, float(np.abs(t_logits).max()))
        # <= 1 <=> np.allclose(o_logits, t_logits, rtol, atol) sur ce batch
        tol = atol_logits + rtol_logits * np.abs(t_logits)
        max_ratio = max(max_ratio, float((diff / tol).max()))
        max_aux = max(max_aux, float(np.abs(t_aux - o_aux).max()))
        max_value = max(max_value, float(np.abs(t_aux).max()))
        labels.append(targets.numpy())
        t_preds.append(t_logits.argmax(1))
        o_preds.append(o_logits.argmax(1))
    y_true = np.concatenate(labels)
    t_pred, o_pred = np.concatenate(t_preds), np.concatenate(o_preds)
    f1_torch = f1_score(y_true, t_pred, average="macro")
    f1_onnx = f1_score(y_true, o_pred, average="macro")
    result = {
        "equiv_images": len(y_true),
        "equiv_atol_logits": atol_logits,
        "equiv_rtol_logits": rtol_logits,
        "equiv_max_abs_diff_logits": max_abs,
        "equiv_max_abs_logit": max_ref,
        "equiv_max_allclose_ratio": max_ratio,
        "equiv_max_abs_diff_aux": max_aux,
        "equiv_max_rel_diff_aux": max_aux / max_value,
        "equiv_rtol_aux": rtol_aux,
        "equiv_same_class_rate": float((t_pred == o_pred).mean()),
        "equiv_f1_macro_torch_cpu": f1_torch,
        "equiv_f1_macro_onnx": f1_onnx,
        "fp32_eval_s": onnx_s,
    }
    failures = []
    if max_ratio > 1:
        failures.append("logits hors de atol + rtol * |ref|")
    if (t_pred != o_pred).any():
        failures.append("classes predites differentes")
    if f1_onnx != f1_torch:
        failures.append("F1 macro differents")
    if max_aux / max_value > rtol_aux:
        failures.append("sortie auxiliaire hors tolerance")
    if failures:
        raise ValueError(f"Export ONNX non equivalent ({failures}) : {result}")
    return result, y_true, o_pred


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


def int8_decision(
    f1_fp32, f1_int8, latency_fp32, latency_int8, max_drop, min_gain, prefix="int8"
):
    """Regle INT8 : perte de F1 macro < max_drop ET gain de latence >= min_gain."""
    f1_drop = f1_fp32 - f1_int8
    latency_gain = (latency_fp32 - latency_int8) / latency_fp32
    return {
        f"{prefix}_f1_drop": f1_drop,
        f"{prefix}_latency_gain": latency_gain,
        f"{prefix}_accepted": int(f1_drop < max_drop and latency_gain >= min_gain),
    }


def int8_variants(arch):
    """Variantes de quantification dynamique : nom -> op_types_to_quantize."""
    variants = {"int8": None}  # None = tous les operateurs supportes
    if arch == "resnet50":
        variants["int8_matmul"] = ["MatMul", "Gemm"]  # Conv laissees en FP32
    return variants


def count_ops(path, op_types=("ConvInteger", "MatMulInteger", "Conv", "MatMul")):
    graph = onnx.load(str(path), load_external_data=False).graph
    ops = [node.op_type for node in graph.node]
    return {f"ops_{op}": ops.count(op) for op in op_types}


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
    fp32_path = onnx_dir / "model.onnx"
    variants = int8_variants(args.arch)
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
    for variant, op_types in variants.items():
        quantize_dynamic(
            str(fp32_path),
            str(onnx_dir / f"model_{variant}.onnx"),
            op_types_to_quantize=op_types,
            weight_type=QuantType.QInt8,
        )
    print(f"[export] {fp32_path} + variantes {list(variants)} ({export_s:.1f} s)")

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

    # Equivalence sur tout le test ; les predictions ONNX FP32 sont gardees
    fp32 = make_session(fp32_path)
    results, y_true, fp32_pred = check_equivalence(
        wrapper,
        fp32,
        DataLoader(test_set, batch_size),
        exp_cfg["atol_logits"],
        exp_cfg["rtol_logits"],
        exp_cfg["rtol_aux"],
    )
    print(f"[export] Equivalence PyTorch / ONNX FP32 : {results}")
    del wrapper, model  # PyTorch n'est plus utile
    gc.collect()

    # Informatif : accord avec le stage evaluate (PyTorch sur MPS, meme manifeste)
    reference = pd.read_csv(metrics_dir / "test_predictions.csv")
    if not (reference["label_idx"].to_numpy() == y_true).all():
        raise ValueError("test_predictions.csv et test.csv ne sont pas alignes")
    results["equiv_agreement_evaluate_mps"] = float(
        (reference["pred_idx"].to_numpy() == fp32_pred).mean()
    )
    results["equiv_f1_macro_evaluate_mps"] = f1_score(
        y_true, reference["pred_idx"], average="macro"
    )

    x = test_set[0][0].unsqueeze(0).numpy()
    runs = exp_cfg["latency_runs"]

    # FP32 (modele servable) : test complet
    results["fp32_eval_images"] = len(y_true)
    results.update(scores("fp32_test", y_true, fp32_pred))
    results["fp32_latency_ms_b1"] = measure_latency_ms(fp32, x, runs=runs)
    results["fp32_size_mb"] = fp32_path.stat().st_size / 1e6
    results.update({f"fp32_{k}": v for k, v in count_ops(fp32_path).items()})
    del fp32
    gc.collect()

    # Variantes INT8 : memes images que la reference FP32
    idx = eval_indices(y_true, exp_cfg["int8_eval_subset"], params["seed"])
    results.update(scores("fp32_eval", y_true[idx], fp32_pred[idx]))
    accepted = []
    for variant in variants:
        path = onnx_dir / f"model_{variant}.onnx"
        session = make_session(path)
        t0 = time.perf_counter()
        y_sub, pred = predict_session(
            session, DataLoader(Subset(test_set, idx.tolist()), batch_size)
        )
        results[f"{variant}_eval_s"] = time.perf_counter() - t0
        results[f"{variant}_eval_images"] = len(y_sub)
        results.update(scores(f"{variant}_eval", y_sub, pred))
        results[f"{variant}_fp32_agreement"] = float((pred == fp32_pred[idx]).mean())
        results[f"{variant}_latency_ms_b1"] = measure_latency_ms(session, x, runs=runs)
        results[f"{variant}_size_mb"] = path.stat().st_size / 1e6
        results.update({f"{variant}_{k}": v for k, v in count_ops(path).items()})
        del session
        gc.collect()
        results.update(
            int8_decision(
                results["fp32_eval_f1_macro"],
                results[f"{variant}_eval_f1_macro"],
                results["fp32_latency_ms_b1"],
                results[f"{variant}_latency_ms_b1"],
                exp_cfg["int8_max_f1_drop"],
                exp_cfg["int8_min_latency_gain"],
                prefix=variant,
            )
        )
        if results[f"{variant}_accepted"]:
            accepted.append(variant)

    results["export_s"] = export_s
    results = {k: round(float(v), 6) for k, v in results.items()}
    # Format servi : la variante INT8 acceptee la plus rapide, sinon FP32
    retained = min(
        accepted, key=lambda v: results[f"{v}_latency_ms_b1"], default="fp32"
    )
    results["retained_format"] = retained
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
        "int8_accepted": {v: bool(results[f"{v}_accepted"]) for v in variants},
        "retained_format": retained,
        "retained_onnx": (
            "model.onnx" if retained == "fp32" else f"model_{retained}.onnx"
        ),
    }
    with open(onnx_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    mlflow.set_tracking_uri(ml_cfg["tracking_uri"])
    with mlflow.start_run(run_id=run_info["run_id"]):
        mlflow.log_metrics(
            {f"onnx_{k}": v for k, v in results.items() if k != "retained_format"}
        )
        mlflow.set_tags(
            {
                "onnx_opset": exp_cfg["opset"],
                "onnxruntime_version": ort.__version__,
                "onnx_retained_format": retained,
            }
        )
        mlflow.log_artifact(str(metrics_dir / "export.json"), "export")
        mlflow.log_artifact(str(onnx_dir / "model_metadata.json"), "export")

    for k, v in results.items():
        print(f"[export] {name} {k}: {v}")
    for variant in variants:
        verdict = "acceptee" if results[f"{variant}_accepted"] else "rejetee"
        print(f"[export] {name} : variante {variant} {verdict}")
    print(f"[export] {name} : format retenu = {retained}")


if __name__ == "__main__":
    main()
