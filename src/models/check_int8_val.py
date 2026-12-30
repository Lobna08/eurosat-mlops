"""
Controle a posteriori de la regle INT8 (perte de F1 macro) sur la VALIDATION.

Le stage DVC export a applique la regle sur le test. Ce script mesure F1 macro
et accuracy des ONNX FP32 et INT8 du modele servi sur data/processed/val.csv,
dans les conditions de l'API : ONNX Runtime CPU, batch 1, pretraitement de
backend/app/inference.py. Le seuil est lu dans params.yaml.

Ce n'est PAS un stage DVC, et le modele servi ne change pas quel que soit le
resultat. models/ est lu seulement ; rien n'est ecrit hors --out, et rien n'est
loggue dans MLflow. Le MD5 de l'INT8 est verifie contre backend/serving.json ;
celui du FP32, absent du manifeste, est seulement rapporte (dvc status verifie
son contenu).

    PYTHONPATH=. python src/models/check_int8_val.py --out <fichier.json>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, f1_score

from backend.app.inference import InferenceService, file_md5, load_image

SERVING = Path("backend/serving.json")
VAL_CSV = Path("data/processed/val.csv")


def scores(y_true, pred):
    return {
        "f1_macro": round(float(f1_score(y_true, pred, average="macro")), 6),
        "accuracy": round(float(accuracy_score(y_true, pred)), 6),
        "errors": int((y_true != pred).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(SERVING.read_text(encoding="utf-8"))
    with open("params.yaml", "r", encoding="utf-8") as f:
        max_drop = yaml.safe_load(f)["export"]["int8_max_f1_drop"]

    onnx_dir = (Path("models") / manifest["onnx_file"]).parent
    fp32_path = onnx_dir / "model.onnx"
    fp32_manifest = {**manifest, "serving_md5": file_md5(fp32_path)}
    services = {
        "fp32": InferenceService(fp32_path, fp32_manifest),
        "int8": InferenceService(onnx_dir / "model_int8.onnx", manifest),
    }

    val = pd.read_csv(VAL_CSV)
    y_true = val["label_idx"].to_numpy()
    preds = {fmt: np.empty(len(val), dtype=int) for fmt in services}
    for i, path in enumerate(val["path"]):
        x = services["fp32"].to_tensor(load_image(Path(path).read_bytes()))
        for fmt, service in services.items():
            preds[fmt][i] = service.logits(x)[0].argmax()

    result = {fmt: scores(y_true, pred) for fmt, pred in preds.items()}
    fp32_ok, int8_ok = preds["fp32"] == y_true, preds["int8"] == y_true
    # Perte calculee sur les F1 non arrondies.
    drop = float(
        f1_score(y_true, preds["fp32"], average="macro")
        - f1_score(y_true, preds["int8"], average="macro")
    )
    report = {
        "config": manifest["config"],
        "run_id": manifest["run_id"],
        "split": str(VAL_CSV),
        "images": len(val),
        "batch_size": 1,
        "onnxruntime": ort.__version__,
        "providers": services["int8"].session.get_providers(),
        "md5": {
            "fp32": fp32_manifest["serving_md5"],
            "int8": manifest["serving_md5"],
        },
        **result,
        "f1_macro_drop": round(drop, 6),
        "accuracy_drop": round(float(fp32_ok.mean() - int8_ok.mean()), 6),
        "changed_predictions": int((preds["fp32"] != preds["int8"]).sum()),
        "fp32_right_int8_wrong": int((fp32_ok & ~int8_ok).sum()),
        "fp32_wrong_int8_right": int((~fp32_ok & int8_ok).sum()),
        "max_f1_drop": max_drop,
        "f1_rule_respected": drop < max_drop,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
