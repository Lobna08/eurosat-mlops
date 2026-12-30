"""
Latence ONNX Runtime CPU, FP32 vs INT8, dans l'image Docker de l'API.

Concu pour tourner DANS l'image eurosat-api (Linux), avec le pretraitement et
les options de session de l'API (backend/app/inference.py : options par
defaut, CPUExecutionProvider, sortie "logits" seule, batch 1). Aucune
dependance hors de backend/requirements.txt (pas de pandas ni de torch).

Protocole :
  - N images du test (data/processed/test.csv), tirees avec random.Random(seed),
    les memes pour les deux modeles, pretraitees une fois avant le chrono ;
  - chauffe : W inferences par modele, non comptees ;
  - mesure alternee image par image (FP32 puis INT8, puis l'inverse a l'image
    suivante) pour que la derive thermique ou la charge touche les deux ;
  - mediane et p95 par modele, gain = (FP32 - INT8) / FP32 sur la mediane
    (meme statistique que le stage export, src/models/export_onnx.py).

Mode --only fp32|int8 : un seul modele charge dans le processus (memes images,
meme chauffe, pas d'alternance). Sert de controle : avec deux sessions dans le
meme processus, leurs pools de threads ORT (options par defaut) peuvent se
concurrencer. Le gain se calcule alors a partir de deux executions separees.

Lecture seule : models/ et data/ sont montes :ro, rien n'est ecrit hors --out.

    docker run --rm -w /work -e PYTHONPATH=/home/appuser/service \\
      -v "$PWD/models:/models:ro" -v "$PWD/data:/work/data:ro" \\
      -v "$PWD/src/models/bench_onnx_latency.py:/work/bench.py:ro" \\
      -v "$OUT_DIR:/out" eurosat-api python /work/bench.py --out /out/bench.json
"""

import argparse
import csv
import json
import os
import platform
import random
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from app.inference import file_md5, load_image, preprocess

MANIFEST = Path("/home/appuser/service/serving.json")


def percentile(values, q):
    return float(np.percentile(np.asarray(values), q))


def summary(values):
    return {
        "median_ms": round(statistics.median(values), 3),
        "p95_ms": round(percentile(values, 95), 3),
        "mean_ms": round(statistics.fmean(values), 3),
        "min_ms": round(min(values), 3),
        "max_ms": round(max(values), 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-dir", type=Path, default=Path("/models"))
    parser.add_argument(
        "--test-csv", type=Path, default=Path("data/processed/test.csv")
    )
    parser.add_argument("--n-images", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only", choices=("fp32", "int8"), default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    onnx_dir = args.model_dir / Path(manifest["onnx_file"]).parent
    files = {"fp32": onnx_dir / "model.onnx", "int8": onnx_dir / "model_int8.onnx"}
    md5 = {k: file_md5(p) for k, p in files.items()}
    if md5["int8"] != manifest["serving_md5"]:
        raise RuntimeError(f"INT8 {md5['int8']} != serving_md5 du manifeste")

    names = (args.only,) if args.only else ("fp32", "int8")
    # Memes options que l'API : SessionOptions par defaut, CPU seulement
    sessions = {
        k: ort.InferenceSession(str(files[k]), providers=["CPUExecutionProvider"])
        for k in names
    }

    with open(args.test_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    picked = random.Random(args.seed).sample(rows, args.n_images)
    tensors = [
        preprocess(
            load_image(Path(r["path"]).read_bytes()),
            manifest["img_size"],
            manifest["mean"],
            manifest["std"],
        )
        for r in picked
    ]

    def infer(name, x):
        t0 = time.perf_counter()
        logits = sessions[name].run(["logits"], {"image": x})[0]
        return (time.perf_counter() - t0) * 1000, int(logits[0].argmax())

    for i in range(args.warmup):  # chauffe, non comptee
        for name in names:
            infer(name, tensors[i % len(tensors)])

    timings = {k: [] for k in names}
    preds = {k: [] for k in names}
    for i, x in enumerate(tensors):
        order = names if i % 2 == 0 else names[::-1]
        for name in order:
            ms, pred = infer(name, x)
            timings[name].append(ms)
            preds[name].append(pred)

    result = {
        "config": manifest["config"],
        "mode": f"only_{args.only}" if args.only else "alternated",
        "n_images": args.n_images,
        "seed": args.seed,
        "warmup_per_model": args.warmup,
        "batch_size": 1,
    }
    for k in names:
        result[k] = summary(timings[k]) | {"file": files[k].name, "md5": md5[k]}
        result[f"{k}_preds"] = preds[k]
    if not args.only:
        fp32, int8 = result["fp32"], result["int8"]
        result["gain_median"] = round(
            (fp32["median_ms"] - int8["median_ms"]) / fp32["median_ms"], 4
        )
        result["gain_p95"] = round(
            (fp32["p95_ms"] - int8["p95_ms"]) / fp32["p95_ms"], 4
        )
        result["fp32_int8_same_class"] = sum(
            a == b for a, b in zip(preds["fp32"], preds["int8"])
        )
    result |= {
        "platform": {
            "machine": platform.machine(),
            "system": platform.platform(),
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "cpu_count": os.cpu_count(),
            "providers": sessions[names[0]].get_providers(),
            "intra_op_num_threads": ort.SessionOptions().intra_op_num_threads,
        },
        "images": [r["path"] for r in picked],
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    shown = {
        k: v for k, v in result.items() if k != "images" and not k.endswith("_preds")
    }
    print(json.dumps(shown, indent=2))


if __name__ == "__main__":
    main()
