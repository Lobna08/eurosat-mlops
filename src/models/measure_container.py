"""
Mesure du modele servi DANS le conteneur Docker (Linux), via l'API HTTP.

Les metriques "mode servi" de serving.json (src/models/measure_serving.py) sont
mesurees en natif sur macOS. Or l'INT8 dynamique depend des noyaux d'ONNX
Runtime de la plateforme : la meme image peut changer de prediction entre
macOS et Linux. Ce script envoie les 4 050 images du test une par une
(batch 1) a POST /predict du conteneur et mesure :
  - F1 macro, accuracy, et nombre d'images dont la classe differe de la
    reference macOS (recalculee ici en natif, meme code que l'API) ;
  - latences serveur et inference (mediane, p95), apres des requetes de
    chauffe non comptees ;
  - plateforme : processeur, alimentation du Mac, limites CPU/RAM de Docker,
    version d'ONNX Runtime dans le conteneur et en natif.

Ce n'est PAS un stage DVC. Rien n'est ecrit dans MLflow, serving.json ni
models/ : le resultat va seulement dans le fichier --out.

    docker compose up -d api
    python src/models/measure_container.py --out /chemin/resultat.json
"""

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import accuracy_score, f1_score

from backend.app.inference import InferenceService, load_image

SERVING = Path("backend/serving.json")
TEST_CSV = Path("data/processed/test.csv")

CONTAINER_PROBE = """
import json, os, platform, onnxruntime as ort
def read(p):
    try:
        return open(p).read().strip()
    except OSError:
        return None
mem = read('/proc/meminfo') or ''
print(json.dumps({
    'onnxruntime': ort.__version__,
    'machine': platform.machine(),
    'system': platform.platform(),
    'python': platform.python_version(),
    'cpu_count': os.cpu_count(),
    'mem_total_kb': next((int(l.split()[1]) for l in mem.splitlines()
                          if l.startswith('MemTotal')), None),
    'cgroup_cpu_max': read('/sys/fs/cgroup/cpu.max'),
    'cgroup_memory_max': read('/sys/fs/cgroup/memory.max'),
}))
"""


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def platform_info(service_name):
    """Hote (Mac), VM Docker et conteneur."""
    container_id = run(["docker", "compose", "ps", "-q", service_name]).strip()
    docker = json.loads(
        run(["docker", "info", "--format", "{{json .}}"])
    )  # NCPU / MemTotal de la VM Docker Desktop
    limits = json.loads(
        run(
            [
                "docker",
                "inspect",
                "--format",
                "{{json .HostConfig}}",
                container_id,
            ]
        )
    )
    probe = json.loads(
        run(
            ["docker", "compose", "exec", "-T", service_name, "python", "-c"]
            + [CONTAINER_PROBE]
        )
    )
    power = run(["pmset", "-g", "batt"]).splitlines()[0]
    import onnxruntime  # natif (reference macOS)

    return {
        "host_cpu": run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip(),
        "host_ncpu": int(run(["sysctl", "-n", "hw.ncpu"]).strip()),
        "host_memory_gb": int(run(["sysctl", "-n", "hw.memsize"])) / 2**30,
        "host_os": platform.platform(),
        "host_power": power,
        "host_onnxruntime": onnxruntime.__version__,
        "docker_server_version": docker.get("ServerVersion"),
        "docker_vm_ncpu": docker.get("NCPU"),
        "docker_vm_memory_gb": round(docker.get("MemTotal", 0) / 2**30, 2),
        "container_nano_cpus": limits.get("NanoCpus"),
        "container_memory_limit": limits.get("Memory"),
        "container": probe,
    }


def summarize(values):
    arr = np.asarray(values)
    return {
        "median": round(float(np.median(arr)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "mean": round(float(arr.mean()), 3),
        "min": round(float(arr.min()), 3),
        "max": round(float(arr.max()), 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--service", default="api", help="service docker-compose")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    with open(SERVING, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    classes = manifest["classes"]
    test = pd.read_csv(TEST_CSV)
    paths = [Path(p) for p in test["path"]]
    y_true = test["label_idx"].to_numpy()

    session = requests.Session()
    health = session.get(f"{args.api_url}/health", timeout=10).json()
    if not (health.get("model_loaded") and health.get("md5_verified")):
        raise RuntimeError(f"API non prete : {health}")
    info = platform_info(args.service)
    print(f"[platform] {json.dumps(info, ensure_ascii=False)}")

    # Reference macOS (natif, batch 1, meme code que l'API)
    service = InferenceService(Path("models") / manifest["onnx_file"], manifest)
    ref = np.array(
        [
            int(
                service.logits(service.to_tensor(load_image(p.read_bytes())))[
                    0
                ].argmax()
            )
            for p in paths
        ]
    )

    def post(path):
        with open(path, "rb") as f:
            r = session.post(
                f"{args.api_url}/predict",
                files={"file": (path.name, f, "image/jpeg")},
                timeout=30,
            )
        r.raise_for_status()
        return r.json()

    for path in paths[: args.warmup]:  # chauffe, non comptee
        post(path)

    pred, server_ms, inference_ms = [], [], []
    start = time.perf_counter()
    for path in paths:
        body = post(path)
        pred.append(classes.index(body["predicted_class"]))
        server_ms.append(body["server_latency_ms"])
        inference_ms.append(body["inference_ms"])
    wall_s = time.perf_counter() - start
    pred = np.array(pred)

    changed = np.flatnonzero(pred != ref)
    result = {
        "model": f"{manifest['model_name']} v{manifest['registry_version']} "
        f"({manifest['registry_stage']})",
        "model_format": manifest["model_format"],
        "serving_md5": manifest["serving_md5"],
        "eval_batch_size": 1,
        "test_images": len(paths),
        "warmup_requests": args.warmup,
        "container": {
            "test_f1_macro": round(f1_score(y_true, pred, average="macro"), 6),
            "test_accuracy": round(accuracy_score(y_true, pred), 6),
            "server_latency_ms": summarize(server_ms),
            "inference_ms": summarize(inference_ms),
            "wall_time_s": round(wall_s, 1),
        },
        "macos_native_reference": {
            "test_f1_macro": round(f1_score(y_true, ref, average="macro"), 6),
            "test_accuracy": round(accuracy_score(y_true, ref), 6),
        },
        "changed_vs_macos": int(len(changed)),
        "changed_images": [
            {
                "path": str(paths[i]),
                "label": classes[y_true[i]],
                "macos": classes[ref[i]],
                "container": classes[pred[i]],
            }
            for i in changed
        ],
        "platform": info,
        "measured_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
        f.write("\n")
    summary = {
        k: v for k, v in result.items() if k not in ("changed_images", "platform")
    }
    print(f"[container] {json.dumps(summary, ensure_ascii=False)}")
    print(f"[container] resultat ecrit dans {args.out}")


if __name__ == "__main__":
    main()
