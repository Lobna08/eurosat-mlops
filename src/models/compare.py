"""
Stage DVC 'compare' : comparaison des 4 configurations (arch x strategy).

  1. Tableau comparatif : validation, test, temps, memoire, ONNX FP32 / INT8.
  2. Selection du meilleur modele sur le F1 macro de VALIDATION uniquement (le
     test ne sert qu'a rapporter). Egalite : latence ONNX FP32 la plus faible.
  3. Predictions test de chaque configuration consolidees (une colonne par
     config) dans metrics/test_predictions_all.csv.
  4. Test de McNemar exact entre chaque paire de configurations, sur les memes
     images de test (calcul seul, pas de reentrainement). p-values brutes et
     corrigees de Bonferroni (nombre de paires).

Aucune promotion en Production ici : la decision reste humaine
(python src/models/promote.py --confirm, apres validation).
"""

import itertools
import json
from math import comb
from pathlib import Path

import mlflow
import pandas as pd
import yaml

from src.models.architecture import config_name

MODEL_DIR = Path("models")
METRICS_DIR = Path("metrics")


def mcnemar_exact(correct_a, correct_b):
    """Test de McNemar exact (binomial bilateral) sur des predictions appariees.

    b = A juste et B faux, c = A faux et B juste. Sous H0 (memes taux d'erreur),
    b ~ Binomiale(b + c, 1/2)."""
    a = pd.Series(correct_a).astype(bool).to_numpy()
    b_ = pd.Series(correct_b).astype(bool).to_numpy()
    b = int((a & ~b_).sum())
    c = int((~a & b_).sum())
    n = b + c
    if n == 0:
        p_value = 1.0
    else:
        tail = sum(comb(n, i) for i in range(min(b, c) + 1))
        p_value = min(1.0, 2 * tail / 2**n)
    return {"b_a_only_correct": b, "c_b_only_correct": c, "p_value": p_value}


def select_best(rows):
    """Meilleur F1 macro de validation ; egalite -> latence ONNX FP32 minimale."""
    return max(
        rows, key=lambda r: (r["best_val_f1_macro"], -r["onnx_fp32_latency_ms_b1"])
    )["config"]


def load_config(name):
    def read(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    run_info = read(MODEL_DIR / name / "run_info.json")
    test = read(METRICS_DIR / name / "scores.json")
    export = read(METRICS_DIR / name / "export.json")
    registry = read(METRICS_DIR / name / "registry.json")
    history = pd.read_csv(METRICS_DIR / name / "train_history.csv")
    later = history["epoch_s"].iloc[1:]
    row = {
        "config": name,
        "run_id": run_info["run_id"],
        "registry_version": registry["model_version"],
        "best_epoch": run_info["best_epoch"],
        "stopped_epoch": run_info["stopped_epoch"],
        "best_val_f1_macro": run_info["best_val_f1_macro"],
        "epoch1_s_raw": float(history["epoch_s"].iloc[0]),
        "mean_epoch_s_excl_epoch1": float(later.mean()) if len(later) else None,
        "total_fit_s": float(history["epoch_s"].sum()),
        "peak_memory_gb": float(history["peak_memory_gb"].max()),
        **test,
    }
    row.update({f"onnx_{k}": v for k, v in export.items()})
    return row


def main():
    with open("params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    grid, ml_cfg = params["grid"], params["mlflow"]
    names = [config_name(a, s) for a in grid["arch"] for s in grid["strategy"]]

    rows = [load_config(name) for name in names]
    best = select_best(rows)

    predictions, reference = None, None
    for name in names:
        df = pd.read_csv(METRICS_DIR / name / "test_predictions.csv")
        if reference is None:
            reference = df[["path", "label_idx"]]
            predictions = reference.copy()
        elif not df[["path", "label_idx"]].equals(reference):
            raise ValueError(f"{name} : images de test differentes des autres configs")
        predictions[f"pred_{name}"] = df["pred_idx"]
        predictions[f"correct_{name}"] = df["correct"]
    predictions.to_csv(METRICS_DIR / "test_predictions_all.csv", index=False)

    pairs = list(itertools.combinations(names, 2))
    mcnemar = []
    for a, b in pairs:
        result = mcnemar_exact(predictions[f"correct_{a}"], predictions[f"correct_{b}"])
        result["p_value_bonferroni"] = min(1.0, result["p_value"] * len(pairs))
        mcnemar.append({"config_a": a, "config_b": b, **result})

    comparison = {
        "selection_criterion": "best_val_f1_macro (validation) ; egalite : latence",
        "selected_config": best,
        "selected_registry_version": next(
            r["registry_version"] for r in rows if r["config"] == best
        ),
        "promoted": False,
        "test_samples": int(len(predictions)),
        "configs": rows,
        "mcnemar": mcnemar,
    }
    with open(METRICS_DIR / "comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    mlflow.set_tracking_uri(ml_cfg["tracking_uri"])
    mlflow.set_experiment(ml_cfg["experiment"])
    with mlflow.start_run(run_name="comparison"):
        mlflow.set_tags({"stage": "compare", "selected_config": best})
        mlflow.log_params({"configs": ",".join(names), "selected_config": best})
        mlflow.log_artifact(str(METRICS_DIR / "comparison.json"), "comparison")
        mlflow.log_artifact(str(METRICS_DIR / "test_predictions_all.csv"), "comparison")

    for r in rows:
        print(
            f"[compare] {r['config']:<22} val_f1={r['best_val_f1_macro']:.4f} "
            f"test_f1={r['test_f1_macro']:.4f} best/stop={r['best_epoch']}/"
            f"{r['stopped_epoch']} int8={'oui' if r['onnx_int8_accepted'] else 'non'}"
        )
    for m in mcnemar:
        print(
            f"[compare] McNemar {m['config_a']} vs {m['config_b']} : "
            f"b={m['b_a_only_correct']} c={m['c_b_only_correct']} "
            f"p={m['p_value']:.4g} (Bonferroni {m['p_value_bonferroni']:.4g})"
        )
    print(f"[compare] Selection (validation) : {best} - NON promu en Production")


if __name__ == "__main__":
    main()
