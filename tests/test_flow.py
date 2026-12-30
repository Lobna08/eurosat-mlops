import json

import pytest
from prefect.testing.utilities import prefect_test_harness

from src import pipeline

STABLE = {"status": "stable", "psi_max": 0.02, "psi_max_feature": "luminosite"}
DRIFT = {"status": "drift", "psi_max": 3.0, "psi_max_feature": "luminosite"}


@pytest.fixture(scope="module", autouse=True)
def prefect_db():
    """Base Prefect temporaire : les tests n'ecrivent pas dans ~/.prefect."""
    with prefect_test_harness(server_startup_timeout=120):
        yield


@pytest.fixture
def commands(monkeypatch):
    """Remplace DVC et le calcul du drift ; liste les commandes DVC demandees."""
    calls, state = [], {"stages": {}}

    def fake_run(command, **kwargs):
        args = command[command.index("dvc") + 1 :]
        calls.append(args)
        changes = {} if "data/raw.dvc" in args else state["stages"]
        return pipeline.subprocess.CompletedProcess(command, 0, json.dumps(changes), "")

    monkeypatch.setattr(pipeline.subprocess, "run", fake_run)
    monkeypatch.setattr(
        pipeline, "run_drift_check", lambda: {"lots": {"a": STABLE, "b": DRIFT}}
    )
    return calls, state


def test_quality_gate_accepts():
    assert pipeline.quality_gate.fn(0.95) is True


@pytest.mark.parametrize("val_f1", [0.9499, float("nan")])
def test_quality_gate_rejects(val_f1):
    with pytest.raises(ValueError, match="Modele rejete"):
        pipeline.quality_gate.fn(val_f1)


def test_served_model_metric_is_the_served_format():
    manifest = json.loads(pipeline.SERVING_MANIFEST.read_text(encoding="utf-8"))
    expected = {
        m["measured_format"]: m["val_f1_macro"] for m in manifest["validation_metrics"]
    }
    assert pipeline.served_val_f1.fn() == expected[manifest["model_format"]]


def test_data_task_retries():
    assert pipeline.check_data.retries == 3
    assert pipeline.check_data.retry_delay_seconds == 10


def test_flow_without_training(commands):
    """Tout est a jour : pas de dvc repro, et un drift n'arrete pas le flow."""
    calls, _ = commands
    result = pipeline.ml_pipeline()
    assert result["drift"] == {"a": "stable", "b": "drift"}
    assert calls == [["status", "--json", "data/raw.dvc"], ["status", "--json"]]


def test_flow_stops_when_a_stage_changed(commands):
    calls, state = commands
    state["stages"] = {"train@resnet50-partial": ["changed deps"]}
    with pytest.raises(RuntimeError, match="Aucun entrainement lance"):
        pipeline.ml_pipeline()
    assert ["repro"] not in calls


def test_flow_trains_only_if_allowed(commands):
    calls, state = commands
    state["stages"] = {"train@resnet50-partial": ["changed deps"]}
    pipeline.ml_pipeline(allow_training=True)
    assert calls.count(["repro"]) == 1


def test_flow_stops_at_the_quality_gate(commands, monkeypatch, tmp_path):
    metrics = [{"measured_format": "onnx-int8", "val_f1_macro": 0.90}]
    manifest = {"model_format": "onnx-int8", "validation_metrics": metrics}
    path = tmp_path / "serving.json"
    path.write_text(json.dumps(manifest))
    task = pipeline.served_val_f1
    monkeypatch.setattr(pipeline, "served_val_f1", lambda: task(path))
    monkeypatch.setattr(pipeline, "check_drift", lambda: pytest.fail("non atteint"))
    with pytest.raises(ValueError, match="0.9 < seuil=0.95"):
        pipeline.ml_pipeline()
