"""
Tests de l'API avec le TestClient de FastAPI (convention TP4).

Deux niveaux :
  - toujours executes (CI comprise, sans DVC) : un petit modele ONNX factice
    (logits, attentions) et un manifeste de test pointant sur son MD5. Ils couvrent les
    endpoints, les codes 400 / 413 / 422 / 503 et le refus de demarrer si le
    MD5 ne correspond pas ;
  - avec le vrai modele (models/ apres `dvc pull`) : MD5 du 17/12 verifie et
    /model/metadata conforme a backend/serving.json (Registry v4, Production).
"""

import copy
import io
import json
import subprocess
import sys

import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto, helper
from PIL import Image

from app.inference import ModelIntegrityError, file_md5, load_manifest
from app.main import BACKEND_DIR, MAX_UPLOAD_BYTES, REPO_DIR, app

SERVING = load_manifest(BACKEND_DIR / "serving.json")
REAL_MODEL = REPO_DIR / "models" / SERVING["onnx_file"]
needs_real_model = pytest.mark.skipif(
    not REAL_MODEL.exists(), reason="Modele ONNX absent (models/) : `dvc pull`"
)


def make_image_bytes(fmt="JPEG", size=64, seed=0):
    """Image RGB aleatoire au format des tuiles EuroSAT (64 x 64)."""
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format=fmt)
    return buffer.getvalue()


def write_dummy_onnx(path, n_classes=10):
    """Modele minimal meme interface que le vrai : image (N,3,224,224) -> logits
    (N,10), par moyenne spatiale puis couche lineaire, et attentions constantes
    (1,12,197,197) ou le CLS regarde surtout le patch 0 (coin haut gauche)."""
    weight = np.random.default_rng(0).standard_normal((3, n_classes))
    attentions = np.full((1, 12, 197, 197), 1 / 197, dtype=np.float32)
    attentions[0, :, 0] = 0.5 / 196
    attentions[0, :, 0, 1] = 0.5 + 0.5 / 196
    graph = helper.make_graph(
        [
            helper.make_node(
                "ReduceMean", ["image"], ["pooled"], axes=[2, 3], keepdims=0
            ),
            helper.make_node("MatMul", ["pooled", "W"], ["logits"]),
            helper.make_node("Identity", ["A"], ["attentions"]),
        ],
        "dummy_eurosat",
        [
            helper.make_tensor_value_info(
                "image", TensorProto.FLOAT, ["batch", 3, 224, 224]
            )
        ],
        [
            helper.make_tensor_value_info(
                "logits", TensorProto.FLOAT, ["batch", n_classes]
            ),
            helper.make_tensor_value_info(
                "attentions", TensorProto.FLOAT, [1, 12, 197, 197]
            ),
        ],
        initializer=[
            helper.make_tensor(
                "W", TensorProto.FLOAT, weight.shape, weight.astype(np.float32).ravel()
            ),
            helper.make_tensor(
                "A", TensorProto.FLOAT, attentions.shape, attentions.ravel()
            ),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, path)


def write_manifest(path, **overrides):
    manifest = copy.deepcopy(SERVING) | overrides
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def dummy_env(tmp_path_factory):
    """Repertoire models/ factice + manifeste dont le MD5 est celui du factice."""
    root = tmp_path_factory.mktemp("serving")
    onnx_file = "dummy/onnx/model_int8.onnx"
    write_dummy_onnx(root / "models" / onnx_file)
    manifest = write_manifest(
        root / "serving.json",
        onnx_file=onnx_file,
        serving_md5=file_md5(root / "models" / onnx_file),
    )
    return {"SERVING_MANIFEST": str(manifest), "MODEL_DIR": str(root / "models")}


def start(env):
    """TestClient (le lifespan s'execute) avec des variables d'environnement."""
    mp = pytest.MonkeyPatch()
    for key, value in env.items():
        mp.setenv(key, value)
    return mp, TestClient(app)


@pytest.fixture(scope="module")
def client(dummy_env):
    mp, test_client = start(dummy_env)
    with test_client as c:
        yield c
    mp.undo()


@pytest.fixture
def restore_state(monkeypatch):
    """Le lifespan remplace app.state.service : on le restaure apres le test."""
    monkeypatch.setattr(app.state, "service", getattr(app.state, "service", None))


# --- Endpoints (modele factice) ------------------------------------------------


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["md5_verified"] is True
    assert data["model_version"] == "EuroSAT-Classifier v4 (Production)"
    assert data["gpu_available"] is False
    assert data["providers"] == ["CPUExecutionProvider"]
    assert "timestamp" in data


def test_model_metadata_endpoint(client):
    response = client.get("/model/metadata")
    assert response.status_code == 200
    data = response.json()
    assert data["registry_version"] == 4
    assert data["registry_stage"] == "Production"
    assert data["run_id"] == SERVING["run_id"]
    assert data["model_format"] == "onnx-int8"
    assert data["classes"] == SERVING["classes"]
    assert data["test_metrics"] == SERVING["test_metrics"]
    assert data["served_metrics"] == SERVING["served_metrics"]
    assert data["validation_metrics"] == SERVING["validation_metrics"]
    assert data["test_metrics"]["eval_batch_size"] == 8
    assert data["served_metrics"]["eval_batch_size"] == 1
    assert data["latency_ms_cpu_b1"] == SERVING["latency_ms_cpu_b1"]


def test_metadata_validation_metrics_name_the_measured_format(client):
    """Validation et test restent separes ; chaque mesure dit son format."""
    data = client.get("/model/metadata").json()
    metrics = {m["measured_format"]: m for m in data["validation_metrics"]}
    assert set(metrics) == {"pytorch", data["model_format"]}
    assert metrics["pytorch"]["val_f1_macro"] == pytest.approx(0.978047)
    assert metrics["pytorch"]["val_accuracy"] == pytest.approx(0.979511)
    assert metrics["onnx-int8"]["val_f1_macro"] == pytest.approx(0.977805)
    assert metrics["onnx-int8"]["val_accuracy"] == pytest.approx(0.979264)
    assert {m["val_images"] for m in metrics.values()} == {4051}
    assert not any(k.startswith("test_") for m in metrics.values() for k in m)
    assert not any(k.startswith("val_") for k in data["test_metrics"])


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_predict_valid_image(client, fmt):
    files = {"file": (f"tile.{fmt.lower()}", make_image_bytes(fmt), "image/*")}
    response = client.post("/predict", files=files)
    assert response.status_code == 200
    data = response.json()
    probs = data["probabilities"]
    assert list(probs) == SERVING["classes"]
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-5)
    assert data["predicted_class"] == max(probs, key=probs.get)
    assert data["confidence"] == pytest.approx(probs[data["predicted_class"]])
    assert data["server_latency_ms"] >= data["inference_ms"] > 0
    assert data["model_version"] == "EuroSAT-Classifier v4 (Production)"


def test_invalid_image_returns_400(client):
    files = {"file": ("notes.txt", b"ceci n'est pas une image", "text/plain")}
    assert client.post("/predict", files=files).status_code == 400


def test_empty_file_returns_400(client):
    response = client.post("/predict", files={"file": ("vide.jpg", b"", "image/jpeg")})
    assert response.status_code == 400


def test_too_large_file_returns_413(client):
    files = {"file": ("big.jpg", b"0" * (MAX_UPLOAD_BYTES + 1), "image/jpeg")}
    assert client.post("/predict", files=files).status_code == 413


def test_predict_without_file_returns_422(client):
    assert client.post("/predict").status_code == 422


def post_visualize(client, data, name="tile.png"):
    return client.post("/predict/visualize", files={"file": (name, data, "image/*")})


@pytest.mark.parametrize(
    "size, expected",
    [((64, 64), (448, 448)), ((64, 32), (448, 224)), ((1000, 500), (448, 224))],
)
def test_visualize_returns_png_with_image_proportions(client, size, expected):
    buffer = io.BytesIO()
    Image.new("RGB", size, (0, 0, 0)).save(buffer, format="PNG")
    response = post_visualize(client, buffer.getvalue())
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    result = Image.open(io.BytesIO(response.content))
    assert result.format == "PNG" and result.mode == "RGB"
    assert result.size == expected
    # Modele factice : le patch 0 domine, le coin haut gauche est le plus clair
    pixels = np.asarray(result).astype(int).sum(axis=-1)
    assert pixels[0, 0] == pixels.max() > pixels[-1, -1]


def test_visualize_errors_match_predict(client):
    for data in (b"ceci n'est pas une image", b"", b"0" * (MAX_UPLOAD_BYTES + 1)):
        files = {"file": ("x.jpg", data, "image/jpeg")}
        expected = client.post("/predict", files=files)
        response = client.post("/predict/visualize", files=files)
        assert response.status_code == expected.status_code >= 400
        assert response.json() == expected.json()
    assert client.post("/predict/visualize").status_code == 422


def test_api_does_not_import_torch():
    """L'image Docker n'a pas torch : l'API ne doit pas l'importer."""
    code = "import sys, app.main; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=BACKEND_DIR).returncode == 0


# --- Demarrage -----------------------------------------------------------------


def test_model_missing_returns_503(dummy_env, tmp_path, restore_state):
    """Modele absent (models/ non monte) : l'API demarre mais repond 503."""
    manifest = write_manifest(
        tmp_path / "serving.json", onnx_file="absent/onnx/model_int8.onnx"
    )
    mp, test_client = start(dummy_env | {"SERVING_MANIFEST": str(manifest)})
    try:
        with test_client as unavailable:
            health = unavailable.get("/health")
            assert health.status_code == 503
            assert health.json()["detail"] == "Le modèle n'est pas chargé."
            assert unavailable.get("/model/metadata").status_code == 503
            files = {"file": ("tile.jpg", make_image_bytes(), "image/jpeg")}
            assert unavailable.post("/predict", files=files).status_code == 503
            visualize = unavailable.post("/predict/visualize", files=files)
            assert visualize.status_code == 503
            assert visualize.json()["detail"] == "Le modèle n'est pas chargé."
    finally:
        mp.undo()


def test_md5_mismatch_refuses_to_start(dummy_env, tmp_path, restore_state):
    """Modele present mais MD5 different du manifeste : l'API ne demarre pas."""
    real = load_manifest(dummy_env["SERVING_MANIFEST"])
    manifest = write_manifest(
        tmp_path / "serving.json", onnx_file=real["onnx_file"], serving_md5="0" * 32
    )
    mp, test_client = start(dummy_env | {"SERVING_MANIFEST": str(manifest)})
    try:
        with pytest.raises(ModelIntegrityError):
            with test_client:
                pass
    finally:
        mp.undo()


# --- Vrai modele (apres dvc pull) ----------------------------------------------


@needs_real_model
def test_real_model_md5_and_metadata(restore_state, monkeypatch):
    """Configuration par defaut : backend/serving.json et models/ du depot."""
    monkeypatch.delenv("SERVING_MANIFEST", raising=False)
    monkeypatch.delenv("MODEL_DIR", raising=False)
    assert file_md5(REAL_MODEL) == SERVING["serving_md5"]
    with TestClient(app) as real:
        health = real.get("/health").json()
        assert health["md5_verified"] is True
        assert health["model_file"] == "model_int8.onnx"
        data = real.get("/model/metadata").json()
        visualize = post_visualize(real, make_image_bytes("PNG"))
        assert visualize.status_code == 200
        assert visualize.headers["content-type"] == "image/png"
    assert data["registry_version"] == 4
    assert data["run_id"] == "b1229c57f0984081a25b88968084a611"
    assert data["serving_md5"] == "02cc61cd71e8ab721301877923d23b53"
    assert data["test_metrics"]["test_f1_macro"] == pytest.approx(0.976552)
    assert data["served_metrics"]["test_f1_macro"] == pytest.approx(0.976031)
    assert data["served_metrics"]["test_accuracy"] == pytest.approx(0.976790)
    assert data["latency_ms_cpu_b1"] == pytest.approx(31.695812)
