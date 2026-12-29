"""
Service d'inference ONNX Runtime (sans PyTorch) : verification d'integrite,
chargement du modele, pretraitement NumPy et prediction. Ne connait pas HTTP.

Le modele servi et ses metadonnees sont decrits par backend/serving.json
(genere par src/models/serving_manifest.py, versionne dans Git). Au chargement,
le MD5 du .onnx est compare a serving_md5 : en cas d'ecart, ModelIntegrityError
empeche l'API de demarrer.

Pretraitement : la reference est build_transforms(img_size, train=False) de
src/data/dataset.py (torchvision : Resize bilineaire, ToTensor, Normalize
ImageNet), utilisee par les stages evaluate et export. L'API, sans torch, en
garde une reimplementation NumPy/PIL : duplication assumee, dont l'equivalence
est testee sur les 4 050 images du test (tests/test_export.py) et de bout en
bout, F1 comprise (tests/test_serving.py).

XAI : visualize() superpose l'Attention Rollout du ViT (app/attention.py) a
l'image, a partir de la sortie "attentions" du meme modele.
"""

import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError

# Import relatif : le module est importe comme app.* (API) et backend.app.* (tests/)
from .attention import attention_rollout, overlay_png


class InvalidImageError(ValueError):
    """Le fichier recu n'est pas une image lisible."""


class ModelIntegrityError(RuntimeError):
    """Le .onnx ne correspond pas au MD5 du manifeste : refus de demarrer."""


def file_md5(path, chunk_size=1 << 20):
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_image(data):
    """Decode des octets en image PIL RGB, ou leve InvalidImageError."""
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError("Fichier illisible comme image") from exc
    return image.convert("RGB")


def preprocess(image, img_size, mean, std):
    """Image PIL RGB -> tenseur float32 (1, 3, img_size, img_size).
    Equivalent NumPy de build_transforms(img_size, train=False)."""
    resized = image.resize((img_size, img_size), Image.Resampling.BILINEAR)
    x = np.asarray(resized, dtype=np.float32) / 255.0
    x = (x - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return x.transpose(2, 0, 1)[np.newaxis]


def softmax(logits, axis=-1):
    z = np.exp(logits - logits.max(axis=axis, keepdims=True))
    return z / z.sum(axis=axis, keepdims=True)


class InferenceService:
    """Encapsule la session ONNX Runtime et le manifeste du modele servi."""

    def __init__(self, model_path, manifest):
        self.model_path = Path(model_path)
        self.manifest = manifest
        self.session = None
        self.md5_verified = False
        self.load()

    def load(self):
        """Verifie le MD5 puis ouvre la session ONNX Runtime (CPU)."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Modele introuvable : {self.model_path}")
        actual = file_md5(self.model_path)
        expected = self.manifest["serving_md5"]
        if actual != expected:
            raise ModelIntegrityError(
                f"MD5 de {self.model_path} = {actual}, attendu {expected} "
                "(backend/serving.json). Modele non conforme au Registry."
            )
        self.md5_verified = True
        self.session = ort.InferenceSession(
            str(self.model_path), providers=["CPUExecutionProvider"]
        )

    def is_ready(self):
        return self.session is not None

    @property
    def classes(self):
        return self.manifest["classes"]

    @property
    def version(self):
        m = self.manifest
        return f"{m['model_name']} v{m['registry_version']} ({m['registry_stage']})"

    def to_tensor(self, image):
        m = self.manifest
        return preprocess(image, m["img_size"], m["mean"], m["std"])

    def logits(self, batch):
        """Tenseur (N, 3, H, W) -> logits (N, 10)."""
        return self.session.run(["logits"], {"image": batch})[0]

    def predict(self, data):
        """Octets d'image -> dict (classe, probabilites, latences en ms)."""
        t0 = time.perf_counter()
        x = self.to_tensor(load_image(data))
        t1 = time.perf_counter()
        probs = softmax(self.logits(x)[0])
        inference_ms = (time.perf_counter() - t1) * 1000
        best = int(probs.argmax())
        return {
            "predicted_class": self.classes[best],
            "confidence": float(probs[best]),
            "probabilities": {c: float(p) for c, p in zip(self.classes, probs)},
            "inference_ms": inference_ms,
            "server_latency_ms": (time.perf_counter() - t0) * 1000,
            "model_version": self.version,
        }

    def visualize(self, data):
        """Octets d'image -> PNG de l'image avec sa carte d'attention."""
        image = load_image(data)
        batch = self.to_tensor(image)
        attentions = self.session.run(["attentions"], {"image": batch})[0]
        return overlay_png(image, attention_rollout(attentions[0]))
