"""
API FastAPI d'inference EuroSAT (ONNX Runtime CPU, sans PyTorch).

Modele servi : EuroSAT-Classifier en Production dans le Model Registry
(ViT-B/16, degel partiel, ONNX INT8), decrit par backend/serving.json.

Cycle de vie (lifespan, convention TP4) : le modele est charge une seule fois
au demarrage.
  - .onnx absent (models/ non monte, ex. CI sans DVC) : l'API demarre et
    repond 503 ;
  - .onnx present mais MD5 different de serving_md5 : l'API REFUSE de
    demarrer (ModelIntegrityError), pour ne jamais servir un modele qui
    n'est pas celui du Registry.

Chemins : SERVING_MANIFEST (defaut backend/serving.json) et MODEL_DIR (defaut
models/ a la racine du depot ; /models dans Docker).
"""

import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from app.inference import InferenceService, InvalidImageError, load_manifest
from app.schemas import (
    ErrorResponse,
    HealthResponse,
    ModelMetadataResponse,
    PredictionResponse,
)

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = BACKEND_DIR.parent
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def settings():
    """Lu au demarrage (et non a l'import) pour que les tests puissent le changer."""
    manifest_path = Path(
        os.getenv("SERVING_MANIFEST", str(BACKEND_DIR / "serving.json"))
    )
    model_dir = Path(os.getenv("MODEL_DIR", str(REPO_DIR / "models")))
    manifest = load_manifest(manifest_path)
    return {"model_path": model_dir / manifest["onnx_file"], "manifest": manifest}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Cycle de vie : chargement unique et verifie du modele au demarrage."""
    print("[INIT] Chargement du modele ONNX...")
    config = settings()
    try:
        app.state.service = InferenceService(**config)
        print(f"[OK] Modele charge : {app.state.service.version} (MD5 verifie)")
    except FileNotFoundError as exc:  # l'API reste joignable et repond 503
        app.state.service = None
        print(f"[ERREUR] Modele non charge : {exc}")
    # ModelIntegrityError (MD5) et toute autre erreur se propagent :
    # l'API ne demarre pas.
    yield
    print("[SHUTDOWN] Liberation des ressources.")
    app.state.service = None


app = FastAPI(
    title="EuroSAT Inference API",
    description="""
## Classification d'occupation des sols (EuroSAT RGB, 10 classes)
Inference ONNX Runtime (CPU) du modele en Production dans le Model Registry
MLflow : ViT-B/16, degel partiel, quantifie en INT8. Le MD5 du modele est
verifie au demarrage.

* **/health** : sonde de sante (modele charge, MD5 verifie, version, GPU)
* **/model/metadata** : version du Registry, run MLflow, MD5, classes,
  F1 du format servi (stage export en batch 8, et mode servi en batch 1), F1 de
  validation (PyTorch et INT8), latence
* **/predict** : image -> classe + probabilites des 10 classes + latences (ms)
* **/predict/visualize** : image -> PNG avec la carte d'attention superposee
  (Attention Rollout). Ce n'est pas une preuve du raisonnement du modele.
""",
    version="0.5.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ERRORS_503 = {503: {"model": ErrorResponse, "description": "Modele non charge"}}
ERRORS_IMAGE = {
    400: {"model": ErrorResponse, "description": "Fichier vide ou non image"},
    413: {"model": ErrorResponse, "description": "Fichier de plus de 10 Mo"},
    500: {"model": ErrorResponse, "description": "Erreur d'inference inattendue"},
    **ERRORS_503,
}


def get_service(request: Request) -> InferenceService:
    service = getattr(request.app.state, "service", None)
    if service is None or not service.is_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Le modèle n'est pas chargé.",
        )
    return service


async def read_upload(file: UploadFile) -> bytes:
    data = await file.read()
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="Fichier vide.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Fichier trop volumineux (max 10 Mo).",
        )
    return data


@app.get(
    "/health",
    response_model=HealthResponse,
    responses=ERRORS_503,
    tags=["Monitoring & Sante"],
    summary="Sonde de sante du service",
)
async def health(request: Request):
    """Verifie que l'API repond et que le modele ONNX est charge (sinon 503)."""
    service = get_service(request)
    return HealthResponse(
        status="healthy",
        model_loaded=True,
        md5_verified=service.md5_verified,
        model_version=service.version,
        model_file=service.model_path.name,
        gpu_available="CUDAExecutionProvider" in ort.get_available_providers(),
        providers=service.session.get_providers(),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@app.get(
    "/model/metadata",
    response_model=ModelMetadataResponse,
    responses=ERRORS_503,
    tags=["Gouvernance & Metadonnees"],
    summary="Metadonnees et metriques du modele servi",
)
async def model_metadata(request: Request):
    """Version du Registry, run MLflow, MD5, classes, F1 et latence du format
    servi sur le test, et F1 de validation avec le format mesure."""
    service = get_service(request)
    m = service.manifest
    return ModelMetadataResponse(
        model_name=m["model_name"],
        registry_version=m["registry_version"],
        registry_stage=m["registry_stage"],
        run_id=m["run_id"],
        config=m["config"],
        architecture=m["architecture"],
        model_format=m["model_format"],
        model_file=service.model_path.name,
        serving_artifact=m["serving_artifact"],
        serving_md5=m["serving_md5"],
        classes=m["classes"],
        img_size=m["img_size"],
        test_metrics=m["test_metrics"],
        served_metrics=m["served_metrics"],
        served_metrics_logged_at=m["served_metrics_logged_at"],
        validation_metrics=m["validation_metrics"],
        latency_ms_cpu_b1=m["latency_ms_cpu_b1"],
        metrics_source=m["metrics_source"],
        metrics_logged_at=m["metrics_logged_at"],
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses=ERRORS_IMAGE,
    tags=["Inference"],
    summary="Classification d'une image",
)
async def predict(request: Request, file: UploadFile = File(...)):
    """Recoit une image (JPEG, PNG...), renvoie la classe predite, les
    probabilites des 10 classes et les latences serveur en ms."""
    service = get_service(request)
    data = await read_upload(file)
    try:
        # Inference CPU bloquante : executee hors de la boucle asyncio
        result = await run_in_threadpool(service.predict, data)
    except InvalidImageError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:  # convention TP4 : erreur d'inference -> 500
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erreur d'inference : {exc}",
        ) from exc
    return PredictionResponse(**result)


@app.post(
    "/predict/visualize",
    response_class=Response,
    responses={
        200: {"content": {"image/png": {}}, "description": "Image annotee (PNG)"},
        **ERRORS_IMAGE,
    },
    tags=["Inference"],
    summary="Carte d'attention superposee a l'image",
)
async def predict_visualize(request: Request, file: UploadFile = File(...)):
    """Recoit une image, renvoie un PNG : l'image et la carte 14 x 14 de
    l'Attention Rollout superposee (sombre : faible, jaune : fort, echelle
    relative a l'image). La carte ne depend pas de la classe predite."""
    service = get_service(request)
    data = await read_upload(file)
    try:
        png = await run_in_threadpool(service.visualize, data)
    except InvalidImageError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:  # meme convention que /predict
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erreur d'inference : {exc}",
        ) from exc
    return Response(content=png, media_type="image/png")
