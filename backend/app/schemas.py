"""
Schemas Pydantic v2 des reponses de l'API (contrats documentes dans Swagger).
Les entrees sont des fichiers (UploadFile) : leur validation (image lisible)
est faite par le service d'inference et renvoie HTTP 400.
"""

from typing import Dict, List

from pydantic import BaseModel, ConfigDict, Field

EXAMPLE_CLASSES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]
EXAMPLE_VERSION = "EuroSAT-Classifier v4 (Production)"
EXAMPLE_MD5 = "02cc61cd71e8ab721301877923d23b53"


class HealthResponse(BaseModel):
    """Etat de sante du service (sonde Docker / readiness)."""

    model_config = ConfigDict(protected_namespaces=())

    status: str = Field(..., description="'healthy' si le modele est charge")
    model_loaded: bool = Field(..., description="Session ONNX Runtime prete")
    md5_verified: bool = Field(
        ..., description="MD5 du .onnx conforme a serving_md5 (backend/serving.json)"
    )
    model_version: str = Field(
        ..., description="Modele du Registry MLflow, version et stage"
    )
    model_file: str = Field(..., description="Fichier ONNX servi")
    gpu_available: bool = Field(
        ...,
        description="Execution provider CUDA disponible dans ONNX Runtime "
        "(false attendu : inference CPU)",
    )
    providers: List[str] = Field(..., description="Execution providers utilises")
    timestamp: str = Field(..., description="Horodatage UTC ISO 8601")


class EvalMetrics(BaseModel):
    """Metriques du format servi sur le test isole, pour une taille de batch."""

    test_f1_macro: float = Field(..., ge=0.0, le=1.0, description="F1 macro")
    test_accuracy: float = Field(..., ge=0.0, le=1.0, description="Accuracy")
    test_images: int = Field(..., gt=0, description="Nombre d'images du test")
    eval_batch_size: int = Field(
        ...,
        gt=0,
        description="Taille de batch de la mesure (INT8 dynamique : la F1 en "
        "depend legerement)",
    )


class ValidationMetrics(BaseModel):
    """Metriques du modele servi sur la validation, pour un format mesure."""

    measured_format: str = Field(
        ...,
        description="Format mesure : 'pytorch' (entrainement, a servi au choix du "
        "modele) ou le format servi (onnx-int8, controle fait apres coup)",
    )
    val_f1_macro: float = Field(..., ge=0.0, le=1.0, description="F1 macro")
    val_accuracy: float = Field(..., ge=0.0, le=1.0, description="Accuracy")
    val_images: int = Field(..., gt=0, description="Nombre d'images de validation")
    eval_batch_size: int = Field(..., gt=0, description="Taille de batch de la mesure")
    logged_at: str = Field(..., description="Date de log dans MLflow (UTC, ISO 8601)")


class ModelMetadataResponse(BaseModel):
    """Caracteristiques du modele servi (gouvernance)."""

    model_config = ConfigDict(
        protected_namespaces=(),
        json_schema_extra={
            "example": {
                "model_name": "EuroSAT-Classifier",
                "registry_version": 4,
                "registry_stage": "Production",
                "run_id": "b1229c57f0984081a25b88968084a611",
                "config": "vit_b_16_partial",
                "architecture": "ViT-B/16 (ImageNet IMAGENET1K_V1), dégel partiel "
                "(dernier quart + tête)",
                "model_format": "onnx-int8",
                "model_file": "model_int8.onnx",
                "serving_artifact": "serving/model_int8.onnx",
                "serving_md5": EXAMPLE_MD5,
                "classes": EXAMPLE_CLASSES,
                "img_size": 224,
                "test_metrics": {
                    "test_f1_macro": 0.976552,
                    "test_accuracy": 0.977284,
                    "test_images": 4050,
                    "eval_batch_size": 8,
                },
                "served_metrics": {
                    "test_f1_macro": 0.976031,
                    "test_accuracy": 0.97679,
                    "test_images": 4050,
                    "eval_batch_size": 1,
                },
                "validation_metrics": [
                    {
                        "measured_format": "pytorch",
                        "val_f1_macro": 0.978047,
                        "val_accuracy": 0.979511,
                        "val_images": 4051,
                        "eval_batch_size": 32,
                        "logged_at": "2026-12-01T12:27:54+00:00",
                    },
                    {
                        "measured_format": "onnx-int8",
                        "val_f1_macro": 0.977805,
                        "val_accuracy": 0.979264,
                        "val_images": 4051,
                        "eval_batch_size": 1,
                        "logged_at": "2026-12-28T23:05:38+00:00",
                    },
                ],
                "served_metrics_logged_at": "2026-12-17T21:55:10.033000+00:00",
                "latency_ms_cpu_b1": 31.695812,
                "metrics_source": "stage DVC export "
                "(metrics/vit_b_16_partial/export.json), ONNX Runtime CPU, "
                "Apple M5 (macOS) : F1 et accuracy en batch 8, latence en batch 1",
                "metrics_logged_at": "2026-12-16T23:28:13.608000+00:00",
            }
        },
    )

    model_name: str = Field(..., description="Nom dans le Model Registry MLflow")
    registry_version: int = Field(..., ge=1, description="Version du Registry")
    registry_stage: str = Field(..., description="Stage MLflow (Production)")
    run_id: str = Field(..., description="Run MLflow d'entrainement et d'evaluation")
    config: str = Field(..., description="Configuration du protocole (arch_strategie)")
    architecture: str = Field(..., description="Reseau et strategie d'entrainement")
    model_format: str = Field(..., description="Format servi (onnx-fp32, onnx-int8)")
    model_file: str = Field(..., description="Fichier ONNX servi")
    serving_artifact: str = Field(
        ..., description="Chemin de l'ONNX servi dans les artefacts du run MLflow"
    )
    serving_md5: str = Field(
        ..., min_length=32, max_length=32, description="MD5 attendu du .onnx servi"
    )
    classes: List[str] = Field(
        ..., min_length=10, max_length=10, description="Les 10 classes EuroSAT"
    )
    img_size: int = Field(..., gt=0, description="Taille d'entree du reseau (pixels)")
    test_metrics: EvalMetrics = Field(
        ..., description="Stage DVC export : test isole, batch 8"
    )
    served_metrics: EvalMetrics = Field(
        ...,
        description="Mode servi par l'API (batch 1, une image par requete) : "
        "meme test, meme modele",
    )
    served_metrics_logged_at: str = Field(
        ..., description="Date de log des metriques batch 1 dans MLflow (UTC)"
    )
    validation_metrics: List[ValidationMetrics] = Field(
        ...,
        min_length=1,
        description="Validation (images distinctes du test) : une entree par format "
        "mesure",
    )
    latency_ms_cpu_b1: float = Field(
        ..., gt=0.0, description="Latence ONNX Runtime CPU, batch 1 (ms)"
    )
    metrics_source: str = Field(..., description="Origine et conditions de mesure")
    metrics_logged_at: str = Field(
        ..., description="Date de log des metriques dans MLflow (UTC, ISO 8601)"
    )


class PredictionResponse(BaseModel):
    """Resultat de la classification d'une image."""

    model_config = ConfigDict(
        protected_namespaces=(),
        json_schema_extra={
            "example": {
                "predicted_class": "Forest",
                "confidence": 0.9876,
                "probabilities": {c: 0.0014 for c in EXAMPLE_CLASSES}
                | {"Forest": 0.9876},
                "inference_ms": 31.2,
                "server_latency_ms": 33.5,
                "model_version": EXAMPLE_VERSION,
            }
        },
    )

    predicted_class: str = Field(..., description="Classe de probabilite maximale")
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Probabilite de la classe predite"
    )
    probabilities: Dict[str, float] = Field(
        ..., min_length=10, max_length=10, description="Softmax sur les 10 classes"
    )
    inference_ms: float = Field(
        ..., ge=0.0, description="Temps du seul appel ONNX Runtime (ms)"
    )
    server_latency_ms: float = Field(
        ...,
        ge=0.0,
        description="Temps serveur : decodage + pretraitement + inference (ms)",
    )
    model_version: str = Field(..., description="Modele et version du Registry")


class ErrorResponse(BaseModel):
    """Format des erreurs HTTP (400, 413, 500, 503)."""

    detail: str = Field(..., description="Message d'erreur")
