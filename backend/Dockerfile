# =============================================================================
# Image de l'API d'inference EuroSAT (FastAPI + ONNX Runtime, CPU).
# Multi-stage : le stage `builder` installe les dependances dans un venv,
# le stage `runtime` ne recopie que ce venv et le code (pas de pip ni de cache).
# Le modele n'est PAS dans l'image (sortie DVC, hors Git) : monter le dossier
# models/ sur /models au lancement, ex. docker run -v "$PWD/models:/models:ro".
# serving.json (versionne dans Git) dit quel .onnx servir et son MD5 attendu.
# =============================================================================

FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip && pip install -r /tmp/requirements.txt


FROM python:3.11-slim AS runtime

LABEL description="API d'inference EuroSAT (ONNX Runtime, CPU)"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    MODEL_DIR=/models

# curl pour le HEALTHCHECK (convention TP4)
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Utilisateur non-root (securite)
RUN useradd -m -u 1000 appuser
WORKDIR /home/appuser/service

COPY --from=builder /opt/venv /opt/venv
COPY --chown=appuser:appuser serving.json ./serving.json
COPY --chown=appuser:appuser app/ ./app/

USER appuser
EXPOSE 8000

# 503 tant que le modele n'est pas monte : le conteneur est alors "unhealthy".
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
