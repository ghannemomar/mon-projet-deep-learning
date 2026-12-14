# Image "pipelines" : entraînement (DVC + Ultralytics + MLflow) et orchestration Prefect.
# Construite par la CD et poussée sur ghcr.io/<owner>/epi-pipelines.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        git libgl1 libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# torch CPU d'abord (image ~1 Go au lieu de ~5 Go avec CUDA)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements-train.txt .
RUN pip install --no-cache-dir -r requirements-train.txt

# le dépôt est monté en volume sur /app en local ; on copie aussi le code pour que l'image soit autonome
COPY . .
RUN git config --global --add safe.directory /app \
    && git config --global user.email "pipelines@epi.local" \
    && git config --global user.name "epi-pipelines"

ENV PYTHONUNBUFFERED=1 PROJECT_ROOT=/app YOLO_CONFIG_DIR=/tmp/ultralytics
EXPOSE 4200
# par défaut : enregistre les 4 déploiements Prefect et attend les exécutions
CMD ["python", "-m", "src.pipelines.serve"]
