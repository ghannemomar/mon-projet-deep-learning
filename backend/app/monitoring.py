"""Monitoring de l'API : métriques Prometheus, journal structuré des prédictions, statut de dérive.

- /metrics expose les métriques système (latence, erreurs, CPU, mémoire du processus) et modèle
  (prédictions, classes détectées, confiance, alertes, version du modèle, dérive).
- Chaque prédiction est écrite en JSON (une ligne) dans PREDICTIONS_LOG, avec des caractéristiques
  d'image et de prédiction : c'est la source du rapport de dérive Evidently (flow monitoring-drift).
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from prometheus_client import Counter, Gauge, Histogram
from prometheus_client.core import REGISTRY, GaugeMetricFamily

PREDICTIONS_LOG = Path(os.getenv("PREDICTIONS_LOG", "monitoring/logs/predictions.jsonl"))
DRIFT_STATUS_PATH = Path(os.getenv("DRIFT_STATUS_PATH", "monitoring/drift_status.json"))

HTTP_REQUESTS = Counter("epi_http_requests_total", "Requêtes HTTP", ["method", "endpoint", "status"])
HTTP_LATENCY = Histogram(
    "epi_http_request_duration_seconds",
    "Durée des requêtes HTTP",
    ["endpoint"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5),
)
INFERENCE_LATENCY = Histogram(
    "epi_inference_duration_seconds",
    "Durée de l'inférence ONNX seule",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2),
)
PREDICTIONS = Counter("epi_predictions_total", "Images analysées", ["model_version", "source"])
DETECTIONS = Counter("epi_detections_total", "Objets détectés par classe", ["label"])
ALERTS = Counter("epi_compliance_alerts_total", "Images en alerte (tête sans casque)")
CONFIDENCE = Histogram(
    "epi_detection_confidence",
    "Confiance des détections",
    buckets=(0.1, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1),
)
BRIGHTNESS = Histogram(
    "epi_image_brightness",
    "Luminosité moyenne des images reçues",
    buckets=(32, 64, 96, 128, 160, 192, 224, 256),
)
MODEL_LOADED = Gauge("epi_model_loaded", "1 si un modèle est chargé")
MODEL_INFO = Gauge("epi_model_info", "Modèle servi", ["name", "version", "source", "alias"])
MODEL_RELOADS = Counter("epi_model_reloads_total", "Rechargements du modèle", ["result"])


class DriftCollector:
    """Lit le statut écrit par le flow Prefect monitoring-drift au moment où Prometheus scrape."""

    def collect(self):
        status = {}
        if DRIFT_STATUS_PATH.exists():
            try:
                status = json.loads(DRIFT_STATUS_PATH.read_text())
            except (OSError, json.JSONDecodeError):
                status = {}
        values = {
            "epi_data_drift_share": (
                "Part des variables en dérive (Evidently)",
                status.get("drift_share", 0.0),
            ),
            "epi_data_drift_detected": (
                "1 si une dérive est détectée",
                float(bool(status.get("drift_detected"))),
            ),
            "epi_confidence_drop": (
                "Baisse relative de confiance moyenne",
                status.get("confidence_drop", 0.0),
            ),
            "epi_drift_samples": ("Prédictions analysées au dernier contrôle", status.get("n_current", 0)),
        }
        for name, (doc, value) in values.items():
            g = GaugeMetricFamily(name, doc)
            g.add_metric([], float(value or 0.0))
            yield g


REGISTRY.register(DriftCollector())


def set_model_info(info: dict, loaded: bool) -> None:
    MODEL_INFO.clear()
    MODEL_LOADED.set(1 if loaded else 0)
    if loaded:
        MODEL_INFO.labels(
            info.get("name") or "",
            str(info.get("version")),
            info.get("source") or "",
            info.get("alias") or "",
        ).set(1)


def image_features(img: np.ndarray) -> dict:
    """Caractéristiques d'image simples et robustes, comparées entre référence et production."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (320, int(320 * gray.shape[0] / gray.shape[1])))
    return {
        "image_width": int(img.shape[1]),
        "image_height": int(img.shape[0]),
        "brightness": round(float(gray.mean()), 2),
        "contrast": round(float(gray.std()), 2),
        "sharpness": round(float(cv2.Laplacian(small, cv2.CV_64F).var()), 2),
    }


def prediction_features(detections: list[dict], compliance: dict) -> dict:
    confs = [d["confidence"] for d in detections]
    return {
        "n_detections": len(detections),
        "mean_confidence": round(float(np.mean(confs)), 4) if confs else 0.0,
        "n_heads": compliance["heads"],
        "n_helmets": compliance["helmets"],
        "alert": compliance["alert"],
    }


class PredictionLogger:
    """Journal JSON Lines des prédictions (thread-safe), aussi envoyé sur la sortie standard."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.logger = logging.getLogger("epi.predictions")

    def log(self, record: dict) -> None:
        record = {"ts": datetime.now(timezone.utc).isoformat(), **record}
        line = json.dumps(record, ensure_ascii=False)
        self.logger.info(line)
        try:
            with self.lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a") as f:
                    f.write(line + "\n")
        except OSError as exc:  # le monitoring ne doit jamais casser une prédiction
            self.logger.warning("Écriture du journal impossible : %s", exc)


prediction_logger = PredictionLogger(PREDICTIONS_LOG)


def observe_prediction(
    result: dict, compliance: dict, model_version: str, source: str, features: dict
) -> None:
    PREDICTIONS.labels(model_version, source).inc()
    INFERENCE_LATENCY.observe(result["latency_ms"]["inference"] / 1000)
    BRIGHTNESS.observe(features["brightness"])
    for d in result["detections"]:
        DETECTIONS.labels(d["label"]).inc()
        CONFIDENCE.observe(d["confidence"])
    if compliance["alert"]:
        ALERTS.inc()


class JsonFormatter(logging.Formatter):
    """Logs structurés : une ligne JSON par événement (niveau, module, message)."""

    def format(self, record: logging.LogRecord) -> str:
        msg = record.getMessage()
        if record.name == "epi.predictions":
            return msg
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": msg,
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(os.getenv("LOG_LEVEL", "INFO"))
