"""Tests d'intégration du monitoring : métriques, journal des prédictions, latence, rechargement."""

import json
import time

import numpy as np

from app import monitoring as mon
from app.main import app


def _post(client, jpeg_bytes, headers=None):
    return client.post("/predict", files={"file": ("a.jpg", jpeg_bytes, "image/jpeg")}, headers=headers or {})


def test_metrics_expose_predictions(client_with_model, jpeg_bytes):
    _post(client_with_model, jpeg_bytes)
    body = client_with_model.get("/metrics/").text
    assert "epi_predictions_total" in body
    assert 'epi_detections_total{label="head"}' in body
    assert "epi_http_request_duration_seconds_bucket" in body
    assert "epi_compliance_alerts_total" in body


def test_prediction_journal_structure(client_with_model, jpeg_bytes, tmp_paths):
    r = _post(client_with_model, jpeg_bytes, {"X-Source": "reference", "X-Request-ID": "test-123"})
    assert r.headers["X-Request-ID"] == "test-123"
    lines = (tmp_paths / "predictions.jsonl").read_text().splitlines()
    rec = json.loads(lines[-1])
    assert rec["request_id"] == "test-123" and rec["source"] == "reference"
    for key in ("brightness", "contrast", "sharpness", "n_detections", "mean_confidence", "n_heads", "alert"):
        assert key in rec
    assert rec["n_detections"] == 3 and rec["alert"] is True


def test_latence_et_payload(client_with_model, jpeg_bytes):
    t = time.perf_counter()
    body = _post(client_with_model, jpeg_bytes).json()
    assert time.perf_counter() - t < 1.0  # budget de latence de l'API hors modèle
    assert set(body["latency_ms"]) == {"preprocess", "inference", "postprocess", "total"}
    assert set(body["compliance"]) >= {"alert", "heads", "helmets", "message"}


def test_erreur_comptee_dans_les_metriques(client_with_model):
    client_with_model.post("/predict", files={"file": ("a.txt", b"x", "text/plain")})
    assert 'status="400"' in client_with_model.get("/metrics/").text


def test_drift_status_expose(client, tmp_paths):
    (tmp_paths / "drift_status.json").write_text(json.dumps({"drift_share": 0.6, "drift_detected": True}))
    body = client.get("/metrics/").text
    assert "epi_data_drift_share 0.6" in body
    assert "epi_data_drift_detected 1.0" in body


def test_reload_protege_par_jeton(client_with_model, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    assert client_with_model.post("/model/reload", headers={"X-Admin-Token": "faux"}).status_code == 403


def test_reload_garde_l_ancien_modele(client_with_model):
    old = app.state.detector
    r = client_with_model.post("/model/reload")  # aucun modèle disponible en CI
    assert r.status_code == 503
    assert app.state.detector is old  # pas d'interruption de service


def test_image_features():
    img = np.full((100, 200, 3), 50, np.uint8)
    f = mon.image_features(img)
    assert f["image_width"] == 200 and f["image_height"] == 100
    assert f["brightness"] == 50.0 and f["contrast"] == 0.0
