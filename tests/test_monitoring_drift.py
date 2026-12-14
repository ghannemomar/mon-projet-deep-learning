"""Tests de la détection de dérive (Evidently) et du statut écrit pour Prometheus."""

import json

import numpy as np
import pandas as pd

from src.monitoring.drift import (
    compute_drift,
    confidence_drop,
    load_logs,
    split_reference_current,
    write_status,
)


def _logs(n, source, brightness, conf, rng):
    return [
        {
            "status": "ok",
            "source": source,
            "brightness": float(b),
            "contrast": 50 + float(rng.normal(0, 5)),
            "sharpness": 100 + float(rng.normal(0, 10)),
            "image_width": 640,
            "image_height": 480,
            "n_detections": int(rng.poisson(8)),
            "mean_confidence": float(c),
            "n_heads": 2,
            "n_helmets": 1,
        }
        for b, c in zip(rng.normal(brightness, 15, n), rng.normal(conf, 0.05, n))
    ]


def _write(tmp_path, rows):
    p = tmp_path / "predictions.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def test_pas_de_derive_sur_meme_distribution(tmp_path):
    rng = np.random.default_rng(0)
    df = load_logs(
        _write(tmp_path, _logs(150, "reference", 120, 0.6, rng) + _logs(100, "production", 120, 0.6, rng))
    )
    ref, cur = split_reference_current(df, window=200)
    assert len(ref) == 150 and len(cur) == 100
    res = compute_drift(ref, cur, drift_share=0.3)
    assert not res["drift_detected"]


def test_derive_detectee_images_sombres(tmp_path):
    rng = np.random.default_rng(1)
    df = load_logs(
        _write(tmp_path, _logs(150, "reference", 130, 0.6, rng) + _logs(80, "production", 40, 0.35, rng))
    )
    ref, cur = split_reference_current(df, window=200)
    res = compute_drift(ref, cur, drift_share=0.2, html_path=tmp_path / "rapport.html")
    assert res["drift_detected"]
    assert "brightness" in res["drifted_columns"] and "mean_confidence" in res["drifted_columns"]
    assert (tmp_path / "rapport.html").exists()
    assert confidence_drop(res) > 0.3


def test_statut_ecrit_atomiquement(tmp_path):
    write_status({"drift_share": 0.5, "drift_detected": True}, tmp_path / "s/status.json")
    assert json.loads((tmp_path / "s/status.json").read_text())["drift_detected"]


def test_journal_absent():
    df = load_logs("/inexistant.jsonl")
    assert isinstance(df, pd.DataFrame) and df.empty
