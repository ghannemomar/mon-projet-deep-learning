"""Tests des flows Prefect : enchaînement des étapes, gestion des erreurs, déclenchement du CT."""

import json

import numpy as np
import pytest
from prefect.testing.utilities import prefect_test_harness

from src.pipelines import flows


@pytest.fixture(scope="module", autouse=True)
def prefect_backend():
    with prefect_test_harness():
        yield


@pytest.fixture
def workspace(tmp_path, monkeypatch, sh17_like):
    (tmp_path / "params.yaml").write_text(
        f"prepare:\n  raw_dir: {sh17_like.relative_to(tmp_path)}\n"
        "monitoring:\n  drift_share: 0.2\n  min_samples: 30\n"
        "  max_confidence_drop: 0.2\n  ct_cooldown_hours: 6\n"
    )
    monkeypatch.setattr(flows, "ROOT", tmp_path)
    monkeypatch.setattr(flows, "ALERTS_LOG", tmp_path / "monitoring/alerts.jsonl")
    monkeypatch.setattr(flows, "CT_STATE", tmp_path / "monitoring/ct_state.json")
    monkeypatch.setattr(flows, "PREDICTIONS_LOG", tmp_path / "monitoring/logs/predictions.jsonl")
    monkeypatch.setattr(flows, "DRIFT_STATUS", tmp_path / "monitoring/drift_status.json")
    monkeypatch.setattr(flows, "pull_data", flows.pull_data.with_options(retries=0))
    monkeypatch.setattr(flows, "push_data", flows.push_data.with_options(retries=0))
    return tmp_path


@pytest.fixture
def commands(monkeypatch):
    calls, fail_on = [], set()

    def fake_run(cmd, env=None):
        calls.append(cmd)
        if any(f in cmd for f in fail_on):
            raise flows.CommandError(f"{cmd} a échoué")
        return ""

    monkeypatch.setattr(flows, "run_cmd", fake_run)
    return calls, fail_on


def test_pipeline_enchaine_les_etapes(workspace, commands, monkeypatch):
    calls, _ = commands
    monkeypatch.setattr(
        "src.models.promote.promote",
        lambda force: {"promoted": False, "reason": "candidat moins bon", "production_version_after": "2"},
    )
    decision = flows.training_pipeline(trigger="test")
    assert [c for c in calls if c.startswith("dvc repro")] == [
        "dvc repro prepare",
        "dvc repro train",
        "dvc repro evaluate",
        "dvc repro export",
    ]
    assert calls[0].startswith("dvc pull") and "dvc push" in calls
    assert decision["promoted"] is False


def test_remote_injoignable_degradation_controlee(workspace, commands, monkeypatch):
    calls, fail_on = commands
    fail_on.add("dvc pull")
    monkeypatch.setattr("src.models.promote.promote", lambda force: {"promoted": False, "reason": "x"})
    flows.training_pipeline(trigger="test")  # continue avec les données locales
    assert "dvc repro train" in calls
    alerts = (workspace / "monitoring/alerts.jsonl").read_text()
    assert "dvc_pull_failed" in alerts


def test_echec_d_une_etape_arrete_le_flow_et_alerte(workspace, commands):
    calls, fail_on = commands
    fail_on.add("dvc repro train")
    state = flows.training_pipeline(trigger="test", return_state=True)
    assert state.is_failed()
    assert "dvc repro evaluate" not in calls  # les étapes suivantes ne tournent pas
    assert "flow_failed" in (workspace / "monitoring/alerts.jsonl").read_text()


def test_donnees_invalides_echec_immediat(workspace, commands, sh17_like):
    calls, _ = commands
    (sh17_like / "labels/img0.txt").write_text("99 0.5 0.5 0.1 0.1\n")
    state = flows.training_pipeline(trigger="test", return_state=True)
    assert state.is_failed()
    assert not any(c.startswith("dvc repro") for c in calls)


def _write_logs(path, n_ref, n_cur, cur_brightness, cur_conf):
    rng = np.random.default_rng(0)
    rows = []
    for src, n, b, c in (("reference", n_ref, 130, 0.6), ("production", n_cur, cur_brightness, cur_conf)):
        for _ in range(n):
            rows.append(
                {
                    "status": "ok",
                    "source": src,
                    "brightness": rng.normal(b, 10),
                    "contrast": rng.normal(50, 5),
                    "sharpness": rng.normal(100, 10),
                    "image_width": 640,
                    "image_height": 480,
                    "n_detections": int(rng.poisson(8)),
                    "mean_confidence": rng.normal(c, 0.03),
                    "n_heads": 2,
                    "n_helmets": 1,
                }
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_monitoring_derive_declenche_le_reentrainement(workspace, monkeypatch):
    _write_logs(workspace / "monitoring/logs/predictions.jsonl", 100, 60, 40, 0.3)
    triggered = []
    monkeypatch.setattr(flows, "trigger_training", lambda reason: triggered.append(reason) or "id")
    res = flows.monitoring_drift()
    assert res["drift_detected"] and triggered == ["dérive des données"]
    status = json.loads((workspace / "monitoring/drift_status.json").read_text())
    assert status["drift_share"] >= 0.2
    assert list((workspace / "monitoring/reports").glob("drift_*.html"))


def test_monitoring_pas_assez_de_donnees(workspace):
    _write_logs(workspace / "monitoring/logs/predictions.jsonl", 100, 5, 130, 0.6)
    res = flows.monitoring_drift()
    assert res["drift_detected"] is False and "moins de" in res["message"]


def test_ingestion_versionne_et_declenche(workspace, commands, monkeypatch, sh17_like):
    calls, _ = commands
    inc = workspace / "data/incoming"
    (inc / "images").mkdir(parents=True)
    (inc / "labels").mkdir()
    (inc / "images/n.jpg").write_bytes((sh17_like / "images/img0.jpg").read_bytes())
    (inc / "labels/n.txt").write_text("10 0.5 0.5 0.2 0.2\n")
    triggered = []
    monkeypatch.setattr(flows, "trigger_training", lambda reason: triggered.append(reason))
    res = flows.data_ingestion()
    assert res["accepted"] == ["n.jpg"]
    assert any(c.startswith("dvc add") for c in calls) and triggered == ["nouvelles données"]


def test_ingestion_rien_a_faire(workspace, commands):
    assert flows.data_ingestion() == {"accepted": [], "rejected": []}
