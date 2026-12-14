"""Tests de la promotion (porte de qualité) et du rollback sur un vrai MLflow Model Registry local."""

import mlflow
import pytest
from mlflow import MlflowClient

from src.models import promote as promote_mod
from src.utils.mlflow_utils import MODEL_NAME


@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    mlflow.set_experiment("test")
    client = MlflowClient()

    def add_version(val_map: float) -> str:
        with mlflow.start_run() as run:
            mlflow.log_metric("val_best_mAP50_95", val_map)
            mlflow.log_text("onnx", "onnx_model/model.onnx")
        mv = mlflow.register_model(f"runs:/{run.info.run_id}/onnx_model", MODEL_NAME)
        client.set_registered_model_alias(MODEL_NAME, "staging", mv.version)
        return mv.version

    return client, add_version


def test_premier_modele_promu(registry):
    client, add = registry
    v1 = add(0.30)
    res = promote_mod.promote()
    assert res["promoted"] and res["production_version_after"] == str(v1)


def test_candidat_moins_bon_refuse(registry):
    client, add = registry
    add(0.33)
    promote_mod.promote()
    add(0.05)
    res = promote_mod.promote()
    assert not res["promoted"]
    assert str(client.get_model_version_by_alias(MODEL_NAME, "production").version) == "1"


def test_candidat_meilleur_puis_rollback(registry):
    client, add = registry
    add(0.30)
    promote_mod.promote()
    add(0.35)
    assert promote_mod.promote()["promoted"]
    assert str(client.get_model_version_by_alias(MODEL_NAME, "production").version) == "2"
    res = promote_mod.rollback()
    assert res == {"from_version": "2", "to_version": "1"}
    assert str(client.get_model_version_by_alias(MODEL_NAME, "production").version) == "1"


def test_rollback_sans_version_precedente(registry):
    client, add = registry
    add(0.3)
    promote_mod.promote()
    with pytest.raises(RuntimeError):
        promote_mod.rollback()
