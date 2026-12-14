"""Promotion et rollback dans le MLflow Model Registry.

- promote : compare le candidat (alias "staging") au modèle en production sur la mAP@[.5:.95] de
  VALIDATION ; s'il fait au moins aussi bien (porte de qualité), l'alias "production" passe sur lui.
- rollback : remet l'alias "production" sur la version précédente (ou une version donnée).

    python -m src.models.promote              # promotion avec porte de qualité
    python -m src.models.promote --force      # promotion forcée
    python -m src.models.promote --rollback   # retour à la version précédente
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.models.quality_gate import decide
from src.utils.mlflow_utils import MODEL_NAME

METRIC = "val_best_mAP50_95"


def _version_by_alias(client: MlflowClient, alias: str):
    try:
        return client.get_model_version_by_alias(MODEL_NAME, alias)
    except MlflowException:
        return None


def _val_metric(client: MlflowClient, mv) -> float | None:
    if mv is None:
        return None
    if mv.run_id:
        value = client.get_run(mv.run_id).data.metrics.get(METRIC)
        if value is not None:
            return float(value)
    tag = (mv.tags or {}).get(METRIC)
    return float(tag) if tag not in (None, "None") else None


def _set_production(client: MlflowClient, version: str) -> None:
    client.set_registered_model_alias(MODEL_NAME, "production", version)
    try:  # vocabulaire "Staging / Production" des anciennes versions de MLflow
        client.transition_model_version_stage(
            MODEL_NAME, version, "Production", archive_existing_versions=True
        )
    except Exception:  # noqa: BLE001
        pass


def promote(force: bool = False, min_improvement: float | None = None) -> dict:
    client = MlflowClient()
    if min_improvement is None:
        params = yaml.safe_load(open("params.yaml")) if Path("params.yaml").exists() else {}
        min_improvement = params.get("promote", {}).get("min_improvement", 0.0)
    candidate = _version_by_alias(client, "staging")
    production = _version_by_alias(client, "production")
    if candidate is None:
        raise RuntimeError("Aucune version candidate (alias staging) dans le Registry")
    onnx_ok = (candidate.tags or {}).get("onnx_ok", "True") == "True"
    if production is not None and str(production.version) == str(candidate.version):
        result = {"promoted": False, "reason": "le candidat est déjà en production"}
    else:
        d = decide(
            _val_metric(client, candidate), _val_metric(client, production), min_improvement, onnx_ok, force
        )
        result = {"promoted": d.promote, **d.to_dict()}
        if d.promote:
            if production is not None:
                client.set_model_version_tag(
                    MODEL_NAME, candidate.version, "previous_production", str(production.version)
                )
            _set_production(client, str(candidate.version))
        client.set_model_version_tag(MODEL_NAME, candidate.version, "quality_gate", d.reason)
    after = _version_by_alias(client, "production")
    result.update(
        {
            "candidate_version": str(candidate.version),
            "production_version_before": str(production.version) if production else None,
            "production_version_after": str(after.version) if after else None,
        }
    )
    Path("reports").mkdir(exist_ok=True)
    json.dump(result, open("reports/promotion.json", "w"), indent=2, ensure_ascii=False)
    return result


def rollback(target_version: str | None = None) -> dict:
    client = MlflowClient()
    current = _version_by_alias(client, "production")
    if current is None:
        raise RuntimeError("Aucun modèle en production : rien à annuler")
    if target_version is None:
        target_version = (current.tags or {}).get("previous_production")
    if target_version is None:
        older = [int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'")]
        older = [v for v in older if v < int(current.version)]
        if not older:
            raise RuntimeError(f"Pas de version antérieure à v{current.version}")
        target_version = str(max(older))
    client.get_model_version(MODEL_NAME, str(target_version))  # lève une erreur si la version n'existe pas
    _set_production(client, str(target_version))
    client.set_model_version_tag(MODEL_NAME, str(target_version), "rolled_back_from", str(current.version))
    return {"from_version": str(current.version), "to_version": str(target_version)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--rollback", action="store_true")
    ap.add_argument("--version", help="version cible du rollback")
    args = ap.parse_args()
    out = rollback(args.version) if args.rollback else promote(force=args.force)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
