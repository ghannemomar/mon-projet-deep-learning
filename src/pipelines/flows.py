"""Orchestration Prefect du cycle de vie du modèle.

Quatre flows, servis par src/pipelines/serve.py et visibles dans l'UI Prefect (http://localhost:4200) :

- training-pipeline : dvc pull -> validation -> dvc repro (prepare, train, evaluate, export)
                      -> dvc push -> porte de qualité / promotion -> rechargement de l'API
- data-ingestion    : nouvelles images dans data/incoming -> validation (quarantaine si invalide)
                      -> ajout au jeu brut -> dvc add + push -> déclenche training-pipeline (CT)
- monitoring-drift  : rapport Evidently sur le journal des prédictions -> statut pour Prometheus
                      -> déclenche training-pipeline si dérive ou baisse de confiance (CT)
- model-rollback    : remet l'alias production sur la version précédente -> rechargement de l'API

Gestion des erreurs et reprise :
- retries avec délais croissants sur les tâches qui touchent le réseau (dvc pull/push, API) ;
- pas de retry sur les erreurs déterministes (données invalides) : on échoue vite et clairement ;
- dvc repro ne relance que les étapes dont les entrées ont changé : relancer un flow après un échec
  reprend à l'étape qui a échoué, les étapes déjà faites sont lues dans le cache DVC ;
- hooks on_failure / on_crashed : chaque échec est journalisé dans monitoring/alerts.jsonl ;
- dégradation contrôlée : si le remote DVC est injoignable mais que les données sont présentes,
  le pipeline continue avec un avertissement ; si l'API ne répond pas au rechargement, le modèle
  reste promu et l'API le chargera à son prochain démarrage.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import yaml
from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact, create_table_artifact

ROOT = Path(os.getenv("PROJECT_ROOT", ".")).resolve()
API_URLS = [u for u in os.getenv("API_URLS", "http://localhost:8000").split(",") if u]
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")
PREDICTIONS_LOG = Path(os.getenv("PREDICTIONS_LOG", ROOT / "monitoring/logs/predictions.jsonl"))
DRIFT_STATUS = Path(os.getenv("DRIFT_STATUS_PATH", ROOT / "monitoring/drift_status.json"))
ALERTS_LOG = ROOT / "monitoring/alerts.jsonl"
CT_STATE = ROOT / "monitoring/ct_state.json"
STAGES = ("prepare", "train", "evaluate", "export")


class CommandError(RuntimeError):
    pass


def params() -> dict:
    return yaml.safe_load(open(ROOT / "params.yaml"))


def run_cmd(cmd: str, env: dict | None = None) -> str:
    """Lance une commande dans le dépôt ; en cas d'échec, l'erreur contient la fin de la sortie."""
    logger = get_run_logger()
    logger.info("$ %s", cmd)
    proc = subprocess.run(
        cmd, shell=True, cwd=ROOT, capture_output=True, text=True, env={**os.environ, **(env or {})}
    )
    output = (proc.stdout + proc.stderr).strip()
    if output:
        logger.info(output[-4000:])
    if proc.returncode != 0:
        raise CommandError(f"`{cmd}` a échoué (code {proc.returncode}) :\n{output[-2000:]}")
    return proc.stdout


def record_alert(kind: str, name: str, message: str) -> None:
    ALERTS_LOG.parent.mkdir(parents=True, exist_ok=True)
    line = {"ts": datetime.now(timezone.utc).isoformat(), "kind": kind, "name": name, "message": message}
    with open(ALERTS_LOG, "a") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")


def on_failure_hook(flow_obj, flow_run, state) -> None:
    """Hook Prefect : appelé quand un flow échoue ou plante."""
    record_alert("flow_failed", flow_run.name, str(state.message))


# ----------------------------------------------------------------------------- tâches


@task(name="dvc-pull", retries=3, retry_delay_seconds=[5, 20, 60])
def pull_data() -> None:
    run_cmd("dvc pull --allow-missing")


@task(name="validate-data")
def validate_data(raw_dir: str) -> dict:
    from src.data.validation import validate_dataset

    report = validate_dataset(ROOT / raw_dir)
    if report["errors"]:  # erreur déterministe : inutile de réessayer
        raise ValueError(f"{len(report['errors'])} erreur(s) dans {raw_dir} : {report['errors'][:5]}")
    return report


@task(
    name="dvc-repro",
    task_run_name="dvc repro {stage}",
    retries=1,
    retry_delay_seconds=30,
    timeout_seconds=6 * 3600,
)
def repro(stage: str, trigger: str) -> dict:
    run_cmd(f"dvc repro {stage}", env={"TRAINING_TRIGGER": trigger})
    metrics_file = {
        "train": "reports/train_metrics.json",
        "evaluate": "reports/eval_metrics.json",
        "export": "reports/export_metrics.json",
    }.get(stage)
    if metrics_file and (ROOT / metrics_file).exists():
        return json.loads((ROOT / metrics_file).read_text())
    return {}


@task(name="dvc-push", retries=3, retry_delay_seconds=[10, 30, 60])
def push_data(targets: str = "") -> None:
    run_cmd(f"dvc push {targets}".strip())


@task(name="quality-gate")
def quality_gate(force: bool) -> dict:
    from src.models.promote import promote

    result = promote(force=force)
    create_table_artifact(
        key="quality-gate",
        table=[{k: str(v) for k, v in result.items()}],
        description="Décision de la porte de qualité (candidat vs production)",
    )
    return result


@task(name="reload-api", retries=3, retry_delay_seconds=[5, 15, 30])
def reload_api() -> list[dict]:
    answers = []
    for url in API_URLS:
        r = httpx.post(f"{url}/model/reload", headers={"X-Admin-Token": ADMIN_TOKEN}, timeout=120)
        r.raise_for_status()
        answers.append({"api": url, **r.json()})
    return answers


@task(name="ingest-new-data")
def ingest_task(incoming: str, raw_dir: str) -> dict:
    from src.data.ingest import ingest

    result = ingest(ROOT / incoming, ROOT / raw_dir, ROOT / "data/quarantine")
    if result["rejected"]:
        record_alert(
            "data_rejected", "data-ingestion", f"{len(result['rejected'])} fichier(s) en quarantaine"
        )
    return result


@task(name="build-reference", retries=3, retry_delay_seconds=[5, 15, 30])
def ensure_reference(min_rows: int, max_images: int = 100) -> int:
    """Crée la référence de dérive en envoyant des images connues (jeu de test) à l'API."""
    from src.monitoring.drift import load_logs

    df = load_logs(PREDICTIONS_LOG)
    have = int((df["source"] == "reference").sum()) if "source" in df else 0
    if have >= min_rows:
        return have
    images = []
    for folder in (ROOT / "data/processed/images/test", ROOT / params()["prepare"]["raw_dir"] / "images"):
        images = sorted(folder.glob("*.jpg"))
        if images:  # échantillon aléatoire reproductible, pas les premiers noms triés
            images = random.Random(0).sample(images, min(max_images, len(images)))
            break
    if not images:
        raise FileNotFoundError("Pas d'images pour construire la référence (lancer dvc pull)")
    for img in images:
        with open(img, "rb") as fh:
            r = httpx.post(
                f"{API_URLS[0]}/predict",
                files={"file": (img.name, fh, "image/jpeg")},
                headers={"X-Source": "reference"},
                timeout=60,
            )
        r.raise_for_status()
    return have + len(images)


def _ct_allowed(cooldown_hours: float) -> bool:
    if not CT_STATE.exists():
        return True
    last = datetime.fromisoformat(json.loads(CT_STATE.read_text())["last_trigger"])
    return datetime.now(timezone.utc) - last > timedelta(hours=cooldown_hours)


def trigger_training(reason: str) -> str:
    """Déclenchement du réentraînement (Continuous Training) : via le déploiement Prefect si servi,
    sinon en sous-flow direct."""
    logger = get_run_logger()
    CT_STATE.parent.mkdir(parents=True, exist_ok=True)
    CT_STATE.write_text(
        json.dumps({"last_trigger": datetime.now(timezone.utc).isoformat(), "reason": reason})
    )
    try:
        from prefect.deployments import run_deployment

        run = run_deployment(
            "training-pipeline/training", parameters={"trigger": reason}, timeout=0, as_subflow=False
        )
        logger.info("Réentraînement planifié : %s", run.name)
        return str(run.id)
    except Exception as exc:  # noqa: BLE001 - pas de déploiement servi : on lance directement
        logger.warning("Déploiement indisponible (%s) : lancement direct du pipeline", exc)
        training_pipeline(trigger=reason)
        return "sous-flow"


# ----------------------------------------------------------------------------- flows


@flow(name="training-pipeline", log_prints=True, on_failure=[on_failure_hook], on_crashed=[on_failure_hook])
def training_pipeline(trigger: str = "manuel", force_promote: bool = False) -> dict:
    """preprocessing -> entraînement -> évaluation -> export -> promotion -> déploiement du modèle."""
    p = params()
    raw_dir = p["prepare"]["raw_dir"]

    pulled = pull_data.submit()
    state = pulled.wait() or pulled.state
    if not state.is_completed():
        if (ROOT / raw_dir / "train_files.txt").exists():
            print("Remote DVC injoignable : on continue avec les données locales")
            record_alert(
                "dvc_pull_failed", "training-pipeline", "remote DVC injoignable, données locales utilisées"
            )
        else:
            raise CommandError("Remote DVC injoignable et aucune donnée locale")

    validate_data(raw_dir)
    results = {}
    for stage in STAGES:  # dépendances explicites : chaque étape attend la précédente
        results[stage] = repro(stage, trigger)

    pushed = push_data.submit()
    if not (pushed.wait() or pushed.state).is_completed():
        print("dvc push impossible : artefacts gardés en local, à pousser plus tard")

    decision = quality_gate(force_promote)
    if decision["promoted"]:
        try:
            reload_api()
        except Exception as exc:  # noqa: BLE001
            print(f"API injoignable ({exc}) : elle chargera le nouveau modèle à son prochain démarrage")

    create_markdown_artifact(
        key="training-summary",
        markdown=(
            f"### Pipeline d'entraînement ({trigger})\n\n"
            f"| Étape | Métriques |\n|---|---|\n"
            + "".join(f"| {s} | {json.dumps(results[s])[:300]} |\n" for s in STAGES)
            + f"\n**Porte de qualité** : {decision.get('reason')} "
            f"(production v{decision.get('production_version_after')})"
        ),
    )
    return decision


@flow(name="data-ingestion", log_prints=True, on_failure=[on_failure_hook], on_crashed=[on_failure_hook])
def data_ingestion(incoming: str = "data/incoming", trigger_retraining: bool = True) -> dict:
    """Nouvelles données annotées -> validation -> versionnement DVC -> réentraînement."""
    from src.data.ingest import pending_images

    if not pending_images(ROOT / incoming):
        print("Aucune nouvelle donnée")
        return {"accepted": [], "rejected": []}
    raw_dir = params()["prepare"]["raw_dir"]
    result = ingest_task(incoming, raw_dir)
    print(f"{len(result['accepted'])} image(s) acceptée(s), {len(result['rejected'])} en quarantaine")
    if result["accepted"]:
        run_cmd(f"dvc add {raw_dir}")
        pushed = push_data.submit(raw_dir)
        if not (pushed.wait() or pushed.state).is_completed():
            print("dvc push impossible : nouvelle version gardée en local")
        if trigger_retraining:
            trigger_training("nouvelles données")
    return result


@flow(name="monitoring-drift", log_prints=True, on_failure=[on_failure_hook], on_crashed=[on_failure_hook])
def monitoring_drift(window: int = 200, trigger_retraining: bool = True) -> dict:
    """Rapport de dérive Evidently + statut Prometheus + réentraînement si dérive (CT)."""
    from src.monitoring.drift import (
        compute_drift,
        confidence_drop,
        load_logs,
        split_reference_current,
        write_status,
    )

    cfg = params().get("monitoring", {})
    min_samples = cfg.get("min_samples", 30)
    ensure_reference(min_samples)
    reference, current = split_reference_current(load_logs(PREDICTIONS_LOG), window)
    if len(current) < min_samples:
        status = {
            "drift_detected": False,
            "drift_share": 0.0,
            "n_current": len(current),
            "message": f"moins de {min_samples} prédictions : pas d'analyse",
        }
        write_status(status, DRIFT_STATUS)
        print(status["message"])
        return status

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    result = compute_drift(
        reference, current, cfg.get("drift_share", 0.3), ROOT / f"monitoring/reports/drift_{stamp}.html"
    )
    result["confidence_drop"] = confidence_drop(result)
    degraded = result["confidence_drop"] > cfg.get("max_confidence_drop", 0.2)
    write_status(result, DRIFT_STATUS)
    create_table_artifact(
        key="data-drift",
        table=[
            {"variable": c, "p_value": round(p, 4), "dérive": c in result["drifted_columns"]}
            for c, p in result["p_values"].items()
        ],
        description=f"Part de variables en dérive : {result['drift_share']:.0%}",
    )
    if result["drift_detected"] or degraded:
        reason = "dérive des données" if result["drift_detected"] else "baisse de confiance"
        record_alert("drift", "monitoring-drift", f"{reason} : {result['drifted_columns']}")
        if trigger_retraining and _ct_allowed(cfg.get("ct_cooldown_hours", 6)):
            result["retraining"] = trigger_training(reason)
        else:
            print("Réentraînement non relancé (désactivé ou délai minimal entre deux réentraînements)")
    return result


@flow(name="model-rollback", log_prints=True, on_failure=[on_failure_hook])
def model_rollback(version: str | None = None) -> dict:
    """Retour arrière : alias production -> version précédente (ou version donnée), puis rechargement."""
    from src.models.promote import rollback

    result = rollback(version)
    print(f"Production : v{result['from_version']} -> v{result['to_version']}")
    try:
        result["api"] = reload_api()
    except Exception as exc:  # noqa: BLE001
        print(f"API injoignable ({exc})")
    return result
