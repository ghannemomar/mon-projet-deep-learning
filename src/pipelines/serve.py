"""Sert les flows Prefect avec leurs planifications (processus longue durée, service docker "pipelines").

    python -m src.pipelines.serve

- training-pipeline/training     : réentraînement périodique (cron, lundi 3 h par défaut) ou à la demande
- data-ingestion/ingestion       : surveille data/incoming toutes les 5 minutes
- monitoring-drift/monitoring    : analyse de dérive toutes les 10 minutes
- model-rollback/rollback        : à la demande depuis l'UI Prefect
Une seule exécution d'entraînement à la fois (concurrency_limit=1).
"""

from __future__ import annotations

import os

from prefect import serve

from src.pipelines.flows import data_ingestion, model_rollback, monitoring_drift, training_pipeline

if __name__ == "__main__":
    serve(
        training_pipeline.to_deployment(
            name="training",
            cron=os.getenv("TRAINING_CRON", "0 3 * * 1"),
            concurrency_limit=1,
            tags=["ct", "entrainement"],
            description="dvc pull -> prepare -> train -> evaluate -> export -> quality gate -> reload",
        ),
        data_ingestion.to_deployment(
            name="ingestion",
            interval=int(os.getenv("INGESTION_INTERVAL", "300")),
            tags=["donnees"],
        ),
        monitoring_drift.to_deployment(
            name="monitoring",
            interval=int(os.getenv("MONITORING_INTERVAL", "600")),
            tags=["monitoring", "ct"],
        ),
        model_rollback.to_deployment(name="rollback", tags=["deploiement"]),
    )
