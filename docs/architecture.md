# Architecture

## Vue d'ensemble

```mermaid
flowchart LR
  subgraph Données
    INC[data/incoming<br/>nouvelles images] -->|flow ingestion<br/>validation| RAW[(data/sample ou data/raw)]
    RAW -->|dvc add / push| REMOTE[(Remote DVC)]
  end

  subgraph Entraînement["Pipeline DVC (orchestré par Prefect)"]
    P[prepare<br/>split + resize] --> T[train<br/>YOLO] --> E[evaluate<br/>test, par taille] --> X[export<br/>ONNX + latence]
  end

  RAW --> P
  T -->|paramètres, métriques| MLF[(MLflow<br/>tracking)]
  X -->|version + alias staging| REG[(Model Registry<br/>sh17-ppe-detector)]
  REG -->|porte de qualité| PROD{{alias production}}

  subgraph Service
    API[FastAPI + ONNX Runtime] --> UI[Frontend React]
  end
  PROD -->|chargé au démarrage<br/>ou POST /model/reload| API

  subgraph Monitoring
    API -->|/metrics| PROM[Prometheus] --> GRAF[Grafana]
    API -->|journal JSON| LOG[(predictions.jsonl)]
    LOG -->|flow monitoring| EV[Evidently<br/>dérive]
    EV -->|drift_status.json| API
  end
  EV -->|dérive ou baisse de confiance| CT[CT : flow entraînement]
  CT --> P

  GH[GitHub Actions<br/>CI / CD] -->|images| GHCR[(GHCR)]
  GHCR -->|deploy.sh| Service
```

## Composants

| Brique | Outil | Rôle |
| --- | --- | --- |
| Versionnement du code | Git + GitHub | Branches `feat/*`, pull requests relues, `main` protégée |
| Versionnement des données | DVC (remote local `dvc-storage/`) | `data/sample.dvc`, `dvc.lock` (empreintes de chaque étape) |
| Pipeline | `dvc.yaml` + `params.yaml` | prepare → train → evaluate → export, ré-exécution incrémentale |
| Expériences | MLflow tracking | Paramètres, métriques par époque, artefacts, tags `data_version` et `trigger` |
| Registry | MLflow Model Registry | Versions ONNX, alias `staging` (candidat) et `production` (servi) |
| Orchestration | Prefect 3 | Flows planifiés, retries, timeouts, hooks d'échec, interface web |
| Service | FastAPI + ONNX Runtime | `/predict`, `/predict/visualize`, `/model/reload`, `/metrics` |
| Interface | React + nginx | Upload, webcam, alerte |
| CI | GitHub Actions `ci.yml` | black, flake8, tests unitaires, tests d'intégration, build front |
| CD | GitHub Actions `cd.yml` | Build et push GHCR, staging (smoke tests), prod (approbation), rollback |
| CT | Prefect | Ré-entraînement sur nouvelles données, dérive, baisse de confiance, planning hebdomadaire |
| Monitoring | Prometheus, Grafana, Evidently | Métriques système et modèle, alertes, rapports de dérive |

## Cycle de vie d'un modèle

1. Une exécution du flow `training-pipeline` lance `dvc repro`. L'étape `train` enregistre le run dans MLflow,
   avec le tag `data_version` (empreinte DVC des données) et le tag `trigger` (cron, dérive, nouvelles données, manuel).
2. L'étape `export` convertit le modèle en ONNX, mesure la latence, vérifie que l'export ne dégrade pas le mAP,
   enregistre une **nouvelle version** dans le Registry et lui donne l'alias `staging`.
3. La **porte de qualité** (`src/models/promote.py`) compare la candidate à la production sur
   `val_best_mAP50_95`. L'alias `production` ne bouge que si la candidate est au moins aussi bonne et que son export ONNX est valide.
   La décision est écrite en tag sur la version (`quality_gate`) et dans `reports/promotion.json`.
4. Si l'alias a bougé, le flow appelle `POST /model/reload` : l'API charge le nouveau modèle sans redémarrer.
   Si le chargement échoue, l'ancien modèle reste en service.
5. Rollback : `python -m src.models.promote --rollback` (ou le flow `model-rollback`) remet l'alias `production`
   sur la version précédente (tag `previous_production`).

## Gestion des erreurs et reprise

| Situation | Comportement |
| --- | --- |
| Remote DVC injoignable | 3 tentatives (5 s, 20 s, 60 s), puis on continue avec les données locales et une alerte est journalisée |
| Données invalides (classe hors 0-16, coordonnées hors [0,1], image sans label) | Arrêt immédiat avant l'entraînement ; à l'ingestion, la paire est mise en quarantaine avec la raison |
| Étape DVC en échec | 1 nouvelle tentative ; puis le flow échoue et les étapes suivantes ne tournent pas |
| Entraînement trop long | Timeout de 6 h par étape |
| Deux entraînements simultanés | `concurrency_limit=1` sur le déploiement |
| API indisponible pendant le rechargement | 3 tentatives ; la production reste sur l'ancien modèle |
| Échec ou crash d'un flow | Hook `on_failure` / `on_crashed` → `monitoring/alerts.jsonl` |
| Rafale de dérives | Délai de 6 h entre deux ré-entraînements automatiques |
