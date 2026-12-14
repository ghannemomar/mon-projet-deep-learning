# Détection d'EPI en milieu de travail — YOLO + plateforme MLOps

Projet des modules **Deep Learning Avancé** et **MLOps** — Cycle ingénieur IA & Data Science, TEK-UP.
Équipe : Omar Ghannem, Wala Mhatli (et Oumaima Ghannem pour la partie Deep Learning).

Une application web détecte, sur une image ou la webcam, les personnes et leurs équipements de protection
(17 classes du dataset SH17) et lève une **alerte** quand une tête est détectée sans casque.
Autour du modèle, une chaîne MLOps complète : données versionnées (DVC), expériences et Model Registry
(MLflow), orchestration (Prefect), CI/CD/CT (GitHub Actions + Prefect), monitoring (Prometheus, Grafana, Evidently).

## Démarrage rapide

```bash
cp .env.example .env              # puis changer ADMIN_TOKEN
dvc pull                          # données (data/sample) depuis le remote DVC
docker compose up -d --build      # toute la plateforme (environnement dev)
```

| Service | Adresse | Rôle |
| --- | --- | --- |
| Frontend React | http://localhost:3000 | Upload, galerie, webcam, boîtes, alerte |
| API FastAPI | http://localhost:8000/docs | Swagger ; `/metrics` pour Prometheus |
| MLflow | http://localhost:5000 | Runs (paramètres, métriques, artefacts) + Model Registry |
| Prefect | http://localhost:4200 | Flows : entraînement, ingestion, monitoring, rollback |
| Prometheus | http://localhost:9090 | Métriques et règles d'alerte |
| Grafana | http://localhost:3002 | Tableau de bord « EPI - Monitoring » (admin / admin) |

Staging et production (images GHCR) : `bash scripts/deploy.sh staging <tag>` puis `bash scripts/deploy.sh prod prod`.

## Documentation

| Document | Contenu |
| --- | --- |
| [docs/architecture.md](docs/architecture.md) | Schéma d'architecture, flux de données et de modèles, choix techniques |
| [docs/deploiement.md](docs/deploiement.md) | Installation, environnements dev/staging/prod, CI/CD, rollback, scénario de démo |
| [docs/api.md](docs/api.md) | Endpoints, exemples de requêtes et de réponses |
| [docs/monitoring.md](docs/monitoring.md) | Métriques, alertes, dérive, rapport de monitoring |
| [docs/collaboration.md](docs/collaboration.md) | Branches, commits et pull requests à deux |
| `rapport_technique.pdf` | Rapport Deep Learning (source LaTeX dans `report/`) |

## Arborescence

```
src/
  data/          dataset.py (split + redimensionnement), validation.py, ingest.py
  models/        train.py, evaluate.py, export.py (ONNX), promote.py (porte de qualité + rollback),
                 quality_gate.py, metrics.py, architecture.py
  monitoring/    drift.py (Evidently : dérive des données et baisse de confiance)
  pipelines/     flows.py (flows Prefect), serve.py (déploiements planifiés)
  utils/         mlflow_utils.py, data_config.py
tests/           tests unitaires : données, modèle, registry, drift, flows Prefect
backend/         API FastAPI + métriques Prometheus + journal des prédictions ; tests d'intégration
frontend/        React (Vite) servi par nginx ; URL de l'API injectée au démarrage
notebooks/       kaggle_training.ipynb (entraînement GPU complet), make_sample.ipynb (échantillon DVC)
configs/         params_gpu.yaml, env/{dev,staging,prod}.env, prometheus/, grafana/
docker/          train.Dockerfile (image d'entraînement et d'orchestration)
scripts/         deploy.sh, rollback.sh, simulate_traffic.py
dvc.yaml         prepare -> train -> evaluate -> export      params.yaml : profil CPU local
.github/workflows/ ci.yml (lint, tests unitaires, intégration, front)   cd.yml (GHCR, staging, prod, rollback)
```

## Pipeline ML (DVC)

```bash
dvc pull                 # récupère data/sample depuis le remote
dvc repro                # prepare -> train -> evaluate -> export (ignore les étapes à jour)
dvc metrics show         # métriques des étapes train / evaluate / export
dvc push                 # sauvegarde des sorties sur le remote
```

`params.yaml` est le profil **CPU local** (échantillon de 500 images, 320 px, 3 époques : quelques minutes,
pour la démo). `configs/params_gpu.yaml` est le profil **GPU** utilisé sur Kaggle (SH17 complet, 640 px, 30 époques).

## Qualité du code

```bash
pip install -r requirements-dev.txt && pytest tests -v       # tests unitaires ML (35)
cd backend && pip install -r requirements-dev.txt && pytest -v   # tests d'intégration API (26)
black --check src tests backend && flake8 src tests backend/app backend/tests
cd frontend && npm ci && npm run lint && npm run build
```

## Données : SH17

8 099 images, 75 994 instances, 17 classes, format YOLO, licence CC BY-NC-SA 4.0
(https://github.com/ahmadmughees/SH17dataset). Split : train 5 831 / val 648 (10 % du train officiel, seed 42) /
test 1 620 (val officiel). Le split est fait avant toute augmentation.

## Résultats (entraînement GPU, Kaggle)

| Run | val mAP50-95 | test mAP50 | test mAP50-95 | AP50 helmet | Registry |
| --- | --- | --- | --- | --- | --- |
| baseline-yolov8n-640 | 32,0 % | 52,7 % | 32,4 % | 60,7 % | — |
| yolo26n-640 | 32,3 % | 53,3 % | 33,2 % | 62,3 % | v1 |
| **yolov8n-960** | **33,7 %** | **56,9 %** | **35,0 %** | **68,5 %** | **v2, production** |

Rappel par taille d'objet (test, IoU 0,5) : < 16 px 22,9 % · 16-32 px 63,0 % · 32-96 px 78,9 % · > 96 px 87,8 %.
ONNX Runtime CPU : 141,6 ms contre 216,9 ms en PyTorch.

## Règle d'alerte

Une tête (`head`) est conforme si le centre d'un casque (`helmet`) se trouve dans sa boîte agrandie de 50 %
vers le haut ; sinon, alerte. Limite : un casque non détecté produit une fausse alerte.
