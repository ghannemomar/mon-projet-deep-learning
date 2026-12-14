# Guide de déploiement

## 1. Prérequis

- Docker Desktop (Windows / macOS) ou Docker Engine + Compose v2 (Linux), 8 Go de RAM libres.
- Git, Python 3.11 et `pip install "dvc>=3.50"` (pour `dvc pull` / `dvc push` depuis le poste).
- Le dossier `mlflow/` (base MLflow + artefacts issus de l'entraînement Kaggle) et `models/model.onnx` à la racine.

## 2. Première installation

```bash
git clone https://github.com/ghannemomar/mon-projet-deep-learning.git
cd mon-projet-deep-learning
cp .env.example .env                 # changer ADMIN_TOKEN
dvc pull                             # data/sample (500 images) depuis le remote DVC
docker compose up -d --build         # 1re fois : 10 à 20 min (image d'entraînement avec PyTorch CPU)
docker compose ps                    # tous les services doivent être "running" / "healthy"
```

Le remote DVC par défaut est le dossier `dvc-storage/` (configuré dans `.dvc/config`). Pour partager
les données entre deux machines, on remplace ce remote par un dossier partagé ou un stockage distant
(`dvc remote add -d partage <url>`), sans rien changer d'autre.

## 3. Environnements

| Environnement | Images | Modèle servi | Ports (API / UI) | Lancement |
| --- | --- | --- | --- | --- |
| dev | construites depuis le code local | alias `production` | 8000 / 3000 | `docker compose up -d --build` |
| staging | GHCR, tag `sha-xxxxxxx` | alias `staging` (candidat) | 8001 / 3001 | `bash scripts/deploy.sh staging sha-xxxxxxx` |
| prod | GHCR, tag `prod` (après approbation) | alias `production` | 8080 / 3080 | `bash scripts/deploy.sh prod prod` |

Les paramètres propres à chaque environnement sont dans `configs/env/<env>.env`. Les secrets (`ADMIN_TOKEN`)
restent dans `.env`, qui n'est pas versionné. Staging et prod réutilisent MLflow et Prometheus de la plateforme dev
(réseau Docker `epi-net`) ; `deploy.sh` ajoute automatiquement l'environnement aux cibles de Prometheus.

## 4. Chaîne CI/CD

```
feature branch ──push──► CI (lint, tests unitaires, tests d'intégration, front, build Docker sur PR)
        │
        └─ pull request relue ──merge──► main ──► CI ──► CD
                                                     ├─ build + push GHCR (backend, frontend, pipelines) : sha-xxxxxxx, staging
                                                     ├─ staging : démarre les images publiées + smoke tests
                                                     └─ production : approbation manuelle -> tag prod
```

Configuration GitHub à faire une fois (Settings du dépôt) :

1. **Environments** → créer `staging`, puis `production` avec *Required reviewers* (l'autre membre du binôme).
2. **Branches** → règle de protection sur `main` : pull request obligatoire + CI verte.
3. **Actions → General** → *Workflow permissions* : *Read and write*.
4. Après le premier passage de la CD : **Packages** → rendre les 3 images publiques (sinon `docker login ghcr.io` est nécessaire pour `deploy.sh`).

## 5. Rollback

| Quoi | Commande |
| --- | --- |
| Image de production (registre) | Actions → CD → *Run workflow* → `rollback_tag = sha-xxxxxxx` |
| Image d'un environnement local | `bash scripts/rollback.sh prod` (tag précédent mémorisé dans `.deploy/`) |
| Modèle en production | `bash scripts/rollback.sh model` (ou flow Prefect `model-rollback`) |
| Échec du smoke test pendant `deploy.sh` | Retour automatique au tag précédent |

## 6. Entraînement continu (CT)

Le flow Prefect `training-pipeline` se déclenche :

| Déclencheur | Mécanisme |
| --- | --- |
| Planning | cron `TRAINING_CRON` (lundi 3 h par défaut) |
| Nouvelles données | flow `data-ingestion` (toutes les 5 min) : validation → `dvc add` → `dvc push` → entraînement |
| Dérive des données | flow `monitoring-drift` (toutes les 10 min) : part de variables en dérive ≥ `drift_share` |
| Dégradation du modèle | même flow : baisse de la confiance moyenne > `max_confidence_drop` |
| Manuel | interface Prefect → *Run*, ou `docker compose exec pipelines prefect deployment run training-pipeline/training` |

Le nouveau modèle n'est servi que s'il passe la porte de qualité (voir `docs/architecture.md`).

## 7. Scénario de démonstration (≈ 15 min)

Tout le scénario est automatisé : `bash scripts/demo.sh` (ou `DEMO_PAUSE=1 bash scripts/demo.sh` pour avancer
étape par étape devant le jury). Il écrit les valeurs observées dans `reports/rapport_demo.md`.

1. **Plateforme** : `docker compose ps`, puis ouvrir Prefect (4 déploiements), MLflow (runs et Registry), Grafana.
2. **Prédiction** : http://localhost:3000, une image avec et sans casque ; Swagger `/predict`.
3. **Référence de dérive** : `python scripts/simulate_traffic.py --mode reference --n 100`.
4. **Ingestion** : dézipper `sh17_incoming.zip` dans `data/incoming/`. Au plus tard 5 min après
   (ou *Run* sur `data-ingestion`), 40 images sont acceptées et `exemple_invalide.jpg` part en quarantaine
   (`data/quarantine/<date>/raisons.json`) ; `dvc push` puis lancement de `training-pipeline`.
5. **Entraînement** : suivre `training-pipeline` dans Prefect (étapes DVC, retries, artefact « porte de qualité »),
   puis le nouveau run dans MLflow (paramètres, métriques, tags `data_version` et `trigger`) et la nouvelle version
   `staging` dans le Registry. Le modèle CPU de démo est moins bon que la v2 : la porte de qualité le refuse et la production reste sur la v2.
6. **Monitoring** : `python scripts/simulate_traffic.py --mode normal --n 60`, puis `--mode drift --n 80`.
   Lancer `monitoring-drift` : rapport Evidently dans `monitoring/reports/`, jauges de dérive dans Grafana,
   alerte `DeriveDesDonnees` dans Prometheus, ré-entraînement déclenché.
7. **Rollback** : `bash scripts/rollback.sh model` (production → v1), `GET /model/metadata`, puis retour à la v2 :
   `bash scripts/rollback.sh model 2`.
8. **CI/CD** : onglet Actions de GitHub (CI verte sur la dernière PR, CD avec approbation de la production), images dans Packages.

## 8. Dépannage

| Symptôme | Solution |
| --- | --- |
| `/health` → `model_loaded: false` | Vérifier `mlflow/` et `models/model.onnx`, puis `docker compose logs backend` |
| `dvc pull` : fichier manquant | Le collègue n'a pas fait `dvc push` ; ou remote différent (`dvc remote list`) |
| Entraînement : `DataLoader worker ... shared memory` | Augmenter `shm_size` du service `pipelines` ou mettre `workers: 0` dans `params.yaml` |
| `/bin/sh^M` au démarrage du frontend | Fins de ligne Windows : `git add --renormalize .` (règle dans `.gitattributes`) |
| Grafana vide | Envoyer du trafic (`simulate_traffic.py`), vérifier http://localhost:9090/targets |
