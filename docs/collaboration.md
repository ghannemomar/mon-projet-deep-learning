# Travailler à deux sur le dépôt

Dépôt : https://github.com/ghannemomar/mon-projet-deep-learning — propriétaire : Omar (`ghannemomar`),
collaboratrice : Wala (`walamhatli02`).

## Répartition

| Membre | Branche | Contenu |
| --- | --- | --- |
| Omar | `feat/pipeline-dvc-prefect` | Données (validation, ingestion), pipeline DVC + remote, MLflow / Registry (porte de qualité, rollback), flows Prefect, dérive Evidently, tests unitaires ML, image Docker d'entraînement |
| Wala | `feat/monitoring-cicd` | Métriques et journal de l'API, Prometheus + alertes, Grafana, docker compose complet, environnements dev/staging/prod, scripts de déploiement et de rollback, CI/CD GitHub Actions, documentation |

## Règles

1. Personne ne pousse directement sur `main` : on passe par une **pull request** relue par l'autre.
2. Une branche par fonctionnalité, nommée `feat/...`, `fix/...` ou `docs/...`.
3. Messages de commit : `type(portée): description` — `feat`, `fix`, `test`, `ci`, `docs`, `build`, `data`.
4. Avant chaque push : `black src tests backend`, `flake8 src tests backend/app backend/tests`, `pytest tests`.
5. Les données ne vont jamais dans Git : `dvc add` puis `dvc push`, et on commite seulement le fichier `.dvc`.
6. Avant de commencer à travailler : `git switch main && git pull && dvc pull`.

## Cycle d'une contribution

```bash
git switch main
git pull
git switch -c feat/ma-fonctionnalite
# ... modifications ...
git add <fichiers>
git commit -m "feat(api): ..."
git push -u origin feat/ma-fonctionnalite
# GitHub -> "Compare & pull request" -> Reviewers : l'autre membre -> attendre la CI verte -> Merge
git switch main
git pull
git branch -d feat/ma-fonctionnalite
```

## Conflits

Si GitHub signale un conflit sur la pull request :

```bash
git switch feat/ma-fonctionnalite
git pull origin main          # Git indique les fichiers en conflit
# ouvrir chaque fichier, garder le bon code entre <<<<<<< ======= >>>>>>>, enlever ces marqueurs
git add <fichier>
git commit
git push
```
