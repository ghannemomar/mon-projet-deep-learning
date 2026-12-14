#!/usr/bin/env bash
# Déploie un environnement à partir des images GHCR.
#   bash scripts/deploy.sh staging sha-1a2b3c4      (tag produit par la CD)
#   bash scripts/deploy.sh prod    prod             (dernière version approuvée)
# Mémorise le tag précédent dans .deploy/previous_<env> pour scripts/rollback.sh.
set -euo pipefail
cd "$(dirname "$0")/.."

ENV_NAME="${1:?usage: deploy.sh staging|prod <tag>}"
TAG="${2:?usage: deploy.sh staging|prod <tag>}"
case "$ENV_NAME" in staging|prod) ;; *) echo "environnement inconnu : $ENV_NAME"; exit 1 ;; esac

set -a; . "configs/env/${ENV_NAME}.env"; [ -f .env ] && . ./.env; set +a
export ENV_NAME TAG
PROJECT="epi-${ENV_NAME}"
mkdir -p .deploy monitoring/targets monitoring/logs

docker network inspect epi-net >/dev/null 2>&1 || { echo "Lance d'abord la plateforme : docker compose up -d"; exit 1; }

CURRENT=$(cat ".deploy/current_${ENV_NAME}" 2>/dev/null || true)
echo ">> ${ENV_NAME} : ${CURRENT:-aucun} -> ${TAG}"
docker compose -p "$PROJECT" -f docker-compose.deploy.yml pull
docker compose -p "$PROJECT" -f docker-compose.deploy.yml up -d

# smoke test : l'API doit répondre, sinon retour automatique à la version précédente
OK=0
for _ in $(seq 1 30); do
  if curl -sf "http://localhost:${BACKEND_PORT}/health" >/dev/null; then OK=1; break; fi
  sleep 3
done
if [ "$OK" != 1 ]; then
  echo "!! /health ne répond pas"
  if [ -n "$CURRENT" ] && [ "$CURRENT" != "$TAG" ]; then
    echo ">> rollback automatique vers ${CURRENT}"
    TAG="$CURRENT" docker compose -p "$PROJECT" -f docker-compose.deploy.yml up -d
  fi
  exit 1
fi
curl -sf "http://localhost:${BACKEND_PORT}/metrics/" | grep -q epi_model_loaded

if [ -n "$CURRENT" ] && [ "$CURRENT" != "$TAG" ]; then echo "$CURRENT" > ".deploy/previous_${ENV_NAME}"; fi
echo "$TAG" > ".deploy/current_${ENV_NAME}"

# Prometheus surveille automatiquement le nouvel environnement
cat > "monitoring/targets/${ENV_NAME}.json" <<JSON
[{"targets": ["backend-${ENV_NAME}:8000"], "labels": {"env": "${ENV_NAME}"}}]
JSON
echo ">> ${ENV_NAME} déployé (${TAG}) : API http://localhost:${BACKEND_PORT}/docs  UI http://localhost:${FRONTEND_PORT}"
