#!/usr/bin/env bash
export MSYS_NO_PATHCONV=1   # Git Bash : ne pas convertir les chemins passés à docker
# Rollback.
#   bash scripts/rollback.sh prod              -> image précédente (.deploy/previous_prod)
#   bash scripts/rollback.sh prod sha-1a2b3c4  -> image précise
#   bash scripts/rollback.sh model [version]   -> modèle : alias "production" du Registry MLflow
set -euo pipefail
cd "$(dirname "$0")/.."
TARGET="${1:?usage: rollback.sh staging|prod [tag]  ou  rollback.sh model [version]}"
[ -f .env ] && { set -a; . ./.env; set +a; }

if [ "$TARGET" = "model" ]; then
  if [ -n "${2:-}" ]; then
    docker compose exec -T pipelines python -m src.models.promote --rollback --version "$2"
  else
    docker compose exec -T pipelines python -m src.models.promote --rollback
  fi
  # l'API recharge le modèle de l'alias production sans redémarrer
  curl -sf -X POST -H "X-Admin-Token: ${ADMIN_TOKEN:-dev-token}" http://localhost:8000/model/reload && echo
  exit 0
fi

PREV="${2:-$(cat ".deploy/previous_${TARGET}" 2>/dev/null || true)}"
[ -n "$PREV" ] || { echo "aucune version précédente connue pour ${TARGET}"; exit 1; }
echo ">> rollback ${TARGET} vers ${PREV}"
bash scripts/deploy.sh "$TARGET" "$PREV"
