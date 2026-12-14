#!/usr/bin/env bash
# Démo complète de la plateforme MLOps : ingestion -> entraînement -> déploiement -> prédiction -> monitoring.
#   bash scripts/demo.sh            # enchaîne tout (~20-30 min, surtout l'entraînement CPU)
#   DEMO_PAUSE=1 bash scripts/demo.sh   # attend "Entrée" entre les étapes (pour la soutenance)
#   DEMO_RAPIDE=1 bash scripts/demo.sh  # sans l'entraînement en direct (~5 min) : montre le dernier run
# Prérequis : docker compose up -d (les 7 services) ; data/sample récupéré par dvc pull.
# Résultat : reports/rapport_demo.md (valeurs observées, à reprendre dans docs/monitoring.md).
set -uo pipefail
export MSYS_NO_PATHCONV=1          # Git Bash : ne pas convertir les chemins passés à docker
cd "$(dirname "$0")/.."

API=http://localhost:8000
REPORT=reports/rapport_demo.md
EXEC="docker compose exec -T pipelines"
mkdir -p reports

step() {
  echo
  echo "=================================================================="
  echo ">> $1"
  echo "=================================================================="
  if [ "${DEMO_PAUSE:-0}" = 1 ]; then read -r -p "(Entrée pour continuer) " _; fi
}
note() { echo "$1" >> "$REPORT"; }
block() { { echo '```'; cat; echo '```'; echo; } >> "$REPORT"; }
run_flow() {  # $1 = déploiement, $@ = options (paramètres)
  local name="$1"; shift
  $EXEC prefect deployment run "$name" --watch --watch-interval 15 "$@"
}

{
  echo "# Rapport de démo MLOps — $(date '+%Y-%m-%d %H:%M')"
  echo
} > "$REPORT"

# ------------------------------------------------------------------ 1
step "1/8  Santé de la plateforme"
ok=1
for url in "$API/health" http://localhost:3000 http://localhost:5000 http://localhost:4200/api/health \
           http://localhost:9090/-/ready http://localhost:3002/api/health; do
  code=000
  for _ in 1 2 3 4 5 6; do   # jusqu'à 30 s si le service vient de (re)démarrer
    code=$(curl -s -o /dev/null -w "%{http_code}" "$url")
    [ "$code" = 200 ] && break
    sleep 5
  done
  if [ "$code" = 200 ]; then echo "  OK   $url"; else echo "  KO   $url (HTTP $code)"; ok=0; fi
done
[ "$ok" = 1 ] || echo "!! Un service ne répond pas : docker compose ps / docker compose logs <service>"
note "## 1. Plateforme"
curl -s "$API/model/metadata" | block
note "Modèle servi au départ (ci-dessus) : alias production du Model Registry."

# ------------------------------------------------------------------ 2
step "2/8  Prédictions : référence (images de test) puis trafic normal"
$EXEC python scripts/simulate_traffic.py --url http://backend:8000 --mode reference --n 100 --delay 0
$EXEC python scripts/simulate_traffic.py --url http://backend:8000 --mode normal --n 40 --delay 0.05
note "## 2. Trafic"
note "- 100 images de référence (X-Source: reference), 40 images normales."

# ------------------------------------------------------------------ 3
step "3/8  Ingestion de nouvelles données (flow Prefect data-ingestion)"
note "## 3. Ingestion"
if ls data/incoming/images/* >/dev/null 2>&1; then
  n=$(ls data/incoming/images | wc -l)
  echo "  $n image(s) dans data/incoming : validation, quarantaine, dvc add + push"
  run_flow data-ingestion/ingestion -p 'trigger_retraining=false' | tee /tmp/ingest.txt
  note "- $n image(s) déposées dans data/incoming."
  ls -d data/quarantine/*/ 2>/dev/null | tail -1 | while read -r q; do
    note "- Quarantaine : \`$q\`"; cat "$q/raisons.json" | block; done
else
  echo "  data/incoming est vide : étape sautée (dézipper sh17_incoming.zip dans data/incoming pour la montrer)"
  note "- Aucune nouvelle donnée dans data/incoming : étape non jouée."
fi

# ------------------------------------------------------------------ 4
step "4/8  Entraînement continu : pipeline DVC orchestré par Prefect (CPU, quelques minutes)"
note "## 4. Entraînement (flow training-pipeline)"
if [ "${DEMO_RAPIDE:-0}" = 1 ]; then
  echo "  mode rapide : pas d'entraînement en direct, résultats du dernier run (voir Prefect et MLflow)"
  note "- Mode rapide : résultats du dernier entraînement."
else
  run_flow training-pipeline/training -p 'trigger="demo"' --watch-timeout 3600
fi
[ -f reports/train_metrics.json ] && { note "Métriques d'entraînement :"; block < reports/train_metrics.json; }
[ -f reports/eval_metrics.json ] && { note "Évaluation sur le test :"; block < reports/eval_metrics.json; }
[ -f reports/export_metrics.json ] && { note "Export ONNX :"; block < reports/export_metrics.json; }
[ -f reports/promotion.json ] && { note "Porte de qualité :"; block < reports/promotion.json; }

# ------------------------------------------------------------------ 5
step "5/8  Dérive : images dégradées (sombres, floues, bruitées)"
$EXEC python scripts/simulate_traffic.py --url http://backend:8000 --mode drift --n 120 --delay 0.05
note "## 5. Trafic dégradé"
note "- 120 images assombries, floutées et bruitées."

# ------------------------------------------------------------------ 6
step "6/8  Monitoring : rapport Evidently + statut Prometheus + déclenchement du CT"
run_flow monitoring-drift/monitoring
note "## 6. Dérive (Evidently)"
[ -f monitoring/drift_status.json ] && block < monitoring/drift_status.json
last=$(ls -t monitoring/reports/drift_*.html 2>/dev/null | head -1)
[ -n "$last" ] && note "Rapport HTML : \`$last\`"
echo "  attente de l'évaluation des alertes Prometheus (40 s)..."
sleep 40
alerts=$(curl -s http://localhost:9090/api/v1/alerts | grep -o '"alertname":"[^"]*"' | sort -u | cut -d'"' -f4)
echo "  alertes actives : ${alerts:-aucune}"
note "Alertes Prometheus actives : ${alerts:-aucune}"
note ""
[ -f monitoring/alerts.jsonl ] && { note "Journal des alertes des flows :"; tail -5 monitoring/alerts.jsonl | block; }

# ------------------------------------------------------------------ 7
step "7/8  Rollback du modèle (production -> version précédente) puis retour"
before=$(curl -s "$API/model/metadata")
run_flow model-rollback/rollback
after=$(curl -s "$API/model/metadata")
echo "  avant : $before"
echo "  après : $after"
note "## 7. Rollback"
{ echo "avant  : $before"; echo "après  : $after"; } | block
prod_before=$(echo "$before" | grep -o '"version":"[^"]*"' | cut -d'"' -f4)
if [ -n "$prod_before" ]; then
  run_flow model-rollback/rollback -p "version=\"$prod_before\""
  final=$(curl -s "$API/model/metadata")
  echo "  retour : $final"
  { echo "retour : $final"; } | block
fi

# ------------------------------------------------------------------ 8
step "8/8  Métriques système (Prometheus)"
q() { curl -s --get http://localhost:9090/api/v1/query --data-urlencode "query=$1" \
        | grep -o '"value":\[[^]]*\]' | head -1 | cut -d, -f2 | tr -d '"]'; }
req=$(q 'sum(epi_http_requests_total{env="dev"})')
p95=$(q 'histogram_quantile(0.95, sum(rate(epi_http_request_duration_seconds_bucket{env="dev",endpoint="/predict"}[15m])) by (le))')
err=$(q 'sum(epi_http_requests_total{env="dev",status=~"5.."}) or vector(0)')
conf=$(q 'sum(epi_detection_confidence_sum{env="dev"}) / sum(epi_detection_confidence_count{env="dev"})')
echo "  requêtes : $req | latence p95 /predict : ${p95}s | réponses 5xx : $err | confiance moyenne : $conf"
note "## 8. Métriques système"
note "| Requêtes | Latence p95 /predict (s) | Réponses 5xx | Confiance moyenne |"
note "| --- | --- | --- | --- |"
note "| $req | $p95 | $err | $conf |"

echo
echo "Démo terminée. Rapport : $REPORT"
echo "À montrer : Prefect http://localhost:4200 (runs, artefacts), MLflow http://localhost:5000 (runs, Models),"
echo "Grafana http://localhost:3002, Prometheus http://localhost:9090/alerts, rapport Evidently dans monitoring/reports/."
