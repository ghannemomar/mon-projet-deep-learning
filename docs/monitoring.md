# Monitoring

## Ce qui est mesuré

### Métriques système (exposées par l'API sur `/metrics`, collectées par Prometheus toutes les 10 s)

| Métrique | Type | Sens |
| --- | --- | --- |
| `epi_http_requests_total{method,endpoint,status}` | compteur | Trafic et erreurs par endpoint |
| `epi_http_request_duration_seconds{endpoint}` | histogramme | Latence HTTP (p50, p95) |
| `epi_inference_duration_seconds` | histogramme | Temps d'inférence ONNX seul |
| `epi_model_loaded` | jauge | 1 si un modèle est chargé |
| `epi_model_info{name,version,source,alias}` | jauge | Version servie |
| `epi_model_reloads_total{result}` | compteur | Rechargements réussis ou en échec |

### Métriques modèle

| Métrique | Sens |
| --- | --- |
| `epi_predictions_total{model_version,source}` | Images analysées (production, référence, simulation) |
| `epi_detections_total{label}` | Distribution des classes prédites (suivi de la répartition des sorties) |
| `epi_detection_confidence` | Histogramme des confiances : une baisse signale un concept drift |
| `epi_image_brightness` | Luminosité des images reçues : signal de dérive des données |
| `epi_compliance_alerts_total` | Images avec au moins une tête sans casque |
| `epi_data_drift_share`, `epi_data_drift_detected`, `epi_confidence_drop`, `epi_drift_samples` | Résultat du dernier contrôle Evidently |

Chaque prédiction est aussi écrite dans `monitoring/logs/predictions.jsonl` (journal JSON : identifiant
de requête, source, version, nombre de détections, confiance moyenne, et 5 descripteurs de l'image :
luminosité, contraste, netteté, largeur, hauteur). Les journaux de l'API sont structurés en JSON.

## Dérive

Le flow Prefect `monitoring-drift` (toutes les 10 minutes) :

1. garantit une **référence** : des images du jeu de test envoyées avec `X-Source: reference` ;
2. compare les 200 dernières prédictions à la référence avec **Evidently** (`DataDriftPreset`, test par variable) ;
3. **dérive des données** si la part de variables en dérive dépasse `monitoring.drift_share` (0,3) ;
4. **concept drift** (approximé sans étiquettes) si la confiance moyenne baisse de plus de `monitoring.max_confidence_drop` (20 %) ;
5. écrit `monitoring/drift_status.json` (lu par l'API → jauges Prometheus) et le rapport HTML `monitoring/reports/drift_<date>.html` ;
6. déclenche le ré-entraînement si besoin, au plus une fois toutes les 6 heures.

Sans étiquettes en production, on ne peut pas mesurer le mAP en direct : la confiance moyenne, le nombre de
détections et la répartition des classes servent d'indicateurs avancés. Le mAP est recalculé à chaque
ré-entraînement sur le jeu de test (étape `evaluate`).

## Alertes (Prometheus → onglet *Alerts*, visibles aussi dans Grafana)

| Alerte | Condition | Gravité |
| --- | --- | --- |
| `ApiIndisponible` | API injoignable depuis 1 min | critique |
| `ModeleNonCharge` | `epi_model_loaded == 0` depuis 1 min | critique |
| `TauxErreursEleve` | plus de 5 % de réponses 5xx sur 5 min | critique |
| `LatenceP95Elevee` | p95 de `/predict` > 1 s pendant 5 min | avertissement |
| `DeriveDesDonnees` | `epi_data_drift_detected == 1` | avertissement |
| `BaisseDeConfiance` | `epi_confidence_drop > 0.2` pendant 10 min | avertissement |
| `EchecsDeRechargement` | un rechargement de modèle a échoué dans les 30 min | avertissement |

Les échecs de flows Prefect sont journalisés dans `monitoring/alerts.jsonl` et visibles dans l'interface Prefect.

## Rapport de monitoring (à compléter après la démo)

| Élément | Valeur observée | Capture |
| --- | --- | --- |
| Trafic simulé | … requêtes (référence / normal / dérive) | Grafana, panneau « Images analysées » |
| Latence p95 `/predict` | … ms | Grafana |
| Taux d'erreurs | … % | Grafana |
| Part de variables en dérive (trafic normal) | … | rapport Evidently |
| Part de variables en dérive (trafic dégradé) | … (variables : luminosité, netteté, confiance…) | rapport Evidently |
| Baisse de confiance (trafic dégradé) | … % | Grafana |
| Alertes déclenchées | … | Prometheus *Alerts* |
| Action automatique | ré-entraînement lancé à … ; décision de la porte de qualité : … | Prefect, MLflow |
