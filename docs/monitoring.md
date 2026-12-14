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

## Rapport de monitoring (démo du 14/12/2026, plateforme locale, CPU)

Valeurs observées pendant `bash scripts/demo.sh`, après correction des deux problèmes décrits en fin de section
(détail brut : `reports/rapport_demo.md`).

| Élément | Valeur observée |
| --- | --- |
| Modèle servi | `sh17-ppe-detector` v2 (yolov8n-960), alias `production`, chargé depuis le Model Registry |
| Trafic | 1 602 requêtes au total (dont 100 images de référence, 40 normales, 120 dégradées) ; 0 réponse 5xx |
| Latence p95 de `/predict` | 0,25 s (ONNX Runtime CPU, images 960 px) |
| Confiance moyenne des détections | 0,68 sur la référence → 0,36 sur le trafic courant dégradé |
| Dérive sur le trafic dégradé | 6 variables sur 9 en dérive (part = 0,67 ; seuil 0,3) : luminosité, contraste, netteté, nombre de détections, nombre de têtes, confiance moyenne. La taille des images (p = 1,0) et le nombre de casques ne dérivent pas : la référence est maintenant représentative |
| Baisse de confiance (concept drift) | 46,5 % (seuil 20 %) |
| Alertes Prometheus déclenchées | `DeriveDesDonnees`, `BaisseDeConfiance` |
| Action automatique | ré-entraînement déclenché par le flow `monitoring-drift` (CT), puis délai de 6 h avant un nouveau déclenchement |
| Rollback | production v2 → v1 (rechargement à chaud par `/model/reload`, sans redémarrer l'API), puis retour en v2 |
| Reprise sur erreur | remote DVC injoignable depuis le conteneur : 3 tentatives, puis poursuite avec les données locales et alerte `dvc_pull_failed` |

### Entraînement de démonstration (profil CPU : 400 images, 320 px, 3 époques)

| Métrique | Candidat de démo (v5) | Production (v2, Kaggle GPU) |
| --- | --- | --- |
| val mAP50-95 | 11,6 % | 33,7 % |
| test mAP50 | 15,4 % | 56,9 % |
| test mAP50-95 | 9,1 % | 35,0 % |
| Rappel par taille (< 16 / 16-32 / 32-96 / > 96 px) | 7,4 / 37,9 / 67,9 / 83,9 % | 22,9 / 63,0 / 78,9 / 87,8 % |
| Latence CPU (p50) | ONNX 11,3 ms contre PyTorch 25,5 ms (× 2,27) | — |
| ONNX vs PyTorch (mAP50) | export validé (écart < 5 points) | — |

**Porte de qualité** : « candidat 0,1159 < production 0,3372 » → v5 reste candidat (`staging`), la production
reste sur la v2. C'est le comportement attendu : un entraînement court sur CPU ne doit jamais remplacer le
modèle entraîné sur GPU. Lors de la relance, DVC n'a ré-exécuté que l'étape `export` (prepare, train et
evaluate étaient à jour).

### Problèmes relevés pendant la première démo et corrections

| Constat | Cause | Correction |
| --- | --- | --- |
| Étape `export` en échec (`Object of type bool is not JSON serializable`) | booléen NumPy écrit dans `export_metrics.json` | conversion en types Python ; l'échec avait bien été capté par le hook Prefect et journalisé dans `alerts.jsonl` |
| Dérive signalée sur du trafic **normal** (taille, netteté, confiance) | la référence prenait les 100 premières images par ordre alphabétique : échantillon non représentatif | référence tirée au hasard avec une graine fixe (`simulate_traffic.py`, `ensure_reference`) |

Ces constats illustrent l'intérêt du monitoring et des hooks d'échec : les erreurs ont été vues,
journalisées et corrigées par des branches `fix/…` relues en pull request.
