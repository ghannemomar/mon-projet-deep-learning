# Rapport de démo MLOps — 2026-12-14 19:30

## 1. Plateforme
```
{"name":"sh17-ppe-detector","version":"2","alias":"production","source":"mlflow-registry","input_size":[960,960],"classes":["person","ear","ear-mufs","face","face-guard","face-mask","foot","tool","glasses","gloves","helmet","hands","head","medical-suit","shoes","safety-suit","safety-vest"],"providers":["CPUExecutionProvider"]}```

Modèle servi au départ (ci-dessus) : alias production du Model Registry.
## 2. Trafic
- 100 images de référence (X-Source: reference), 40 images normales.
## 3. Ingestion
- Aucune nouvelle donnée dans data/incoming : étape non jouée.
## 4. Entraînement (flow training-pipeline)
Métriques d'entraînement :
```
{
  "val_best_mAP50_95": 0.11591,
  "val_best_mAP50": 0.20665,
  "test_mAP50": 0.1535798462646842,
  "test_mAP50_95": 0.09055663308461678
}```

Évaluation sur le test :
```
{
  "recall_lt16px": 0.07418397626112759,
  "recall_16-32px": 0.37890625,
  "recall_32-96px": 0.6788321167883211,
  "recall_gt96px": 0.8387096774193549,
  "test_mAP50": 0.1535798462646842,
  "test_mAP50_95": 0.09055663308461678,
  "val_best_mAP50_95": 0.11591
}```

Export ONNX :
```
{
  "version": 5,
  "onnx_ok": true,
  "onnx_cpu_ms_p50": 11.258970000199042,
  "torch_cpu_ms_p50": 25.540648499827512,
  "onnx_speedup": 2.2684711389564045
}```

Porte de qualité :
```
{
  "promoted": false,
  "promote": false,
  "reason": "candidat 0.1159 < production 0.3372",
  "candidate": 0.11591,
  "production": 0.33721,
  "candidate_version": "5",
  "production_version_before": "2",
  "production_version_after": "2"
}```

## 5. Trafic dégradé
- 120 images assombries, floutées et bruitées.
## 6. Dérive (Evidently)
```
{
  "timestamp": "2026-12-14T18:53:33.960845+00:00",
  "n_reference": 100,
  "n_current": 160,
  "drift_share": 0.6666666666666666,
  "drift_detected": true,
  "drifted_columns": [
    "brightness",
    "contrast",
    "mean_confidence",
    "n_detections",
    "n_heads",
    "sharpness"
  ],
  "p_values": {
    "brightness": 1.268571683114055e-25,
    "contrast": 4.359410224807738e-30,
    "sharpness": 1.0531517691091923e-20,
    "image_width": 0.9999999999999973,
    "image_height": 0.9999979806713937,
    "n_detections": 5.577404619534477e-21,
    "mean_confidence": 3.7088984697007635e-14,
    "n_heads": 7.2335487970570044e-09,
    "n_helmets": 0.18643222700816217
  },
  "mean_confidence_reference": 0.679523,
  "mean_confidence_current": 0.36333187499999997,
  "report": "/app/monitoring/reports/drift_20261214T185328.html",
  "confidence_drop": 0.46531335216026537
}```

Rapport HTML : `monitoring/reports/drift_20261214T185328.html`
Alertes Prometheus actives : BaisseDeConfiance
DeriveDesDonnees

Journal des alertes des flows :
```
{"ts": "2026-12-14T18:13:47.225778+00:00", "kind": "dvc_pull_failed", "name": "training-pipeline", "message": "remote DVC injoignable, données locales utilisées"}
{"ts": "2026-12-14T18:15:19.916625+00:00", "kind": "drift", "name": "monitoring-drift", "message": "dérive des données : ['brightness', 'contrast', 'image_height', 'image_width', 'mean_confidence', 'n_detections', 'n_heads', 'n_helmets', 'sharpness']"}
{"ts": "2026-12-14T18:25:28.033632+00:00", "kind": "drift", "name": "monitoring-drift", "message": "dérive des données : ['brightness', 'contrast', 'image_height', 'image_width', 'mean_confidence', 'n_detections', 'n_heads', 'n_helmets', 'sharpness']"}
{"ts": "2026-12-14T18:33:50.751406+00:00", "kind": "dvc_pull_failed", "name": "training-pipeline", "message": "remote DVC injoignable, données locales utilisées"}
{"ts": "2026-12-14T18:53:33.995331+00:00", "kind": "drift", "name": "monitoring-drift", "message": "dérive des données : ['brightness', 'contrast', 'mean_confidence', 'n_detections', 'n_heads', 'sharpness']"}
```

## 7. Rollback
```
avant  : {"name":"sh17-ppe-detector","version":"2","alias":"production","source":"mlflow-registry","input_size":[960,960],"classes":["person","ear","ear-mufs","face","face-guard","face-mask","foot","tool","glasses","gloves","helmet","hands","head","medical-suit","shoes","safety-suit","safety-vest"],"providers":["CPUExecutionProvider"]}
après  : {"name":"sh17-ppe-detector","version":"1","alias":"production","source":"mlflow-registry","input_size":[640,640],"classes":["person","ear","ear-mufs","face","face-guard","face-mask","foot","tool","glasses","gloves","helmet","hands","head","medical-suit","shoes","safety-suit","safety-vest"],"providers":["CPUExecutionProvider"]}
```

```
retour : {"name":"sh17-ppe-detector","version":"2","alias":"production","source":"mlflow-registry","input_size":[960,960],"classes":["person","ear","ear-mufs","face","face-guard","face-mask","foot","tool","glasses","gloves","helmet","hands","head","medical-suit","shoes","safety-suit","safety-vest"],"providers":["CPUExecutionProvider"]}
```

## 8. Métriques système
| Requêtes | Latence p95 /predict (s) | Réponses 5xx | Confiance moyenne |
| --- | --- | --- | --- |
| 1602 | 0.2474137931034483 | 0 | 0.6725511181192664 |
