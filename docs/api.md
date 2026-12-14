# API

Documentation interactive (Swagger) : http://localhost:8000/docs — schéma OpenAPI : `/openapi.json`.

| Méthode | Chemin | Rôle |
| --- | --- | --- |
| GET | `/health` | État de l'API et du modèle chargé |
| GET | `/model/metadata` | Nom, version, alias, source (Registry ou fichier), classes, taille d'entrée |
| POST | `/predict?conf=0.25` | Image (multipart, champ `file`) → détections JSON + conformité casque |
| POST | `/predict/visualize?conf=0.25` | Même entrée → image JPEG annotée |
| POST | `/model/reload` | Recharge le modèle de l'alias configuré ; en-tête `X-Admin-Token` obligatoire |
| GET | `/metrics/` | Métriques Prometheus |

## En-têtes optionnels

| En-tête | Effet |
| --- | --- |
| `X-Request-ID` | Identifiant repris dans la réponse et dans les journaux (généré sinon) |
| `X-Source` | `production` par défaut ; `reference` pour construire la référence de dérive ; `simulation` pour la démo |

## Exemples

```bash
curl http://localhost:8000/health
curl -F "file=@ouvrier.jpg" "http://localhost:8000/predict?conf=0.3"
curl -F "file=@ouvrier.jpg" -o annotee.jpg http://localhost:8000/predict/visualize
curl -X POST -H "X-Admin-Token: $ADMIN_TOKEN" http://localhost:8000/model/reload
```

Réponse de `/predict` (abrégée) :

```json
{
  "detections": [
    {"label": "head", "class_id": 12, "confidence": 0.81,
     "box": {"x1": 412, "y1": 96, "x2": 470, "y2": 160}}
  ],
  "count": 1,
  "image_width": 1280,
  "image_height": 853,
  "compliance": {
    "alert": true, "heads": 1, "helmets": 0, "heads_without_helmet": 1,
    "violations": [{"x1": 412, "y1": 96, "x2": 470, "y2": 160}],
    "message": "ALERTE : 1 personne(s) sans casque sur 1"
  },
  "latency_ms": {"preprocess": 6.1, "inference": 138.4, "postprocess": 1.2, "total": 145.7}
}
```

## Codes d'erreur

| Code | Cas |
| --- | --- |
| 400 | Fichier vide, image illisible ou image de plus de 10 Mo |
| 403 | `/model/reload` sans jeton valide |
| 503 | Aucun modèle chargé, ou nouveau modèle introuvable au rechargement (l'ancien reste servi) |

Les tests d'intégration (`backend/tests/`) couvrent chaque endpoint, le format des réponses, les erreurs,
la latence, les métriques exposées et le rechargement du modèle.
