#!/bin/sh
# Exécuté par l'image nginx au démarrage : écrit l'URL de l'API de l'environnement (dev/staging/prod).
set -e
echo "window.API_URL = '${API_URL:-http://localhost:8000}'" > /usr/share/nginx/html/config.js
echo "config.js : API_URL=${API_URL:-http://localhost:8000}"
