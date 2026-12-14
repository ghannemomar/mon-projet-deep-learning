"""Fichier de configuration des données pour Ultralytics, avec chemin absolu."""

from __future__ import annotations

from pathlib import Path

import yaml


def data_yaml() -> str:
    """Écrit runs/data.yaml (chemin absolu : marche en local, dans Docker, sur Kaggle et sur Colab)."""
    data = yaml.safe_load(open("data/processed/sh17.yaml"))
    data["path"] = str(Path("data/processed").resolve())
    Path("runs").mkdir(exist_ok=True)
    yaml.safe_dump(data, open("runs/data.yaml", "w"), sort_keys=False)
    return "runs/data.yaml"
