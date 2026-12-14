"""Ingestion de nouvelles données annotées (utilisée par le flow Prefect « data-ingestion »).

Les nouvelles images et leurs labels YOLO sont déposés dans data/incoming/{images,labels}.
Chaque paire est validée : les paires valides rejoignent le jeu brut (et la liste d'entraînement),
les paires invalides partent en quarantaine (data/quarantine) avec la raison du rejet.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from src.data.validation import IMAGE_EXT, validate_pair


def pending_images(incoming: Path) -> list[Path]:
    folder = Path(incoming) / "images"
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT)


def ingest(incoming: Path, raw: Path, quarantine: Path) -> dict:
    incoming, raw, quarantine = Path(incoming), Path(raw), Path(quarantine)
    accepted, rejected = [], []
    existing = (
        set((raw / "train_files.txt").read_text().split()) if (raw / "train_files.txt").exists() else set()
    )
    for img in pending_images(incoming):
        label = incoming / "labels" / f"{img.stem}.txt"
        errors = validate_pair(img, incoming / "labels")
        if errors:
            dest = quarantine / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            (dest / "images").mkdir(parents=True, exist_ok=True)
            (dest / "labels").mkdir(parents=True, exist_ok=True)
            shutil.move(str(img), dest / "images" / img.name)
            if label.exists():
                shutil.move(str(label), dest / "labels" / label.name)
            (dest / "raisons.json").write_text(json.dumps({img.name: errors}, ensure_ascii=False, indent=2))
            rejected.append({"image": img.name, "errors": errors})
            continue
        name = img.name if img.name not in existing else f"new_{img.name}"
        shutil.move(str(img), raw / "images" / name)
        shutil.move(str(label), raw / "labels" / f"{Path(name).stem}.txt")
        accepted.append(name)
    if accepted:
        with open(raw / "train_files.txt", "a") as f:
            f.write("".join(f"{n}\n" for n in accepted))
    return {"accepted": accepted, "rejected": rejected}
