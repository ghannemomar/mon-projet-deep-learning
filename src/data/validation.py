"""Contrôles qualité des données au format YOLO (utilisés par prepare, l'ingestion et les tests)."""

from __future__ import annotations

from pathlib import Path

N_CLASSES = 17
IMAGE_EXT = {".jpg", ".jpeg", ".png"}


def check_label_file(path: Path, n_classes: int = N_CLASSES) -> list[str]:
    """Renvoie la liste des erreurs d'un fichier label YOLO (vide si tout va bien)."""
    errors = []
    for i, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"{path.name}:{i} : 5 valeurs attendues, {len(parts)} trouvées")
            continue
        try:
            cls = int(parts[0])
            coords = [float(v) for v in parts[1:]]
        except ValueError:
            errors.append(f"{path.name}:{i} : valeur non numérique")
            continue
        if not 0 <= cls < n_classes:
            errors.append(f"{path.name}:{i} : classe {cls} hors de [0, {n_classes - 1}]")
        if any(not 0 <= c <= 1 for c in coords):
            errors.append(f"{path.name}:{i} : coordonnées hors de [0, 1]")
        if coords[2] <= 0 or coords[3] <= 0:
            errors.append(f"{path.name}:{i} : boîte de largeur ou hauteur nulle")
    return errors


def validate_pair(image: Path, labels_dir: Path) -> list[str]:
    """Vérifie une image et son label : extension, fichier non vide, label valide."""
    if image.suffix.lower() not in IMAGE_EXT:
        return [f"{image.name} : extension non supportée"]
    if image.stat().st_size == 0:
        return [f"{image.name} : fichier vide"]
    label = labels_dir / f"{image.stem}.txt"
    if not label.exists():
        return [f"{image.name} : label manquant"]
    return check_label_file(label)


def validate_dataset(raw: Path) -> dict:
    """Valide un dossier au format SH17 : images/, labels/, train_files.txt, val_files.txt."""
    raw = Path(raw)
    errors = []
    for f in ("train_files.txt", "val_files.txt"):
        if not (raw / f).exists():
            errors.append(f"{f} manquant")
    if errors:
        return {"images": 0, "errors": errors}
    listed = []
    for f in ("train_files.txt", "val_files.txt"):
        listed += [
            Path(x.strip().replace("\\", "/")).name for x in (raw / f).read_text().splitlines() if x.strip()
        ]
    for name in listed:
        img = raw / "images" / name
        if not img.exists():
            errors.append(f"{name} : image absente")
            continue
        errors += validate_pair(img, raw / "labels")
    return {"images": len(listed), "errors": errors}
