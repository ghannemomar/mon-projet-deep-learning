"""Simule du trafic sur l'API pour la démo du monitoring.

Modes :
  reference : envoie les images de test (en-tête X-Source: reference) -> référence de la dérive
  normal    : images de test non modifiées (trafic de production sans dérive)
  drift     : images assombries, floutées et bruitées (caméra de nuit / objectif sale) -> dérive

Exemples :
  python scripts/simulate_traffic.py --mode reference --n 150
  python scripts/simulate_traffic.py --mode drift --n 80 --url http://localhost:8000
"""

import argparse
import random
import time
from pathlib import Path

import cv2
import httpx
import numpy as np

IMAGE_DIRS = ["data/processed/images/test", "data/sample/images"]


def find_images() -> list[Path]:
    for d in IMAGE_DIRS:
        files = sorted(p for p in Path(d).glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if files:
            return files
    raise SystemExit("Aucune image trouvée : lance d'abord `dvc pull` puis `dvc repro prepare`.")


def degrade(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Conditions dégradées : faible luminosité, flou, bruit de capteur."""
    img = cv2.convertScaleAbs(img, alpha=rng.uniform(0.25, 0.45), beta=0)
    k = rng.choice([5, 7, 9])
    img = cv2.GaussianBlur(img, (k, k), 0)
    noise = np.random.default_rng(rng.randint(0, 10**6)).normal(0, 8, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["reference", "normal", "drift"], default="normal")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--delay", type=float, default=0.05, help="pause entre deux requêtes (s)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    images = find_images()
    if args.mode == "reference":  # échantillon représentatif, reproductible
        images = random.Random(args.seed).sample(images, min(args.n, len(images)))
    source = "reference" if args.mode == "reference" else "simulation"
    ok = errors = 0
    latencies = []
    with httpx.Client(base_url=args.url, timeout=30) as client:
        for i in range(args.n):
            path = images[i % len(images)] if args.mode == "reference" else rng.choice(images)
            img = cv2.imread(str(path))
            if args.mode == "drift":
                img = degrade(img, rng)
            _, buf = cv2.imencode(".jpg", img)
            t0 = time.perf_counter()
            r = client.post(
                "/predict",
                files={"file": (path.name, buf.tobytes(), "image/jpeg")},
                headers={"X-Source": source},
            )
            latencies.append(time.perf_counter() - t0)
            if r.status_code == 200:
                ok += 1
            else:
                errors += 1
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{args.n} envoyées")
            time.sleep(args.delay)
    p95 = sorted(latencies)[int(0.95 * (len(latencies) - 1))] if latencies else 0
    print(f"mode={args.mode} ok={ok} erreurs={errors} latence p95={p95 * 1000:.0f} ms")


if __name__ == "__main__":
    main()
