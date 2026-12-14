"""Analyse d'erreurs d'un modèle + tableau comparatif des runs MLflow.

1) Rappel par taille d'objet sur le test (justifie le test d'un imgsz plus grand :
   35,7 % des boîtes font moins de 32 px à 640 px d'entrée).
2) Tableau comparatif des runs (mAP, latence) -> reports/comparison.csv, logué dans MLflow.

Deux modes :
    python -m src.models.evaluate             meilleur run de l'expérience, choisi sur la VALIDATION
    python -m src.models.evaluate --pipeline  run produit par l'étape train (reports/train_run.json),
                                              écrit reports/eval_metrics.json (étape DVC "evaluate")
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.models.metrics import BUCKETS, match_greedy, size_bucket_counts, yolo_to_xyxy  # noqa: E402
from src.utils.data_config import data_yaml  # noqa: E402
from src.utils.mlflow_utils import setup_experiment  # noqa: E402

COMPARISON_COLS = {
    "tags.mlflow.runName": "run",
    "params.model": "modele",
    "params.imgsz": "imgsz",
    "params.epochs": "epochs",
    "metrics.val_best_mAP50_95": "val_mAP50_95",
    "metrics.test_mAP50": "test_mAP50",
    "metrics.test_mAP50_95": "test_mAP50_95",
    "metrics.test_AP50_helmet": "AP50_helmet",
    "metrics.test_AP50_safety-vest": "AP50_vest",
    "metrics.gpu_inference_ms": "gpu_ms",
}


def best_run(exp_id: str) -> pd.Series:
    runs = mlflow.search_runs([exp_id], order_by=["metrics.val_best_mAP50_95 DESC"])
    runs = runs[runs["metrics.val_best_mAP50_95"].notna()]
    return runs.iloc[0]


def size_analysis(weights: str, imgsz: int, conf: float = 0.25) -> pd.DataFrame:
    from ultralytics import YOLO

    cfg = yaml.safe_load(open(data_yaml()))
    img_dir = Path(cfg["path"]) / cfg["test"]
    lbl_dir = Path(str(img_dir).replace("/images/", "/labels/"))
    model = YOLO(weights)
    totals = {b[0]: {"objets": 0, "detectes": 0} for b in BUCKETS}
    for res in model.predict(source=str(img_dir), imgsz=imgsz, conf=conf, stream=True, verbose=False):
        h, w = res.orig_shape
        scale = imgsz / max(h, w)  # taille de l'objet telle que le réseau la voit
        lbl = lbl_dir / f"{Path(res.path).stem}.txt"
        rows = [list(map(float, x.split())) for x in lbl.read_text().splitlines() if x.strip()]
        if not rows:
            continue
        g = np.array(rows)
        gt = yolo_to_xyxy(g, w, h)
        matched = match_greedy(
            res.boxes.xyxy.cpu().numpy(),
            res.boxes.cls.cpu().numpy().astype(int),
            res.boxes.conf.cpu().numpy(),
            gt,
            g[:, 0].astype(int),
        )
        sizes = np.sqrt((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])) * scale
        for name, c in size_bucket_counts(sizes, matched).items():
            totals[name]["objets"] += c["objets"]
            totals[name]["detectes"] += c["detectes"]
    return pd.DataFrame(
        [
            {
                "taille": n,
                "objets": t["objets"],
                "detectes": t["detectes"],
                "rappel": t["detectes"] / t["objets"] if t["objets"] else 0.0,
            }
            for n, t in totals.items()
        ]
    )


def plot_recall(df: pd.DataFrame, title: str, path: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(df["taille"], df["rappel"] * 100, color="#2a78d6")
    ax.set_ylabel("Rappel (%) à IoU 0,5")
    ax.set_title(title)
    for i, v in enumerate(df["rappel"] * 100):
        ax.text(i, v + 1, f"{v:.0f} %", ha="center")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id")
    ap.add_argument("--pipeline", action="store_true", help="évalue le run de l'étape train (DVC)")
    args = ap.parse_args()
    exp_id = setup_experiment()
    Path("reports").mkdir(exist_ok=True)

    # tableau comparatif de tous les runs terminés
    runs = mlflow.search_runs([exp_id])
    comp = runs[[c for c in COMPARISON_COLS if c in runs]].rename(columns=COMPARISON_COLS)
    if "test_mAP50" in comp:
        comp = comp[comp["test_mAP50"].notna()].sort_values("val_mAP50_95", ascending=False)
    comp.to_csv("reports/comparison.csv", index=False)
    print(comp.to_string(index=False))

    if args.pipeline:
        info = json.load(open("reports/train_run.json"))
        run_id, weights = info["run_id"], "artifacts/best.pt"
    else:
        run_id = args.run_id or best_run(exp_id)["run_id"]
        weights = mlflow.get_run(run_id).data.tags.get("weights_path")
        if not weights or not Path(weights).exists():
            weights = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="weights/best.pt")
    run = mlflow.get_run(run_id)
    imgsz = int(run.data.params["imgsz"])
    conf = yaml.safe_load(open("params.yaml")).get("evaluate", {}).get("conf", 0.25)
    print(f"Run évalué : {run.info.run_name} ({run_id})")

    df = size_analysis(weights, imgsz, conf)
    df.to_csv("reports/recall_by_size.csv", index=False)
    print(df.to_string(index=False))
    plot_recall(df, f"Rappel par taille d'objet — {run.info.run_name}", "reports/recall_by_size.png")

    eval_metrics = {
        f"recall_{r['taille'].replace(' ', '').replace('<', 'lt').replace('>', 'gt')}": float(r["rappel"])
        for _, r in df.iterrows()
    }
    eval_metrics.update(
        {k: run.data.metrics.get(k) for k in ("test_mAP50", "test_mAP50_95", "val_best_mAP50_95")}
    )
    json.dump(eval_metrics, open("reports/eval_metrics.json", "w"), indent=2)

    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({f"test_{k}": v for k, v in eval_metrics.items() if k.startswith("recall_")})
        for f in ["reports/recall_by_size.csv", "reports/recall_by_size.png", "reports/comparison.csv"]:
            mlflow.log_artifact(f, "analysis")


if __name__ == "__main__":
    main()
