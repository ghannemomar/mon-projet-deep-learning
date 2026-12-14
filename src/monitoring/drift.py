"""Détection de dérive (data drift et prediction drift) avec Evidently.

Source : le journal JSONL des prédictions écrit par l'API (une ligne par image analysée).
- référence : images envoyées avec l'en-tête X-Source: reference (jeu de test connu)
- courant   : les N dernières prédictions réelles (webcam, upload, simulation)
On compare les distributions de caractéristiques d'image (luminosité, contraste, netteté, taille)
et de prédiction (nombre de détections, confiance moyenne, têtes, casques).
Sans vérité terrain en production, la dérive des prédictions sert d'indicateur de dérive de concept.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

IMAGE_FEATURES = ["brightness", "contrast", "sharpness", "image_width", "image_height"]
PREDICTION_FEATURES = ["n_detections", "mean_confidence", "n_heads", "n_helmets"]
FEATURES = IMAGE_FEATURES + PREDICTION_FEATURES


def load_logs(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=["source", *FEATURES])
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    if "status" in df:
        df = df[df["status"] == "ok"]
    return df


def split_reference_current(df: pd.DataFrame, window: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty or "source" not in df:
        return df, df
    reference = df[df["source"] == "reference"]
    current = df[df["source"] != "reference"].tail(window)
    return reference, current


def compute_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    drift_share: float = 0.3,
    html_path: str | Path | None = None,
) -> dict:
    """Lance le preset DataDrift d'Evidently ; renvoie un résumé prêt pour Prometheus et Prefect."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    cols = [c for c in FEATURES if c in reference and c in current]
    ref = reference[cols].astype(float).reset_index(drop=True)
    cur = current[cols].astype(float).reset_index(drop=True)
    definition = DataDefinition(numerical_columns=cols)
    snapshot = Report([DataDriftPreset(drift_share=drift_share)]).run(
        Dataset.from_pandas(cur, data_definition=definition),
        Dataset.from_pandas(ref, data_definition=definition),
    )
    if html_path:
        Path(html_path).parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html_path))
    share, p_values = 0.0, {}
    for metric in snapshot.dict()["metrics"]:
        name = metric.get("metric_name", "")
        if name.startswith("DriftedColumnsCount"):
            share = float(metric["value"]["share"])
        elif name.startswith("ValueDrift(column="):
            col = name.split("column=")[1].split(",")[0]
            p_values[col] = float(metric["value"])
    drifted = sorted(c for c, p in p_values.items() if p < 0.05)
    conf_ref = float(ref["mean_confidence"].mean()) if "mean_confidence" in ref else None
    conf_cur = float(cur["mean_confidence"].mean()) if "mean_confidence" in cur else None
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_reference": len(ref),
        "n_current": len(cur),
        "drift_share": share,
        "drift_detected": share >= drift_share,
        "drifted_columns": drifted,
        "p_values": p_values,
        "mean_confidence_reference": conf_ref,
        "mean_confidence_current": conf_cur,
        "report": str(html_path) if html_path else None,
    }


def confidence_drop(result: dict) -> float:
    """Baisse relative de la confiance moyenne : indicateur de dégradation sans vérité terrain."""
    ref, cur = result.get("mean_confidence_reference"), result.get("mean_confidence_current")
    if not ref or cur is None:
        return 0.0
    return max(0.0, (ref - cur) / ref)


def write_status(result: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    tmp.replace(path)  # écriture atomique : l'API ne lit jamais un fichier à moitié écrit
