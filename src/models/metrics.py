"""Fonctions de métriques pures (sans PyTorch), testées unitairement."""

from __future__ import annotations

import numpy as np

BUCKETS = [("<16 px", 0, 16), ("16-32 px", 16, 32), ("32-96 px", 32, 96), (">96 px", 96, 1e9)]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU entre toutes les boîtes de a (N, 4) et b (M, 4), au format x1, y1, x2, y2."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def yolo_to_xyxy(rows: np.ndarray, w: int, h: int) -> np.ndarray:
    """Labels YOLO normalisés (cls, xc, yc, bw, bh) -> boîtes en pixels x1, y1, x2, y2."""
    return np.stack(
        [
            (rows[:, 1] - rows[:, 3] / 2) * w,
            (rows[:, 2] - rows[:, 4] / 2) * h,
            (rows[:, 1] + rows[:, 3] / 2) * w,
            (rows[:, 2] + rows[:, 4] / 2) * h,
        ],
        1,
    )


def match_greedy(pred_boxes, pred_cls, pred_conf, gt_boxes, gt_cls, iou_thr: float = 0.5) -> np.ndarray:
    """Appariement glouton par confiance décroissante.

    Renvoie, pour chaque vérité terrain, si elle est trouvée."""
    matched = np.zeros(len(gt_boxes), bool)
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return matched
    ious = iou_matrix(np.asarray(pred_boxes, float), np.asarray(gt_boxes, float))
    for i in np.argsort(pred_conf)[::-1]:
        cand = np.where((gt_cls == pred_cls[i]) & ~matched & (ious[i] >= iou_thr))[0]
        if len(cand):
            matched[cand[ious[i, cand].argmax()]] = True
    return matched


def size_bucket_counts(sizes: np.ndarray, matched: np.ndarray) -> dict:
    """Nombre d'objets et d'objets retrouvés par tranche de taille."""
    out = {}
    for name, lo, hi in BUCKETS:
        sel = (sizes >= lo) & (sizes < hi)
        out[name] = {"objets": int(sel.sum()), "detectes": int((sel & matched).sum())}
    return out
