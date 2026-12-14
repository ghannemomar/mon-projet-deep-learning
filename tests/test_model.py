"""Tests des composants modèle : architectures, métriques, porte de qualité."""

import numpy as np

from src.models.architecture import MODELS, weights_for
from src.models.metrics import iou_matrix, match_greedy, size_bucket_counts, yolo_to_xyxy
from src.models.quality_gate import decide


def test_architectures_connues():
    assert weights_for("yolov8n") == "yolov8n.pt"
    assert weights_for("yolo26n") == MODELS["yolo26n"]
    assert weights_for("yolov8s") == "yolov8s.pt"
    assert weights_for("custom.yaml") == "custom.yaml"


def test_iou():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    iou = iou_matrix(a, b)[0]
    assert np.isclose(iou[0], 1) and np.isclose(iou[1], 50 / 150) and iou[2] == 0


def test_yolo_to_xyxy():
    box = yolo_to_xyxy(np.array([[0, 0.5, 0.5, 0.2, 0.4]]), 100, 50)[0]
    assert np.allclose(box, [40, 15, 60, 35])


def test_appariement_glouton_une_verite_par_prediction():
    gt = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], float)
    pred = np.array([[0, 0, 10, 10], [1, 1, 10, 10]], float)  # deux prédictions sur le même objet
    matched = match_greedy(pred, np.array([1, 1]), np.array([0.9, 0.8]), gt, np.array([1, 1]))
    assert matched.tolist() == [True, False]


def test_appariement_respecte_la_classe():
    gt = np.array([[0, 0, 10, 10]], float)
    matched = match_greedy(gt, np.array([2]), np.array([0.9]), gt, np.array([1]))
    assert not matched.any()


def test_tranches_de_taille():
    counts = size_bucket_counts(np.array([10, 20, 50, 200]), np.array([False, True, True, True]))
    assert counts["<16 px"] == {"objets": 1, "detectes": 0}
    assert counts[">96 px"] == {"objets": 1, "detectes": 1}


def test_porte_de_qualite():
    assert decide(0.35, 0.33).promote
    assert not decide(0.05, 0.33).promote
    assert decide(None, 0.33).promote is False
    assert decide(0.2, None).promote  # premier modèle
    assert not decide(0.4, 0.33, onnx_ok=False).promote
    assert decide(0.01, 0.33, force=True).promote
    assert not decide(0.335, 0.33, min_improvement=0.01).promote
