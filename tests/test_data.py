"""Tests des composants données : listes, split sans fuite, redimensionnement, validation, ingestion."""

import shutil

import pytest
from PIL import Image

from src.data import dataset
from src.data.ingest import ingest, pending_images
from src.data.validation import check_label_file, validate_dataset


def test_read_list_accepte_chemins_windows(tmp_path):
    f = tmp_path / "l.txt"
    f.write_text("C:\\\\data\\\\images\\\\a.jpg\nb.jpg\n\n")
    assert dataset.read_list(f) == ["a.jpg", "b.jpg"]


def test_split_sans_fuite_et_deterministe():
    train, test = [f"t{i}.jpg" for i in range(100)], [f"v{i}.jpg" for i in range(20)]
    a = dataset.make_splits(train, test, 0.1, seed=42)
    b = dataset.make_splits(train, test, 0.1, seed=42)
    assert a == b  # même seed -> même découpage
    assert len(a["val"]) == 10 and len(a["train"]) == 90 and a["test"] == sorted(test)
    assert not set(a["train"]) & set(a["val"])


def test_split_refuse_une_fuite():
    with pytest.raises(AssertionError):
        dataset.make_splits(["a.jpg", "b.jpg"], ["a.jpg"], 0.5, 42)


def test_process_redimensionne_et_garde_les_labels(sh17_like, tmp_path, monkeypatch):
    monkeypatch.setattr(dataset, "OUT", tmp_path / "out")
    (tmp_path / "out/images/train").mkdir(parents=True)
    (tmp_path / "out/labels/train").mkdir(parents=True)
    n = dataset.process("img0.jpg", "train", 320, sh17_like)
    assert n == 2
    assert max(Image.open(tmp_path / "out/images/train/img0.jpg").size) == 320
    label = (tmp_path / "out/labels/train/img0.txt").read_text()
    assert label == (sh17_like / "labels/img0.txt").read_text()  # labels normalisés : inchangés


def test_validation_jeu_valide(sh17_like):
    report = validate_dataset(sh17_like)
    assert report["images"] == 12 and report["errors"] == []


@pytest.mark.parametrize(
    "line,attendu",
    [
        ("17 0.5 0.5 0.1 0.1", "classe"),
        ("1 1.5 0.5 0.1 0.1", "coordonnées"),
        ("1 0.5 0.5", "5 valeurs"),
        ("1 0.5 0.5 0 0.1", "nulle"),
        ("x 0.5 0.5 0.1 0.1", "numérique"),
    ],
)
def test_validation_detecte_les_labels_invalides(tmp_path, line, attendu):
    f = tmp_path / "a.txt"
    f.write_text(line + "\n")
    errors = check_label_file(f)
    assert errors and attendu in errors[0]


def test_validation_image_absente(sh17_like):
    (sh17_like / "images/img3.jpg").unlink()
    assert any("absente" in e for e in validate_dataset(sh17_like)["errors"])


def test_ingestion_accepte_et_met_en_quarantaine(sh17_like, tmp_path):
    inc = tmp_path / "incoming"
    (inc / "images").mkdir(parents=True)
    (inc / "labels").mkdir()
    shutil.copy(sh17_like / "images/img0.jpg", inc / "images/nouvelle.jpg")
    (inc / "labels/nouvelle.txt").write_text("10 0.5 0.5 0.2 0.2\n")
    shutil.copy(sh17_like / "images/img1.jpg", inc / "images/sans_label.jpg")
    assert len(pending_images(inc)) == 2
    res = ingest(inc, sh17_like, tmp_path / "quarantine")
    assert res["accepted"] == ["nouvelle.jpg"]
    assert res["rejected"][0]["image"] == "sans_label.jpg"
    assert "nouvelle.jpg" in (sh17_like / "train_files.txt").read_text()
    assert pending_images(inc) == []
    assert validate_dataset(sh17_like)["errors"] == []
