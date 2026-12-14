import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture
def sh17_like(tmp_path):
    """Mini jeu au format SH17 : images/, labels/, train_files.txt, val_files.txt."""
    raw = tmp_path / "raw"
    (raw / "images").mkdir(parents=True)
    (raw / "labels").mkdir()
    names = []
    for i in range(12):
        name = f"img{i}.jpg"
        Image.fromarray(np.full((480, 960, 3), i * 10, np.uint8)).save(raw / "images" / name)
        (raw / "labels" / f"img{i}.txt").write_text("12 0.5 0.5 0.1 0.2\n10 0.5 0.4 0.1 0.05\n")
        names.append(name)
    (raw / "train_files.txt").write_text("\n".join(names[:10]) + "\n")
    (raw / "val_files.txt").write_text("\n".join(names[10:]) + "\n")
    return raw
