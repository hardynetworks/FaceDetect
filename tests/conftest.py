import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TESTPHOTOS = Path(os.environ.get("FACESORT_TESTPHOTOS", "/home/user/testphotos"))

if not os.environ.get("FACESORT_HOME"):
    # never touch the real app data dir from tests
    _tmp_home = Path(__file__).resolve().parent / ".facesort_home"
    os.environ["FACESORT_HOME"] = str(_tmp_home)


@pytest.fixture
def synth_db(tmp_path):
    from facesort.db import Database
    db = Database(tmp_path / "lib" / "facesort.db")
    yield db
    db.close()


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def make_identities(k, rng):
    return unit(rng.normal(size=(k, 512)))


def sample_faces(center, n, rng, sigma=1.0):
    """Faces whose cosine to the identity centre is ~1/sqrt(1+sigma^2) (0.7 for sigma=1),
    pairwise ~0.5: like real ArcFace embeddings of one person."""
    return unit(center[None, :] + sigma * rng.normal(size=(n, 512)) / np.sqrt(512))


def add_photo_with_faces(db, path, embs, size=1000):
    pid, _ = db.upsert_photo(str(path), size, 1.0)
    n = len(embs)
    boxes = np.array([[10 + 100 * i, 10, 90 + 100 * i, 90] for i in range(n)], np.float32).reshape(-1, 4)
    db.add_faces(pid, boxes, np.full(n, 0.9, np.float32), None, np.asarray(embs, np.float32))
    db.mark_photo(pid, "done", width=1000, height=800)
    return pid
