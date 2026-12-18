"""End-to-end tests on real photos with the real models (CPU).

Need the buffalo_l pack in FACESORT_HOME/models and the sample photos in
/home/user/testphotos (or FACESORT_TESTPHOTOS); skipped otherwise.
"""
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from conftest import TESTPHOTOS
from facesort.config import library_dir
from facesort.library import CancelToken, ExportOptions, Library, ScanOptions

pytestmark = pytest.mark.skipif(
    not (TESTPHOTOS / "a" / "obama.jpg").exists() or not Library.models_ready("accurate"),
    reason="sample photos or models not available")


@pytest.fixture(scope="module")
def models():
    from facesort.engine.pipeline import Models
    return Models.get("accurate", "cpu")


@pytest.fixture(scope="module")
def scanned(tmp_path_factory):
    root = tmp_path_factory.mktemp("photos") / "lib"
    shutil.copytree(TESTPHOTOS, root)
    lib = Library.open(root)
    events = []
    lib.scan(ScanOptions(device="cpu"), progress=events.append)
    yield lib, root, events
    lib.close()
    shutil.rmtree(library_dir(root), ignore_errors=True)


def _person_of_file(lib, name):
    rows = lib.db.conn.execute(
        "SELECT f.person_id FROM faces f JOIN photos p ON p.id=f.photo_id WHERE p.path LIKE ?",
        ("%" + os.sep + name,)).fetchall()
    return [r[0] for r in rows]


def test_detector_finds_faces(models):
    from facesort.engine.images import load_image
    img, scale, w, h = load_image(TESTPHOTOS / "a" / "obama.jpg", max_side=1600)
    boxes, scores, lms = models.detector.detect(img, 0.6)
    assert len(boxes) == 1 and scores[0] > 0.6 and lms.shape == (1, 5, 2)
    x1, y1, x2, y2 = boxes[0]
    # landmarks inside the box, eyes above mouth
    assert (lms[0, :, 0] > x1).all() and (lms[0, :, 0] < x2).all()
    assert lms[0, 0, 1] < lms[0, 3, 1]
    img, *_ = load_image(TESTPHOTOS / "b" / "t1.jpg", max_side=1600)
    boxes, scores, lms = models.detector.detect(img, 0.6)
    assert len(boxes) >= 5
    emb = models.embedder.embed(img, lms)
    assert emb.shape == (len(boxes), 512)
    assert np.allclose(np.linalg.norm(emb, axis=1), 1, atol=1e-4)


def test_scan_groups_people(scanned):
    lib, root, events = scanned
    st = lib.stats()
    assert st["pending"] == 0 and st["duplicates"] == 1 and st["faces"] >= 12
    stages = {e.stage for e in events}
    assert {"discover", "detect", "cluster", "done"} <= stages
    obama = set()
    for f in ["obama.jpg", "obama2.jpg", "obama-480p.jpg", "obama-720p.jpg", "obama-1080p.jpg"]:
        obama.update(_person_of_file(lib, f))
    assert len(obama) == 1 and None not in obama
    biden = _person_of_file(lib, "biden.jpg")
    assert len(biden) == 1 and biden[0] not in obama
    two = set(_person_of_file(lib, "two_people.jpg"))
    assert obama <= two  # Obama found in the group shot too
    dup = lib.db.conn.execute("SELECT status FROM photos WHERE path LIKE ?",
                              ("%biden_copy.jpg",)).fetchone()[0]
    assert dup == "duplicate"


def test_thumbnails(scanned):
    lib, root, _ = scanned
    from PIL import Image
    import io
    pid = lib.people()[0].id
    fid = lib.person_cover_face(pid)
    b = lib.face_thumbnail(fid, 160)
    assert Image.open(io.BytesIO(b)).size == (160, 160)
    assert lib.face_thumbnail(fid, 160) == b  # cached
    ph = lib.person_photos(pid)[0]
    im = Image.open(io.BytesIO(lib.photo_thumbnail(ph.id, 256)))
    assert max(im.size) == 256


def test_export_and_rescan(scanned, tmp_path):
    lib, root, _ = scanned
    out = root / "_export"  # inside root: must be skipped by the next scan
    res = lib.export(ExportOptions(output_dir=str(out)))
    unnamed = [k for k in res if k.startswith("Unnamed_")]
    assert len(unnamed) >= 2 and max(res[k] for k in unnamed) >= 6
    f = next((out / unnamed[0]).iterdir())
    assert os.stat(f).st_nlink >= 2

    # rescan is incremental and ignores the export folder
    lib.scan(ScanOptions(device="cpu"))
    assert lib.last_scan_summary["processed"] == 0
    shutil.copy(TESTPHOTOS / "a" / "obama2.jpg", root / "new_obama.jpg")
    with open(root / "new_obama.jpg", "ab") as fh:  # not a byte duplicate
        fh.write(b"\0" * 10)
    lib.scan(ScanOptions(device="cpu"))
    assert lib.last_scan_summary["processed"] == 1
    obama = set(_person_of_file(lib, "obama.jpg"))
    assert set(_person_of_file(lib, "new_obama.jpg")) == obama
    assert lib.stats()["photos"] == 13


def test_edits_on_real_data(scanned):
    lib, root, _ = scanned
    obama = _person_of_file(lib, "obama.jpg")[0]
    biden = _person_of_file(lib, "biden.jpg")[0]
    lib.rename_person(obama, "Barack Obama")
    lib.recluster(0.55)
    assert lib.person(obama).name == "Barack Obama"
    assert _person_of_file(lib, "obama2.jpg") == [obama]
    # "not this person"
    face = lib.person_faces(obama)[-1]
    lib.remove_face(face.id)
    lib.recluster(0.55)
    assert lib.db.get_face(face.id).person_id != obama
    # split and merge back
    faces = [f.id for f in lib.person_faces(obama)]
    new = lib.split_person(obama, faces[:2])
    assert lib.person(new).face_count == 2
    assert any({s.person_a, s.person_b} == {obama, new} for s in lib.merge_suggestions(obama))
    lib.merge_people(obama, new)
    assert lib.person(new) is None and lib.person(obama).face_count == len(faces)
    assert biden != obama


def test_cancel_and_resume(tmp_path):
    root = tmp_path / "c"
    shutil.copytree(TESTPHOTOS / "a", root)
    lib = Library.open(root)
    try:
        cancel = CancelToken()
        seen = []

        def prog(p):
            seen.append(p)
            if p.stage == "detect" and p.done >= 2:
                cancel.cancel()
        lib.scan(ScanOptions(device="cpu", batch_size=1), prog, cancel)
        st = lib.stats()
        assert st["pending"] > 0 and st["done"] >= 1
        lib.scan(ScanOptions(device="cpu"))
        st = lib.stats()
        assert st["pending"] == 0 and st["done"] == 10
    finally:
        lib.close()
        shutil.rmtree(library_dir(root), ignore_errors=True)
