"""Find one person end to end on the sample photos with the real models (CPU).

Skipped when the buffalo_l pack or the sample photos are missing (see conftest)."""
import os
import shutil

import numpy as np
import pytest
from PIL import Image, ImageFilter

from conftest import TESTPHOTOS
from facesort.config import library_dir
from facesort.library import FindExportOptions, FindOptions, Library, ScanOptions

pytestmark = pytest.mark.skipif(
    not (TESTPHOTOS / "a" / "obama.jpg").exists() or not Library.models_ready("accurate"),
    reason="sample photos or models not available")

OBAMA = {"obama.jpg", "obama2.jpg", "obama-480p.jpg", "obama-720p.jpg", "obama-1080p.jpg",
         "obama_small.jpg", "two_people.jpg"}
NOT_OBAMA = {"biden.jpg", "biden_copy.jpg", "t1.jpg", "alex-lacamoire.png", "lin-manuel-miranda.png"}
CPU = ScanOptions(device="cpu")


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    base = tmp_path_factory.mktemp("find")
    root = base / "lib"
    shutil.copytree(TESTPHOTOS, root)
    lib = Library.open(root)
    yield lib, root, base
    lib.close()
    shutil.rmtree(library_dir(root), ignore_errors=True)


@pytest.fixture(scope="module")
def refs(env):
    lib, root, base = env
    # reference photos live OUTSIDE the library root
    blur = base / "blurry.jpg"
    im = Image.open(TESTPHOTOS / "a" / "obama.jpg")
    im.resize((im.width // 5, im.height // 5)).filter(ImageFilter.GaussianBlur(3)).save(blur)
    blank = base / "blank.jpg"
    Image.new("RGB", (400, 300), (90, 140, 200)).save(blank)
    paths = [str(TESTPHOTOS / "a" / "obama.jpg"), str(TESTPHOTOS / "a" / "obama2.jpg"),
             str(TESTPHOTOS / "a" / "two_people.jpg"), str(blur), str(blank), str(base / "missing.jpg")]
    before = lib.db.conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0]
    photos = lib.analyze_reference_photos(paths, device="cpu")
    assert lib.db.conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0] == before
    return photos


def _names(matches):
    return {os.path.basename(m.path) for m in matches}


def test_analyze_reference_photos(refs):
    good1, good2, two, blur, blank, missing = refs
    assert good1.status == "good" and good1.chosen == 0 and len(good1.faces) == 1
    assert good1.angle == "front" and good2.status == "good"
    f = good1.faces[0]
    assert f.quality > 0.7 and f.thumbnail[:2] == b"\xff\xd8"
    assert np.linalg.norm(f.embedding) == pytest.approx(1, abs=1e-4) and f.embedding.shape == (512,)
    assert two.status == "pick" and len(two.faces) == 2 and two.chosen in (0, 1)
    assert "click" in two.note
    assert blur.status == "weak" and blur.faces
    assert blank.status == "no_face" and blank.chosen is None
    assert missing.status == "error"


def test_find_new_then_saved_refine_export_save(env, refs, tmp_path):
    lib, root, base = env
    ref = lib.build_reference("Barack", refs[:2])
    assert ref.strength in ("ok", "strong") and "may not" not in ref.strength_note
    # fresh library: everything is found by the scan stage (and added to the library)
    events = []
    res = lib.find_person(ref, FindOptions(scan_options=CPU), progress=events.append)
    stages = [e.stage for e in events]
    assert "find_saved" in stages and "find_new" in stages and stages[-1] == "done"
    assert lib.stats()["pending"] == 0 and lib.stats()["faces"] >= 12
    assert lib.db.get_meta("clustered") == "0" and lib.db.get_meta("model_quality") == "accurate"
    assert _names(res.sure) == OBAMA
    assert not _names(res.matches) & NOT_OBAMA
    assert all(m.similarity > 0.9 for m in res.sure)
    assert events[-1].faces_found == len(res.sure)
    # the group shot matches with the Obama face, not Biden's
    two = next(m for m in res.matches if m.path.endswith("two_people.jpg"))
    # second run: from the stored faces only, same answer
    res2 = lib.find_person(ref, FindOptions(scan_new_photos=False))
    assert _names(res2.sure) == OBAMA and {m.face_id for m in res2.sure} == {m.face_id for m in res.sure}

    # Not him on the group photo face -> dropped; Him again -> back and sure
    r2 = lib.refine_find(res2, [], [two.face_id])
    assert "two_people.jpg" not in _names(r2.matches)
    r3 = lib.refine_find(r2, [two.face_id], [])
    assert "two_people.jpg" in _names(r3.sure)

    out = tmp_path / "Barack"
    st = lib.export_find(r2, FindExportOptions(output_dir=str(out), by_year=True))
    files = {f for _d, _s, fs in os.walk(out) for f in fs if not f.startswith(".")}
    assert files == OBAMA - {"two_people.jpg"} and st["exported"] == 6 and st["errors"] == 0
    assert (out / ".facesort-export").exists()
    assert any(d.isdigit() and len(d) == 4 for d in os.listdir(out))

    pid = lib.save_find_as_person(r3, "Barack")
    p = lib.person(pid)
    assert p.name == "Barack" and p.photo_count == len(OBAMA)
    assert all(f.locked for f in lib.person_faces(pid))

    # pick the person as the reference this time
    photos = lib.reference_from_person(pid, max_faces=4)
    assert 1 <= len(photos) <= 4 and all(ph.status == "good" for ph in photos)
    assert all(ph.faces[0].thumbnail[:2] == b"\xff\xd8" for ph in photos)
    pref = lib.build_reference("Barack", photos)
    assert pref.person_id == pid
    res3 = lib.find_person(pref, FindOptions(scan_new_photos=False))
    assert _names(res3.sure) == OBAMA and not res3.possible


def test_wrong_face_in_group_warns(env, refs):
    lib, *_ = env
    two = refs[2]
    obama_idx = None
    for f in two.faces:
        if float(f.embedding @ refs[0].faces[0].embedding) > 0.5:
            obama_idx = f.index
    assert obama_idx is not None
    other = 1 - obama_idx
    ok = lib.build_reference("B", refs[:3], chosen={2: obama_idx})
    assert "may not all be the same person" not in ok.strength_note
    bad = lib.build_reference("B", refs[:3], chosen={2: other})
    assert bad.strength == "weak" and "may not all be the same person" in bad.strength_note
    with pytest.raises(ValueError):
        lib.build_reference("B", refs[4:])


def test_cli_find(env, tmp_path, capsys):
    from facesort.cli import main
    lib, root, base = env
    out = tmp_path / "cli_out"
    rc = main(["find", str(root), "--ref", str(TESTPHOTOS / "a" / "obama.jpg"),
               str(TESTPHOTOS / "a" / "obama2.jpg"), "--name", "Grandpa Joe", "--out", str(out),
               "--device", "cpu", "--mode", "copy"])
    assert rc == 0
    text = capsys.readouterr().out
    assert "7 sure" in text and "Exported 7 photos" in text
    assert len([f for f in os.listdir(out) if f.endswith((".jpg", ".png"))]) == 7
