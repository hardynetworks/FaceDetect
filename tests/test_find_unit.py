"""Fast Find-one-person tests with synthetic embeddings (no models, no real photos)."""
import os
import time

import numpy as np
import pytest

from conftest import add_photo_with_faces, make_identities, sample_faces, unit
from facesort.engine import findperson as fp
from facesort.library import (FindExportOptions, FindOptions, Library, RefFace, ReferencePhoto,
                              ReferenceSet)

NO_SCAN = dict(scan_new_photos=False)


def _ref_photos(embs, quality=0.9, angles=None):
    out = []
    for i, e in enumerate(embs):
        ang = (angles or ["front"] * len(embs))[i]
        out.append(ReferencePhoto(f"/refs/{i}.jpg", [RefFace(0, (0, 0, 100, 100), 0.9, quality, b"", e, angle=ang)],
                                  0, "good", "Clear front view", ang))
    return out


# ---------------------------------------------------------------- scoring

def test_thresholds_and_display():
    sure0, poss0 = fp.thresholds(0.0)
    sure1, poss1 = fp.thresholds(1.0)
    assert (sure0, poss0) == pytest.approx((0.40, 0.22))
    assert (sure1, poss1) == pytest.approx((0.58, 0.36))
    assert fp.thresholds(5) == fp.thresholds(1.0) and fp.thresholds(-1) == fp.thresholds(0)
    for s in np.linspace(0, 1, 11):
        su, po = fp.thresholds(s)
        assert po < su
        # calibration: different people (< 0.25) are never sure, same person (> 0.6) always is
        assert su > 0.25 and su < 0.6
    d = fp.display_score([-1, 0.1, 0.3, 0.5, 0.85, 2])
    assert list(d) == pytest.approx([0, 0, 0.5, 0.85, 1, 1])
    assert np.all(np.diff(fp.display_score(np.linspace(0, 1, 50))) >= 0)


def test_score_top2_and_mean():
    rng = np.random.default_rng(1)
    a, b = make_identities(2, rng)
    refs = sample_faces(a, 4, rng)
    same, other = sample_faces(a, 50, rng), sample_faces(b, 50, rng)
    rs, _ = fp.score_embeddings(same, refs)
    ro, _ = fp.score_embeddings(other, refs)
    assert rs.min() > fp.thresholds(0.55)[0]
    assert ro.max() < fp.thresholds(0.0)[1]
    # one reference: the score is just the cosine
    x = sample_faces(a, 5, rng)
    r1, _ = fp.score_embeddings(x, refs[:1])
    assert r1 == pytest.approx(x @ refs[0], abs=1e-5)
    # a single close reference (e.g. the only photo from another decade) still carries a face
    young = sample_faces(a, 1, rng, sigma=2.0)[0]          # ~0.45 to the identity
    refs2 = np.vstack([refs, young])
    near_young = unit(young + 0.5 * rng.normal(size=512) / np.sqrt(512))
    r_top, _ = fp.score_embeddings(near_young[None], refs2)
    r_without, _ = fp.score_embeddings(near_young[None], refs)
    assert r_top[0] > fp.thresholds(0.55)[0] and r_top[0] > r_without[0] + 0.15
    # low weight -> counts less
    r_lo, _ = fp.score_embeddings(near_young[None], refs2, np.array([1, 1, 1, 1, 0.1], np.float32))
    assert r_lo[0] < r_top[0]


def test_score_negatives():
    rng = np.random.default_rng(2)
    a, b = make_identities(2, rng)
    refs = sample_faces(a, 3, rng)
    # a relative of "a": somewhat like a
    lookalike = unit(0.6 * a + b)
    twins = unit(lookalike[None] + 0.3 * rng.normal(size=(5, 512)) / np.sqrt(512))
    raw0, cs0 = fp.score_embeddings(twins, refs)
    raw1, cs1 = fp.score_embeddings(twins, refs, negatives=twins[:1])
    assert cs0.all() and not cs1.any()
    assert (raw1 < raw0 - 0.3).all()
    # a true match far from the negative is untouched
    true = sample_faces(a, 5, rng)
    t0, _ = fp.score_embeddings(true, refs)
    t1, c1 = fp.score_embeddings(true, refs, negatives=twins[:1])
    assert t1 == pytest.approx(t0) and c1.all()


def test_quality_and_angle():
    lm = np.array([[40, 50], [70, 50], [55, 65], [45, 80], [65, 80]], np.float32)
    assert fp.yaw_ratio(lm) == pytest.approx(0) and fp.angle_of(fp.yaw_ratio(lm)) == "front"
    lm2 = lm.copy()
    lm2[2, 0] = 42
    assert fp.angle_of(fp.yaw_ratio(lm2)) == "left"
    lm2[2, 0] = 68
    assert fp.angle_of(fp.yaw_ratio(lm2)) == "right"
    assert fp.angle_of(None) == "unknown"
    assert fp.face_quality(200, 0.9, 0.0, 1.0) > 0.95
    assert fp.face_quality(35, 0.6, 0.8, 0.1) < 0.3
    flat = np.full((112, 112, 3), 128, np.uint8)
    noisy = np.random.default_rng(0).integers(0, 255, (112, 112, 3)).astype(np.uint8)
    assert fp.sharpness(flat) == 0 and fp.sharpness(noisy) == 1


# ---------------------------------------------------------------- references

def test_build_reference_strength():
    rng = np.random.default_rng(3)
    a, b = make_identities(2, rng)
    with pytest.raises(ValueError):
        fp.build_reference(None, "X", [ReferencePhoto("/x.jpg", [], None, "no_face", "No face")])
    one = fp.build_reference(None, "X", _ref_photos(sample_faces(a, 1, rng)))
    assert one.strength == "weak" and "Add" in one.strength_note
    four = fp.build_reference(None, "X", _ref_photos(sample_faces(a, 4, rng),
                                                     angles=["front", "left", "front", "right"]))
    assert four.strength == "strong" and four.embeddings.shape == (4, 512)
    assert "front, left side and right side" in four.strength_note
    mixed = list(sample_faces(a, 3, rng)) + [sample_faces(b, 1, rng)[0]]
    m = fp.build_reference(None, "X", _ref_photos(mixed))
    assert m.strength == "weak" and "may not all be the same person" in m.strength_note
    assert "photo 4" in m.strength_note
    # no-face photos are skipped, weak photos weigh less
    photos = _ref_photos(sample_faces(a, 3, rng))
    photos.insert(1, ReferencePhoto("/n.jpg", [], None, "no_face", "No face"))
    photos[2].faces[0].quality = 0.2
    photos[2].status = "weak"
    r = fp.build_reference(None, "X", photos)
    assert len(r.embeddings) == 3 and r.weights[1] < r.weights[0]
    assert "small or blurry" in r.strength_note
    # chosen overrides the default face in a multi-face photo
    two = ReferencePhoto("/g.jpg", [RefFace(0, (0, 0, 9, 9), .9, .9, b"", sample_faces(b, 1, rng)[0]),
                                    RefFace(1, (0, 0, 9, 9), .9, .9, b"", sample_faces(a, 1, rng)[0])],
                         0, "pick", "2 faces found")
    base = _ref_photos(sample_faces(a, 2, rng))
    assert "may not all" in fp.build_reference(None, "X", base + [two]).strength_note
    assert "may not all" not in fp.build_reference(None, "X", base + [two], {2: 1}).strength_note
    # near-identical references
    e = sample_faces(a, 1, rng)[0]
    same = fp.build_reference(None, "X", _ref_photos([e, e, e, e]))
    assert same.strength == "ok" and "almost the same" in same.strength_note


# ---------------------------------------------------------------- search on a synthetic library

@pytest.fixture
def synth_lib(tmp_path, synth_db):
    rng = np.random.default_rng(7)
    src = tmp_path / "photos"
    src.mkdir()
    a, b, c = make_identities(3, rng)
    info = {"a": [], "a_far": [], "b": [], "group": None, "c": []}

    def photo(name, embs, data=b"x"):
        p = src / name
        p.write_bytes(data * 10)
        return add_photo_with_faces(synth_db, p, embs)

    for i in range(8):
        info["a"].append(photo(f"a{i}.jpg", sample_faces(a, 1, rng)))
    for i in range(3):   # same person, but hard: possible matches
        info["a_far"].append(photo(f"afar{i}.jpg", sample_faces(a, 1, rng, sigma=1.7)))
    for i in range(6):
        info["b"].append(photo(f"b{i}.jpg", sample_faces(b, 1, rng)))
    info["group"] = photo("group.jpg", np.vstack([sample_faces(b, 1, rng), sample_faces(a, 1, rng),
                                                   sample_faces(c, 1, rng)]))
    for i in range(4):
        info["c"].append(photo(f"c{i}.jpg", sample_faces(c, 1, rng)))
    synth_db.commit()
    lib = Library(src, synth_db)
    ref = fp.build_reference(lib, "Ann", _ref_photos(sample_faces(a, 4, rng)))
    yield lib, ref, info, (a, b, c), src


def _by_photo(res):
    return {m.photo_id: m for m in res.matches}


def test_find_saved_sure_possible_one_per_photo(synth_lib):
    lib, ref, info, _ids, _src = synth_lib
    events = []
    res = lib.find_person(ref, FindOptions(**NO_SCAN), progress=events.append)
    got = _by_photo(res)
    sure = {m.photo_id for m in res.sure}
    poss = {m.photo_id for m in res.possible}
    assert set(info["a"]) | {info["group"]} <= sure
    assert set(info["a_far"]) <= sure | poss and set(info["a_far"]) & poss
    assert not (set(info["b"]) | set(info["c"])) & set(got)
    assert len(res.matches) == len(got)      # one per photo
    # the group photo's match is the "a" face (2nd face in that photo)
    gface = lib.db.conn.execute("SELECT id FROM faces WHERE photo_id=? ORDER BY id", (info["group"],)).fetchall()
    assert got[info["group"]].face_id == gface[1][0]
    sims = [m.similarity for m in res.matches]
    assert sims == sorted(sims, reverse=True) and all(0 <= s <= 1 for s in sims)
    assert all(m.taken is not None for m in res.matches)   # file mtime (no EXIF)
    assert res.searched_photos == 22
    stages = [e.stage for e in events]
    assert stages[0] == "find_saved" and stages[-1] == "done" and "find_new" not in stages
    assert events[-1].faces_found == len(res.sure) and events[-1].people == len(res.possible)


def test_strictness_moves_matches(synth_lib):
    lib, ref, *_ = synth_lib
    lo = lib.find_person(ref, FindOptions(strictness=0.0, **NO_SCAN))
    hi = lib.find_person(ref, FindOptions(strictness=1.0, **NO_SCAN))
    assert len(lo.matches) >= len(hi.matches)
    assert len(lo.sure) >= len(hi.sure)


def test_find_cancel(synth_lib):
    from facesort.library import CancelToken
    lib, ref, *_ = synth_lib
    c = CancelToken()
    c.cancel()
    res = lib.find_person(ref, FindOptions(**NO_SCAN), cancel=c)
    assert res.cancelled and res.matches == []


def test_refine_confirm_reject(synth_lib):
    lib, ref, info, (a, b, c), _src = synth_lib
    res = lib.find_person(ref, FindOptions(**NO_SCAN))
    poss = res.possible
    assert poss
    target = poss[0]
    r2 = lib.refine_find(res, [target.face_id], [])
    m2 = _by_photo(r2)[target.photo_id]
    assert m2.sure and m2.face_id == target.face_id
    assert len(r2.reference.embeddings) == len(ref.embeddings) + 1
    assert r2.confirmed_ids == [target.face_id]
    # reject a sure one: it disappears; answers are cumulative and the newest wins
    victim = r2.sure[-1] if r2.sure[-1].face_id != target.face_id else r2.sure[-2]
    r3 = lib.refine_find(r2, [], [victim.face_id])
    assert victim.photo_id not in _by_photo(r3)
    assert target.photo_id in {m.photo_id for m in r3.sure}
    r4 = lib.refine_find(r3, [victim.face_id], [])     # changed their mind
    assert _by_photo(r4)[victim.photo_id].sure and victim.face_id not in r4.rejected_ids
    # strictness can be changed on refine
    r5 = lib.refine_find(r4, [], [], strictness=1.0)
    assert r5.strictness == 1.0


def test_refine_negatives_drop_lookalikes(tmp_path, synth_db):
    rng = np.random.default_rng(11)
    a, b = make_identities(2, rng)
    look = unit(a + 0.8 * b)          # a relative: closer to a than a stranger is
    src = tmp_path / "p"
    src.mkdir()
    ids = []
    for i in range(6):
        p = src / f"l{i}.jpg"
        p.write_bytes(b"z")
        ids.append(add_photo_with_faces(synth_db, p, sample_faces(look, 1, rng, sigma=0.5)))
    synth_db.commit()
    lib = Library(src, synth_db)
    ref = fp.build_reference(lib, "A", _ref_photos(sample_faces(a, 4, rng)))
    res = lib.find_person(ref, FindOptions(strictness=0.0, **NO_SCAN))
    assert len(res.matches) == 6
    r2 = lib.refine_find(res, [], [res.matches[0].face_id])
    assert len(r2.matches) < 3     # the other lookalike faces are pushed out too


def test_refine_without_pool(synth_lib):
    from facesort.library import FindResult
    lib, ref, *_ = synth_lib
    res = lib.find_person(ref, FindOptions(**NO_SCAN))
    bare = FindResult(reference=ref, matches=list(res.matches), searched_photos=res.searched_photos)
    r2 = lib.refine_find(bare, [res.possible[0].face_id], [res.sure[0].face_id])
    assert res.sure[0].photo_id not in _by_photo(r2)
    assert _by_photo(r2)[res.possible[0].photo_id].sure


def test_reference_from_person_and_rejections(synth_lib):
    lib, ref, info, (a, b, c), _src = synth_lib
    lib.recluster(0.55)
    pid = lib.db.conn.execute("SELECT person_id FROM faces WHERE photo_id=?", (info["a"][0],)).fetchone()[0]
    lib.rename_person(pid, "Ann")
    photos = lib.reference_from_person(pid, max_faces=5)
    assert 1 <= len(photos) <= 5
    assert all(p.status == "good" and len(p.faces) == 1 and p.chosen == 0 for p in photos)
    fids = [p.faces[0].face_id for p in photos]
    assert len(set(fids)) == len(fids)
    assert all(lib.db.get_face(f).person_id == pid for f in fids)
    r = lib.build_reference("Ann", photos)
    assert r.person_id == pid and sorted(r.face_ids) == sorted(fids)
    # a face the user said is "not Ann" is never a match, a locked one is always sure
    victim = info["a"][-1]
    vf = lib.db.conn.execute("SELECT id FROM faces WHERE photo_id=?", (victim,)).fetchone()[0]
    if lib.db.get_face(vf).person_id == pid:
        lib.remove_face(vf)
    else:
        lib.db.conn.execute("UPDATE faces SET rejected_person_id=? WHERE id=?", (pid, vf))
    far = info["a_far"][0]
    ff = lib.db.conn.execute("SELECT id FROM faces WHERE photo_id=?", (far,)).fetchone()[0]
    lib.assign_face(ff, pid)
    res = lib.find_person(r, FindOptions(**NO_SCAN))
    got = _by_photo(res)
    assert victim not in got
    assert got[far].sure
    assert lib.reference_from_person(999999) == []


# ---------------------------------------------------------------- export / save

def test_export_find(synth_lib, tmp_path):
    lib, ref, info, _ids, src = synth_lib
    # same file name in another folder -> " (2)"
    sub = src / "sub"
    sub.mkdir()
    dup = sub / "a0.jpg"
    dup.write_bytes(b"other data")
    rng = np.random.default_rng(5)
    add_photo_with_faces(lib.db, dup, sample_faces(_ids[0], 1, rng))
    os.utime(dup, (0, 946728000))   # 2000-01-01 12:00 UTC; no EXIF -> mtime
    lib.db.conn.execute("UPDATE photos SET mtime=? WHERE path=?", (946728000.0, str(dup)))
    lib.db.commit()
    res = lib.find_person(ref, FindOptions(**NO_SCAN))
    assert res.possible
    conf = res.possible[0]
    rejected = res.sure[0]
    removed = res.sure[1]
    out = tmp_path / "out"
    st = lib.export_find(res, FindExportOptions(output_dir=str(out), unchecked="subfolder"),
                         confirmed_face_ids=[conf.face_id], rejected_face_ids=[rejected.face_id],
                         removed_photo_ids=[removed.photo_id])
    main = sorted(f for f in os.listdir(out) if f.endswith(".jpg"))
    assert st["exported"] == len(res.sure) - 2 + 1 == len(main)
    assert st["check"] == len(res.possible) - 1 == len(os.listdir(out / "Check"))
    assert os.path.basename(rejected.path) not in main or rejected.path.endswith("a0.jpg")
    assert "a0.jpg" in main and "a0 (2).jpg" in main
    assert st["linked"] == st["exported"] + st["check"] and st["errors"] == 0
    assert os.stat(out / "a0.jpg").st_nlink >= 2
    assert (out / ".facesort-export").exists()
    assert str(out.resolve()) in lib.export_dirs()
    # idempotent
    st2 = lib.export_find(res, FindExportOptions(output_dir=str(out), unchecked="subfolder"),
                          confirmed_face_ids=[conf.face_id], rejected_face_ids=[rejected.face_id],
                          removed_photo_ids=[removed.photo_id])
    assert st2["skipped"] == st["exported"] + st["check"] and st2["linked"] == 0
    # by year, copy, skip unchecked
    out2 = tmp_path / "out2"
    st3 = lib.export_find(res, FindExportOptions(output_dir=str(out2), mode="copy", by_year=True))
    years = sorted(d for d in os.listdir(out2) if not d.startswith("."))
    assert "2000" in years and st3["check"] == 0 and st3["copied"] == st3["exported"] == len(res.sure)
    assert time.localtime(next(m for m in res.matches if m.path == str(dup)).taken).tm_year == 2000
    with pytest.raises(ValueError):
        lib.export_find(res, FindExportOptions(output_dir=""))


def test_save_find_as_person(synth_lib):
    lib, ref, info, _ids, _src = synth_lib
    lib.recluster(0.55)
    res = lib.find_person(ref, FindOptions(**NO_SCAN))
    conf = res.possible[0].face_id
    rej = res.sure[0].face_id
    pid = lib.save_find_as_person(res, "Ann", [conf], [rej])
    faces = {f.id: f for f in lib.person_faces(pid, limit=1000)}
    expect = {m.face_id for m in res.sure if m.face_id != rej} | {conf}
    assert set(faces) == expect and all(f.locked for f in faces.values())
    assert lib.person(pid).name == "Ann"
    assert lib.db.conn.execute("SELECT rejected_person_id FROM faces WHERE id=?", (rej,)).fetchone()[0] == pid
    cen = lib.db.conn.execute("SELECT centroid FROM people WHERE id=?", (pid,)).fetchone()[0]
    assert cen is not None
    # same name again -> same person; the rejected face stays out
    pid2 = lib.save_find_as_person(res, "Ann", [conf, rej], [])
    assert pid2 == pid
    assert lib.db.get_face(rej).person_id == pid    # newest answer (confirmed) wins
    pid3 = lib.save_find_as_person(lib.refine_find(res, [], [rej]), "Ann")
    assert pid3 == pid and lib.db.get_face(rej).person_id is None
    # recluster keeps them (locked)
    lib.recluster(0.55)
    assert {f.id for f in lib.person_faces(pid, limit=1000)} >= expect - {rej}
    with pytest.raises(ValueError):
        lib.save_find_as_person(res, "  ")


def test_saved_pass_speed(tmp_path):
    """The stored-face pass is a streamed matmul: 100k faces well under a few seconds."""
    from facesort.db import Database
    db = Database(tmp_path / "big" / "facesort.db")
    rng = np.random.default_rng(0)
    n = 100_000
    db.conn.executemany("INSERT INTO photos(id,path,size,mtime,status,face_count) VALUES(?,?,1,1,'done',1)",
                        [(i + 1, f"/x/{i}.jpg") for i in range(n)])
    e = unit(rng.normal(size=(n, 512)))
    db.conn.executemany("INSERT INTO faces(photo_id,x1,y1,x2,y2,score,embedding) VALUES(?,0,0,100,100,.9,?)",
                        [(i + 1, e[i].tobytes()) for i in range(n)])
    db.commit()
    lib = Library(tmp_path / "x", db)
    ref = ReferenceSet("r", np.vstack([e[5], unit(e[5] + 0.02 * rng.normal(size=512))]), np.ones(2, np.float32))
    t = time.monotonic()
    res = lib.find_person(ref, FindOptions(**NO_SCAN))
    dt = time.monotonic() - t
    db.close()
    assert [m.face_id for m in res.sure] == [6]
    assert dt < 5.0
