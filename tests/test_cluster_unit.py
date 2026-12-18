"""Fast clustering tests on synthetic embeddings (no models needed)."""
import numpy as np
import pytest

from conftest import add_photo_with_faces, make_identities, sample_faces, unit
from facesort.engine import cluster
from facesort.library import Library


def _fill(db, tmp_path, rng, k=3, per=6, noise=3):
    centers = make_identities(k, rng)
    truth = {}
    n = 0
    for i in range(k):
        for e in sample_faces(centers[i], per, rng):
            pid = add_photo_with_faces(db, tmp_path / f"p{n}.jpg", [e])
            truth[pid] = i
            n += 1
    for e in unit(rng.normal(size=(noise, 512))):
        pid = add_photo_with_faces(db, tmp_path / f"p{n}.jpg", [e])
        truth[pid] = -1
        n += 1
    db.commit()
    return centers, truth


def _groups(db):
    out = {}
    for fid, photo_id, person_id in db.conn.execute("SELECT id, photo_id, person_id FROM faces"):
        out.setdefault(person_id, set()).add(photo_id)
    return out


def test_params_mapping_monotone():
    lo, mid, hi = cluster.params_for(0), cluster.params_for(0.55), cluster.params_for(1)
    assert lo.match_threshold < mid.match_threshold < hi.match_threshold
    assert abs(mid.match_threshold - 0.4875) < 1e-6
    assert lo.min_cluster_size >= hi.min_cluster_size


def test_clusters_are_pure(synth_db, tmp_path):
    rng = np.random.default_rng(1)
    _, truth = _fill(synth_db, tmp_path, rng)
    cluster.recluster(synth_db, 0.55)
    groups = _groups(synth_db)
    people = [g for p, g in groups.items() if p is not None]
    assert len(people) == 3
    for g in people:
        assert len({truth[p] for p in g}) == 1
        assert len(g) == 6
    assert all(truth[p] == -1 for p in groups.get(None, ()))


def test_named_people_and_stable_ids(synth_db, tmp_path):
    rng = np.random.default_rng(2)
    centers, truth = _fill(synth_db, tmp_path, rng)
    cluster.recluster(synth_db, 0.55)
    ids_before = sorted(p.id for p in synth_db.list_people())
    cluster.recluster(synth_db, 0.55)
    assert sorted(p.id for p in synth_db.list_people()) == ids_before  # stable ids

    lib = Library(tmp_path, synth_db)
    pid = ids_before[0]
    lib.rename_person(pid, "Alice")
    ident = truth[next(iter(_groups(synth_db)[pid]))]
    # a new photo of Alice arrives (single face -> could not form a cluster alone)
    new_photo = add_photo_with_faces(synth_db, tmp_path / "new.jpg", sample_faces(centers[ident], 1, rng))
    synth_db.commit()
    cluster.recluster(synth_db, 0.55)
    assert new_photo in _groups(synth_db)[pid]
    assert lib.person(pid).name == "Alice"


def test_rejected_face_never_returns(synth_db, tmp_path):
    rng = np.random.default_rng(3)
    _fill(synth_db, tmp_path, rng)
    cluster.recluster(synth_db, 0.55)
    lib = Library(tmp_path, synth_db)
    pid = lib.people()[0].id
    lib.rename_person(pid, "Bob")
    face = lib.person_faces(pid)[0]
    lib.remove_face(face.id)
    for s in (0.0, 0.55, 1.0):
        lib.recluster(s)
        assert synth_db.get_face(face.id).person_id != pid


def test_one_face_per_photo(synth_db, tmp_path):
    rng = np.random.default_rng(4)
    c = make_identities(1, rng)[0]
    for i in range(4):
        add_photo_with_faces(synth_db, tmp_path / f"a{i}.jpg", sample_faces(c, 1, rng))
    # a photo with two faces that both look like the same person (e.g. a mirror)
    two = add_photo_with_faces(synth_db, tmp_path / "two.jpg", sample_faces(c, 2, rng))
    synth_db.commit()
    cluster.recluster(synth_db, 0.55)
    rows = synth_db.conn.execute("SELECT person_id FROM faces WHERE photo_id=?", (two,)).fetchall()
    assigned = [r[0] for r in rows if r[0] is not None]
    assert len(assigned) == len(set(assigned))


def test_large_path_sampling(monkeypatch):
    rng = np.random.default_rng(5)
    monkeypatch.setattr(cluster, "FULL_DIM_MAX", 100)
    monkeypatch.setattr(cluster, "SAMPLE_MAX", 300)
    centers = make_identities(40, rng)
    lab = np.repeat(np.arange(40), 20)
    x = np.concatenate([sample_faces(centers[i], 20, rng, sigma=0.8) for i in range(40)])
    out = cluster.cluster_embeddings(x, cluster.params_for(0.55))
    assert (out >= 0).mean() > 0.8
    # purity: each found cluster maps to one identity
    for c in np.unique(out[out >= 0]):
        assert len(np.unique(lab[out == c])) == 1


def test_merge_suggestions_and_edits(synth_db, tmp_path):
    rng = np.random.default_rng(6)
    _fill(synth_db, tmp_path, rng, k=2, per=5, noise=0)
    cluster.recluster(synth_db, 0.55)
    lib = Library(tmp_path, synth_db)
    a, b = [p.id for p in lib.people()]
    # split person a into two halves: they must be suggested for merging
    fa = [f.id for f in lib.person_faces(a)]
    new = lib.split_person(a, fa[:2])
    assert lib.person(new).face_count == 2 and lib.person(a).face_count == 3
    sugg = lib.merge_suggestions()
    assert sugg and {sugg[0].person_a, sugg[0].person_b} == {a, new}
    assert lib.merge_suggestions(person_id=b) == [] or all(b in (s.person_a, s.person_b)
                                                           for s in lib.merge_suggestions(person_id=b))
    lib.rename_person(new, "Carol")
    lib.merge_people(a, new)
    assert lib.person(new) is None
    assert lib.person(a).name == "Carol" and lib.person(a).face_count == 5
    assert all(f.locked for f in lib.person_faces(a) if f.id in fa[:2])
    # assign a face of b to a, then hide b
    fb = lib.person_faces(b)[0].id
    lib.assign_face(fb, a)
    assert synth_db.get_face(fb).person_id == a and synth_db.get_face(fb).locked
    lib.hide_person(b)
    assert b not in [p.id for p in lib.people()]
    assert b in [p.id for p in lib.people(include_hidden=True)]
    assert lib.person_cover_face(a) in [f.id for f in lib.person_faces(a)]
    st = lib.stats()
    assert st["faces"] == 10 and st["named"] == 1
    lib.recluster(0.55)  # edits survive a recluster
    assert lib.person(a).name == "Carol" and synth_db.get_face(fb).person_id == a


def test_empty_db(synth_db, tmp_path):
    cluster.recluster(synth_db, 0.55)
    assert Library(tmp_path, synth_db).merge_suggestions() == []


def test_single_person_library(synth_db, tmp_path):
    rng = np.random.default_rng(7)
    _fill(synth_db, tmp_path, rng, k=1, per=5, noise=2)
    cluster.recluster(synth_db, 0.55)
    people = synth_db.list_people()
    assert len(people) == 1 and people[0].face_count == 5
