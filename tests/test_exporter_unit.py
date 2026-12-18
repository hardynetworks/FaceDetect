"""Fast exporter tests with a synthetic database and dummy files (no models)."""
import os

import numpy as np

from conftest import add_photo_with_faces, make_identities, sample_faces
from facesort.engine.exporter import folder_for, safe_folder_name
from facesort.library import ExportOptions, Library


def test_safe_names():
    assert safe_folder_name('Bob: "the" <builder>?') == "Bob the builder"
    assert safe_folder_name("con") == "_con"
    assert safe_folder_name("COM1.txt") == "_COM1.txt"
    assert safe_folder_name("Anne... ") == "Anne"
    assert safe_folder_name("  ") == "Unnamed"
    assert safe_folder_name("Zoë 李") == "Zoë 李"
    assert folder_for(7, None) == "Unnamed_007"


def _setup(tmp_path, synth_db):
    rng = np.random.default_rng(0)
    src = tmp_path / "photos"
    (src / "x").mkdir(parents=True)
    (src / "y").mkdir(parents=True)
    a, b = make_identities(2, rng)
    paths = []
    for i, (folder, ident) in enumerate([("x", a), ("y", a), ("x", b), ("y", b)]):
        p = src / folder / "IMG_0001.jpg"  # same name in two folders
        if p.exists():
            p = src / folder / f"IMG_{i}.jpg"
        p.write_bytes(b"jpegdata" * (i + 1))
        add_photo_with_faces(synth_db, p, sample_faces(ident, 1, rng))
        paths.append(p)
    group = src / "x" / "group.jpg"
    group.write_bytes(b"group")
    add_photo_with_faces(synth_db, group, np.stack([sample_faces(a, 1, rng)[0], sample_faces(b, 1, rng)[0]]))
    noface = src / "y" / "landscape.jpg"
    noface.write_bytes(b"tree")
    pid, _ = synth_db.upsert_photo(str(noface), 4, 1.0)
    synth_db.mark_photo(pid, "done")
    synth_db.commit()
    lib = Library(src, synth_db)
    lib.recluster(0.55)
    return lib, src


def test_export_hardlinks_collisions_idempotent(tmp_path, synth_db):
    lib, src = _setup(tmp_path, synth_db)
    people = lib.people()
    assert len(people) == 2
    lib.rename_person(people[0].id, "Ann/Lee")
    out = tmp_path / "out"
    res = lib.export(ExportOptions(output_dir=str(out)))
    assert res["AnnLee"] == 3 and res[f"Unnamed_{people[1].id:03d}"] == 3 and res["_No_Face"] == 1
    names = sorted(os.listdir(out / "AnnLee"))
    assert "IMG_0001.jpg" in names and "IMG_0001 (2).jpg" in names and "group.jpg" in names
    f = out / "AnnLee" / "group.jpg"
    assert os.stat(f).st_nlink >= 2
    assert lib.last_export_stats["linked"] == 7
    # idempotent
    res2 = lib.export(ExportOptions(output_dir=str(out)))
    assert res2 == res
    assert lib.last_export_stats["linked"] == 0 and lib.last_export_stats["skipped"] == 7
    assert sorted(os.listdir(out / "AnnLee")) == names
    # originals untouched
    assert (src / "x" / "IMG_0001.jpg").read_bytes() == b"jpegdata"
    # export dir remembered so scans skip it
    assert str(out.resolve()) in lib.export_dirs()


def test_export_options(tmp_path, synth_db):
    lib, _ = _setup(tmp_path, synth_db)
    p0 = lib.people()[0]
    lib.rename_person(p0.id, "Ann")
    out = tmp_path / "out2"
    res = lib.export(ExportOptions(output_dir=str(out), mode="copy", include_unnamed=False,
                                   include_no_face=False, group_photos_in_each=False, write_xmp=True))
    assert set(res) == {"Ann"}
    assert lib.last_export_stats["copied"] == res["Ann"]
    xmps = [p for p in (tmp_path / "photos").rglob("*.xmp")]
    assert xmps and all("Ann" in p.read_text(encoding="utf-8") for p in xmps)
    # a foreign sidecar is never overwritten
    xmps[0].write_text("<x:xmpmeta something else/>")
    lib.export(ExportOptions(output_dir=str(out), mode="copy", write_xmp=True))
    assert xmps[0].read_text() == "<x:xmpmeta something else/>"
    assert lib.last_export_stats["xmp_skipped"] >= 1


def test_shortcut_mode(tmp_path, synth_db):
    lib, _ = _setup(tmp_path, synth_db)
    out = tmp_path / "out3"
    res = lib.export(ExportOptions(output_dir=str(out), mode="shortcut"))
    st = lib.last_export_stats
    assert st["linked"] + st["copied"] == sum(res.values())
