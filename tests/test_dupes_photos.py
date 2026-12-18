"""Duplicate finder on real photos with variants derived by Pillow (exact / near levels,
cache, actions and undo, thumbnails, CLI)."""
import csv
import io
import os
import shutil
from pathlib import Path

import pytest
from PIL import Image

from dupes_helpers import have_photos, make_variants

from facesort.duplicates import DupAction, DuplicateFinder, DupOptions
from facesort.library import CancelToken

pytestmark = pytest.mark.skipif(not have_photos(), reason="test photos not available")


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    monkeypatch.setenv("FACESORT_HOME", str(h))
    return h


@pytest.fixture
def folder(tmp_path, home):
    d = tmp_path / "photos"
    v = make_variants(d)
    return d, v


def _group_of(res, path):
    path = str(path)
    for g in res.groups:
        if any(p.path == path for p in g.photos):
            return g
    return None


def _names(g):
    return {Path(p.path).name for p in g.photos}


def test_exact_level(folder):
    d, v = folder
    res = DuplicateFinder(d).scan(DupOptions(level="exact"))
    assert res.scanned == 14                    # the 16x16 icon is below min_file_bytes
    assert len(res.groups) == 1
    g = res.groups[0]
    assert g.kind == "exact"
    assert _names(g) == {"orig.jpg", "orig - Copy.jpg"}
    assert g.keeper.path == str(v["orig"])
    assert "original name" in g.keeper.reasons
    assert g.keeper.width == 1126 and g.keeper.height == 661   # read from the header
    assert g.reclaimable_bytes == v["orig"].stat().st_size
    assert all(p.similarity == 1.0 and p.kind == "exact" for p in g.photos)


def test_near_level_groups_variants(folder):
    d, v = folder
    events = []
    res = DuplicateFinder(d).scan(DupOptions(level="near"), progress=events.append)
    stages = [e.stage for e in events]
    assert stages[0] == "discover" and stages[-1] == "done" and "hash" in stages and "group" in stages
    assert "embed" not in stages
    g = _group_of(res, v["orig"])
    assert g is not None and g.kind == "near"
    assert _names(g) >= {"orig.jpg", "orig - Copy.jpg", "half.jpg", "q60.jpg", "rot90.jpg", "rot_exif.jpg",
                         "mirror.jpg"}
    # unrelated photos stay out
    for u in ("biden", "obama", "alex-lacamoire", "lin-manuel-miranda", "t1", "obama2"):
        assert _group_of(res, v[u]) is None, u
    # one keeper: the original, not the resized or low-quality copy
    assert sum(p.keep for p in g.photos) == 1
    assert g.keeper.path == str(v["orig"])
    assert g.photos[0].keep
    by = {Path(p.path).name: p for p in g.photos}
    assert by["orig - Copy.jpg"].kind == "exact"
    assert by["half.jpg"].kind == "near" and by["q60.jpg"].kind == "near"
    assert by["half.jpg"].width == 563 and by["rot90.jpg"].width == 661
    assert by["rot_exif.jpg"].width == 1126            # EXIF orientation applied
    assert by["half.jpg"].score < g.keeper.score and by["q60.jpg"].score < g.keeper.score
    assert all(0.0 <= p.similarity <= 1.0 for p in g.photos)
    assert g.reclaimable_bytes == sum(p.size for p in g.photos if not p.keep)
    assert res.reclaimable_bytes == sum(x.reclaimable_bytes for x in res.groups)


def test_rotation_matching(folder):
    d, v = folder
    # rotated / mirrored copies match only through the rotated hashes
    os.remove(v["bytecopy"])
    for k in ("half", "q60", "rot_exif", "cropbright"):
        os.remove(v[k])
    res = DuplicateFinder(d).scan(DupOptions(level="near", sensitivity=0.0))
    g = _group_of(res, v["orig"])
    assert g is not None and _names(g) == {"orig.jpg", "rot90.jpg", "mirror.jpg"}


def test_keeper_when_original_missing(folder):
    d, v = folder
    os.remove(v["orig"])
    os.remove(v["bytecopy"])
    res = DuplicateFinder(d).scan(DupOptions(level="near"))
    g = _group_of(res, v["q60"])
    # full-size copies beat the half-size one
    assert Path(g.keeper.path).name != "half.jpg"
    assert g.keeper.width * g.keeper.height == max(p.width * p.height for p in g.photos)


def test_sensitivity_changes_grouping(folder):
    d, v = folder
    f = DuplicateFinder(d)
    strict = f.scan(DupOptions(level="near", sensitivity=0.0))
    assert "cropbright.jpg" not in _names(_group_of(strict, v["orig"]))
    loose = f.scan(DupOptions(level="near", sensitivity=1.0))
    assert "cropbright.jpg" in _names(_group_of(loose, v["orig"]))
    assert loose.computed == 0
    # regroup from the cached data gives the same answer without reading files
    again = f.regroup(strict, 1.0, None)
    assert {g.keeper.path: _names(g) for g in again.groups} == {g.keeper.path: _names(g) for g in loose.groups}
    assert again.options.sensitivity == 1.0 and strict.options.sensitivity == 0.0
    back = f.regroup(again, 0.0, None)
    assert [(_names(g)) for g in back.groups] == [(_names(g)) for g in strict.groups]


def test_rescan_uses_cache(folder, home):
    d, v = folder
    f = DuplicateFinder(d)
    r1 = f.scan(DupOptions(level="near"))
    assert r1.computed == 14
    assert (home / "duplicates" / "cache.db").is_file()
    r2 = f.scan(DupOptions(level="near"))
    assert r2.computed == 0
    assert [_names(g) for g in r2.groups] == [_names(g) for g in r1.groups]
    # a changed file is read again, the rest is not
    Image.open(v["t1"]).convert("RGB").save(v["t1"], quality=70)
    r3 = f.scan(DupOptions(level="near"))
    assert r3.computed == 1
    # a new byte copy only needs its sha1 + the sha1 of its twin... and hashing itself
    shutil.copyfile(v["biden"], d / "biden_copy.jpg")
    r4 = f.scan(DupOptions(level="near"))
    assert r4.computed == 2
    g = _group_of(r4, v["biden"])
    assert _names(g) == {"biden.jpg", "biden_copy.jpg"} and g.kind == "exact"
    assert g.keeper.path == str(v["biden"])
    # a deleted file is forgotten
    os.remove(d / "biden_copy.jpg")
    r5 = f.scan(DupOptions(level="near"))
    assert _group_of(r5, v["biden"]) is None and r5.computed == 0


def test_skips_export_folders_and_skip_dirs(folder):
    d, v = folder
    exp = d / "export"
    exp.mkdir()
    (exp / ".facesort-export").write_text("x")
    shutil.copyfile(v["orig"], exp / "orig.jpg")
    other = d / "other"
    other.mkdir()
    shutil.copyfile(v["orig"], other / "orig.jpg")
    res = DuplicateFinder(d).scan(DupOptions(level="exact", skip_dirs=[str(other)]))
    assert _names(res.groups[0]) == {"orig.jpg", "orig - Copy.jpg"}
    rel = {os.path.relpath(p.path, d).split(os.sep)[0] for p in res.groups[0].photos}
    assert rel == {"orig.jpg", "sub"}
    top = DuplicateFinder(d).scan(DupOptions(level="exact", include_subfolders=False))
    assert top.groups == [] and top.scanned == 13


def test_cancelled_scan(folder):
    d, _v = folder
    c = CancelToken()
    c.cancel()
    res = DuplicateFinder(d).scan(DupOptions(level="near"), cancel=c)
    assert res.cancelled


def test_cancel_during_hash_returns_partial(folder):
    d, v = folder
    c = CancelToken()

    def prog(p):
        if p.stage == "hash" and p.done >= 1:
            c.cancel()
    res = DuplicateFinder(d).scan(DupOptions(level="near"), progress=prog, cancel=c)
    assert res.cancelled and 1 <= res.computed < 14
    assert isinstance(res.groups, list)
    # the next scan picks up where it stopped
    res2 = DuplicateFinder(d).scan(DupOptions(level="near"))
    assert not res2.cancelled and res2.computed == 14 - res.computed


def test_act_move_and_undo_roundtrip(folder, tmp_path, home):
    d, v = folder
    f = DuplicateFinder(d)
    res = f.scan(DupOptions(level="near"))
    g = _group_of(res, v["orig"])
    extras = [p.path for p in g.photos if not p.keep]
    sizes = {p: os.path.getsize(p) for p in extras}
    review = tmp_path / "review"
    events = []
    st = f.act(DupAction(mode="move", move_to=str(review), paths=extras), progress=events.append)
    assert st["done"] == len(extras) and st["errors"] == 0 and st["bytes"] == sum(sizes.values())
    assert events and events[-1].stage in ("act", "done")
    for p in extras:
        assert not os.path.exists(p)
        assert (review / os.path.relpath(p, d)).is_file()
    assert (review / "sub" / "orig - Copy.jpg").is_file()        # relative structure kept
    assert (review / ".facesort-export").is_file()               # later scans skip it
    log = Path(f.last_log_path)
    assert log.parent == home / "duplicates" / "actions" and log.suffix == ".csv"
    rows = list(csv.DictReader(log.open(encoding="utf-8")))
    assert len(rows) == len(extras) and all(r["status"] == "ok" and r["mode"] == "move" for r in rows)
    # a file that reappeared at its original place is not overwritten
    keep_back = extras[0]
    Path(keep_back).write_bytes(b"new file")
    u = DuplicateFinder.undo(str(log))
    assert u["restored"] == len(extras) - 1 and u["errors"] == 0 and u["skipped"] == 1
    assert Path(keep_back).read_bytes() == b"new file"
    for p in extras[1:]:
        assert os.path.getsize(p) == sizes[p]
    # undoing twice does nothing more
    u2 = DuplicateFinder.undo(str(log))
    assert u2["restored"] == 0


def test_act_refuses_paths_outside_root(folder, tmp_path):
    d, v = folder
    outside = tmp_path / "outside.jpg"
    shutil.copyfile(v["orig"], outside)
    sneaky = str(d / ".." / "outside.jpg")
    calls = []
    import send2trash
    orig = send2trash.send2trash
    send2trash.send2trash = calls.append
    try:
        f = DuplicateFinder(d)
        st = f.act(DupAction(mode="recycle", paths=[str(outside), sneaky, str(d), str(v["q60"])]))
    finally:
        send2trash.send2trash = orig
    assert st["errors"] == 3 and st["refused"] == 3 and st["done"] == 1
    assert calls == [str(v["q60"])]
    assert outside.is_file()
    rows = list(csv.DictReader(open(f.last_log_path, encoding="utf-8")))
    assert [r["status"] for r in rows] == ["refused", "refused", "refused", "ok"]
    with pytest.raises(ValueError):
        f.act(DupAction(mode="move", move_to=str(d), paths=[str(v["q60"])]))


def test_act_recycle_uses_send2trash(folder, monkeypatch):
    d, v = folder
    import send2trash
    calls = []

    def fake(p):
        calls.append(p)
        os.remove(p)
    monkeypatch.setattr(send2trash, "send2trash", fake)
    f = DuplicateFinder(d)
    paths = [str(v["half"]), str(v["q60"]), str(d / "missing.jpg")]
    size = os.path.getsize(v["half"]) + os.path.getsize(v["q60"])
    st = f.act(DupAction(mode="recycle", paths=paths))
    assert calls == paths[:2]
    assert st == {"done": 2, "errors": 1, "bytes": size, "refused": 0}
    u = DuplicateFinder.undo(f.last_log_path)
    assert u["restored"] == 0 and u["recycled"] == 2 and "Recycle Bin" in u["note"]


def test_thumbnail(folder, home):
    d, v = folder
    f = DuplicateFinder(d)
    data = f.thumbnail(str(v["rot_exif"]), 128)
    im = Image.open(io.BytesIO(data))
    assert im.format == "JPEG" and max(im.size) == 128 and im.size[0] > im.size[1]   # upright
    assert f.thumbnail(str(v["rot_exif"]), 128) == data
    assert any((home / "duplicates" / "thumbs").rglob("*.jpg"))


def test_cli_dupes(folder, tmp_path, capsys):
    from facesort.cli import main
    d, v = folder
    assert main(["dupes", str(d)]) == 0
    out = capsys.readouterr().out
    assert "#1 near" in out and "keep   " + str(v["orig"]) in out and "reclaimable" in out
    assert v["half"].is_file()                   # default only prints
    review = tmp_path / "rev"
    assert main(["dupes", str(d), "--level", "exact", "--move-to", str(review), "--dry-run"]) == 0
    assert "Dry run" in capsys.readouterr().out and not review.exists()
    assert main(["dupes", str(d), "--level", "exact", "--move-to", str(review)]) == 0
    assert (review / "sub" / "orig - Copy.jpg").is_file() and not v["bytecopy"].exists()
