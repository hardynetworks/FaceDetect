"""Duplicate finder level "similar" (image-embedding model).

Runs with a tiny ONNX stand-in that has the DINOv2 interface (pixel_values ->
last_hidden_state + pooler_output). The real model is tested only when
FACESORT_SIMILAR_MODEL points at a downloaded dinov2-small model.onnx."""
import os
import time
from pathlib import Path

import numpy as np
import pytest

from dupes_helpers import build_tiny_dinov2, have_photos, make_variants

from facesort.duplicates import DuplicateFinder, DupOptions

onnx = pytest.importorskip("onnx")
needs_photos = pytest.mark.skipif(not have_photos(), reason="test photos not available")


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    monkeypatch.setenv("FACESORT_HOME", str(h))
    return h


@pytest.fixture
def tiny_model(tmp_path, home):
    from facesort.engine import imgembed
    p = build_tiny_dinov2(tmp_path / "tiny" / "model.onnx")
    imgembed.install_model_file(p, "dinov2-small")
    yield p
    imgembed._Embedders.clear()


def _group_of(res, path):
    for g in res.groups:
        if any(p.path == str(path) for p in g.photos):
            return g
    return None


def _names(g):
    return {Path(p.path).name for p in g.photos}


def test_model_ready_and_download_with_fallback(tmp_path, home, monkeypatch):
    from facesort.engine import imgembed
    assert not DuplicateFinder.model_ready()
    src = build_tiny_dinov2(tmp_path / "srv" / "model.onnx")
    bad = tmp_path / "srv" / "missing.onnx"
    junk = tmp_path / "srv" / "junk.onnx"
    junk.write_bytes(b"not an onnx file")
    monkeypatch.setattr(imgembed, "SIMILAR_MODEL_URLS",
                        [("dinov2-small", bad.as_uri()), ("dinov2-small", junk.as_uri()),
                         ("dinov2-small", src.as_uri())])
    events = []
    DuplicateFinder.download_model(events.append)
    assert DuplicateFinder.model_ready()
    assert imgembed.model_name() == "dinov2-small"
    assert events[-1].stage == "done"
    assert not list(imgembed.model_dir().glob("*.part"))
    imgembed._Embedders.clear()


def test_download_all_mirrors_fail(tmp_path, home, monkeypatch):
    from facesort.engine import imgembed
    monkeypatch.setattr(imgembed, "SIMILAR_MODEL_URLS", [("dinov2-small", (tmp_path / "nope").as_uri())])
    with pytest.raises(RuntimeError, match="Could not download"):
        DuplicateFinder.download_model()
    assert not DuplicateFinder.model_ready()


def test_embedder_reads_names_from_session(tiny_model):
    from facesort.engine import imgembed
    e = imgembed.get_embedder("cpu")
    assert e.input_name == "pixel_values" and e.output_name == "pooler_output"
    assert e.input_hw == (224, 224) and e.dim == 384
    from PIL import Image
    blob = e.prepare(Image.new("RGB", (640, 480), (10, 120, 200)))
    assert blob.shape == (3, 224, 224) and blob.dtype == np.float32
    out = e.embed([blob, blob, blob])
    assert out.shape == (3, 384)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)


def test_preprocess_dinov2():
    from PIL import Image
    from facesort.engine.imgembed import MODEL_SPECS, preprocess
    im = Image.new("RGB", (800, 400), (255, 0, 0))
    a = preprocess(im, MODEL_SPECS["dinov2-small"])
    assert a.shape == (3, 224, 224)
    assert np.allclose(a[0], (1 - 0.485) / 0.229, atol=1e-3) and np.allclose(a[2], (0 - 0.406) / 0.225, atol=1e-3)


@needs_photos
def test_similar_scan_groups_retakes(tmp_path, tiny_model):
    d = tmp_path / "photos"
    v = make_variants(d)
    f = DuplicateFinder(d)
    events = []
    res = f.scan(DupOptions(level="similar", sensitivity=0.5, time_window_s=120), progress=events.append)
    stages = {e.stage for e in events}
    assert {"discover", "hash", "group", "done"} <= stages
    g = _group_of(res, v["orig"])
    # the cropped + brightened shot is not a near duplicate at 0.5, but is similar
    assert "cropbright.jpg" in _names(g)
    assert g.kind == "similar"
    by = {Path(p.path).name: p for p in g.photos}
    assert by["cropbright.jpg"].kind == "similar" and by["half.jpg"].kind == "near"
    assert by["orig - Copy.jpg"].kind == "exact"
    assert g.keeper.path == str(v["orig"])
    for u in ("biden", "obama", "alex-lacamoire", "lin-manuel-miranda", "t1", "obama2"):
        assert _group_of(res, v[u]) is None, u
    # embeddings are cached
    again = f.scan(DupOptions(level="similar", sensitivity=0.5, time_window_s=120))
    assert again.computed == 0
    # files hashed at level near earlier only need the embedding pass
    d2 = tmp_path / "photos2"
    make_variants(d2)
    f2 = DuplicateFinder(d2)
    assert f2.scan(DupOptions(level="near")).computed == 14
    ev2 = []
    r2 = f2.scan(DupOptions(level="similar"), progress=ev2.append)
    assert r2.computed == 14 and "embed" in {e.stage for e in ev2}


@needs_photos
def test_similar_time_window(tmp_path, tiny_model):
    d = tmp_path / "photos"
    v = make_variants(d)
    old = time.time() - 3 * 3600
    os.utime(v["cropbright"], (old, old))         # no EXIF time: mtime is used
    f = DuplicateFinder(d)
    res = f.scan(DupOptions(level="similar", time_window_s=120))
    assert "cropbright.jpg" not in _names(_group_of(res, v["orig"]))
    anytime = f.regroup(res, 0.5, None)
    assert "cropbright.jpg" in _names(_group_of(anytime, v["orig"]))
    assert _names(_group_of(f.regroup(anytime, 0.5, 120), v["orig"])) == _names(_group_of(res, v["orig"]))


@needs_photos
def test_similar_scan_requires_model(tmp_path, home):
    d = tmp_path / "photos"
    make_variants(d)
    with pytest.raises(RuntimeError, match="not installed"):
        DuplicateFinder(d).scan(DupOptions(level="similar"))


REAL = os.environ.get("FACESORT_SIMILAR_MODEL", "")


@needs_photos
@pytest.mark.skipif(not (REAL and Path(REAL).is_file()), reason="set FACESORT_SIMILAR_MODEL to a dinov2-small onnx")
def test_real_dinov2_model(tmp_path, home):
    from facesort.engine import imgembed
    imgembed.install_model_file(REAL, "dinov2-small")
    e = imgembed.get_embedder("auto")
    assert e.dim == 384
    d = tmp_path / "photos"
    v = make_variants(d)
    res = DuplicateFinder(d).scan(DupOptions(level="similar", time_window_s=None))
    g = _group_of(res, v["orig"])
    assert "cropbright.jpg" in _names(g)
    for u in ("biden", "alex-lacamoire", "lin-manuel-miranda", "t1"):
        assert _group_of(res, v[u]) is None or _group_of(res, v[u]) is not g, u
    imgembed._Embedders.clear()
