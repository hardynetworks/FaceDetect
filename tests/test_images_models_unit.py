"""Image loading, discovery and model-pack download (no real models needed)."""
import io
import os
import zipfile

import numpy as np
import pytest
from PIL import Image

from facesort.engine import images, pipeline


def _jpeg(path, size=(400, 200), orientation=None):
    im = Image.new("RGB", size, (200, 10, 10))
    im.paste((10, 200, 10), (0, 0, size[0] // 2, size[1]))  # left half green
    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    im.save(path, "JPEG", exif=exif.tobytes())


def test_exif_rotation_and_unicode_path(tmp_path):
    p = tmp_path / "Ünïcødé 照片" / "rot.jpg"
    p.parent.mkdir()
    _jpeg(p, orientation=6)  # rotate 90 CW when displayed
    arr, scale, w, h = images.load_image(p)
    assert arr.shape == (400, 200, 3) and (w, h) == (200, 400) and scale == 1.0
    assert arr[5, 100, 1] > 150  # green (old left half) is now on top
    small, scale, w, h = images.load_image(p, max_side=100)
    assert max(small.shape[:2]) <= 100 and (w, h) == (200, 400)
    assert abs(scale - small.shape[1] / 200) < 1e-6


def test_png_alpha_and_16bit(tmp_path):
    p = tmp_path / "a.png"
    Image.new("RGBA", (50, 40), (0, 0, 0, 0)).save(p)
    arr, *_ = images.load_image(p)
    assert arr.shape == (40, 50, 3) and arr.dtype == np.uint8
    p16 = tmp_path / "b.tif"
    Image.fromarray(np.full((30, 20), 40000, np.uint16)).save(p16)
    arr, *_ = images.load_image(p16)
    assert arr.shape == (30, 20, 3)


def test_heif_if_supported(tmp_path):
    pillow_heif = pytest.importorskip("pillow_heif")
    p = tmp_path / "x.heic"
    try:
        Image.new("RGB", (64, 48), (1, 2, 3)).save(p, format="HEIF")
    except Exception:
        pytest.skip("no HEIF encoder")
    arr, _, w, h = images.load_image(p)
    assert arr.shape == (48, 64, 3) and (w, h) == (64, 48)


def test_thumbnails_and_cache(tmp_path):
    p = tmp_path / "t.jpg"
    _jpeg(p, size=(800, 600))
    b = images.make_face_thumbnail(str(p), (100, 100, 200, 220), 800, 600, 96)
    assert Image.open(io.BytesIO(b)).size == (96, 96)
    cache = images.ThumbCache(tmp_path / "thumbs")
    calls = []
    for _ in range(2):
        out = cache.get_or_make("p", 5, 64, lambda: calls.append(1) or images.make_photo_thumbnail(str(p), 64))
    assert len(calls) == 1 and max(Image.open(io.BytesIO(out)).size) == 64


def test_discovery_skips(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "out").mkdir()
    (tmp_path / "marked").mkdir()
    (tmp_path / "marked" / pipeline.EXPORT_MARKER).write_text("x")
    for d in ["a", ".hidden", "out", "marked", "."]:
        _jpeg(tmp_path / d / "x.JPG")
    (tmp_path / "a" / "notes.txt").write_text("x")
    (tmp_path / "a" / "._x.jpg").write_bytes(b"appledouble")
    found = [f[0] for f in pipeline.iter_image_files(tmp_path, exclude=(str(tmp_path / "out"),))]
    assert sorted(os.path.relpath(f, tmp_path) for f in found) == sorted(["x.JPG", os.path.join("a", "x.JPG")])


def test_quick_hash_consistent(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(os.urandom(300_000))
    assert pipeline.quick_hash(p.read_bytes()) == pipeline.quick_hash_file(str(p))


@pytest.mark.parametrize("nested", [False, True])
def test_download_models_from_zip(tmp_path, monkeypatch, nested):
    monkeypatch.setenv("FACESORT_HOME", str(tmp_path / "home"))
    from facesort.engine import models
    z = tmp_path / "pack.zip"
    with zipfile.ZipFile(z, "w") as zf:
        pre = "buffalo_l/" if nested else ""
        zf.writestr(pre + "det_10g.onnx", b"det")
        zf.writestr(pre + "w600k_r50.onnx", b"rec")
        zf.writestr(pre + "genderage.onnx", b"x")
    monkeypatch.setitem(models.MODEL_URLS, "accurate", z.as_uri())
    assert not models.models_ready("accurate")
    events = []
    models.download_models("accurate", progress=events.append)
    assert models.models_ready("accurate")
    assert models.detector_path().parent == tmp_path / "home" / "models" / "buffalo_l"
    assert events[-1].stage == "done"
    assert not list((tmp_path / "home" / "models").glob("*.part"))


def test_download_cancel(tmp_path, monkeypatch):
    monkeypatch.setenv("FACESORT_HOME", str(tmp_path / "home"))
    from facesort.engine import models
    from facesort.library import CancelToken
    z = tmp_path / "pack.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("det_10g.onnx", b"det")
    monkeypatch.setitem(models.MODEL_URLS, "accurate", z.as_uri())
    c = CancelToken()
    c.cancel()
    with pytest.raises(models.DownloadCancelled):
        models.download_models("accurate", cancel=c)
    assert not models.models_ready("accurate")


def test_devices_and_runtime():
    from facesort.engine import runtime
    from facesort.library import Library
    devs = Library.available_devices()
    assert devs[0].key == "auto" and any(d.key == "cpu" for d in devs)
    assert runtime.resolve_device("cuda") in ("cuda", "cpu")
    assert runtime.resolve_device("cpu") == "cpu"


def test_recent_roots(tmp_path, monkeypatch):
    monkeypatch.setenv("FACESORT_HOME", str(tmp_path / "home"))
    from facesort.library import Library
    for r in ["r1", "r2", "r1"]:
        (tmp_path / r).mkdir(exist_ok=True)
        Library.open(tmp_path / r).close()
    assert Library.recent_roots() == [str((tmp_path / "r1").resolve()), str((tmp_path / "r2").resolve())]
    lib = Library.open(tmp_path / "r2")
    _jpeg(tmp_path / "r2" / "a.jpg")
    assert lib.count_images() == 1
    lib.close()


def test_cli_smoke(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FACESORT_HOME", str(tmp_path / "home"))
    from facesort.cli import main
    assert main(["devices"]) == 0
    assert "cpu" in capsys.readouterr().out
    (tmp_path / "r").mkdir()
    assert main(["people", str(tmp_path / "r")]) == 0
    assert main(["export", str(tmp_path / "r"), str(tmp_path / "o")]) == 0
