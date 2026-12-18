"""Model pack location and download (InsightFace buffalo_l / buffalo_s)."""
from __future__ import annotations

import os
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

from ..config import MODEL_PACK, MODEL_URLS, models_dir

# file names inside the packs
_DETECTORS = ("det_10g.onnx", "det_500m.onnx", "det_2.5g.onnx")
_RECOGNISERS = ("w600k_r50.onnx", "w600k_mbf.onnx")


class DownloadCancelled(Exception):
    pass


def pack_dir(quality: str = "accurate") -> Path:
    return models_dir() / MODEL_PACK[quality]


def _find(d: Path, names: tuple[str, ...], prefix: str) -> Optional[Path]:
    for n in names:
        if (d / n).is_file():
            return d / n
    if d.is_dir():
        cands = sorted(p for p in d.glob(prefix + "*.onnx"))
        if cands:
            return cands[0]
    return None


def detector_path(quality: str = "accurate") -> Optional[Path]:
    return _find(pack_dir(quality), _DETECTORS, "det_")


def recogniser_path(quality: str = "accurate") -> Optional[Path]:
    return _find(pack_dir(quality), _RECOGNISERS, "w600k")


def models_ready(quality: str = "accurate") -> bool:
    return detector_path(quality) is not None and recogniser_path(quality) is not None


def _normalise(pack: Path) -> None:
    """Zips unpack either flat or into <pack>/<pack>/ (or another single subfolder):
    move the onnx files up so they live directly in models_dir()/<pack>/."""
    if any(pack.glob("*.onnx")):
        return
    for f in list(pack.rglob("*.onnx")):
        dest = pack / f.name
        if not dest.exists():
            shutil.move(str(f), str(dest))
    for sub in list(pack.iterdir()):
        if sub.is_dir():
            shutil.rmtree(sub, ignore_errors=True)


def download_file(url: str, part: Path, progress=None, cancel=None, label: str = "") -> tuple[int, int]:
    """Stream `url` into the file `part` (overwritten). Reports Progress(stage="download",
    done/total in bytes). Raises DownloadCancelled (and deletes `part`) if cancelled.
    Returns (bytes downloaded, Content-Length or 0)."""
    from ..library import Progress
    req = urllib.request.Request(url, headers={"User-Agent": "FaceSort"})
    t0 = time.monotonic()
    part.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        last = 0.0
        while True:
            if cancel is not None and cancel.cancelled:
                out.close()
                part.unlink(missing_ok=True)
                raise DownloadCancelled()
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            now = time.monotonic()
            if progress and now - last > 0.25:
                last = now
                rate = done / max(now - t0, 1e-6)
                eta = (total - done) / rate if total and rate else 0.0
                progress(Progress("download", done, total, rate=rate, eta_seconds=eta,
                                  message=f"Downloading {label} ({done >> 20} MB)"))
    return done, total


def download_models(quality: str = "accurate", progress=None, cancel=None) -> None:
    """Download the pack zip to models_dir()/<pack>.zip.part, then unzip into
    models_dir()/<pack>/. Reports Progress(stage="download", done/total in bytes).
    Raises DownloadCancelled if the CancelToken is set."""
    from ..library import Progress
    if models_ready(quality):
        if progress:
            progress(Progress("done", 1, 1, message="Models already installed"))
        return
    url = MODEL_URLS[quality]
    mdir = models_dir()
    part = mdir / (MODEL_PACK[quality] + ".zip.part")
    final_zip = mdir / (MODEL_PACK[quality] + ".zip")
    done, total = download_file(url, part, progress, cancel, MODEL_PACK[quality])
    os.replace(part, final_zip)
    if progress:
        progress(Progress("download", done, total or done, message="Unpacking"))
    pack = pack_dir(quality)
    pack.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(final_zip) as z:
        for info in z.infolist():
            name = Path(info.filename)
            if info.is_dir() or name.is_absolute() or ".." in name.parts:
                continue
            target = pack / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
    _normalise(pack)
    final_zip.unlink(missing_ok=True)
    if not models_ready(quality):
        raise RuntimeError(f"Model pack {MODEL_PACK[quality]} is incomplete after unpacking")
    if progress:
        progress(Progress("done", 1, 1, message="Models installed"))
