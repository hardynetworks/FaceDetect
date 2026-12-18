"""Image loading (any IMAGE_EXTS, EXIF-upright, RGB uint8) and thumbnails.

All file access reads bytes with open() (works with unicode and, via
long_path(), with Windows paths over 260 chars); cv2.imread is never used on
paths. Raw files use the embedded JPEG preview when there is one, else a
half-size demosaic. Coordinates stored in the DB are pixels of the upright
image returned by load_image(path) at full size (for raw files: the preview).
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None  # big panoramas are legitimate photos
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover
    pillow_heif = None

RAW_EXTS = {".dng", ".cr2", ".cr3", ".nef", ".arw", ".orf", ".rw2", ".raf"}
_ROTATED = {5, 6, 7, 8}


def long_path(p: str | Path) -> str:
    s = str(p)
    if sys.platform == "win32":
        s = os.path.abspath(s)
        if len(s) >= 248 and not s.startswith("\\\\?\\"):
            s = "\\\\?\\UNC\\" + s[2:] if s.startswith("\\\\") else "\\\\?\\" + s
    return s


def read_bytes(p: str | Path) -> bytes:
    with open(long_path(p), "rb") as f:
        return f.read()


def _to_rgb(im: Image.Image) -> np.ndarray:
    if im.mode in ("I;16", "I;16B", "I;16L", "I"):
        a = np.asarray(im, dtype=np.float32)
        a = np.clip(a / (256.0 if a.max() > 255 else 1.0), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(np.stack([a] * 3, axis=-1))
    if im.mode == "RGBA" or (im.mode == "P" and "transparency" in im.info) or im.mode == "LA":
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    elif im.mode != "RGB":
        im = im.convert("RGB")
    return np.ascontiguousarray(np.asarray(im))


def _rot_from_flip(flip: int) -> Optional[int]:
    # LibRaw sizes.flip -> PIL transpose
    return {3: Image.Transpose.ROTATE_180, 5: Image.Transpose.ROTATE_90,
            6: Image.Transpose.ROTATE_270}.get(flip)


def _load_raw(data: bytes, max_side: Optional[int]) -> tuple[Image.Image, int, int]:
    import rawpy
    with rawpy.imread(io.BytesIO(data)) as raw:
        flip = raw.sizes.flip
        try:
            th = raw.extract_thumb()
        except Exception:
            th = None
        if th is not None and th.format == rawpy.ThumbFormat.JPEG:
            im = Image.open(io.BytesIO(th.data))
            orient = im.getexif().get(0x0112, 1)
            im = ImageOps.exif_transpose(im)
            if orient == 1:
                t = _rot_from_flip(flip)
                if t is not None:
                    im = im.transpose(t)
            if min(im.size) >= 256:
                return im, im.size[0], im.size[1]
        elif th is not None and th.format == rawpy.ThumbFormat.BITMAP and min(th.data.shape[:2]) >= 256:
            im = Image.fromarray(th.data)
            t = _rot_from_flip(flip)
            im = im.transpose(t) if t is not None else im
            return im, im.size[0], im.size[1]
        rgb = raw.postprocess(half_size=True, use_camera_wb=True, no_auto_bright=False, output_bps=8)
        im = Image.fromarray(rgb)
        return im, im.size[0], im.size[1]


def open_image(path: str | Path, max_side: Optional[int] = None,
               data: Optional[bytes] = None) -> tuple[Image.Image, int, int]:
    """Open as an upright PIL image. Returns (image possibly reduced, full_w, full_h)
    where full_w/full_h are the upright full-resolution dimensions."""
    if data is None:
        data = read_bytes(path)
    ext = Path(str(path)).suffix.lower()
    if ext in RAW_EXTS:
        im, fw, fh = _load_raw(data, max_side)
        if max_side and max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        return im, fw, fh
    im = Image.open(io.BytesIO(data))
    w, h = im.size
    orient = 1
    try:
        orient = im.getexif().get(0x0112, 1) or 1
    except Exception:
        pass
    if orient in _ROTATED:
        w, h = h, w
    if max_side and im.format == "JPEG" and max(w, h) > max_side:
        im.draft("RGB", (max_side, max_side))  # decode at 1/2, 1/4, 1/8 scale: much faster
    try:
        im = ImageOps.exif_transpose(im)
    except Exception:
        pass
    if max_side and max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    return im, w, h


def load_image(path: str | Path, max_side: Optional[int] = None,
               data: Optional[bytes] = None) -> tuple[np.ndarray, float, int, int]:
    """Returns (rgb uint8 [H,W,3], scale, full_w, full_h). Multiply coordinates in
    the returned array by 1/scale to get full-resolution coordinates."""
    im, fw, fh = open_image(path, max_side, data)
    arr = _to_rgb(im)
    scale = arr.shape[1] / fw if fw else 1.0
    return arr, scale, fw, fh


def face_crop_box(box, img_w: int, img_h: int, margin: float = 0.4) -> tuple[float, float, float, float]:
    """Square box around a face, with `margin` of the face size added on each side."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * margin)
    return cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2


def jpeg_bytes(im: Image.Image, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    if im.mode != "RGB":
        im = im.convert("RGB")
    im.save(buf, "JPEG", quality=quality, optimize=False)
    return buf.getvalue()


def make_face_thumbnail(path: str, box, full_w: Optional[int], full_h: Optional[int], size: int = 160) -> bytes:
    if full_w and full_h:
        x1, y1, x2, y2 = face_crop_box(box, full_w, full_h)
        side = max(x2 - x1, 1.0)
        # decode only as much resolution as the crop needs (2x for quality)
        need = int(max(full_w, full_h) * min(1.0, 2.0 * size / side)) + 1
        im, fw, fh = open_image(path, max_side=max(need, 64))
    else:
        im, fw, fh = open_image(path)
    return crop_face_thumbnail(im, box, fw, fh, size)


def crop_face_thumbnail(im: Image.Image, box, full_w: int, full_h: int, size: int = 160) -> bytes:
    """Square JPEG of a face from an already opened (possibly reduced) upright image;
    `box` is in full-resolution pixels (full_w x full_h)."""
    x1, y1, x2, y2 = face_crop_box(box, full_w, full_h)
    s = im.size[0] / full_w if full_w else 1.0
    crop_box = tuple(int(round(v * s)) for v in (x1, y1, x2, y2))
    crop = im.crop(crop_box)  # out-of-bounds areas are filled black
    crop = crop.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    return jpeg_bytes(crop)


def make_photo_thumbnail(path: str, size: int = 256) -> bytes:
    im, _, _ = open_image(path, max_side=size * 2)
    im = im.convert("RGB")
    im.thumbnail((size, size), Image.Resampling.LANCZOS)
    return jpeg_bytes(im)


class ThumbCache:
    """JPEG thumbnails on disk under <library_dir>/thumbs/<shard>/."""

    def __init__(self, base: Path):
        self.base = Path(base)

    def _path(self, kind: str, ident: int, size: int, tag: str = "") -> Path:
        d = self.base / f"{kind}{ident // 1000:04d}"
        return d / f"{kind}{ident}_{size}{tag}.jpg"

    def get_or_make(self, kind: str, ident: int, size: int, maker, tag: str = "") -> bytes:
        p = self._path(kind, ident, size, tag)
        try:
            return p.read_bytes()
        except OSError:
            pass
        data = maker()
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, p)
        except OSError:
            pass
        return data
