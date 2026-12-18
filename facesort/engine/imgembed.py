"""Whole-image embedding model for the duplicate finder's "similar" level.

Preferred model: DINOv2-small (ViT-S/14) image features as ONNX, from Hugging
Face (URLs in config.SIMILAR_MODEL_URLS, tried in order). Interface, as exported
by transformers.js / optimum:

    input   pixel_values        float32 [N, 3, 224, 224]
    outputs last_hidden_state   float32 [N, 257, 384]   (token 0 = CLS)
            pooler_output       float32 [N, 384]        (layer-normed CLS)

Preprocessing (HF BitImageProcessor for dinov2): resize the short side to 256
(bicubic), centre-crop 224, scale to 0..1, normalise with the ImageNet mean/std.
The embedding is pooler_output if present, else the CLS token of
last_hidden_state, then L2-normalised. Input/output names and fixed input sizes
are read from the session at runtime, nothing is hard-coded, so the CLIP
fallback (vision_model.onnx: pixel_values -> image_embeds) works the same way
with its own mean/std.

The installed model lives in <models_dir>/similar/<name>.onnx with a model.json
next to it that says which spec it is.

Verified 2026-12-18 with Xenova/dinov2-small onnx/model.onnx (pixel_values ->
last_hidden_state [N,257,384], CLS token): burst-like crops/brightness changes of
one shot scored 0.92-0.99 cosine; different photos (even of the same people)
scored <= 0.73; unrelated scenes ~0.0-0.4. The 0.92..0.80 threshold range
(default 0.86) sits in that gap.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from ..config import SIMILAR_MODEL_URLS, models_dir

log = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

# thresholds: cosine similarity at sensitivity 0 (strict) and 1 (loose); linear in between
MODEL_SPECS: dict[str, dict] = {
    "dinov2-small": dict(resize=256, crop=224, mean=IMAGENET_MEAN, std=IMAGENET_STD,
                         outputs=("pooler_output", "last_hidden_state"), thresholds=(0.92, 0.80)),
    "clip-vit-b32": dict(resize=224, crop=224, mean=CLIP_MEAN, std=CLIP_STD,
                         outputs=("image_embeds", "pooler_output", "last_hidden_state"),
                         thresholds=(0.95, 0.87)),
}
DEFAULT_SPEC = "dinov2-small"


def model_dir() -> Path:
    p = models_dir() / "similar"
    p.mkdir(parents=True, exist_ok=True)
    return p


def installed() -> Optional[tuple[str, Path]]:
    """(spec name, model path) of the installed model, or None."""
    d = model_dir()
    try:
        meta = json.loads((d / "model.json").read_text(encoding="utf-8"))
        name, path = meta["name"], d / meta["file"]
    except (OSError, ValueError, KeyError):
        return None
    if name not in MODEL_SPECS or not path.is_file():
        return None
    return name, path


def model_ready() -> bool:
    return installed() is not None


def model_name() -> Optional[str]:
    inst = installed()
    return inst[0] if inst else None


def thresholds(name: Optional[str]) -> tuple[float, float]:
    return MODEL_SPECS.get(name or DEFAULT_SPEC, MODEL_SPECS[DEFAULT_SPEC])["thresholds"]


def _write_meta(name: str, file: str, url: str) -> None:
    d = model_dir()
    tmp = d / "model.json.tmp"
    tmp.write_text(json.dumps({"name": name, "file": file, "url": url}), encoding="utf-8")
    os.replace(tmp, d / "model.json")


def install_model_file(src: str | Path, name: str = DEFAULT_SPEC, url: str = "") -> Path:
    """Install an ONNX file you already have (or a test stand-in) as the similar-shot model."""
    if name not in MODEL_SPECS:
        raise ValueError(f"unknown model spec {name!r}")
    dest = model_dir() / f"{name}.onnx"
    shutil.copyfile(src, dest)
    _write_meta(name, dest.name, url or Path(src).resolve().as_uri())
    _Embedders.clear()
    return dest


def _verify(path: Path) -> None:
    """Raise if the file is not an image model we can use."""
    from .runtime import make_session
    sess = make_session(str(path), "cpu")
    ins = sess.get_inputs()
    if len(ins) != 1 or len(ins[0].shape) != 4:
        raise RuntimeError(f"unexpected model inputs {[(i.name, i.shape) for i in ins]}")


def download_model(progress=None, cancel=None) -> None:
    """Try each URL in SIMILAR_MODEL_URLS until one downloads and loads."""
    from ..library import Progress
    from .models import DownloadCancelled, download_file
    if model_ready():
        if progress:
            progress(Progress("done", 1, 1, message="Model already installed"))
        return
    errors = []
    d = model_dir()
    for name, url in SIMILAR_MODEL_URLS:
        part = d / f"{name}.onnx.part"
        try:
            download_file(url, part, progress, cancel, name)
            _verify(part)
            dest = d / f"{name}.onnx"
            os.replace(part, dest)
            _write_meta(name, dest.name, url)
            _Embedders.clear()
            if progress:
                progress(Progress("done", 1, 1, message="Model installed"))
            return
        except DownloadCancelled:
            raise
        except Exception as e:  # noqa: BLE001 - try the next mirror
            log.warning("Could not get %s from %s: %s", name, url, e)
            errors.append(f"{url}: {type(e).__name__}: {e}")
            part.unlink(missing_ok=True)
    raise RuntimeError("Could not download the similar-photo model:\n" + "\n".join(errors))


def preprocess(im: Image.Image, spec: dict, size: Optional[tuple[int, int]] = None) -> np.ndarray:
    """PIL image -> float32 [3, H, W]: short side to spec resize, centre crop, normalise."""
    crop_h, crop_w = size or (spec["crop"], spec["crop"])
    im = im.convert("RGB")
    w, h = im.size
    short = spec["resize"] * max(crop_h, crop_w) / spec["crop"]
    s = short / min(w, h)
    nw, nh = max(crop_w, round(w * s)), max(crop_h, round(h * s))
    im = im.resize((nw, nh), Image.Resampling.BICUBIC)
    left, top = (nw - crop_w) // 2, (nh - crop_h) // 2
    im = im.crop((left, top, left + crop_w, top + crop_h))
    a = np.asarray(im, dtype=np.float32) / 255.0
    a = (a - np.asarray(spec["mean"], np.float32)) / np.asarray(spec["std"], np.float32)
    return np.ascontiguousarray(a.transpose(2, 0, 1))


class ImageEmbedder:
    """Batched whole-image embeddings (L2-normalised float32) on the GPU when there is one."""

    def __init__(self, model_path: str | Path, name: str, device: str = "auto", max_batch: int = 32):
        from .runtime import make_session, session_device
        self.name = name
        self.spec = MODEL_SPECS[name]
        self.model_path = str(model_path)
        self.session = make_session(self.model_path, device)
        self.device = session_device(self.session)
        self._setup(max_batch)
        try:
            self.embed(np.zeros((1, 3, *self.input_hw), np.float32))
        except Exception as e:  # e.g. cuDNN DLL missing only shows up on the first run
            if self.device == "cpu":
                raise
            log.warning("GPU inference failed (%s); falling back to CPU", e)
            self.session = make_session(self.model_path, "cpu")
            self.device = "cpu"
            self._setup(max_batch)

    def _setup(self, max_batch: int) -> None:
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = list(inp.shape)
        b, h, w = shape[0], shape[2], shape[3]
        self.max_batch = int(b) if isinstance(b, int) and b > 0 else max_batch
        self.input_hw = (int(h) if isinstance(h, int) and h > 0 else self.spec["crop"],
                         int(w) if isinstance(w, int) and w > 0 else self.spec["crop"])
        outs = {o.name: o for o in self.session.get_outputs()}
        self.output_name = next((n for n in self.spec["outputs"] if n in outs),
                                self.session.get_outputs()[0].name)
        o = outs[self.output_name]
        self.dim = int(o.shape[-1]) if isinstance(o.shape[-1], int) else 0

    def prepare(self, im: Image.Image) -> np.ndarray:
        return preprocess(im, self.spec, self.input_hw)

    def embed(self, blobs: np.ndarray | list[np.ndarray]) -> np.ndarray:
        """blobs: N preprocessed [3,H,W] arrays. Returns float32 [N, D], L2-normalised."""
        n = len(blobs)
        if n == 0:
            return np.zeros((0, self.dim or 1), np.float32)
        out = []
        for i in range(0, n, self.max_batch):
            x = np.ascontiguousarray(np.asarray(blobs[i:i + self.max_batch], dtype=np.float32))
            y = self.session.run([self.output_name], {self.input_name: x})[0]
            if y.ndim == 3:      # [N, tokens, D]: CLS token
                y = y[:, 0, :]
            elif y.ndim > 3:
                y = y.reshape(y.shape[0], -1)
            out.append(y.astype(np.float32))
        e = np.concatenate(out)
        e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
        return e


class _Embedders:
    _cache: dict[tuple[str, str], ImageEmbedder] = {}

    @classmethod
    def get(cls, device: str) -> ImageEmbedder:
        inst = installed()
        if inst is None:
            raise RuntimeError("The similar-photo model is not installed. "
                               "Run: python -m facesort dupes --download-model")
        name, path = inst
        key = (str(path), device)
        if key not in cls._cache:
            cls._cache[key] = ImageEmbedder(path, name, device)
        return cls._cache[key]

    @classmethod
    def clear(cls) -> None:
        cls._cache.clear()


def get_embedder(device: str = "auto") -> ImageEmbedder:
    return _Embedders.get(device)
