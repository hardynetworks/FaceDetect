"""Paths and app-wide settings."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

APP_NAME = "FaceSort"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".heic", ".heif",
              ".dng", ".cr2", ".cr3", ".nef", ".arw", ".orf", ".rw2", ".raf"}

MODEL_URLS = {
    # InsightFace model packs (non-commercial licence; personal use).
    "accurate": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
    "fast": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip",
}
MODEL_PACK = {"accurate": "buffalo_l", "fast": "buffalo_s"}


def app_data_dir() -> Path:
    """%LOCALAPPDATA%\\FaceSort on Windows, ~/.local/share/FaceSort elsewhere.
    Override with the FACESORT_HOME environment variable (used by tests)."""
    if os.environ.get("FACESORT_HOME"):
        p = Path(os.environ["FACESORT_HOME"])
    elif sys.platform == "win32":
        p = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / APP_NAME
    else:
        p = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / APP_NAME
    p.mkdir(parents=True, exist_ok=True)
    return p


def models_dir() -> Path:
    p = app_data_dir() / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def library_dir(root: str | Path) -> Path:
    root = str(Path(root).resolve())
    slug = Path(root).name.replace(" ", "_")[:40] + "-" + hashlib.sha1(root.lower().encode()).hexdigest()[:10]
    p = app_data_dir() / "libraries" / slug
    p.mkdir(parents=True, exist_ok=True)
    return p


# Image-embedding model for the duplicate finder's "similar" level, tried in order
# (the first URL that downloads and loads wins). DINOv2 features are good at
# "same scene / same moment"; CLIP ViT-B/32 is the fallback. Preprocessing and
# similarity thresholds per model are in facesort/engine/imgembed.py (MODEL_SPECS).
SIMILAR_MODEL_URLS = [
    ("dinov2-small", "https://huggingface.co/Xenova/dinov2-small/resolve/main/onnx/model.onnx"),
    ("dinov2-small", "https://huggingface.co/onnx-community/dinov2-small/resolve/main/onnx/model.onnx"),
    ("clip-vit-b32", "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model.onnx"),
]
