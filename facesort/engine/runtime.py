"""ONNX Runtime provider selection and GPU discovery.

"auto" picks CUDA when the CUDA execution provider is available, then DirectML,
then CPU. Session creation on a GPU provider that fails (missing DLLs, old
driver...) falls back to CPU with a logged warning instead of crashing.
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
from functools import lru_cache
from typing import Optional

log = logging.getLogger(__name__)

_PROVIDER = {"cuda": "CUDAExecutionProvider", "directml": "DmlExecutionProvider", "cpu": "CPUExecutionProvider"}
_preloaded = False


def _ort():
    global _preloaded
    import onnxruntime as ort
    if not _preloaded:
        _preloaded = True
        # onnxruntime-gpu >= 1.21: lets it find the pip nvidia-* CUDA/cuDNN DLLs.
        if hasattr(ort, "preload_dlls") and "CUDAExecutionProvider" in ort.get_available_providers():
            try:
                ort.preload_dlls()
            except Exception as e:  # pragma: no cover - platform specific
                log.warning("onnxruntime.preload_dlls failed: %s", e)
    return ort


def available_providers() -> list[str]:
    try:
        return list(_ort().get_available_providers())
    except Exception:  # pragma: no cover
        return ["CPUExecutionProvider"]


def resolve_device(device: str = "auto") -> str:
    """Map a Device value to a concrete key that is available: cuda|directml|cpu."""
    avail = available_providers()
    if device == "auto":
        for key in ("cuda", "directml"):
            if _PROVIDER[key] in avail:
                return key
        return "cpu"
    if device in _PROVIDER and _PROVIDER[device] in avail:
        return device
    if device not in ("cpu",):
        log.warning("Device %r not available, using CPU", device)
    return "cpu"


def providers_for(device: str = "auto") -> list:
    key = resolve_device(device)
    if key == "cuda":
        return [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC",
                                           "arena_extend_strategy": "kSameAsRequested"}),
                "CPUExecutionProvider"]
    if key == "directml":
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def make_session(model_path: str, device: str = "auto"):
    """Create an InferenceSession with full graph optimisation; falls back to CPU."""
    ort = _ort()
    key = resolve_device(device)

    def opts():
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        if key == "directml":
            # DirectML requires these settings.
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        return so

    if key != "cpu":
        try:
            sess = ort.InferenceSession(model_path, sess_options=opts(), providers=providers_for(key))
            if sess.get_providers()[0] != "CPUExecutionProvider":
                return sess
            log.warning("GPU provider %s not used for %s; running on CPU", key, model_path)
            return sess
        except Exception as e:
            log.warning("Could not create %s session (%s); falling back to CPU", key, e)
        key = "cpu"
    return ort.InferenceSession(model_path, sess_options=opts(), providers=["CPUExecutionProvider"])


def _run(cmd: list[str], timeout: float = 4.0) -> str:
    kw = {}
    if sys.platform == "win32":
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           stdin=subprocess.DEVNULL, **kw)
        return r.stdout if r.returncode == 0 else ""
    except Exception:
        return ""


def _clean(lines: str, skip: tuple[str, ...] = ()) -> list[str]:
    out = []
    for ln in lines.splitlines():
        ln = ln.strip()
        if ln and ln.lower() not in skip:
            out.append(ln)
    return out


@lru_cache(maxsize=1)
def gpu_names() -> tuple[list[str], list[str]]:
    """(nvidia names, all display adapter names), best effort, never raises."""
    nvidia = _clean(_run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]))
    adapters: list[str] = []
    if sys.platform == "win32":
        adapters = _clean(_run(["wmic", "path", "win32_VideoController", "get", "name"]), ("name",))
        if not adapters:
            adapters = _clean(_run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                                    "(Get-CimInstance Win32_VideoController).Name"], timeout=8))
    adapters = [a for a in adapters if "basic" not in a.lower() and "remote" not in a.lower()]
    return nvidia, adapters or nvidia


def available_devices():
    """List of DeviceInfo, best first. Never raises."""
    from ..library import DeviceInfo
    avail = available_providers()
    try:
        nvidia, adapters = gpu_names()
    except Exception:  # pragma: no cover
        nvidia, adapters = [], []
    out = []
    has_cuda = "CUDAExecutionProvider" in avail
    has_dml = "DmlExecutionProvider" in avail
    if has_cuda:
        out.append(DeviceInfo("cuda", f"{nvidia[0] if nvidia else 'NVIDIA GPU'} (CUDA)", True))
    if has_dml:
        name = next((a for a in adapters if "nvidia" not in a.lower()), None) or (adapters[0] if adapters else "GPU")
        out.append(DeviceInfo("directml", f"{name} (DirectML)", True))
    if not has_cuda and nvidia:
        out.append(DeviceInfo("cuda", f"{nvidia[0]} (CUDA - install the NVIDIA build of onnxruntime)", False))
    best = "cuda" if has_cuda else ("directml" if has_dml else "cpu")
    best_label = next((d.label for d in out if d.key == best), "CPU only (slow)")
    out.insert(0, DeviceInfo("auto", f"Automatic - {best_label}", True))
    out.append(DeviceInfo("cpu", "CPU only (slow)", True))
    return out


def session_device(sess) -> str:
    p = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
    return {v: k for k, v in _PROVIDER.items()}.get(p, "cpu")
