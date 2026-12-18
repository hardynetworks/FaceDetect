"""Duplicate and similar photo finder: the API the UI and CLI use.

Works on any folder (not only a FaceSort library root). Three levels, each
including the ones before it:

  "exact"    byte-identical files (size, then full SHA-1)
  "near"     the same picture re-saved, resized, re-compressed, lightly edited
             or rotated (perceptual hashes: 64-bit DCT pHash + dHash, Hamming
             distance; EXIF-rotated before hashing)
  "similar"  different shots of the same moment: bursts, retakes, a few
             seconds apart (image embedding model on the GPU, cosine similarity,
             optionally limited to photos taken close together in time)

Per-file results (hashes, embeddings, size, sharpness, EXIF time) are cached in
<app data>/duplicates/cache.db keyed by (path, size, mtime), so a rescan only
processes new or changed files.

Nothing is ever deleted permanently. Extras are sent to the Windows Recycle
Bin (send2trash) or moved into a review folder, and every action is written to
a CSV log in <app data>/duplicates/actions/ so it can be undone.

Threading: like Library, long jobs (scan, act) run in a worker thread with
their own DuplicateFinder; they report Progress and honour Cancel/Pause tokens.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

from .library import CancelToken, PauseToken, Progress, ProgressCallback, Device

Level = Literal["exact", "near", "similar"]
MatchKind = Literal["exact", "near", "similar"]


@dataclass
class DupOptions:
    level: Level = "near"
    sensitivity: float = 0.5          # 0 = only very close matches, 1 = looser (more groups, check more)
    time_window_s: Optional[float] = 120.0   # "similar" only: only group photos taken within this many
                                             # seconds of each other (EXIF time, else mtime); None = any time
    include_subfolders: bool = True
    skip_dirs: list[str] = field(default_factory=list)   # e.g. FaceSort export folders
    min_file_bytes: int = 10_000      # ignore tiny icons/thumbnails
    device: Device = "auto"


@dataclass
class DupPhoto:
    path: str
    size: int                         # bytes
    width: int
    height: int
    taken: Optional[float]            # EXIF DateTimeOriginal (unix), else None
    mtime: float
    sharpness: float                  # Laplacian variance on a downscaled grey image
    score: float                      # "best copy" score used to choose keep (higher = better)
    keep: bool                        # suggested keeper (exactly one per group)
    similarity: float                 # 0..1 to the group's keeper (1.0 for the keeper)
    kind: MatchKind                   # how it matched the keeper ("exact" for the keeper itself)
    reasons: list[str] = field(default_factory=list)  # short words for the keep choice: "largest", "sharpest", "original name", "has date"


@dataclass
class DupGroup:
    id: int
    kind: MatchKind                   # loosest kind of match inside the group
    photos: list[DupPhoto]            # keeper first, then by similarity desc
    reclaimable_bytes: int            # total size of the non-keepers

    @property
    def keeper(self) -> DupPhoto: return next(p for p in self.photos if p.keep)


@dataclass
class DupResult:
    root: str
    options: DupOptions
    groups: list[DupGroup]            # sorted: exact first, then near, then similar; bigger reclaim first
    scanned: int = 0
    seconds: float = 0.0
    cancelled: bool = False

    @property
    def reclaimable_bytes(self) -> int: return sum(g.reclaimable_bytes for g in self.groups)


ActionMode = Literal["recycle", "move"]


@dataclass
class DupAction:
    mode: ActionMode = "recycle"
    move_to: str = ""                 # for "move": folder; relative subfolder structure is kept
    paths: list[str] = field(default_factory=list)   # the files to act on (the UI sends the unticked/extra ones)


class DuplicateFinder:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    @staticmethod
    def model_ready() -> bool:
        """True if the image-embedding model for level "similar" is on disk."""
        raise NotImplementedError

    @staticmethod
    def download_model(progress: Optional[ProgressCallback] = None,
                       cancel: Optional[CancelToken] = None) -> None:
        raise NotImplementedError

    def scan(self, options: DupOptions, progress: Optional[ProgressCallback] = None,
             cancel: Optional[CancelToken] = None, pause: Optional[PauseToken] = None) -> DupResult:
        """Progress stages: "discover", "hash", "embed" (similar only), "group", "done".
        Worker thread only. A cancelled scan returns the groups found so far (cancelled=True)."""
        raise NotImplementedError

    def regroup(self, result: DupResult, sensitivity: float,
                time_window_s: Optional[float] = None) -> DupResult:
        """Re-group from cached data with new settings, without rescanning. Fast."""
        raise NotImplementedError

    def thumbnail(self, path: str, size: int = 256) -> bytes:
        """JPEG bytes, EXIF-rotated, longest side = size, cached."""
        raise NotImplementedError

    def act(self, action: DupAction, progress: Optional[ProgressCallback] = None,
            cancel: Optional[CancelToken] = None) -> dict[str, int]:
        """Recycle or move files. Never touches a file outside root. Writes a CSV
        action log. Returns {"done", "errors", "bytes"} and sets self.last_log_path."""
        raise NotImplementedError

    @staticmethod
    def undo(log_path: str) -> dict[str, int]:
        """Undo a "move" action from its log (moves files back). Recycle Bin actions
        are undone from the Windows Recycle Bin; returns {"restored", "errors"}."""
        raise NotImplementedError
