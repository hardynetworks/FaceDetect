"""Library: the one API the desktop UI (and the CLI) talks to.

A Library is a photo root folder plus its database, stored in
<app data dir>/libraries/<slug>/facesort.db (see facesort.config).

Threading: the UI creates one Library on the GUI thread for reads and edits.
Long jobs (scan, recluster, export) run in a worker thread that opens its OWN
Library on the same root (Library.open(root)), because SQLite connections are
per thread. Jobs report through a ProgressCallback and stop when the
CancelToken is set; they can be paused with PauseToken.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal, Optional

from .db import Database, Person, Face, Photo

ExportMode = Literal["hardlink", "copy", "shortcut"]
Device = Literal["auto", "cuda", "directml", "cpu"]
ModelQuality = Literal["accurate", "fast"]


@dataclass
class ScanOptions:
    device: Device = "auto"
    quality: ModelQuality = "accurate"       # accurate = buffalo_l, fast = buffalo_s
    min_face_px: int = 60                    # skip faces whose short side is smaller (in original pixels)
    det_threshold: float = 0.6               # detector confidence
    skip_duplicates: bool = True
    batch_size: int = 16                     # images per GPU batch for the recogniser
    max_side: int = 1600                     # downscale before detection (boxes reported in original pixels)
    strictness: float = 0.55                 # 0..1 slider: 0 = fewer, bigger groups; 1 = more, purer groups


@dataclass
class ExportOptions:
    output_dir: str = ""
    mode: ExportMode = "hardlink"            # falls back to copy when hardlink fails (other drive)
    include_unnamed: bool = True             # Unnamed_<id> folders
    include_no_face: bool = True             # _No_Face folder
    group_photos_in_each: bool = True        # a group photo goes to every person in it
    min_photos: int = 1
    write_xmp: bool = False                  # write person names to XMP sidecars (<photo>.xmp)


@dataclass
class Progress:
    stage: str                    # "discover" | "detect" | "cluster" | "export" | "done"
    done: int = 0
    total: int = 0
    faces_found: int = 0
    people: int = 0
    rate: float = 0.0             # items per second over the last few seconds
    eta_seconds: float = 0.0
    message: str = ""


ProgressCallback = Callable[[Progress], None]


class CancelToken:
    def __init__(self) -> None:
        self._ev = threading.Event()
    def cancel(self) -> None: self._ev.set()
    @property
    def cancelled(self) -> bool: return self._ev.is_set()


class PauseToken:
    def __init__(self) -> None:
        self._run = threading.Event(); self._run.set()
    def pause(self) -> None: self._run.clear()
    def resume(self) -> None: self._run.set()
    @property
    def paused(self) -> bool: return not self._run.is_set()
    def wait(self, cancel: Optional[CancelToken] = None) -> None:
        while not self._run.wait(0.2):
            if cancel and cancel.cancelled:
                return


@dataclass
class DeviceInfo:
    key: Device                   # value to pass in ScanOptions.device
    label: str                    # e.g. "NVIDIA GeForce RTX 4070 (CUDA)", "CPU only (slow)"
    available: bool


@dataclass
class MergeSuggestion:
    person_a: int
    person_b: int
    similarity: float             # cosine similarity of centroids, 0..1


class Library:
    """See module docstring. Every method below must be implemented."""

    def __init__(self, root: str | Path, db: Database):
        self.root = Path(root)
        self.db = db

    # ---- lifecycle ----
    @classmethod
    def open(cls, root: str | Path) -> "Library":
        """Open (creating if needed) the library for this photo root folder."""
        raise NotImplementedError

    @staticmethod
    def recent_roots() -> list[str]:
        """Photo roots opened before, most recent first."""
        raise NotImplementedError

    def close(self) -> None:
        self.db.close()

    # ---- environment ----
    @staticmethod
    def available_devices() -> list[DeviceInfo]:
        """GPU/CPU options for the "Run on" dropdown, best first."""
        raise NotImplementedError

    @staticmethod
    def models_ready(quality: ModelQuality = "accurate") -> bool:
        raise NotImplementedError

    @staticmethod
    def download_models(quality: ModelQuality = "accurate",
                        progress: Optional[ProgressCallback] = None,
                        cancel: Optional[CancelToken] = None) -> None:
        """Download and unpack the InsightFace model pack into the app data dir."""
        raise NotImplementedError

    def count_images(self) -> int:
        """Quick count of image files under root (for the New scan screen)."""
        raise NotImplementedError

    # ---- long jobs (call from a worker thread with its own Library) ----
    def scan(self, options: ScanOptions, progress: Optional[ProgressCallback] = None,
             cancel: Optional[CancelToken] = None, pause: Optional[PauseToken] = None) -> None:
        """Discover new/changed photos, detect + fingerprint faces, then group them
        (calls self.recluster at the end). Resumable: re-running only processes
        pending photos."""
        raise NotImplementedError

    def recluster(self, strictness: float = 0.55, progress: Optional[ProgressCallback] = None) -> None:
        """Group faces into people. Keeps named people and locked faces stable:
        unlocked faces are first matched to existing named people's centroids,
        the rest are clustered into new unnamed people. Never assigns a face to
        its rejected_person_id. Updates centroids."""
        raise NotImplementedError

    def export(self, options: ExportOptions, progress: Optional[ProgressCallback] = None,
               cancel: Optional[CancelToken] = None) -> dict[str, int]:
        """Build one folder per person under options.output_dir. Returns
        {folder_name: file_count}. Never moves or modifies originals."""
        raise NotImplementedError

    # ---- reads for the UI ----
    def stats(self) -> dict[str, int]:
        """{"photos", "done", "pending", "faces", "people", "named", "no_face", "unassigned"}"""
        raise NotImplementedError

    def people(self, include_hidden: bool = False, min_photos: int = 0) -> list[Person]:
        raise NotImplementedError

    def person(self, person_id: int) -> Optional[Person]:
        raise NotImplementedError

    def person_faces(self, person_id: int, limit: int = 60) -> list[Face]:
        raise NotImplementedError

    def person_photos(self, person_id: int) -> list[Photo]:
        raise NotImplementedError

    def review_queue(self, limit: int = 200) -> list[Face]:
        """Unassigned faces, best quality first."""
        raise NotImplementedError

    def face_thumbnail(self, face_id: int, size: int = 160) -> bytes:
        """Square JPEG bytes of the face crop (with some margin), cached on disk."""
        raise NotImplementedError

    def photo_thumbnail(self, photo_id: int, size: int = 256) -> bytes:
        """JPEG bytes, longest side = size, cached on disk."""
        raise NotImplementedError

    def person_cover_face(self, person_id: int) -> Optional[int]:
        """Best face id to show as the person's avatar."""
        raise NotImplementedError

    def merge_suggestions(self, person_id: Optional[int] = None, limit: int = 10) -> list[MergeSuggestion]:
        """Pairs of people that are probably the same person, most likely first.
        With person_id, only pairs including that person."""
        raise NotImplementedError

    # ---- edits from the UI (commit immediately) ----
    def rename_person(self, person_id: int, name: Optional[str]) -> None:
        raise NotImplementedError

    def merge_people(self, keep_id: int, merge_id: int) -> None:
        """Move all faces of merge_id into keep_id (locked), delete merge_id, update centroid.
        If keep has no name and merge has one, keep that name."""
        raise NotImplementedError

    def remove_face(self, face_id: int) -> None:
        """'Not this person': unassign and remember the rejection."""
        raise NotImplementedError

    def assign_face(self, face_id: int, person_id: int) -> None:
        """Assign (locked) and update the centroid."""
        raise NotImplementedError

    def split_person(self, person_id: int, face_ids: list[int]) -> int:
        """Move the given faces into a new unnamed person. Returns its id."""
        raise NotImplementedError

    def hide_person(self, person_id: int, hidden: bool = True) -> None:
        raise NotImplementedError
