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

import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal, Optional

from .config import app_data_dir, library_dir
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



# ---- Find one person (search a library for one person from reference photos) ----

@dataclass
class RefFace:
    index: int                    # position within its reference photo
    box: tuple[float, float, float, float]   # pixels in the upright original image
    score: float                  # detector confidence
    quality: float                # 0..1: size, sharpness, frontal-ness combined
    thumbnail: bytes              # square JPEG of the face crop (~160 px)
    embedding: "object" = field(repr=False, default=None)   # np.ndarray float32[512], normalised
    angle: Literal["front", "left", "right", "unknown"] = "unknown"   # rough yaw of this face
    face_id: Optional[int] = None         # library face id when the reference came from the library


@dataclass
class ReferencePhoto:
    path: str
    faces: list[RefFace]
    chosen: Optional[int]         # index into faces FaceSort picked (largest/best); None if no face
    status: Literal["good", "weak", "pick", "no_face", "error"]
    note: str                     # short user-facing sentence, e.g. "Clear front view", "2 faces found: click the right one"
    angle: Literal["front", "left", "right", "unknown"] = "unknown"   # rough yaw from landmarks


@dataclass
class ReferenceSet:
    """What the search uses. Build it with Library.build_reference(...)."""
    name: str
    embeddings: "object" = field(repr=False, default=None)  # np.ndarray float32[K,512]
    weights: "object" = field(repr=False, default=None)     # np.ndarray float32[K]; weak refs count less
    strength: Literal["weak", "ok", "strong"] = "ok"
    strength_note: str = ""       # e.g. "Front, side and a younger photo. Add one from another decade to find more old pictures."
    face_ids: list[int] = field(default_factory=list)   # library face ids used as references (if any)
    person_id: Optional[int] = None       # set when all references are faces of one library person
    negatives: "object" = field(repr=False, default=None)   # np.ndarray float32[M,512]: rejected faces


@dataclass
class FindOptions:
    strictness: float = 0.55      # 0 = find more (check more), 1 = fewer mistakes
    include_small_faces: bool = False   # include faces under ScanOptions.min_face_px
    scan_new_photos: bool = True  # also detect+fingerprint photos not scanned yet (adds them to the library too)
    scan_options: Optional[ScanOptions] = None   # device etc. for the new-photo scan; defaults if None


@dataclass
class FindMatch:
    face_id: int
    photo_id: int
    path: str
    similarity: float             # 0..1 score shown as a percent
    sure: bool                    # True = sure match; False = possible, ask the user
    taken: Optional[float] = None # EXIF DateTimeOriginal as a unix time, else file mtime


@dataclass
class FindResult:
    reference: ReferenceSet
    matches: list[FindMatch]      # best per photo only (one match per photo), sorted by similarity desc
    searched_photos: int = 0
    seconds: float = 0.0
    strictness: float = 0.55              # strictness the sure/possible split was made with
    confirmed_ids: list[int] = field(default_factory=list)   # answers folded in by refine_find
    rejected_ids: list[int] = field(default_factory=list)
    cancelled: bool = False               # the search was stopped before it finished
    base_reference: Optional["ReferenceSet"] = field(default=None, repr=False)  # before refinement
    pool: "object" = field(default=None, repr=False)   # engine candidate faces (for fast refine)

    @property
    def sure(self) -> list[FindMatch]: return [m for m in self.matches if m.sure]
    @property
    def possible(self) -> list[FindMatch]: return [m for m in self.matches if not m.sure]


@dataclass
class FindExportOptions:
    output_dir: str = ""
    mode: ExportMode = "hardlink"
    by_year: bool = False                 # <output>/<YYYY>/file
    unchecked: Literal["skip", "subfolder"] = "skip"   # "subfolder" puts unanswered possibles in <output>/Check


class Library:
    """See module docstring. Every method below must be implemented."""

    def __init__(self, root: str | Path, db: Database):
        self.root = Path(root)
        self.db = db

    # ---- lifecycle ----
    @classmethod
    def open(cls, root: str | Path) -> "Library":
        """Open (creating if needed) the library for this photo root folder."""
        root = Path(root).resolve()
        lib = cls(root, Database(library_dir(root) / "facesort.db"))
        _remember_root(str(root))
        if lib.db.get_meta("root") != str(root):
            lib.db.set_meta("root", str(root))
        return lib

    @staticmethod
    def recent_roots() -> list[str]:
        """Photo roots opened before, most recent first."""
        try:
            data = json.loads(_recent_file().read_text(encoding="utf-8"))
            return [str(r) for r in data if isinstance(r, str)]
        except (OSError, ValueError):
            return []

    def close(self) -> None:
        self.db.close()

    # ---- environment ----
    @staticmethod
    def available_devices() -> list[DeviceInfo]:
        """GPU/CPU options for the "Run on" dropdown, best first."""
        from .engine.runtime import available_devices
        return available_devices()

    @staticmethod
    def models_ready(quality: ModelQuality = "accurate") -> bool:
        from .engine.models import models_ready
        return models_ready(quality)

    @staticmethod
    def download_models(quality: ModelQuality = "accurate",
                        progress: Optional[ProgressCallback] = None,
                        cancel: Optional[CancelToken] = None) -> None:
        """Download and unpack the InsightFace model pack into the app data dir."""
        from .engine.models import download_models
        download_models(quality, progress, cancel)

    def count_images(self) -> int:
        """Quick count of image files under root (for the New scan screen)."""
        from .engine.pipeline import iter_image_files
        return sum(1 for _ in iter_image_files(self.root, tuple(self.export_dirs())))

    # ---- long jobs (call from a worker thread with its own Library) ----
    def scan(self, options: ScanOptions, progress: Optional[ProgressCallback] = None,
             cancel: Optional[CancelToken] = None, pause: Optional[PauseToken] = None) -> None:
        """Discover new/changed photos, detect + fingerprint faces, then group them
        (calls self.recluster at the end). Resumable: re-running only processes
        pending photos."""
        from .engine.pipeline import run_scan
        self.last_scan_summary = run_scan(self, options, progress, cancel, pause)
        if self.last_scan_summary.get("processed", 0) or self.last_scan_summary.get("removed", 0):
            self.db.set_meta("clustered", "0")
        if self.last_scan_summary.get("cancelled") or (cancel is not None and cancel.cancelled):
            return
        summ = self.last_scan_summary
        unchanged = (summ.get("processed", 0) == 0 and summ.get("removed", 0) == 0
                     and self.db.get_meta("strictness") == str(options.strictness)
                     and self.db.get_meta("clustered") == "1")
        if not unchanged:  # nothing new: skip the (whole-library) regrouping
            self.recluster(options.strictness, progress)
            self.db.set_meta("strictness", str(options.strictness))
            self.db.set_meta("clustered", "1")
        if progress:
            st = self.stats()
            progress(Progress("done", st["done"], st["photos"], faces_found=st["faces"],
                              people=st["people"], message="Scan finished"))

    def recluster(self, strictness: float = 0.55, progress: Optional[ProgressCallback] = None) -> None:
        """Group faces into people. Keeps named people and locked faces stable:
        unlocked faces are first matched to existing named people's centroids,
        the rest are clustered into new unnamed people. Never assigns a face to
        its rejected_person_id. Updates centroids."""
        from .engine.cluster import recluster
        self.last_cluster_summary = recluster(self.db, strictness, progress)
        if progress:
            progress(Progress("cluster", 1, 1, faces_found=self.last_cluster_summary.get("faces", 0),
                              people=len(self.db.list_people()), message="Grouping finished"))

    def export(self, options: ExportOptions, progress: Optional[ProgressCallback] = None,
               cancel: Optional[CancelToken] = None) -> dict[str, int]:
        """Build one folder per person under options.output_dir. Returns
        {folder_name: file_count}. Never moves or modifies originals."""
        from .engine.exporter import run_export
        result, self.last_export_stats = run_export(self.db, options, progress, cancel)
        self._remember_export_dir(options.output_dir)
        return result

    # ---- reads for the UI ----
    def stats(self) -> dict[str, int]:
        """{"photos", "done", "pending", "faces", "people", "named", "no_face", "unassigned"}"""
        c = self.db.photo_counts()
        q = lambda sql: int(self.db.conn.execute(sql).fetchone()[0])
        return {
            "photos": c["total"], "done": c["done"], "pending": c["pending"],
            "faces": q("SELECT COUNT(*) FROM faces"),
            "people": q("SELECT COUNT(*) FROM people p WHERE hidden=0 AND EXISTS"
                        " (SELECT 1 FROM faces f WHERE f.person_id=p.id)"),
            "named": q("SELECT COUNT(*) FROM people WHERE name IS NOT NULL AND hidden=0"),
            "no_face": c["no_face"],
            "unassigned": q("SELECT COUNT(*) FROM faces WHERE person_id IS NULL"),
            "errors": c["error"], "duplicates": c["duplicate"],
        }

    def people(self, include_hidden: bool = False, min_photos: int = 0) -> list[Person]:
        return self.db.list_people(include_hidden=include_hidden, min_photos=min_photos)

    def person(self, person_id: int) -> Optional[Person]:
        return self.db.get_person(person_id)

    def person_faces(self, person_id: int, limit: int = 60) -> list[Face]:
        return self.db.faces_of_person(person_id, limit)

    def person_photos(self, person_id: int) -> list[Photo]:
        return self.db.photos_of_person(person_id)

    def review_queue(self, limit: int = 200) -> list[Face]:
        """Unassigned faces, best quality first."""
        return self.db.unassigned_faces(limit)

    def face_thumbnail(self, face_id: int, size: int = 160) -> bytes:
        """Square JPEG bytes of the face crop (with some margin), cached on disk."""
        from .engine import images
        r = self.db.conn.execute(
            "SELECT f.x1,f.y1,f.x2,f.y2, ph.path, ph.width, ph.height FROM faces f"
            " JOIN photos ph ON ph.id=f.photo_id WHERE f.id=?", (face_id,)).fetchone()
        if r is None:
            raise KeyError(f"no face {face_id}")
        return self._thumbs().get_or_make(
            "f", face_id, size,
            lambda: images.make_face_thumbnail(r[4], (r[0], r[1], r[2], r[3]), r[5], r[6], size))

    def photo_thumbnail(self, photo_id: int, size: int = 256) -> bytes:
        """JPEG bytes, longest side = size, cached on disk."""
        from .engine import images
        ph = self.db.get_photo(photo_id)
        if ph is None:
            raise KeyError(f"no photo {photo_id}")
        tag = "_%x" % (int(ph.mtime) & 0xFFFFFF)
        return self._thumbs().get_or_make("p", photo_id, size,
                                          lambda: images.make_photo_thumbnail(ph.path, size), tag)

    def person_cover_face(self, person_id: int) -> Optional[int]:
        """Best face id to show as the person's avatar."""
        rows = self.db.conn.execute(
            "SELECT f.id, f.score, f.x2-f.x1, f.locked, f.embedding, p.centroid FROM faces f"
            " JOIN people p ON p.id=f.person_id WHERE f.person_id=?"
            " ORDER BY f.locked DESC, f.score DESC LIMIT 300", (person_id,)).fetchall()
        if not rows:
            return None
        import numpy as np
        best, best_v = None, -1e9
        for fid, score, w, locked, emb, cen in rows:
            sim = float(np.frombuffer(emb, np.float32) @ np.frombuffer(cen, np.float32)) if cen else 0.5
            v = sim + 0.3 * score + 0.2 * min(1.0, w / 200.0) + 0.1 * locked
            if v > best_v:
                best, best_v = fid, v
        return int(best)

    def merge_suggestions(self, person_id: Optional[int] = None, limit: int = 10) -> list[MergeSuggestion]:
        """Pairs of people that are probably the same person, most likely first.
        With person_id, only pairs including that person."""
        from .engine.cluster import merge_suggestions, params_for
        thr = params_for(float(self.db.get_meta("strictness", "0.55"))).suggest_threshold
        return [MergeSuggestion(a, b, s) for a, b, s in
                merge_suggestions(self.db, person_id, limit, threshold=thr)]

    # ---- edits from the UI (commit immediately) ----
    def rename_person(self, person_id: int, name: Optional[str]) -> None:
        self.db.rename_person(person_id, (name or "").strip() or None)

    def merge_people(self, keep_id: int, merge_id: int) -> None:
        """Move all faces of merge_id into keep_id (locked), delete merge_id, update centroid.
        If keep has no name and merge has one, keep that name."""
        if keep_id == merge_id:
            return
        keep, merge = self.db.get_person(keep_id), self.db.get_person(merge_id)
        if keep is None or merge is None:
            raise KeyError("unknown person")
        c = self.db.conn
        c.execute("UPDATE faces SET person_id=?, locked=1 WHERE person_id=?", (keep_id, merge_id))
        c.execute("UPDATE faces SET rejected_person_id=? WHERE rejected_person_id=?", (keep_id, merge_id))
        if not keep.name and merge.name:
            c.execute("UPDATE people SET name=? WHERE id=?", (merge.name, keep_id))
        if merge.hidden is False and keep.hidden:
            pass  # keep the user's choice for keep_id
        self.db.delete_person(merge_id)
        self._centroids([keep_id])
        self.db.commit()

    def remove_face(self, face_id: int) -> None:
        """'Not this person': unassign and remember the rejection."""
        f = self.db.get_face(face_id)
        if f is None or f.person_id is None:
            return
        self.db.reject_face(face_id)
        self._centroids([f.person_id])
        self._drop_if_empty_unnamed(f.person_id)
        self.db.commit()

    def assign_face(self, face_id: int, person_id: int) -> None:
        """Assign (locked) and update the centroid."""
        f = self.db.get_face(face_id)
        if f is None:
            raise KeyError(f"no face {face_id}")
        self.db.assign_faces([face_id], person_id, locked=True)
        self.db.conn.execute("UPDATE faces SET rejected_person_id=NULL WHERE id=? AND rejected_person_id=?",
                             (face_id, person_id))
        self._centroids([person_id, f.person_id])
        if f.person_id is not None and f.person_id != person_id:
            self._drop_if_empty_unnamed(f.person_id)
        self.db.commit()

    def split_person(self, person_id: int, face_ids: list[int]) -> int:
        """Move the given faces into a new unnamed person. Returns its id."""
        new_id = self.db.create_person(None)
        ids = [int(i) for i in face_ids]
        if ids:
            qmarks = ",".join("?" * len(ids))
            ids = [r[0] for r in self.db.conn.execute(
                f"SELECT id FROM faces WHERE person_id=? AND id IN ({qmarks})", (person_id, *ids))]
        self.db.assign_faces(ids, new_id, locked=True)
        # the faces left behind must not be pulled into the split-off person by recluster
        self.db.conn.execute("UPDATE faces SET rejected_person_id=? WHERE person_id=?"
                             " AND rejected_person_id IS NULL", (new_id, person_id))
        self._centroids([person_id, new_id])
        self.db.commit()
        return new_id

    def hide_person(self, person_id: int, hidden: bool = True) -> None:
        self.db.set_person_hidden(person_id, hidden)

    def create_person(self, name: Optional[str] = None) -> int:
        """New empty person (add faces with assign_face)."""
        pid = self.db.create_person(name or None)
        self.db.commit()
        return pid

    def photo(self, photo_id: int) -> Optional[Photo]:
        return self.db.get_photo(photo_id)

    def delete_all_data(self) -> None:
        """Delete this library's database, thumbnails and Recent entry.
        Photos and exported folders are not touched. The Library is closed."""
        import shutil
        lib_dir = self.db.path.parent
        self.db.close()
        shutil.rmtree(lib_dir, ignore_errors=True)
        norm = os.path.normcase(str(self.root))
        roots = [r for r in Library.recent_roots() if os.path.normcase(r) != norm]
        try:
            _recent_file().write_text(json.dumps(roots, indent=1), encoding="utf-8")
        except OSError:
            pass

    # ---- Find one person ----
    def analyze_reference_photos(self, paths: list[str], device: Device = "auto") -> list[ReferencePhoto]:
        """Detect + fingerprint faces in the given photos (may be outside root).
        Blocking: call from a worker thread. Picks the best face per photo; for
        photos with several sizeable faces and no clear winner, status="pick"."""
        from .engine.findperson import analyze_reference_photos
        return analyze_reference_photos(self, paths, device)

    def reference_from_person(self, person_id: int, max_faces: int = 12) -> list[ReferencePhoto]:
        """Use an already-named person's best, most varied faces as references (fast, no detection)."""
        from .engine.findperson import reference_from_person
        return reference_from_person(self, person_id, max_faces)

    def build_reference(self, name: str, photos: list[ReferencePhoto],
                        chosen: Optional[dict[int, int]] = None) -> ReferenceSet:
        """chosen maps photo index -> face index for photos the user picked a face in.
        Skips photos with no face. Computes strength + strength_note (variety of angle,
        how similar the refs are to each other, count). Raises ValueError if no usable face."""
        from .engine.findperson import build_reference
        return build_reference(self, name, photos, chosen)

    def find_person(self, ref: ReferenceSet, options: FindOptions,
                    progress: Optional[ProgressCallback] = None,
                    cancel: Optional[CancelToken] = None,
                    pause: Optional[PauseToken] = None) -> FindResult:
        """Stage "find_saved": score every stored face (fast, vectorised). Stage "find_new"
        (if scan_new_photos): run the normal scan pipeline on pending photos, scoring new
        faces as they come. Progress.faces_found = sure matches so far, Progress.people =
        possible matches so far (reused fields). Worker thread only."""
        from .engine.findperson import find_person
        return find_person(self, ref, options, progress, cancel, pause)

    def refine_find(self, result: FindResult, confirmed_face_ids: list[int],
                    rejected_face_ids: list[int], strictness: Optional[float] = None) -> FindResult:
        """Re-score using confirmed faces as extra references and rejected faces as
        negatives. Confirmed stay sure; rejected are dropped. Fast (no detection).
        Answers are cumulative: those already folded into `result` are kept, and a
        new answer for the same face replaces the old one."""
        from .engine.findperson import refine_find
        return refine_find(self, result, confirmed_face_ids, rejected_face_ids, strictness)

    def export_find(self, result: FindResult, options: FindExportOptions,
                    confirmed_face_ids: Optional[list[int]] = None,
                    rejected_face_ids: Optional[list[int]] = None,
                    removed_photo_ids: Optional[list[int]] = None,
                    progress: Optional[ProgressCallback] = None,
                    cancel: Optional[CancelToken] = None) -> dict[str, int]:
        """Export sure matches + confirmed possibles (minus removed/rejected). Unanswered
        possibles per options.unchecked. Same hard-link/copy/collision rules as export().
        Returns {"exported", "check", "linked", "copied", "skipped", "errors"} (+ "fallbacks")."""
        from .engine.findperson import export_find
        return export_find(self, result, options, confirmed_face_ids, rejected_face_ids,
                           removed_photo_ids, progress, cancel)

    def save_find_as_person(self, result: FindResult, name: str,
                            confirmed_face_ids: Optional[list[int]] = None,
                            rejected_face_ids: Optional[list[int]] = None) -> int:
        """Create (or reuse, if a person with this exact name exists) a named person
        and assign + lock the sure and confirmed faces. Returns person id."""
        from .engine.findperson import save_find_as_person
        return save_find_as_person(self, result, name, confirmed_face_ids, rejected_face_ids)

    # ---- helpers (not part of the UI contract) ----
    def export_dirs(self) -> list[str]:
        """Export output folders used before (scans skip them if inside root)."""
        try:
            return list(json.loads(self.db.get_meta("export_dirs", "[]")))
        except ValueError:
            return []

    def _remember_export_dir(self, d: str) -> None:
        d = str(Path(d).resolve())
        dirs = [x for x in self.export_dirs() if x != d]
        self.db.set_meta("export_dirs", json.dumps([d] + dirs[:19]))

    def _thumbs(self):
        from .engine.images import ThumbCache
        return ThumbCache(self.db.path.parent / "thumbs")

    def _centroids(self, person_ids) -> None:
        from .engine.cluster import update_centroids
        update_centroids(self.db, [p for p in person_ids if p is not None])

    def _drop_if_empty_unnamed(self, person_id: int) -> None:
        p = self.db.get_person(person_id)
        if p is not None and not p.name and p.face_count == 0:
            self.db.delete_person(person_id)


def _recent_file() -> Path:
    return app_data_dir() / "recent_roots.json"


def _remember_root(root: str) -> None:
    try:
        roots = Library.recent_roots()
    except Exception:
        roots = []
    norm = os.path.normcase(root)
    roots = [root] + [r for r in roots if os.path.normcase(r) != norm]
    tmp = _recent_file().with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(roots[:20], indent=1), encoding="utf-8")
        os.replace(tmp, _recent_file())
    except OSError:
        pass
