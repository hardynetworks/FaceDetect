"""Export: one folder per person under ExportOptions.output_dir.

Modes:
  hardlink  os.link (no extra disk space, same file as the original). Falls back to
            shutil.copy2 when linking fails (e.g. output on another drive or a FAT/exFAT
            volume); fallbacks are counted.
  copy      shutil.copy2.
  shortcut  A real Windows .lnk needs COM/pywin32, so this mode creates a symbolic
            link instead (works on Windows with Developer Mode or admin rights, and on
            Linux/macOS) and falls back to a copy when symlinks are not allowed.

Originals are never moved or modified. Re-running is idempotent: a target that
already exists with the same size as its source is left alone. Same file names
from different folders get " (2)", " (3)"... (assigned in sorted path order, so
the names are stable between runs). Optional XMP sidecars (<photo stem>.xmp
next to the ORIGINAL) carry dc:subject + MWG-RS face regions with person names;
an existing sidecar not written by FaceSort is never overwritten.
"""
from __future__ import annotations

import os
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Optional
from xml.sax.saxutils import escape

from .pipeline import EXPORT_MARKER

_BAD = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
NO_FACE = "_No_Face"
XMP_MARK = "FaceSort"


def safe_folder_name(name: str, fallback: str = "Unnamed") -> str:
    s = _BAD.sub("", name or "").strip()
    s = s.rstrip(". ").strip()
    if not s:
        s = fallback
    if s.split(".")[0].upper() in _RESERVED:
        s = "_" + s
    return s[:120].rstrip(". ")


def folder_for(person_id: int, name: Optional[str]) -> str:
    if name:
        return safe_folder_name(name, f"Person_{person_id:03d}")
    return f"Unnamed_{person_id:03d}"


def _place(src: str, dst: str, mode: str, stats: dict) -> None:
    if mode == "hardlink":
        try:
            os.link(src, dst)
            stats["linked"] += 1
            return
        except OSError:
            stats["fallbacks"] += 1
    elif mode == "shortcut":
        try:
            os.symlink(src, dst)
            stats["linked"] += 1
            return
        except (OSError, NotImplementedError):
            stats["fallbacks"] += 1
    shutil.copy2(src, dst)
    stats["copied"] += 1


def mark_export_dir(out: Path) -> None:
    """Create `out` and drop the marker file that makes later scans skip it."""
    out.mkdir(parents=True, exist_ok=True)
    try:
        (out / EXPORT_MARKER).write_text("FaceSort export folder; skipped by scans.\n")
    except OSError:
        pass


def place_unique(src: str, d: Path, used: dict[str, str], mode: str, stats: dict) -> Optional[str]:
    """Put `src` into folder `d` under its own name, or "name (2).ext", "(3)"... when that
    name is taken by another file in this run (`used`, lower-case name -> source) or by an
    existing file of a different size. An existing target with the same size counts as
    already exported (stats["skipped"]). Returns the file name used, or None on error
    (stats["errors"])."""
    name = os.path.basename(src)
    stem, ext = os.path.splitext(name)
    try:
        src_size = os.path.getsize(src)
    except OSError:
        stats["errors"] += 1
        return None
    n = 1
    while True:
        cand = name if n == 1 else f"{stem} ({n}){ext}"
        key = cand.lower()
        dst = d / cand
        if key in used:
            n += 1
            continue
        if os.path.lexists(dst):
            try:
                same = os.path.getsize(dst) == src_size
            except OSError:
                same = False
            if same:
                stats["skipped"] += 1
                break
            n += 1
            continue
        try:
            _place(src, str(dst), mode, stats)
        except OSError:
            stats["errors"] += 1
            return None
        break
    used[key] = src
    return cand


def _xmp(names: list[str], regions: list[tuple[str, float, float, float, float]], w: int, h: int) -> str:
    subj = "".join(f"<rdf:li>{escape(n)}</rdf:li>" for n in names)
    regs = "".join(
        f"""
     <rdf:li rdf:parseType="Resource">
      <mwg-rs:Name>{escape(n)}</mwg-rs:Name>
      <mwg-rs:Type>Face</mwg-rs:Type>
      <mwg-rs:Area stArea:x="{x:.5f}" stArea:y="{y:.5f}" stArea:w="{rw:.5f}" stArea:h="{rh:.5f}" stArea:unit="normalized"/>
     </rdf:li>""" for n, x, y, rw, rh in regions)
    return f"""<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="{XMP_MARK}">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:dc="http://purl.org/dc/elements/1.1/"
    xmlns:mwg-rs="http://www.metadataworkinggroup.com/schemas/regions/"
    xmlns:stDim="http://ns.adobe.com/xap/1.0/sType/Dimensions#"
    xmlns:stArea="http://ns.adobe.com/xmp/sType/Area#"
    xmlns:xmp="http://ns.adobe.com/xap/1.0/">
   <xmp:CreatorTool>{XMP_MARK}</xmp:CreatorTool>
   <dc:subject><rdf:Bag>{subj}</rdf:Bag></dc:subject>
   <mwg-rs:Regions rdf:parseType="Resource">
    <mwg-rs:AppliedToDimensions stDim:w="{w}" stDim:h="{h}" stDim:unit="pixel"/>
    <mwg-rs:RegionList><rdf:Bag>{regs}
    </rdf:Bag></mwg-rs:RegionList>
   </mwg-rs:Regions>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>
"""


def write_xmp_sidecars(db, stats: dict) -> None:
    rows = db.conn.execute("""
        SELECT ph.path, ph.width, ph.height, f.x1, f.y1, f.x2, f.y2, p.name
        FROM faces f JOIN photos ph ON ph.id=f.photo_id JOIN people p ON p.id=f.person_id
        WHERE p.name IS NOT NULL AND p.hidden=0 ORDER BY ph.path""").fetchall()
    by_sidecar: dict[str, dict] = defaultdict(lambda: {"names": [], "regions": [], "w": 0, "h": 0})
    for path, w, h, x1, y1, x2, y2, name in rows:
        sc = str(Path(path).with_suffix(".xmp"))
        d = by_sidecar[sc]
        if name not in d["names"]:
            d["names"].append(name)
        if w and h:
            d["w"], d["h"] = w, h
            d["regions"].append((name, (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h))
    for sc, d in by_sidecar.items():
        try:
            if os.path.exists(sc):
                with open(sc, "r", encoding="utf-8", errors="ignore") as f:
                    if f'x:xmptk="{XMP_MARK}"' not in f.read(400):
                        stats["xmp_skipped"] += 1
                        continue
            with open(sc, "w", encoding="utf-8") as f:
                f.write(_xmp(d["names"], d["regions"], d["w"], d["h"]))
            stats["xmp_written"] += 1
        except OSError:
            stats["xmp_skipped"] += 1


def plan(db, options) -> dict[str, list[str]]:
    """{folder name: sorted source paths}."""
    people = {r[0]: (r[1], bool(r[2])) for r in db.conn.execute("SELECT id, name, hidden FROM people")}
    by_person: dict[int, set[str]] = defaultdict(set)
    if options.group_photos_in_each:
        for pid, path in db.iter_person_photo_paths():
            by_person[pid].add(path)
    else:
        # a group photo goes only to the person with the largest face in it
        best: dict[str, tuple[float, int]] = {}
        for pid, path, area in db.conn.execute("""
                SELECT f.person_id, ph.path, (f.x2-f.x1)*(f.y2-f.y1) FROM faces f
                JOIN photos ph ON ph.id=f.photo_id JOIN people p ON p.id=f.person_id
                WHERE p.hidden=0"""):
            if path not in best or area > best[path][0]:
                best[path] = (area, pid)
        for path, (_a, pid) in best.items():
            by_person[pid].add(path)
    folders: dict[str, set[str]] = defaultdict(set)
    for pid, paths in by_person.items():
        if pid not in people:
            continue
        name, hidden = people[pid]
        if hidden or (not name and not options.include_unnamed):
            continue
        if len(paths) < max(1, options.min_photos):
            continue
        folders[folder_for(pid, name)].update(paths)
    if options.include_no_face:
        nf = [p.path for p in db.photos_without_faces()]
        if nf:
            folders[NO_FACE].update(nf)
    return {k: sorted(v) for k, v in folders.items()}


def run_export(db, options, progress=None, cancel=None) -> tuple[dict[str, int], dict[str, int]]:
    """Returns ({folder: file_count}, stats{linked, copied, skipped, fallbacks, errors, ...})."""
    from ..library import Progress
    out = Path(options.output_dir)
    if not str(options.output_dir):
        raise ValueError("ExportOptions.output_dir is empty")
    mark_export_dir(out)
    folders = plan(db, options)
    total = sum(len(v) for v in folders.values())
    stats = {"linked": 0, "copied": 0, "skipped": 0, "fallbacks": 0, "errors": 0,
             "xmp_written": 0, "xmp_skipped": 0}
    result: dict[str, int] = {}
    done = 0
    mode = options.mode
    for folder, paths in sorted(folders.items()):
        d = out / folder
        d.mkdir(parents=True, exist_ok=True)
        used: dict[str, str] = {}
        count = 0
        for src in paths:
            if cancel is not None and cancel.cancelled:
                result[folder] = count
                return result, stats
            done += 1
            if place_unique(src, d, used, mode, stats) is not None:
                count += 1
            if progress and (done % 25 == 0 or done == total):
                progress(Progress("export", done, total, message=folder))
        result[folder] = count
    if options.write_xmp:
        write_xmp_sidecars(db, stats)
    if progress:
        progress(Progress("done", total, total, message="Export finished"))
    return result, stats
