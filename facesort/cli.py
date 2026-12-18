"""Command line interface.

    python -m facesort scan <root> [--device auto|cuda|directml|cpu] [--fast] [--strictness 0.55]
    python -m facesort export <root> <out> [--mode hardlink|copy|shortcut] [--xmp] [--no-unnamed] [--no-noface]
    python -m facesort people <root>
    python -m facesort find <root> --ref a.jpg b.jpg ... --name "Grandpa Joe" --out <dir>
                       [--strictness 0.55] [--include-possible] [--by-year] [--mode hardlink|copy]
    python -m facesort dupes <folder> [--level exact|near|similar] [--sensitivity 0.5] [--window 120]
                       [--recycle | --move-to DIR] [--dry-run] [--device auto|cuda|directml|cpu]
    python -m facesort devices
    python -m facesort models download [--fast]
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time

from .library import (CancelToken, ExportOptions, FindExportOptions, FindOptions, Library, Progress,
                      ScanOptions)


def _fmt_eta(s: float) -> str:
    if s <= 0:
        return "--:--"
    s = int(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:02d}:{s % 60:02d}"


class LineProgress:
    """Prints progress on one console line."""

    def __init__(self, stream=None):
        self.stream = stream or sys.stderr
        self.last_stage = None
        self.last_t = 0.0

    def __call__(self, p: Progress) -> None:
        now = time.monotonic()
        if p.stage == self.last_stage and now - self.last_t < 0.1 and p.done != p.total:
            return
        self.last_t = now
        if self.last_stage is not None and p.stage != self.last_stage:
            self.stream.write("\n")
        self.last_stage = p.stage
        if p.stage == "detect":
            line = (f"detect {p.done}/{p.total} photos  {p.faces_found} faces  "
                    f"{p.rate:.1f}/s  eta {_fmt_eta(p.eta_seconds)}  {p.message}")
        elif p.stage == "download":
            line = f"download {p.done >> 20}/{p.total >> 20} MB  {p.message}"
        elif p.total:
            line = f"{p.stage} {p.done}/{p.total}  {p.message}"
        else:
            line = f"{p.stage} {p.done or ''}  {p.message}"
        width = shutil.get_terminal_size((100, 20)).columns - 1
        self.stream.write("\r" + line[:width].ljust(width))
        self.stream.flush()

    def end(self) -> None:
        if self.last_stage is not None:
            self.stream.write("\n")
            self.stream.flush()
            self.last_stage = None


def _cmd_scan(a) -> int:
    quality = "fast" if a.fast else "accurate"
    prog = LineProgress()
    if not Library.models_ready(quality):
        print("Face models not found; downloading...", file=sys.stderr)
        Library.download_models(quality, prog)
        prog.end()
    lib = Library.open(a.root)
    cancel = CancelToken()
    opts = ScanOptions(device=a.device, quality=quality, strictness=a.strictness)
    if a.max_side:
        opts.max_side = a.max_side
    t0 = time.monotonic()
    try:
        lib.scan(opts, prog, cancel)
    except KeyboardInterrupt:
        cancel.cancel()
        prog.end()
        lib.db.commit()
        print("Cancelled; run the same command again to resume.")
        return 130
    prog.end()
    s = lib.stats()
    summ = getattr(lib, "last_scan_summary", {})
    dt = time.monotonic() - t0
    n = summ.get("processed", 0)
    print(f"Scanned {n} new photos in {dt:.1f}s ({n / dt if dt else 0:.2f} photos/s) on "
          f"{summ.get('device', '-')}; duplicates skipped: {summ.get('duplicates', 0)}, "
          f"errors: {summ.get('errors', 0)}")
    print(f"Library: {s['photos']} photos, {s['faces']} faces, {s['people']} people, "
          f"{s['unassigned']} unassigned faces, {s['no_face']} photos without faces")
    lib.close()
    return 0


def _cmd_export(a) -> int:
    lib = Library.open(a.root)
    prog = LineProgress()
    opts = ExportOptions(output_dir=a.out, mode=a.mode, write_xmp=a.xmp,
                         include_unnamed=not a.no_unnamed, include_no_face=not a.no_noface,
                         min_photos=a.min_photos)
    res = lib.export(opts, prog)
    prog.end()
    for folder, n in sorted(res.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"{n:6d}  {folder}")
    st = getattr(lib, "last_export_stats", {})
    print(f"linked {st.get('linked', 0)}, copied {st.get('copied', 0)}, already there {st.get('skipped', 0)}, "
          f"link fallbacks {st.get('fallbacks', 0)}, errors {st.get('errors', 0)}")
    lib.close()
    return 0


def _cmd_find(a) -> int:
    prog = LineProgress()
    if not Library.models_ready("accurate"):
        print("Face models not found; downloading...", file=sys.stderr)
        Library.download_models("accurate", prog)
        prog.end()
    lib = Library.open(a.root)
    photos = lib.analyze_reference_photos(a.ref, a.device)
    for i, ph in enumerate(photos, 1):
        print(f"ref {i}: {ph.path}  {ph.status}: {ph.note}")
    try:
        ref = lib.build_reference(a.name, photos)
    except ValueError as e:
        print(f"Cannot search: {e}", file=sys.stderr)
        lib.close()
        return 2
    print(f"Reference: {ref.strength}. {ref.strength_note}")
    cancel = CancelToken()
    opts = FindOptions(strictness=a.strictness, scan_new_photos=not a.no_scan,
                       scan_options=ScanOptions(device=a.device))
    try:
        res = lib.find_person(ref, opts, prog, cancel)
    except KeyboardInterrupt:
        cancel.cancel()
        prog.end()
        lib.db.commit()
        print("Cancelled.")
        return 130
    prog.end()
    print(f"Searched {res.searched_photos} photos in {res.seconds:.1f}s: "
          f"{len(res.sure)} sure, {len(res.possible)} possible matches")
    confirmed = [m.face_id for m in res.possible] if a.include_possible else []
    st = lib.export_find(res, FindExportOptions(output_dir=a.out, mode=a.mode, by_year=a.by_year,
                                                unchecked="skip" if a.include_possible else "subfolder"),
                         confirmed_face_ids=confirmed, progress=prog)
    prog.end()
    print(f"Exported {st['exported']} photos to {a.out}"
          + (f", {st['check']} to check in {a.out}{os_sep()}Check" if st["check"] else "")
          + f" (linked {st['linked']}, copied {st['copied']}, already there {st['skipped']},"
            f" errors {st['errors']})")
    lib.close()
    return 0


def os_sep() -> str:
    import os
    return os.sep


def _cmd_people(a) -> int:
    lib = Library.open(a.root)
    people = lib.people(include_hidden=a.all)
    for p in people:
        print(f"{p.id:5d}  {p.display_name:30s}  {p.photo_count:6d} photos  {p.face_count:6d} faces"
              + ("  (hidden)" if p.hidden else ""))
    s = lib.stats()
    print(f"{len(people)} people; {s['unassigned']} faces waiting for review")
    lib.close()
    return 0


def _fmt_mb(n: int) -> str:
    return f"{n / 1e6:.1f} MB"


def _cmd_dupes(a) -> int:
    from .duplicates import DupAction, DuplicateFinder, DupOptions
    prog = LineProgress()
    if a.level == "similar" and not DuplicateFinder.model_ready():
        print("Image model not found; downloading...", file=sys.stderr)
        DuplicateFinder.download_model(prog)
        prog.end()
        if not DuplicateFinder.model_ready():
            print("Could not install the image model.", file=sys.stderr)
            return 1
    finder = DuplicateFinder(a.folder)
    opts = DupOptions(level=a.level, sensitivity=a.sensitivity,
                      time_window_s=a.window if a.window and a.window > 0 else None,
                      include_subfolders=not a.no_subfolders, min_file_bytes=a.min_bytes, device=a.device)
    if a.move_to:
        opts.skip_dirs.append(a.move_to)
    cancel = CancelToken()
    try:
        res = finder.scan(opts, prog, cancel)
    except KeyboardInterrupt:
        cancel.cancel()
        prog.end()
        print("Cancelled.")
        return 130
    prog.end()
    extras: list[str] = []
    for g in res.groups:
        k = g.keeper
        print(f"#{g.id} {g.kind}: {len(g.photos)} photos, {_fmt_mb(g.reclaimable_bytes)} reclaimable")
        print(f"  keep   {k.path}  ({k.width}x{k.height}, {_fmt_mb(k.size)}; {', '.join(k.reasons)})")
        for p in g.photos:
            if not p.keep:
                extras.append(p.path)
                print(f"  extra  {p.path}  ({p.width}x{p.height}, {_fmt_mb(p.size)}; {p.kind} {p.similarity:.2f})")
    print(f"{len(res.groups)} groups in {res.scanned} photos ({res.computed} read, the rest cached), "
          f"{len(extras)} extra copies, {_fmt_mb(res.reclaimable_bytes)} reclaimable, {res.seconds:.1f}s")
    if not (a.recycle or a.move_to) or not extras:
        return 0
    verb = "recycle" if a.recycle else f"move to {a.move_to}"
    if a.dry_run:
        print(f"Dry run: would {verb} {len(extras)} files ({_fmt_mb(res.reclaimable_bytes)}).")
        return 0
    action = DupAction(mode="recycle" if a.recycle else "move", move_to=a.move_to or "", paths=extras)
    st = finder.act(action, prog)
    prog.end()
    print(f"{verb}: {st['done']} files ({_fmt_mb(st['bytes'])}), errors {st['errors']}. "
          f"Log: {finder.last_log_path}")
    return 0 if not st["errors"] else 1


def _cmd_devices(a) -> int:
    for d in Library.available_devices():
        print(f"{d.key:9s} {'yes' if d.available else 'no ':3s}  {d.label}")
    return 0


def _cmd_models(a) -> int:
    quality = "fast" if a.fast else "accurate"
    if a.action == "download":
        prog = LineProgress()
        Library.download_models(quality, prog)
        prog.end()
    print("ready" if Library.models_ready(quality) else "missing")
    return 0 if Library.models_ready(quality) else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="facesort", description="Group photos by the people in them.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan", help="find and group faces under a photo folder")
    s.add_argument("root")
    s.add_argument("--device", default="auto", choices=["auto", "cuda", "directml", "cpu"])
    s.add_argument("--fast", action="store_true", help="smaller, faster models (buffalo_s)")
    s.add_argument("--strictness", type=float, default=0.55)
    s.add_argument("--max-side", type=int, default=0, help="downscale before detection (default 1600)")
    s.set_defaults(fn=_cmd_scan)
    e = sub.add_parser("export", help="build one folder per person")
    e.add_argument("root")
    e.add_argument("out")
    e.add_argument("--mode", default="hardlink", choices=["hardlink", "copy", "shortcut"])
    e.add_argument("--xmp", action="store_true", help="write XMP sidecars with person names")
    e.add_argument("--no-unnamed", action="store_true")
    e.add_argument("--no-noface", action="store_true")
    e.add_argument("--min-photos", type=int, default=1)
    e.set_defaults(fn=_cmd_export)
    f = sub.add_parser("find", help="find one person from a few reference photos and export their photos")
    f.add_argument("root")
    f.add_argument("--ref", nargs="+", required=True, help="4-5 photos of the person")
    f.add_argument("--name", required=True)
    f.add_argument("--out", required=True, help="folder to put their photos in")
    f.add_argument("--strictness", type=float, default=0.55)
    f.add_argument("--include-possible", action="store_true",
                   help="export possible matches too (default: they go to <out>/Check)")
    f.add_argument("--by-year", action="store_true", help="<out>/<YYYY>/ subfolders")
    f.add_argument("--mode", default="hardlink", choices=["hardlink", "copy"])
    f.add_argument("--device", default="auto", choices=["auto", "cuda", "directml", "cpu"])
    f.add_argument("--no-scan", action="store_true", help="only search photos scanned before")
    f.set_defaults(fn=_cmd_find)
    p = sub.add_parser("people", help="list people")
    p.add_argument("root")
    p.add_argument("--all", action="store_true", help="include hidden people")
    p.set_defaults(fn=_cmd_people)
    u = sub.add_parser("dupes", help="find duplicate / similar photos in any folder")
    u.add_argument("folder")
    u.add_argument("--level", default="near", choices=["exact", "near", "similar"])
    u.add_argument("--sensitivity", type=float, default=0.5, help="0 = only very close matches, 1 = looser")
    u.add_argument("--window", type=float, default=120.0,
                   help="similar: only group photos taken within this many seconds (0 = any time)")
    act = u.add_mutually_exclusive_group()
    act.add_argument("--recycle", action="store_true", help="send the extra copies to the Recycle Bin")
    act.add_argument("--move-to", metavar="DIR", default="", help="move the extra copies into DIR")
    u.add_argument("--dry-run", action="store_true", help="only say what --recycle/--move-to would do")
    u.add_argument("--min-bytes", type=int, default=10_000)
    u.add_argument("--no-subfolders", action="store_true")
    u.add_argument("--device", default="auto", choices=["auto", "cuda", "directml", "cpu"])
    u.set_defaults(fn=_cmd_dupes)
    d = sub.add_parser("devices", help="list GPUs / CPU")
    d.set_defaults(fn=_cmd_devices)
    m = sub.add_parser("models", help="manage face models")
    m.add_argument("action", choices=["download", "status"])
    m.add_argument("--fast", action="store_true")
    m.set_defaults(fn=_cmd_models)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return int(a.fn(a) or 0)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
