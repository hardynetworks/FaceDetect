"""Smoke tests for the desktop UI, run against the in-memory FakeLibrary.

Run headless:  QT_QPA_PLATFORM=offscreen python -m pytest -q tests/test_ui_smoke.py
Set FACESORT_SHOTS_DIR to keep the screenshots test_screenshots takes.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QItemSelectionModel, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from facesort.ui import fake_library  # noqa: E402
from facesort.ui.fake_library import DEMO_ROOT, FakeLibrary  # noqa: E402


def pump(seconds: float = 0.05) -> None:
    end = time.monotonic() + seconds
    while True:
        QApplication.processEvents()
        if time.monotonic() >= end:
            break
        time.sleep(0.005)


def wait_until(pred, timeout: float = 15.0, msg: str = "condition") -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        QApplication.processEvents()
        if pred():
            return
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for {msg}")


class Recorder:
    def __init__(self):
        self.errors: list = []
        self.opened: list = []


@pytest.fixture
def rec(monkeypatch, tmp_path):
    monkeypatch.setenv("FACESORT_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("FACESORT_DEMO_PEOPLE", raising=False)
    monkeypatch.delenv("FACESORT_DEMO_PREFILL", raising=False)
    fake_library.reset()
    monkeypatch.setattr(FakeLibrary, "TIME_SCALE", 0.05)
    r = Recorder()
    from facesort.ui import main_window, person_panel, review_page, widgets

    def fake_error(parent, title, message, details=""):
        r.errors.append((title, message, details))

    for mod in (widgets, person_panel, review_page, main_window):
        monkeypatch.setattr(mod, "show_error", fake_error)

    class FakeDS:
        @staticmethod
        def openUrl(url):
            r.opened.append(url.toLocalFile())
            return True

    monkeypatch.setattr(widgets, "QDesktopServices", FakeDS)
    return r


@pytest.fixture
def win(rec):
    from facesort.ui.app import build
    _app, w = build(["facesort", "--demo"])
    w.resize(1440, 900)
    w.show()
    pump(0.2)
    wait_until(lambda: w.scan_page.devices, msg="device detection")
    yield w
    w.shutdown()
    w.close()
    w.deleteLater()
    pump(0.05)


# --------------------------------------------------------------------------- basics


def test_backend_choice(monkeypatch):
    from facesort.library import Library
    from facesort.ui.app import choose_backend, want_demo
    monkeypatch.delenv("FACESORT_DEMO", raising=False)
    assert choose_backend(False) is Library            # real library is the default
    assert choose_backend(True) is FakeLibrary
    assert want_demo(["facesort", "--demo"])
    assert not want_demo(["facesort"])
    monkeypatch.setenv("FACESORT_DEMO", "1")
    assert want_demo(["facesort"])


def test_app_constructs(win):
    from facesort.ui.main_window import PAGE_PEOPLE, PAGE_REVIEW
    assert "FaceSort" in win.windowTitle()
    assert win.root == DEMO_ROOT
    assert win.current_page() == PAGE_PEOPLE
    assert win.people_page.model.rowCount() == 15
    assert win.nav[PAGE_PEOPLE]._count == 15
    assert win.nav[PAGE_REVIEW]._count == 38
    assert win.nav[PAGE_PEOPLE].accessibleName() == "People, 15"
    assert not win.windowIcon().isNull()


def test_each_page_shows(win):
    for page in range(5):
        win.show_page(page)
        pump(0.05)
        assert win.stack.currentIndex() == page
        assert win.stack.currentWidget().isVisible()
        assert win.nav[page].isChecked()
        assert not win.grab().isNull()
    # keyboard shortcut Ctrl+3 -> review queue
    QTest.keyClick(win, Qt.Key.Key_3, Qt.KeyboardModifier.ControlModifier)
    pump(0.05)
    assert win.current_page() == 2
    assert win.review_page.grid.model().rowCount() == 38


def test_select_person_fills_panel(win):
    page = win.people_page
    second = page.model.rows[1]
    assert page.select_person(second.id)
    pump(0.05)
    panel = page.panel
    assert panel.person.id == second.id
    assert panel.title.text() == second.display_name
    assert panel.name_edit.text() == (second.name or "")
    faces = panel.faces.model_.faces
    assert len(faces) == min(60, second.face_count)
    assert panel.photos_btn.text() == f"Open photos ({second.photo_count})"
    # thumbnails load on worker threads and land in the cache
    wait_until(lambda: win.loader.peek(("face", faces[0].id, 160)) is not None, msg="face thumbnail")
    wait_until(lambda: win.loader.peek(("cover", second.id, 160)) is not None, msg="cover thumbnail")
    # clicking a card in the grid selects it too
    idx = page.model.index(4)
    rect = page.grid.visualRect(idx)
    QTest.mouseClick(page.grid.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
    pump(0.05)
    assert panel.person.id == page.model.rows[4].id


def test_rename(win):
    page = win.people_page
    unnamed = next(p for p in page.model.rows if p.name is None)
    page.select_person(unnamed.id)
    edit = page.panel.name_edit
    edit.setFocus()
    edit.clear()
    QTest.keyClicks(edit, "Grandpa Joe")
    QTest.keyClick(edit, Qt.Key.Key_Return)
    pump(0.05)
    assert win.lib.person(unnamed.id).name == "Grandpa Joe"
    row = page.model.row_of(unnamed.id)
    assert page.model.index(row).data() == "Grandpa Joe"
    assert page.panel.title.text() == "Grandpa Joe"
    # clearing the name makes it unnamed again
    edit.clear()
    QTest.keyClick(edit, Qt.Key.Key_Return)
    pump(0.05)
    assert win.lib.person(unnamed.id).name is None


def test_fix_groups(win, rec):
    page, panel = win.people_page, win.people_page.panel
    mom = page.model.rows[0]
    page.select_person(mom.id)
    # merge suggestion banner (fake: Unnamed #7 looks like Mom)
    assert panel.banner.isVisibleTo(panel)
    other = panel._suggestion[0]
    # not this person: two faces go to the review queue
    sm = panel.faces.selectionModel()
    for r in (0, 1):
        sm.select(panel.faces.model_.index(r), QItemSelectionModel.SelectionFlag.Select)
    assert panel.not_btn.isEnabled()
    before_unassigned = win.lib.stats()["unassigned"]
    panel.remove_selected()
    pump(0.05)
    assert win.lib.person(mom.id).face_count == mom.face_count - 2
    assert win.lib.stats()["unassigned"] == before_unassigned + 2
    assert win.nav[2]._count == before_unassigned + 2
    # split three faces into a new person; the new person gets selected
    page.select_person(mom.id)
    for r in (0, 1, 2):
        panel.faces.selectionModel().select(panel.faces.model_.index(r), QItemSelectionModel.SelectionFlag.Select)
    panel.split_selected()
    pump(0.05)
    new_id = panel.person.id
    assert new_id != mom.id and win.lib.person(new_id).face_count == 3
    # merge the suggestion back into Mom
    page.select_person(mom.id)
    panel.merge_into(other)
    pump(0.05)
    assert win.lib.person(other) is None
    assert page.model.row_of(other) is None
    # hide
    page.select_person(new_id)
    panel.toggle_hidden()
    pump(0.05)
    assert win.lib.person(new_id).hidden
    assert page.model.row_of(new_id) is None
    assert not rec.errors


def test_open_photos(win, rec):
    page = win.people_page
    p = page.model.rows[2]
    page.select_person(p.id)
    page.panel.open_photos()
    pump(0.1)
    dlg = page.panel._photos_dialog
    assert dlg.isVisible()
    assert dlg.model.rowCount() == p.photo_count
    wait_until(lambda: win.loader.peek(("photo", dlg.model.photos[0].id, 256)) is not None, msg="photo thumbnail")
    dlg.grid.activated.emit(dlg.model.index(0))
    assert rec.opened == [dlg.model.photos[0].path]
    dlg.close()


def test_review_queue(win, rec):
    from facesort.ui.main_window import PAGE_REVIEW
    win.show_page(PAGE_REVIEW)
    rp = win.review_page
    grid = rp.grid
    assert grid.model().rowCount() == 38
    assert not rp.assign_btn.isEnabled()
    for r in (0, 1):
        grid.selectionModel().select(grid.model().index(r), QItemSelectionModel.SelectionFlag.Select)
    pump(0.02)
    assert rp.assign_btn.isEnabled() and rp.sel_label.text() == "2 selected"
    ids = grid.selected_face_ids()
    target = win.people_page.model.rows[0].id
    before = win.lib.person(target).face_count
    assert rp.assign_selected_to(target)
    assert win.lib.person(target).face_count == before + 2
    assert grid.model().rowCount() == 36
    assert all(f.id not in ids for f in grid.model_.faces)
    # new named person from three faces
    for r in (0, 1, 2):
        grid.selectionModel().select(grid.model().index(r), QItemSelectionModel.SelectionFlag.Select)
    pid = rp.create_person_from_selected("New Friend")
    assert pid is not None
    assert win.lib.person(pid).name == "New Friend" and win.lib.person(pid).face_count == 3
    assert win.people_page.model.row_of(pid) is not None
    assert win.nav[PAGE_REVIEW]._count == 33
    assert not rec.errors


def test_scan_runs_through_worker(win, rec, tmp_path):
    from facesort.ui.widgets import JobDialog
    sp = win.scan_page
    win.show_page(0)
    root = str(tmp_path / "photos")
    sp.src.setText(root)
    pump(0.6)                          # debounce + demo image count
    assert sp.start.isEnabled()
    assert "images found" in sp.count_label.text()
    sp.dst.setText(str(tmp_path / "out"))
    sp.strict.setValue(70)
    # models are missing -> the one-time download dialog comes first
    QTest.mouseClick(sp.start, Qt.MouseButton.LeftButton)
    pump(0.05)
    dlg = win.active_dialog
    assert isinstance(dlg, JobDialog) and dlg.state == "intro"
    progress = []
    dlg.start_btn.click()
    dlg.worker.progress.connect(progress.append)
    wait_until(lambda: win.scan_worker is not None, msg="scan start after download")
    assert FakeLibrary.models_ready("accurate")
    assert progress and progress[-1].total > 200_000
    # the scan runs on its own worker with its own Library
    w = win.scan_worker
    assert win.root == root and w.root == root
    assert win.strip.isVisible()
    seen = []
    w.progress.connect(seen.append)
    win.toggle_pause()
    assert w.paused and win.strip.pause.text() == "Resume"
    pump(0.15)
    win.toggle_pause()
    assert not w.paused
    finished = []
    win.scanFinished.connect(finished.append)
    wait_until(lambda: finished, timeout=30, msg="scan to finish")
    assert finished == [True]
    assert win.scan_worker is None and not win.strip.isVisible()
    stages = {p.stage for p in seen}
    assert {"detect", "cluster"} <= stages
    assert any(p.faces_found for p in seen)
    assert win.people_page.model.rowCount() == 15
    assert FakeLibrary.open(root).people()
    from facesort.ui.widgets import lib_setting
    assert lib_setting(root, "output_dir") == str(tmp_path / "out")
    assert abs(float(lib_setting(root, "strictness")) - 0.7) < 1e-6
    assert not rec.errors


def test_scan_cancel(win, rec, tmp_path):
    FakeLibrary.download_models("accurate")
    from facesort.library import ScanOptions
    finished = []
    win.scanFinished.connect(finished.append)
    win.start_scan(str(tmp_path / "p2"), ScanOptions())
    assert win.scan_worker is not None
    assert not win.scan_page.start.isEnabled()
    pump(0.1)
    win.cancel_scan(confirm=False)
    wait_until(lambda: finished, msg="cancel")
    assert finished == [False] and win.scan_worker is None
    assert not rec.errors


def test_export_flow(win, rec, tmp_path):
    from facesort.ui.widgets import set_lib_setting
    out = tmp_path / "Sorted"
    out.mkdir()
    set_lib_setting(win.root, "output_dir", str(out))
    win.show_page(3)
    pump(0.05)
    assert win.export_page.dst.text() == str(out)
    assert "15 person folders" in win.export_page.summary.text()
    dlg = win.start_export()
    assert dlg is not None
    wait_until(lambda: dlg.state == "done", msg="export to finish")
    assert dlg.open_btn.isVisible()
    assert "Created" in dlg.text.text()
    assert dlg.result_value["Mom"] == 341
    dlg.open_btn.click()
    pump(0.05)
    assert rec.opened == [str(out)]
    assert not dlg.isVisible()
    assert not rec.errors


def test_job_failure_shows_friendly_error(win, rec, monkeypatch, tmp_path):
    from facesort.config import app_data_dir
    from facesort.ui.widgets import set_lib_setting
    set_lib_setting(win.root, "output_dir", str(tmp_path))

    def boom(self, options, progress=None, cancel=None):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(FakeLibrary, "export", boom)
    win.start_export()
    wait_until(lambda: rec.errors, msg="error dialog")
    title, message, details = rec.errors[0]
    assert "Disk on fire" in message and "Traceback" in details
    log = (app_data_dir() / "facesort.log").read_text(encoding="utf-8")
    assert "disk on fire" in log


def test_recluster(win, rec):
    from facesort.ui.main_window import PAGE_SETTINGS
    win.show_page(PAGE_SETTINGS)
    dlg = win.start_recluster(0.6)
    wait_until(lambda: dlg.state == "done", msg="recluster")
    assert not rec.errors


def test_delete_library_data(win):
    root = win.root
    assert win.delete_library(confirm=False)
    assert win.lib is None and win.current_page() == 0
    assert root not in FakeLibrary.recent_roots()
    assert not win.nav[1].isEnabled()
    assert win.scan_page.src.text() == root


def test_settings_persist(rec):
    from facesort.ui.app import build
    from facesort.ui.widgets import app_settings
    _app, w = build(["facesort", "--demo"])
    w.resize(1200, 800)
    w.show()
    pump(0.1)
    w.shutdown()
    w.close()
    s = app_settings()
    assert s.value("last_library") == DEMO_ROOT
    assert s.value("window/geometry")
    _app, w2 = build(["facesort", "--demo"])
    pump(0.1)
    assert w2.root == DEMO_ROOT
    # restored from settings instead of the 1440x900 default (the offscreen platform's
    # 800x600 virtual screen clamps the restored size, so don't compare exact pixels)
    assert w2.width() < 1440
    w2.shutdown()
    w2.close()


def test_many_people_stays_fast(rec, monkeypatch):
    monkeypatch.setenv("FACESORT_DEMO_PEOPLE", "1500")
    monkeypatch.setenv("FACESORT_DEMO_PREFILL", "1")
    from facesort.ui.app import build
    _app, w = build(["facesort", "--demo"])
    w.resize(1440, 900)
    w.show()
    pump(0.1)
    t0 = time.monotonic()
    assert w.open_library("/tmp/big-library")
    w.show_page(1)
    w.grab()
    assert w.people_page.model.rowCount() == 1500
    assert time.monotonic() - t0 < 3.0
    grid = w.people_page.grid
    t0 = time.monotonic()
    for v in range(0, grid.verticalScrollBar().maximum(), 2000):
        grid.verticalScrollBar().setValue(v)
        grid.viewport().repaint()
    assert time.monotonic() - t0 < 3.0
    w.people_page.search.setText("Friend 1")
    pump(0.3)
    assert 0 < w.people_page.model.rowCount() < 1500
    w.shutdown()
    w.close()


def test_screenshots(win, tmp_path):
    out = Path(os.environ.get("FACESORT_SHOTS_DIR") or tmp_path)
    out.mkdir(parents=True, exist_ok=True)
    win.resize(1440, 900)
    win.show_page(1)
    pump(0.1)
    for key in [("cover", p.id, 160) for p in win.people_page.model.rows]:
        wait_until(lambda key=key: win.loader.is_known(key), msg=str(key))
    wait_until(lambda: win.loader.wait_idle(0.01), msg="thumbnails idle")
    pump(0.2)
    shot = win.grab()
    assert shot.width() >= 1440 * shot.devicePixelRatio() - 1
    assert shot.save(str(out / "people.png"))
    win.show_page(0)
    pump(0.6)
    assert win.grab().save(str(out / "scan.png"))
    assert (out / "people.png").stat().st_size > 10_000


# --------------------------------------------------------------------------- real Library (no models needed)


def _make_real_library(root: Path, rng):
    """Real photos on disk + a real database with two look-alike groups, then recluster."""
    import numpy as np
    from PIL import Image, ImageDraw
    from facesort.library import Library

    def unit(v):
        v = np.asarray(v, np.float32)
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    root.mkdir(parents=True)
    ids = unit(rng.normal(size=(2, 512)))
    lib = Library.open(root)
    db = lib.db
    n = 0
    for who in range(2):
        for k in range(8):
            p = root / f"p{who}_{k}.jpg"
            img = Image.new("RGB", (800, 600), (40 + 80 * who, 90, 140))
            ImageDraw.Draw(img).ellipse([300, 150, 500, 400], fill=(230, 190, 160))
            img.save(p, quality=85)
            st = p.stat()
            pid, _ = db.upsert_photo(str(p), st.st_size, st.st_mtime)
            emb = unit(ids[who] + 0.6 * rng.normal(size=512) / np.sqrt(512))[None, :]
            db.add_faces(pid, np.array([[300, 150, 500, 400]], np.float32), np.array([0.95], np.float32), None, emb)
            db.mark_photo(pid, "done", width=800, height=600)
            n += 1
    db.commit()
    lib.recluster(0.55)
    lib.close()
    return n


def test_real_library_integration(rec, tmp_path):
    np = pytest.importorskip("numpy")
    try:
        from facesort.library import Library
        Library.available_devices  # noqa: B018
        import facesort.engine.cluster  # noqa: F401
        import facesort.engine.images  # noqa: F401
    except ImportError as exc:                       # engine not installed in this environment
        pytest.skip(f"engine not available: {exc}")
    root = tmp_path / "Real Photos"
    _make_real_library(root, np.random.default_rng(3))
    from facesort.ui.app import build
    _app, w = build(["facesort"])                     # no --demo: the real Library
    assert w.backend is Library
    w.resize(1440, 900)
    w.show()
    assert w.open_library(str(root))
    w.show_page(1)
    pump(0.1)
    page = w.people_page
    assert page.model.rowCount() >= 2
    first = page.model.rows[0]
    page.select_person(first.id)
    faces = page.panel.faces.model_.faces
    assert faces
    wait_until(lambda: w.loader.peek(("face", faces[0].id, 160)) is not None, msg="real face thumbnail")
    wait_until(lambda: w.loader.peek(("cover", first.id, 160)) is not None, msg="real cover")
    page.panel.name_edit.setText("Alice")
    page.panel.save_name()
    assert w.lib.person(first.id).name == "Alice"
    out = tmp_path / "Sorted"
    from facesort.ui.widgets import set_lib_setting
    set_lib_setting(w.root, "output_dir", str(out))
    set_lib_setting(w.root, "export_mode", "copy")
    dlg = w.start_export()
    wait_until(lambda: dlg.state in ("done", "failed"), timeout=30, msg="real export")
    assert dlg.state == "done", rec.errors
    assert (out / "Alice").is_dir() and any((out / "Alice").iterdir())
    w.shutdown()
    w.close()
    assert not rec.errors


def test_real_scan_with_models(rec, tmp_path, monkeypatch):
    """Full GUI scan with the real engine. Opt-in: set FACESORT_TEST_MODELS_DIR to a
    models folder (containing buffalo_l/) and FACESORT_TESTPHOTOS to some photos."""
    import shutil
    models = os.environ.get("FACESORT_TEST_MODELS_DIR")
    photos = Path(os.environ.get("FACESORT_TESTPHOTOS", "/home/user/testphotos"))
    if not models or not Path(models, "buffalo_l").is_dir() or not photos.is_dir():
        pytest.skip("set FACESORT_TEST_MODELS_DIR (and FACESORT_TESTPHOTOS) to run")
    from facesort.config import app_data_dir
    (app_data_dir() / "models").symlink_to(Path(models).resolve(), target_is_directory=True) \
        if not (app_data_dir() / "models").exists() else None
    root = tmp_path / "photos"
    shutil.copytree(photos, root)
    from facesort.ui.app import build
    _app, w = build(["facesort"])
    w.resize(1440, 900)
    w.show()
    wait_until(lambda: w.scan_page.devices, timeout=60, msg="devices")
    finished = []
    w.scanFinished.connect(finished.append)
    w.scan_page.src.setText(str(root))
    w.scan_page.dst.setText(str(tmp_path / "out"))
    pump(0.6)
    w.scan_page.request_start()
    assert w.active_dialog is None, "models should already be installed"
    wait_until(lambda: finished, timeout=600, msg="real scan")
    assert finished == [True], rec.errors
    assert w.people_page.model.rowCount() >= 1
    shots = os.environ.get("FACESORT_SHOTS_DIR")
    if shots:
        page = w.people_page
        wait_until(lambda: all(w.loader.is_known(("cover", p.id, 160)) for p in page.model.rows), msg="covers")
        pump(0.3)
        w.grab().save(str(Path(shots) / "people_real.png"))
    w.shutdown()
    w.close()
    assert not rec.errors
