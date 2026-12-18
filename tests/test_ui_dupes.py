"""UI tests for the Duplicates page, run against FakeDuplicateFinder (and the FakeLibrary).

Run headless:  QT_QPA_PLATFORM=offscreen python -m pytest -q tests/test_ui_dupes.py
Set FACESORT_SHOTS_DIR to keep the screenshots (dupes_setup.png, dupes_scan.png, dupes_results.png).
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import Qt, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from facesort.ui import fake_duplicates, fake_library  # noqa: E402
from facesort.ui.fake_duplicates import FakeDuplicateFinder  # noqa: E402
from facesort.ui.fake_library import DEMO_ROOT, FakeLibrary  # noqa: E402


def pump(seconds: float = 0.05) -> None:
    end = time.monotonic() + seconds
    while True:
        QApplication.processEvents()
        if time.monotonic() >= end:
            break
        time.sleep(0.005)


def wait_until(pred, timeout: float = 20.0, msg: str = "condition") -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        QApplication.processEvents()
        if pred():
            return
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for {msg}")


def answer_next_box(seen: list, button: str = "default", tries: int = 200) -> None:
    """Click a button of the next modal QMessageBox (they run a nested event loop)."""
    def tick(n=tries):
        box = QApplication.activeModalWidget()
        if isinstance(box, QMessageBox) and box.isVisible():
            seen.append(box.text() + "\n" + box.informativeText())
            if button == "default":
                b = box.defaultButton()
            else:
                b = next(x for x in box.buttons() if box.buttonRole(x) == QMessageBox.ButtonRole.RejectRole
                         or x.text().replace("&", "") in ("Close", "Cancel"))
            b.click()
        elif n > 0:
            QTimer.singleShot(20, lambda: tick(n - 1))
    QTimer.singleShot(20, tick)


@pytest.fixture
def rec(monkeypatch, tmp_path):
    monkeypatch.setenv("FACESORT_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("FACESORT_DEMO_PEOPLE", raising=False)
    monkeypatch.delenv("FACESORT_DEMO_PREFILL", raising=False)
    fake_library.reset()
    fake_duplicates.reset()
    monkeypatch.setattr(FakeLibrary, "TIME_SCALE", 0.05)
    monkeypatch.setattr(FakeDuplicateFinder, "TIME_SCALE", 0.05)
    r = type("Rec", (), {})()
    r.errors, r.opened = [], []
    from facesort.ui import main_window, widgets

    def fake_error(parent, title, message, details=""):
        r.errors.append((title, message, details))

    for mod in (widgets, main_window):
        monkeypatch.setattr(mod, "show_error", fake_error, raising=False)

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
    yield w
    w.shutdown()
    w.close()
    w.deleteLater()
    pump(0.05)


def open_dupes(win):
    from facesort.ui.main_window import PAGE_DUPES
    win.show_page(PAGE_DUPES)
    pump(0.05)
    return win.dupes_page


def run_check(win, level: str = "near"):
    from facesort.ui.dupes_page import VIEW_RESULTS
    d = open_dupes(win)
    d.setup.level_radios[level].setChecked(True)
    d.setup.request_start()
    wait_until(lambda: d.view() == VIEW_RESULTS and not d.busy, msg="duplicate check to finish")
    pump(0.05)
    return d


def all_paths(result) -> set:
    return {p.path for g in result.groups for p in g.photos}


# --------------------------------------------------------------------------- tests


def test_nav_item_and_setup(win):
    from facesort.duplicates import DuplicateFinder
    from facesort.ui.app import choose_dupes_backend
    from facesort.ui.dupes_page import VIEW_SETUP
    from facesort.ui.main_window import PAGE_DUPES, PAGE_FIND
    assert choose_dupes_backend(True) is FakeDuplicateFinder
    assert choose_dupes_backend(False) is DuplicateFinder
    assert win.dupes_backend is FakeDuplicateFinder
    nav = [b.text() for b in win.nav_group.buttons()]
    assert nav[:4] == ["New scan", "Find a person", "Duplicates", "People"]
    assert win.nav[PAGE_DUPES]._tag == "New" and win.nav[PAGE_FIND]._tag == "New"
    assert "Ctrl+Shift+D" in win.nav[PAGE_DUPES].toolTip()
    QTest.keyClick(win, Qt.Key.Key_D, Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
    pump(0.05)
    assert win.current_page() == PAGE_DUPES and win.nav[PAGE_DUPES].isChecked()
    d = win.dupes_page
    assert d.isVisible() and d.view() == VIEW_SETUP
    s = d.setup
    assert s.folder.text() == DEMO_ROOT                      # defaults to the library root
    assert s.subfolders.isChecked()
    assert s.level() == "near" and s.level_cards["near"].property("selected") == "true"
    assert not s.time_row.isVisible()
    s.level_radios["similar"].setChecked(True)
    pump(0.02)
    assert s.time_row.isVisible() and s.window.currentText() == "2 minutes"
    assert [s.window.itemText(i) for i in range(s.window.count())] == \
        ["30 seconds", "2 minutes", "10 minutes", "1 hour", "Any time"]
    assert "90 MB" in s.model_label.text()
    o = s.options()
    assert o.level == "similar" and o.time_window_s == 120.0 and o.include_subfolders
    s.window.setCurrentIndex(4)
    assert s.options().time_window_s is None
    s.level_radios["exact"].setChecked(True)
    assert not s.sens.isEnabled()
    assert s.start.isEnabled()


def test_scan_runs_and_lists_groups(win, rec):
    from facesort.ui.dupes_page import VIEW_RESULTS, VIEW_SCAN
    d = open_dupes(win)
    seen = []
    d.setup.request_start()
    assert d.view() == VIEW_SCAN and d.busy
    d.scan_worker.progress.connect(seen.append)
    assert d.scan.pause.isEnabled()
    d.toggle_pause()
    assert d.scan_worker.paused and d.scan.pause.text() == "Resume"
    pump(0.1)
    d.toggle_pause()
    wait_until(lambda: d.view() == VIEW_RESULTS, msg="results")
    assert not d.busy
    stages = {p.stage for p in seen}
    assert {"hash", "group", "done"} <= stages, stages
    assert "embed" not in stages                              # near: no GPU stage
    r = d.results
    res = r.result
    assert res.groups and r.groups.model_.rowCount() == len(res.groups)
    kinds = {g.kind for g in res.groups}
    assert kinds == {"exact", "near"}
    extra = sum(len(g.photos) - 1 for g in res.groups)
    assert r.summary.text().startswith(f"{len(res.groups)} groups · {extra:,} extra copies · ")
    assert r.summary.text().endswith("can be freed")
    assert r.chips["exact"].text().startswith("Exact copies") and not r.chips["similar"].isVisible()
    # first group is selected and shown side by side
    g = r.current_group()
    assert g is not None and r.panel.group is g
    assert len(r.panel.cards) == len(g.photos)
    # selecting another group shows its photos
    r.select_group(3)
    pump(0.05)
    g = r.current_group()
    assert r.panel.group is g and [c.photo.path for c in r.panel.cards] == [p.path for p in g.photos]
    keeper = next(c for c in r.panel.cards if c.photo.keep)
    assert keeper.keep.isChecked() and keeper.thumb.ribbon.startswith("Keep")
    assert all(not c.keep.isChecked() for c in r.panel.cards if not c.photo.keep)
    assert all(c.thumb.pill for c in r.panel.cards if not c.photo.keep)
    # thumbnails load lazily through the worker threads
    wait_until(lambda: r.loader.peek(("dup", g.photos[0].path, 640)) is not None, msg="thumbnail")
    # double-click opens the photo in the default viewer
    QTest.mouseDClick(r.panel.cards[0], Qt.MouseButton.LeftButton)
    assert rec.opened[-1] == r.panel.cards[0].photo.path
    # filter + sort
    r.set_filter("near")
    assert all(x.kind == "near" for x in r.groups.model_.groups)
    r.set_sort("copies")
    sizes = [len(x.photos) for x in r.groups.model_.groups]
    assert sizes == sorted(sizes, reverse=True)
    r.set_sort("folder")
    r.set_filter(None)
    assert r.groups.model_.rowCount() == len(res.groups)
    assert not rec.errors


def test_keep_ticks_change_removal_count(win):
    d = run_check(win)
    r = d.results
    res = r.result
    n0 = len(r.removal_paths())
    assert n0 == sum(len(g.photos) - 1 for g in res.groups)       # every extra preselected
    assert r.sel_label.text().startswith(f"Selected for removal: {n0:,} photos · ")
    assert r.act_btn.isEnabled() and f"{n0:,} photos" in r.act_btn.text()
    g = r.current_group()
    extra = next(c for c in r.panel.cards if not c.photo.keep)
    extra.keep.setChecked(True)                                    # keep this one too
    assert len(r.removal_paths()) == n0 - 1
    assert f"{n0 - 1:,} photos" in r.sel_label.text()
    assert r.marked_in(g) == len(g.photos) - 2
    keeper = next(c for c in r.panel.cards if c.photo.keep)
    keeper.keep.setChecked(False)
    assert len(r.removal_paths()) == n0
    r.set_group_keep(g, "best")
    assert r.marked_in(g) == len(g.photos) - 1 and len(r.removal_paths()) == n0
    r.set_group_keep(g, "all")
    assert r.marked_in(g) == 0
    r.clear_selection()
    assert r.removal_paths() == [] and not r.act_btn.isEnabled()
    assert "0 photos" in r.sel_label.text()
    r.select_extras({"exact"}, exclusive=True)
    exact_extras = sum(len(x.photos) - 1 for x in res.groups if x.kind == "exact")
    assert len(r.removal_paths()) == exact_extras
    assert all(gr.kind == "exact" for gr, _p in r.removal())
    r.select_extras(None)
    assert len(r.removal_paths()) == n0


def test_regroup_on_slider_keeps_ticks(win):
    d = run_check(win)
    r = d.results
    before = len(r.result.groups)
    g = next(x for x in r.result.groups if x.kind == "exact")
    r.set_filter("exact")
    r.select_group(r.groups.model_.groups.index(g))
    pump(0.02)
    extra = next(p for p in g.photos if not p.keep)
    r.set_keep(extra.path, True)                                  # a manual tick
    n_sel = len(r.removal_paths())
    r.sens.setValue(100)                                          # looser: more near duplicates
    assert d.regroups == 0                                        # debounced
    wait_until(lambda: d.regroups >= 1 and d.regroup_worker is None and
               len(r.result.groups) != before, msg="regroup")
    assert len(r.result.groups) > before
    assert abs(r.result.options.sensitivity - 1.0) < 1e-6
    assert r.keep_state(g, extra) is True                         # manual tick survived
    assert r.current_group().keeper.path == g.keeper.path         # same group still selected
    assert len(r.removal_paths()) > n_sel
    r.sens.setValue(0)
    wait_until(lambda: d.regroup_worker is None and len(r.result.groups) < before, msg="tighter regroup")
    assert d.view() == 2


def test_similar_downloads_model_and_never_preselects(win, rec):
    from facesort.ui.dupes_page import VIEW_RESULTS
    from facesort.ui.widgets import JobDialog
    d = open_dupes(win)
    assert not FakeDuplicateFinder.model_ready()
    d.setup.level_radios["similar"].setChecked(True)
    assert "downloaded first" in d.setup.footer_note.text()
    d.setup.request_start()
    pump(0.05)
    dlg = d.active_dialog
    assert isinstance(dlg, JobDialog) and dlg.state == "intro" and "90 MB" in dlg.text.text()
    assert d.busy and d.scan_worker is None
    progress = []
    dlg.start_btn.click()
    dlg.worker.progress.connect(progress.append)
    wait_until(lambda: d.scan_worker is not None or d.view() == VIEW_RESULTS, msg="scan after download")
    assert FakeDuplicateFinder.model_ready()
    assert progress and progress[-1].total == fake_duplicates.MODEL_BYTES
    seen = []
    if d.scan_worker is not None:
        d.scan_worker.progress.connect(seen.append)
    wait_until(lambda: d.view() == VIEW_RESULTS and not d.busy, msg="similar results")
    if seen:
        assert "embed" in {p.stage for p in seen}
    r = d.results
    sim = [g for g in r.result.groups if g.kind == "similar"]
    assert sim
    assert all(r.marked_in(g) == 0 for g in sim)                  # safety: nothing preselected
    assert r.window.isVisible() and r.window.currentText() == "2 minutes"
    r.set_filter("similar")
    pump(0.02)
    assert r.panel.group.kind == "similar" and r.panel.hint.isVisible()
    assert all(c.keep.isChecked() for c in r.panel.cards)
    assert r.panel.cards[0].thumb.ribbon.startswith("Best shot")
    # compare two photos at full size
    r.panel._pick(r.panel.cards[1].photo.path)
    r.panel.compare.setChecked(True)
    pump(0.02)
    assert r.panel.stack.currentIndex() == 1
    shown = [c.photo.path for c in r.panel.cmp_cards]
    assert shown[0] == r.panel.cards[1].photo.path and len(set(shown)) == 2
    r.panel.compare.setChecked(False)
    # time window regroups without rescanning
    n = len(sim)
    r.window.setCurrentIndex(4)                                   # any time
    wait_until(lambda: d.regroups >= 1 and d.regroup_worker is None, msg="time window regroup")
    assert sum(1 for g in r.result.groups if g.kind == "similar") >= n
    # only the auto-select button selects similar shots
    r.select_extras(None)
    assert any(r.marked_in(g) for g in r.result.groups if g.kind == "similar")
    assert not rec.errors


def test_act_recycle_removes_and_explains_undo(win, rec):
    d = run_check(win)
    r = d.results
    paths = r.removal_paths()
    n = len(paths)
    assert n and r.recycle.isChecked()
    texts: list = []
    answer_next_box(texts)
    assert r.request_act()
    assert texts and "Nothing is deleted permanently" in texts[0] and "Restore" in texts[0]
    wait_until(lambda: d.act_worker is None and not d.busy, msg="act")
    act = fake_duplicates.ACTIONS[-1]
    assert act.mode == "recycle" and sorted(act.paths) == sorted(paths)
    assert not (set(paths) & all_paths(r.result))               # gone from the results
    assert r.removal_paths() == []
    assert r.toast.isVisible() and r.toast.text.text().startswith(f"Moved {n:,} photos to the Recycle Bin")
    assert r.toast.undo.isVisible()
    # Undo for the Recycle Bin explains how to restore (and offers to open it on Windows)
    texts.clear()
    answer_next_box(texts, button="close")
    r.toast.undo.click()
    assert texts and "Recycle Bin" in texts[0] and "Restore" in texts[0]
    assert fake_duplicates.UNDOS == []
    # a regroup afterwards doesn't bring the removed photos back
    r.sens.setValue(90)
    wait_until(lambda: d.regroups >= 1 and d.regroup_worker is None, msg="regroup after act")
    assert not (set(paths) & all_paths(r.result))
    assert not rec.errors


def test_act_move_and_undo(win, rec, tmp_path, monkeypatch):
    d = run_check(win)
    r = d.results
    target = str(tmp_path / "Duplicates")
    from facesort.ui import dupes_page
    monkeypatch.setattr(dupes_page.QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: target))
    r.move.click()
    pump(0.02)
    assert r.move.isChecked() and r.move_to == target
    r.select_extras({"near"}, exclusive=True)
    paths = r.removal_paths()
    assert paths and r.act_btn.text() == f"Move {len(paths):,} photos"
    before = all_paths(r.result)
    texts: list = []
    answer_next_box(texts)
    assert r.request_act()
    assert "Nothing is deleted" in texts[0] and target in texts[0]
    wait_until(lambda: not d.busy, msg="move")
    act = fake_duplicates.ACTIONS[-1]
    assert act.mode == "move" and act.move_to == target and sorted(act.paths) == sorted(paths)
    assert not (set(paths) & all_paths(r.result))
    assert r.toast.isVisible() and "Duplicates" in r.toast.text.text()
    log = d.last_log_path
    assert log
    r.toast.undo.click()
    wait_until(lambda: not d.busy and fake_duplicates.UNDOS, msg="undo")
    assert fake_duplicates.UNDOS == [log]
    assert all_paths(r.result) == before                          # back in the results
    assert "back" in r.toast.text.text()
    assert not rec.errors


def test_cancel_and_blocking(win, rec):
    from facesort.library import ScanOptions
    from facesort.ui.dupes_page import VIEW_SCAN
    d = open_dupes(win)
    monkey = FakeDuplicateFinder.TIME_SCALE
    FakeDuplicateFinder.TIME_SCALE = 0.5
    try:
        d.setup.request_start()
        assert d.view() == VIEW_SCAN
        # a face scan can't start while duplicates are checked (and the scan page says so)
        FakeLibrary.download_models("accurate")
        win.start_scan(str(Path(DEMO_ROOT)), ScanOptions())
        assert win.scan_worker is None
        assert not win.scan_page.start.isEnabled()
        pump(0.15)
        d.cancel_scan()
        wait_until(lambda: not d.busy, msg="cancel")
    finally:
        FakeDuplicateFinder.TIME_SCALE = monkey
    assert d.view() in (0, 2)
    if d.view() == 2:
        assert d.results.result.cancelled and "stopped early" in d.results.detail.full_text()
    # ... and the other way round: no duplicate check while a face scan runs
    finished = []
    win.scanFinished.connect(finished.append)
    win.start_scan(DEMO_ROOT, ScanOptions())
    assert win.scan_worker is not None
    open_dupes(win)
    assert d.blocked_reason and not d.setup.start.isEnabled()
    assert "face scan" in d.setup.footer_note.text()
    assert not d.start_scan(DEMO_ROOT, d.setup.options())
    win.cancel_scan(confirm=False)
    wait_until(lambda: finished, msg="face scan cancel")
    assert not d.blocked_reason and d.setup.start.isEnabled()
    assert not rec.errors


def test_screenshots(win, tmp_path):
    out = Path(os.environ.get("FACESORT_SHOTS_DIR") or tmp_path)
    out.mkdir(parents=True, exist_ok=True)
    d = open_dupes(win)
    pump(0.1)
    assert win.grab().save(str(out / "dupes_setup.png"))
    FakeDuplicateFinder.TIME_SCALE = 1.0
    try:
        d.setup.request_start()
        wait_until(lambda: d.scan_worker is not None and d.scan_worker.last_progress is not None
                   and d.scan_worker.last_progress.stage == "hash" and d.scan_worker.last_progress.done > 4000,
                   msg="scan progress")
        assert win.grab().save(str(out / "dupes_scan.png"))
    finally:
        FakeDuplicateFinder.TIME_SCALE = 0.05
    wait_until(lambda: d.view() == 2 and not d.busy, timeout=40, msg="results")
    r = d.results
    wait_until(lambda: all(r.loader.peek(("dup", c.photo.path, 640)) is not None for c in r.panel.cards),
               msg="thumbnails")
    pump(0.3)
    assert win.grab().save(str(out / "dupes_results.png"))
