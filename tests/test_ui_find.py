"""UI tests for "Find a person", run against the in-memory FakeLibrary.

Run headless:  QT_QPA_PLATFORM=offscreen python -m pytest -q tests/test_ui_find.py
Set FACESORT_SHOTS_DIR to keep the screenshots (find_refs.png, find_search.png, find_results.png).
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from facesort.ui import fake_library  # noqa: E402
from facesort.ui.fake_library import FakeLibrary, write_demo_reference  # noqa: E402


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


@pytest.fixture
def rec(monkeypatch, tmp_path):
    monkeypatch.setenv("FACESORT_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("FACESORT_DEMO_PEOPLE", raising=False)
    monkeypatch.delenv("FACESORT_DEMO_PREFILL", raising=False)
    fake_library.reset()
    monkeypatch.setattr(FakeLibrary, "TIME_SCALE", 0.05)
    r = type("Rec", (), {})()
    r.errors, r.opened = [], []
    from facesort.ui import find_page, main_window, widgets

    def fake_error(parent, title, message, details=""):
        r.errors.append((title, message, details))

    for mod in (widgets, main_window, find_page):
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


@pytest.fixture
def ref_photos(tmp_path):
    d = tmp_path / "refs"
    return [write_demo_reference(d / "IMG_0412.jpg", (0,), 11),
            write_demo_reference(d / "beach_2019.jpg", (0,), 23),
            write_demo_reference(d / "xmas_party.jpg", (0, 4), 35),
            write_demo_reference(d / "scan_1978.jpg", (0,), 47),
            write_demo_reference(d / "IMG_2201_blurry.jpg", (0,), 59)]


def open_find(win):
    from facesort.ui.main_window import PAGE_FIND
    win.show_page(PAGE_FIND)
    pump(0.05)
    assert win.current_page() == PAGE_FIND
    return win.find_page


def add_refs(fp, paths):
    refs = fp.refs
    assert refs.add_paths(paths) == len(paths)
    wait_until(lambda: not refs.analyzing(), msg="reference analysis")
    pump(0.3)                                  # debounced strength + image loading
    wait_until(lambda: all(e.image_tried for e in refs.entries), msg="images")
    return refs


def run_search(fp):
    assert fp.refs.search_btn.isEnabled(), fp.refs.search_btn.toolTip()
    fp.refs.search_btn.click()
    assert fp.step() == 1 and fp.search.running
    wait_until(lambda: fp.step() == 2, timeout=30, msg="search to finish")


# --------------------------------------------------------------------------- tests


def test_nav_item(win):
    from facesort.ui.main_window import PAGE_FIND, PAGE_PEOPLE, PAGE_SCAN
    nav = list(win.nav_group.buttons())
    assert [b.text() for b in nav[:4]] == ["New scan", "Find a person", "Duplicates", "People"]
    assert win.nav[PAGE_FIND]._tag == "New"
    assert win.nav[PAGE_FIND].isEnabled()
    QTest.keyClick(win, Qt.Key.Key_F, Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
    pump(0.05)
    assert win.current_page() == PAGE_FIND
    assert win.nav[PAGE_FIND].isChecked()
    assert win.nav[PAGE_SCAN].isEnabled() and win.nav[PAGE_PEOPLE].isEnabled()


def test_refs_pick_and_strength(win, rec, ref_photos):
    fp = open_find(win)
    refs = fp.refs
    assert not refs.search_btn.isEnabled()
    assert refs.where.text().startswith(fake_library.DEMO_ROOT)
    wait_until(lambda: "photos" in refs.where_info.text() and "Counting" not in refs.where_info.text(),
               msg="photo count")
    refs.add_paths(ref_photos[:1])
    assert refs.entries[0].pending and refs.cards[id(refs.entries[0])].spinner.isVisibleTo(refs)
    wait_until(lambda: not refs.analyzing(), msg="analysis")
    pump(0.3)
    assert refs.entries[0].status == "good"
    assert refs.strength_word.text() == "Weak" and refs.bars.n == 1
    # no name yet -> can't search
    assert not refs.search_btn.isEnabled()
    refs.name_edit.setText("Grandpa Joe")
    assert refs.search_btn.text() == "Search for Grandpa Joe"
    assert refs.search_btn.isEnabled()
    assert refs.add_people.text() == "Also add Grandpa Joe to People"
    assert refs.output_dir().endswith("Grandpa Joe")
    # the rest, including a group photo where the user must pick the face
    refs.add_paths(ref_photos[1:])
    assert refs.add_paths(ref_photos[1:2]) == 0          # duplicates are ignored
    wait_until(lambda: not refs.analyzing(), msg="analysis")
    pump(0.3)
    group = next(e for e in refs.entries if "xmas" in e.path)
    assert group.status == "pick" and not group.usable
    assert len(refs.usable_entries()) == 4
    assert refs.strength_word.text() == "Good" and refs.bars.n == 3
    # click the left face on the card
    card = refs.cards[id(group)]
    r = card.pick_rects()[0]
    QTest.mouseClick(card, Qt.MouseButton.LeftButton, pos=r.center().toPoint())
    pump(0.3)
    assert group.chosen == 0 and group.usable
    assert group.note()[0] == "Group photo: you picked the left face"
    photos, chosen = refs.reference_inputs()
    assert len(photos) == 5 and chosen == {photos.index(group.photo): 0}
    assert refs.strength_word.text() == "Strong" and refs.bars.n == 4
    # removing photos updates the strength
    for e in list(refs.entries)[1:]:
        refs.remove_entry(e)
    pump(0.3)
    assert len(refs.entries) == 1 and refs.strength_word.text() == "Weak"
    refs.remove_entry(refs.entries[0])
    pump(0.3)
    assert not refs.search_btn.isEnabled() and refs.bars.n == 0
    assert not rec.errors


def test_folder_drop_and_no_face(win, rec, tmp_path):
    fp = open_find(win)
    d = tmp_path / "drop"
    write_demo_reference(d / "a.jpg", (0,), 1)
    write_demo_reference(d / "sub" / "b.jpg", (0,), 2)
    write_demo_reference(d / "landscape.jpg", (), 3)
    (d / "notes.txt").write_text("x")
    refs = fp.refs
    assert refs.add_paths([str(d)]) == 3
    wait_until(lambda: not refs.analyzing(), msg="analysis")
    pump(0.3)
    bad = next(e for e in refs.entries if "landscape" in e.path)
    assert bad.status == "no_face" and not bad.usable
    assert len(refs.usable_entries()) == 2
    assert not rec.errors


def test_full_flow(win, rec, ref_photos, tmp_path):
    fp = open_find(win)
    refs = add_refs(fp, ref_photos)
    refs.choose_face(next(i for i, e in enumerate(refs.entries) if "xmas" in e.path), 0)
    refs.name_edit.setText("Grandpa Joe")
    out = tmp_path / "Out" / "Grandpa Joe"
    refs.out_edit.setText(str(out))
    seen = []
    fp.refs.search_btn.click()
    assert fp.step() == 1
    fp.search.worker.progress.connect(seen.append)
    assert not win.scan_page.start.isEnabled()           # the scan waits while a search runs
    wait_until(lambda: fp.step() == 2, timeout=30, msg="search to finish")
    stages = [p.stage for p in seen]
    assert stages[0] == "find_saved" and "find_new" in stages and stages[-1] == "done"
    assert stages.index("find_new") > max(i for i, s in enumerate(stages) if s == "find_saved")
    assert fp.search.streaming and fp.search.grid.model_.rowCount() > 0
    assert fp.search.saved_state.text() == "Done"
    res = fp.results
    base = res.base
    assert base.sure and base.possible
    assert res.title.text().startswith("Grandpa Joe: ")
    assert res.maybe.model_.rowCount() == len(base.possible)
    assert res.sure.model_.rowCount() == len(base.sure)
    c0 = res.counts()
    assert c0["left"] == len(base.possible) and c0["export"] == len(base.sure)
    assert res.export_btn.text() == f"Export {c0['export']} photos"
    # answer with the buttons on the first tile, then with the keyboard
    first = res.maybe.model_.matches[0]
    rect = res.maybe.visualRect(res.maybe.model_.index(0))
    yes, no = res.maybe.button_rects(rect)
    QTest.mouseClick(res.maybe.viewport(), Qt.MouseButton.LeftButton, pos=yes.center().toPoint())
    assert res.answers[first.face_id] == "y"
    QTest.mouseClick(res.maybe.viewport(), Qt.MouseButton.LeftButton, pos=yes.center().toPoint())
    assert first.face_id not in res.answers                 # toggles off
    QTest.mouseClick(res.maybe.viewport(), Qt.MouseButton.LeftButton, pos=yes.center().toPoint())
    res.maybe.setFocus()
    cur = res.maybe.currentIndex().data(Qt.ItemDataRole.UserRole + 20)
    assert cur.face_id != first.face_id                    # focus moved on to the next unchecked tile
    QTest.keyClick(res.maybe, Qt.Key.Key_N)
    assert res.answers[cur.face_id] == "n"
    c1 = res.counts()
    assert c1["no"] == 1 and c1["left"] == c0["left"] - 2 and c1["export"] == c0["export"] + 1
    assert res.n_no.text() == "1"
    # refine runs once, debounced, off the GUI thread
    assert res.refines == 0
    wait_until(lambda: res.refines >= 1 and res.refine_worker is None, msg="refine")
    pump(0.7)
    assert res.refines == 1
    assert res.answers == {first.face_id: "y", cur.face_id: "n"}          # answers kept
    shown = [m.face_id for m in res.maybe.model_.matches]
    assert first.face_id in shown and cur.face_id in shown               # answered tiles stay put
    assert res.result is not base
    assert all(m.face_id not in shown for m in res.sure_list)
    # remove a sure photo by clicking it; double-click opens the photo instead
    s0 = res.sure.model_.matches[0]
    r0 = res.sure.visualRect(res.sure.model_.index(0)).center()
    QTest.mouseClick(res.sure.viewport(), Qt.MouseButton.LeftButton, pos=r0)
    assert s0.photo_id in res.removed
    QTest.mouseDClick(res.sure.viewport(), Qt.MouseButton.LeftButton, pos=r0)
    pump(0.05)
    assert rec.opened == [s0.path]
    exp_before = res.counts()["export"]
    # export (+ save as person)
    res.un_sub.setChecked(True)
    assert res.dest.text() == str(out)
    assert not res.watch.isEnabled() and res.watch.toolTip().startswith("Coming soon")
    people_before = {p.id for p in win.lib.people()}
    assert res.start_export()
    assert res.ex_box.isVisibleTo(res) and not res.export_btn.isVisibleTo(res)
    wait_until(lambda: res.export_result is not None, msg="export")
    assert res.export_result["exported"] == exp_before
    assert res.export_result["check"] == res.counts()["left"]
    assert res.success.isVisibleTo(res)
    assert f"{exp_before} photos are in the Grandpa Joe folder." in res.success_text.text()
    # also added to People
    joe = [p for p in win.lib.people() if p.name == "Grandpa Joe"]
    assert len(joe) == 1 and joe[0].id not in people_before and fp.last_person_id == joe[0].id
    assert win.people_page.model.row_of(joe[0].id) is not None
    res.open_btn.click()
    assert rec.opened[-1] == str(out)
    res.again_btn.click()
    assert fp.step() == 0 and not fp.refs.entries and fp.refs.name() == ""
    assert not rec.errors


def test_use_named_person_and_stop(win, rec):
    fp = open_find(win)
    refs = fp.refs
    mom = next(p for p in win.lib.people() if p.name == "Mom")
    assert refs.add_person(mom.id)
    wait_until(lambda: refs._person_worker is None and refs.entries, msg="reference_from_person")
    pump(0.3)
    assert refs.name() == "Mom"
    assert len(refs.entries) == 12 and all(e.usable for e in refs.entries)
    refs.add_people.setChecked(False)
    fp.refs.search_btn.click()
    assert fp.search.running
    wait_until(lambda: fp.search.worker is not None and fp.search.worker.last_progress is not None, msg="progress")
    fp.search.toggle_pause()
    assert fp.search.worker.paused and fp.search.pause_btn.text() == "Resume"
    fp.search.toggle_pause()
    fp.search.stop()                                       # Stop and review
    wait_until(lambda: fp.step() == 2, timeout=30, msg="stopped search")
    assert fp.results.base is not None
    res = fp.results
    out = res.dest.text()
    assert out.endswith("Mom")
    assert res.start_export()
    wait_until(lambda: res.export_result is not None, msg="export")
    assert fp.last_person_id is None                       # not saved: the box was unticked
    assert not rec.errors


def test_search_failure_goes_back(win, rec, ref_photos, monkeypatch):
    fp = open_find(win)
    refs = add_refs(fp, ref_photos[:2])
    refs.name_edit.setText("Joe")

    def boom(self, ref, options, progress=None, cancel=None, pause=None):
        raise RuntimeError("gpu melted")

    monkeypatch.setattr(FakeLibrary, "find_person", boom)
    refs.search_btn.click()
    wait_until(lambda: rec.errors, msg="error")
    assert fp.step() == 0 and "Gpu melted" in rec.errors[0][1]


def test_screenshots(win, ref_photos, tmp_path):
    out = Path(os.environ.get("FACESORT_SHOTS_DIR") or tmp_path)
    out.mkdir(parents=True, exist_ok=True)
    fp = open_find(win)
    refs = add_refs(fp, ref_photos)
    refs.name_edit.setText("Grandpa Joe")
    refs.choose_face(next(i for i, e in enumerate(refs.entries) if "xmas" in e.path), 0)
    pump(0.4)
    assert refs.strength_word.text() == "Strong"
    assert win.grab().save(str(out / "find_refs.png"))
    # slow the fake search down so the screenshot catches it mid-way through the GPU pass
    FakeLibrary.TIME_SCALE = 1.0
    refs.search_btn.click()
    wait_until(lambda: fp.search.worker.last_progress is not None
               and fp.search.worker.last_progress.stage == "find_new"
               and fp.search.worker.last_progress.done >= 80, timeout=30, msg="half way")
    grid = fp.search.grid
    fp.search.worker.pause_token.pause()                  # hold still (without the Paused look) for the shot
    pump(0.3)
    wait_until(lambda: all(win.loader.is_known(("face", m.face_id, 160)) for m in grid.model_.matches),
               msg="live thumbs")
    pump(0.2)
    assert win.grab().save(str(out / "find_search.png"))
    fp.search.worker.pause_token.resume()
    FakeLibrary.TIME_SCALE = 0.05
    wait_until(lambda: fp.step() == 2, timeout=60, msg="search done")
    res = fp.results
    ms = res.maybe.model_.matches
    res.answer(ms[0].face_id, "y")
    res.answer(ms[2].face_id, "n")
    wait_until(lambda: res.refines >= 1, msg="refine")
    keys = [("face", m.face_id, 160) for m in res.maybe.model_.matches[:16] + res.sure.model_.matches[:60]]
    for k in keys:
        win.loader.get(k)
    wait_until(lambda: all(win.loader.is_known(k) for k in keys), msg="result thumbs")
    pump(0.2)
    assert win.grab().save(str(out / "find_results.png"))
