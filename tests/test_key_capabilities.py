"""Replay voice streams against synthetic frames and a recording input device only."""
import asyncio
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from openskidive.metrics import clock
from openskidive.session_flow import KeyCapabilities
from test_board_stream import GRID, board, finish, grid_frame, keys
from test_scheduler import cache, frame, running, until


def game():
    s, r, p = board()
    r.checks = []
    r.identity = (7, 42)
    r.bounds = (0, 0, 192, 120)
    r.game_region = lambda _: r.bounds

    def bind(window):
        r.checks.append(("bind", window))
        return r.identity

    def check(window, identity):
        r.checks.append(("check", window))
        return r.identity

    r.confirm_board = bind
    r.recheck_board = check
    return s, r, p


def test_repaint_during_both_native_checks_keeps_keys_but_discards_pixel_hints():
    async def run():
        s, r, p = game()
        s.args.precompute = True
        cache(s, "File")
        original, again = r.confirm_board, r.recheck_board

        def repaint(fn, *args):
            r.current = frame(220 if len(r.checks) % 2 == 0 else 0)
            return fn(*args)

        r.confirm_board = lambda w: repaint(original, w)
        r.recheck_board = lambda w, target: repaint(again, w, target)
        async with running(s):
            s.voice.partial(p, "左下右上")
            await until(lambda: s.phase == "board_wait")
            assert s.cache is None and s.key_capabilities.identity == (7, 42)
            r.current = frame(120)
            s.observe(r.current)
            s._maybe_prepare(r.current, clock() + 5)
            assert s.background is None
            finish(s, p, "左下右上")
            await until(s.done.is_set)
            assert not r.requests and not r.prepares and s.key_capabilities is None
            assert keys(r) == ["left", "down", "right", "up"]
            assert r.checks == [("bind", 7)] + [("check", 7)] * 3
            receipts = [v for k, v in r.logs if k == "board_key"]
            assert [v["capability_reused"] for v in receipts] == [False, True, True, True]
            assert all(v["crossed_repaint"] and v["check_ms"] >= 0 for v in receipts)
            assert s.session.timeline.revision == 4
            s._maybe_prepare(r.current, clock() + 5)
            assert s.background is not None
    asyncio.run(run())


@pytest.mark.parametrize("change", ["document", "bounds", "uia", "window_back", "edit", "stop"])
def test_queued_keys_cannot_migrate_during_verification(change):
    async def run():
        s, r, p = game()
        release = asyncio.Event()

        async def verify(turn):
            await release.wait()
            return "verified"

        r.verify = verify
        async with running(s):
            s.voice.partial(p, "左下右")
            await until(lambda: keys(r) == ["left"])
            if change == "document":
                r.identity = (7, 43)
            elif change == "bounds":
                r.bounds = (0, 0, 170, 110)
            elif change == "uia":
                s._changed("uia", clock())
            elif change == "window_back":
                s.observe(frame(window=8))
                r.current = frame(window=7)
                s.observe(r.current)
            elif change == "edit":
                def reject(*_):
                    raise ValueError("target_changed")
                r.recheck_board = reject
            else:
                s.voice.partial(p, "停止")
            release.set()
            await until(s.done.is_set)
            finish(s, p, "左下右")
            assert keys(r) == ["left"] and s.key_capabilities is None
            assert not r.requests and s.current.status != "verified"
    asyncio.run(run())


def test_late_native_result_cannot_restore_an_interrupted_binding():
    async def run():
        s, r, p = game()
        started, release = threading.Event(), threading.Event()

        def slow(_):
            started.set()
            release.wait(1)
            return (7, 42)

        r.confirm_board = slow
        async with running(s):
            s.voice.partial(p, "左下")
            await until(started.is_set)
            s.voice.partial(p, "停止")
            release.set()
            finish(s, p, "左下")
            await asyncio.sleep(.03)
            assert s.done.is_set() and not r.events and s.key_capabilities is None
    asyncio.run(run())


@pytest.mark.parametrize("mode,expected", [("legacy", []), ("shadow", []), ("active", ["up"])])
def test_only_active_policy_allows_explicit_direction_across_repaint(mode, expected):
    async def run():
        s, r, p = game()
        s.flow.mode = mode
        def reflow(window):
            r.current = frame(170)
            return (window, 65)
        r.confirm_board = reflow
        async with running(s):
            finish(s, p, "向上")
            await until(s.done.is_set)
            assert keys(r) == expected
            assert s.current.status == ("verified" if expected else "stale_scene")
    asyncio.run(run())


def test_manual_receipt_wakes_capture_once_after_animation_starts(monkeypatch):
    from openskidive import visual, board_view
    now = 0.
    captures = []
    async def advance(dt):
        nonlocal now
        now += dt
    monkeypatch.setattr(visual, "clock", lambda: now)
    monkeypatch.setattr(visual, "asyncio", SimpleNamespace(sleep=advance))
    box = (0, 0, 192, 120)
    def read():
        f = grid_frame(bool(captures))
        f.at = captures[-1] if captures else .005
        return f
    screen = SimpleNamespace(read=read, request_frame=lambda: captures.append(now))
    device = SimpleNamespace(screen=screen, focus=lambda: 7, region=lambda _: box,
                             quit=lambda: False, win=SimpleNamespace(title=lambda _: "2048"))
    t = SimpleNamespace(interrupted=False, window=7, streaming_board=True)
    original = board_view.sample(grid_frame().pixels, GRID)
    assert asyncio.run(visual.verify(device, t, "arrow", (box, original, GRID), 0)) == "verified"
    assert len(captures) == 1 and .09 <= captures[0] < now < .15


def test_desktop_uses_latest_pixels_only_for_spoken_moves():
    from openskidive.__main__ import Desktop
    from openskidive.control import Action
    from openskidive.board_view import sample
    events = []
    box = (0, 0, 192, 120)
    old, latest = grid_frame(), grid_frame(True)
    device = SimpleNamespace(target=lambda *_: None, enabled=True,
                             board_key=lambda *_: True, game_region=lambda _: box,
                             screen=SimpleNamespace(read=lambda: latest),
                             win=SimpleNamespace(inject=lambda *_: events.append(clock())))
    turn = SimpleNamespace(window=7, board_only=True)
    with pytest.raises(ValueError, match="board_unavailable"):
        Desktop.step(device, turn, old, Action("arrow", {"key": "left"}))
    with pytest.raises(ValueError, match="target_changed"):
        Desktop.step(device, turn, old, Action("arrow", {"key": "left"}, input_scope="board", evidence_box=GRID))
    assert not events
    Desktop.step(device, turn, old, Action("press_key", {"key": "left"}, input_scope="board", evidence_box=GRID))
    _, (_, original, grid), stamp = device.pending_visual
    assert len(events) == 1 and stamp >= events[0]
    assert grid == GRID and original == sample(latest.pixels, GRID)


@pytest.mark.parametrize("scope,goal", [("", "left"), ("board", "enter"), ("editor", "left")])
def test_no_implicit_cross_frame_access(scope, goal):
    methods = KeyCapabilities("board", frozenset(("left",)), "1", 1, (7,), None, (2, 3))
    req = SimpleNamespace(key_scope=scope, goal=goal, turn="1", scene=3, context=(7,), viewport=None)
    assert not methods.allows(req, 1)


@pytest.mark.parametrize("change,status", [
    ("passive", "verified"), ("late_tab", "verified"), ("tab", "board_context_changed"),
    ("lost_tab", "board_context_changed"),
    ("other_doc", "board_context_changed"), ("edit", "board_context_changed"),
])
def test_real_poll_differentiates_same_board_from_changed_target(change, status):
    async def run():
        s, r, p = game()
        state = (123, 50030, r.identity, None, None if change == "late_tab" else (42,), r.identity)
        s.ui_state = state
        s.ui_sampled = clock()
        async with running(s):
            s.voice.partial(p, "左")
            await until(lambda: s.phase == "board_wait")
            previous = s.scene
            tab = (11,) if change == "tab" else (42,)
            if change == "lost_tab":
                tab = None
            doc = (7, 45) if change == "other_doc" else r.identity
            state = (123, 50026, (7, 49), None, tab, doc)
            if change == "edit":
                state = (123, 50004, (7, 49), None, tab)
            r.read_ui_state = lambda _: state
            s.ui_next = 0
            await until(lambda: s.scene != previous)
            finish(s, p, "左下")
            await until(s.done.is_set)
            assert s.current.status == status
            assert keys(r) == (["left", "down"] if status == "verified" else ["left"])
    asyncio.run(run())


@pytest.mark.parametrize("second", [False, True])
def test_declined_direction_logs_cause_and_never_resends(second):
    async def run():
        s, r, p = game()
        def decline(*_):
            raise ValueError("board_input_focused")
        if second:
            r.recheck_board = decline
        else:
            r.confirm_board = decline
        async with running(s):
            finish(s, p, "上左右")
            await until(s.done.is_set)
            event, = [v for k, v in r.logs if k == "board_guard"]
            assert event["stage"] == ("recheck" if second else "bind")
            assert event["index"] == (2 if second else 1)
            assert event["reason"] == s.current.status == "board_input_focused"
            assert keys(r) == (["up"] if second else [])
            assert not r.requests and s.key_capabilities is None
    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows browser adapter")
@pytest.mark.parametrize("focus,reason", [
    ("document", None), ("tile", None), ("pane", None), ("text", None),
    ("field", "board_input_focused"), ("password", "board_input_focused"),
    ("editable_group", "board_input_focused"), ("custom_edit", "board_input_focused"),
    ("button", "board_control_focused"), ("link_parent", "board_control_focused"),
    ("invoke", "board_control_focused"), ("dialog", "board_overlay"),
    ("inner_frame", "board_document_changed"), ("detached", "board_focus_missing"),
    ("missing", "board_focus_missing"), ("switch_during_check", "board_document_changed"),
])
def test_board_focus_must_belong_to_safe_document_path(monkeypatch, focus, reason):
    from contextlib import nullcontext
    from openskidive import browser, reading, word
    from openskidive.__main__ import Desktop
    m = SimpleNamespace(UIA_DocumentControlTypeId=50030, UIA_EditControlTypeId=50004, UIA_ButtonControlTypeId=50000,
                        UIA_TextControlTypeId=50020, UIA_PaneControlTypeId=50033,
                        UIA_GroupControlTypeId=50026, UIA_ImageControlTypeId=50006,
                        UIA_CustomControlTypeId=50025, UIA_TabItemControlTypeId=50019,
                        UIA_AriaRolePropertyId=1, UIA_ClassNamePropertyId=2,
                        UIA_IsOffscreenPropertyId=3, TreeScope_Descendants=4,
                        UIA_IsTextEditPatternAvailablePropertyId=5, UIA_IsValuePatternAvailablePropertyId=6,
                        UIA_IsInvokePatternAvailablePropertyId=7, UIA_IsRangeValuePatternAvailablePropertyId=8,
                        UIA_ValueValuePropertyId=9)
    address = "https://play2048.co/"
    def node(kind, parent, rid, role="", feature=None):
        def prop(key):
            if key == m.UIA_ValueValuePropertyId:
                assert kind == m.UIA_DocumentControlTypeId, "Never inspect a control's value"
                return address
            return key == feature
        return SimpleNamespace(CurrentControlType=kind, CurrentIsPassword=False, CurrentIsEnabled=True,
                               CurrentIsOffscreen=False, CurrentAriaRole=role, parent=parent,
                               GetRuntimeId=lambda: (7, rid), GetCurrentPropertyValue=prop,
                               FindFirst=lambda *_: None)
    doc = node(50030, None, 42)
    group = node(50026, doc, 43, "group")
    field = node(50004, doc, 44)
    password = node(50025, doc, 45)
    password.CurrentIsPassword = True
    nested = node(50030, doc, 46)
    items = {
        "document": doc, "tile": node(50006, group, 50, "img"),
        "pane": node(50033, group, 51), "text": node(50020, group, 52),
        "field": node(50020, field, 53), "password": password,
        "editable_group": node(50026, doc, 54, "textbox"),
        "custom_edit": node(50025, doc, 55, feature=5),
        "button": node(50000, doc, 56), "link_parent": node(50020, node(50005, doc, 57), 58),
        "invoke": node(50025, doc, 59, feature=7), "dialog": node(50026, doc, 60, "dialog"),
        "inner_frame": node(50020, nested, 61), "detached": node(50033, None, 62),
        "missing": None, "switch_during_check": group,
    }
    ui = SimpleNamespace(GetFocusedElement=lambda: items[focus], CompareElements=lambda a, b: a is b,
                         CreatePropertyCondition=lambda *args: args, CreateOrCondition=lambda *args: args,
                         CreateAndCondition=lambda *args: args,
                         RawViewWalker=SimpleNamespace(GetParentElement=lambda n: n.parent))
    if focus == "switch_during_check":
        def switch(*_):
            items[focus] = nested
            return None
        doc.FindFirst = switch
    monkeypatch.setattr(reading, "_document", lambda *a, **k: nullcontext((m, ui, doc, address)))
    monkeypatch.setattr(browser, "_automation", lambda: nullcontext((m, ui)))
    monkeypatch.setattr(word, "_belongs", lambda *a: True)
    d = Desktop(None, False)
    d.focus = lambda: 7
    d.is_browser = d.on_board = lambda _: True
    d.win = SimpleNamespace(title=lambda _: "2048")
    if reason:
        with pytest.raises(ValueError, match=reason):
            d.confirm_board(7)
        if focus == "switch_during_check":
            items[focus] = group
        with pytest.raises(ValueError, match=reason):
            d.recheck_board(7, (7, 42))
    else:
        assert d.confirm_board(7) == d.recheck_board(7, (7, 42)) == (7, 42)
        state = d.read_ui_state(7)
        assert state[2] == items[focus].GetRuntimeId() and state[5] == (7, 42)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows process and class guards")
@pytest.mark.parametrize("name,modal,expected", [("Code.exe", False, False), ("chrome.exe", True, False),
                                                ("chrome.exe", False, True)])
def test_electron_and_modal_windows_are_not_board_contexts(monkeypatch, name, modal, expected):
    from openskidive import browser, winapps, native_windows
    from openskidive.__main__ import Desktop
    device = Desktop(None, False)
    device.win = SimpleNamespace(title=lambda _: "2048.py - Visual Studio Code" if name == "Code.exe" else "2048")
    monkeypatch.setattr(browser, "is_browser", lambda _: True)
    monkeypatch.setattr(winapps, "_pid", lambda _: 85)
    monkeypatch.setattr(winapps, "_image", lambda _: Path(name))
    monkeypatch.setattr(native_windows, "modal", lambda _: modal)
    assert device.on_board(7) is expected
