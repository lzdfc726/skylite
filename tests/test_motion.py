"""Dry-run and interruption checks with a simulated pointer. No native input."""
import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from openskidive import __main__ as cli, motion
from openskidive.control import validate

if sys.platform != "win32":
    pytest.skip("Windows desktop only", allow_module_level=True)

from openskidive.launcher import flags
from test_control import begin, system


POINT = (1400, 800)
CLICK = validate("click", {"x": 700, "y": 400}, True)


@pytest.fixture
def desktop(monkeypatch):
    ctrl, _ = system()
    begin(ctrl)
    cues, events = [], []
    screen = SimpleNamespace(point=Mock(return_value=POINT))
    ctrl.device = cli.Desktop(screen, True, feedback=cues.append, verify_moves=True)
    win = ctrl.device.win = SimpleNamespace(
        xy=(100, 100), window=123, cursor=lambda: win.xy, foreground=lambda: win.window,
        under=lambda x, y: 123, escape_down=lambda: False, on_move=lambda: None)

    def inject(name, args, window, point):
        assert win.window == window and win.under(*point) == window
        win.xy = point
        events.append((name, point))
        if name == "move":
            win.on_move()

    win.inject = inject
    now = ctrl.current.endpoint

    async def advance(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(cli, "clock", lambda: now)
    monkeypatch.setattr(motion, "clock", lambda: now)
    monkeypatch.setattr(motion, "asyncio", SimpleNamespace(sleep=advance))
    return SimpleNamespace(ctrl=ctrl, win=win, events=events, cues=cues, point=screen.point,
                           run=lambda action=CLICK: asyncio.run(ctrl._perform(ctrl.current, None, action)))


def test_preview_is_visual_only(desktop):
    desktop.ctrl.device.enabled = False
    assert desktop.run() == "preview"
    cue, = desktop.cues
    assert cue.preview and cue.target == POINT and cue.duration > 0
    assert not desktop.events and desktop.ctrl.current.dispatch is None


def test_glide_revalidates_and_clicks_once(desktop):
    assert desktop.run() == "dispatched"
    moves, last = desktop.events[:-1], desktop.events[-1]
    assert len(moves) > 3 and all(kind == "move" for kind, _ in moves)
    assert [pt for _, pt in moves] == sorted(set(pt for _, pt in moves))
    assert last == ("click", POINT) and desktop.point.call_count == 2
    assert 0 < desktop.cues[0].duration <= .18


@pytest.mark.parametrize("reason", ["interrupted", "user_input", "lost_focus", "target_changed"])
def test_abort_in_flight_without_click(desktop, reason):
    def disturb():
        if reason == "interrupted":
            desktop.ctrl.cancel(reason)
        elif reason == "user_input":
            desktop.win.xy = (500, 300)
        elif reason == "lost_focus":
            desktop.win.window = 432
        else:
            desktop.point.side_effect = ValueError(reason)
    desktop.win.on_move = disturb
    if reason == "interrupted":
        assert desktop.run() == reason
    else:
        with pytest.raises(ValueError, match=reason):
            desktop.run()
    assert desktop.events and all(name == "move" for name, _ in desktop.events)
    assert desktop.ctrl.current.dispatch is None


def test_motion_stays_in_target_window(desktop):
    desktop.win.under = lambda x, y: 123 if x >= 800 else 777
    assert desktop.run() == "dispatched"
    assert all(pt[0] >= 800 for _, pt in desktop.events)


def test_optional_motion_and_navigation_label(desktop):
    desktop.ctrl.device.animate = False
    assert desktop.run() == "dispatched"
    assert desktop.events == [("click", POINT)]
    assert desktop.cues[0].duration == 0
    desktop.ctrl.device.enabled = False
    assert desktop.run(validate("navigate", {"key": "page_down"})) == "preview"
    assert desktop.cues[-1].detail == "Page down" and desktop.cues[-1].target is None


@pytest.mark.parametrize("mode,execute,click", [(0, False, True), (1, True, False), (2, True, True)])
def test_panel_access_modes(mode, execute, click):
    settings = cli.options(flags(mode=mode))
    assert settings.execute == execute and settings.allow_click == click
