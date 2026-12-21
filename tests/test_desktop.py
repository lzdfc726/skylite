import ctypes
from contextlib import nullcontext
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from openskidive.metrics import clock
from openskidive.__main__ import Desktop
from openskidive.control import validate

if sys.platform != "win32":
    pytest.skip("Win32 only", allow_module_level=True)

from openskidive import windows
from openskidive.windows import Screen, Frame
from openskidive.bench import solid, COLORS


def test_refresh_wakes_capture_but_skips_a_grab_already_in_progress(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    calls = []
    def grab(_):
        calls.append(clock())
        if len(calls) == 1:
            entered.set()
            release.wait(1)
        return SimpleNamespace(size=(1, 1), raw=bytes((0, 0, len(calls), 0)))

    monkeypatch.setattr(windows.mss, "MSS", lambda: nullcontext(SimpleNamespace(grab=grab)))
    monkeypatch.setattr(windows, "foreground", lambda: 7)
    screen = Screen(1, dict(left=0, top=0, width=1, height=1))
    screen.thread.start()
    try:
        assert entered.wait(1)
        request = screen.request_frame
        def wake():
            request()
            release.set()
        screen.request_frame = wake
        screen.refresh()
        assert screen.read().pixels.getpixel((0, 0)) == (2, 0, 0)
    finally:
        release.set()
        screen.__exit__()


def test_refresh_stops_on_capture_error():
    screen = Screen(15)
    screen.error = OSError()
    with pytest.raises(ValueError, match="stale_screen"):
        screen.refresh()


def test_pointer_scaling_and_revalidation():
    screen = Screen(15, dict(top=10, left=20, width=2880, height=1800))
    image = Image.new("RGB", (1280, 800), color="black")
    ref = Frame(image, clock(), 12)
    screen.latest = ref
    assert screen.point(ref, 12, 500, 250) == (1460, 460)
    with pytest.raises(ValueError, match="stale_screen"):
        screen.point(ref, 13, 500, 250)
    with pytest.raises(ValueError, match="stale_screen"):
        screen.point(Frame(image, clock()-12, 12), 12, 500, 250)
    screen.latest = Frame(Image.new("RGB", image.size, "white"), clock(), 12)
    with pytest.raises(ValueError, match="target_changed"):
        screen.point(ref, 12, 500, 250)


def test_board_masks_all_other_pixels():
    image = Image.new("RGB", (100, 80), COLORS[0])
    assert solid(image) == COLORS[0]
    image.putpixel((0, 0), (110, 110, 110))
    assert solid(image) is None


def test_preview_keeps_unscaled_local_coordinates():
    frame = Frame(Image.new("RGB", (2880, 1800)), clock(), 1)
    assert frame.preview().size == (1280, 800)
    assert frame.pixels.size == (2880, 1800)
    bgra = bytearray([140, 83, 18, 0]*25)
    small = Frame(Image.frombytes("RGB", (5, 5), bgra, "raw", "BGRX"), clock(), 1)
    assert solid(small.preview()) == COLORS[0]


def test_preview_never_injects(monkeypatch):
    inject = Mock()
    monkeypatch.setattr(windows, "inject", inject)
    desktop = Desktop(None, enabled=False)
    desktop.step(SimpleNamespace(steps=0), None, validate("scroll", dict(steps=1, direction="down")))
    inject.assert_not_called()


def test_win32_input_packing_and_focus(monkeypatch):
    assert ctypes.sizeof(windows.Input) == (40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)
    sent = []
    monkeypatch.setattr(windows, "foreground", lambda: 123)
    monkeypatch.setattr(windows, "under", lambda *args: 123)
    monkeypatch.setattr(windows, "cursor", lambda: (50, 50))
    monkeypatch.setattr(windows, "user", SimpleNamespace(GetAsyncKeyState=lambda _: 0))
    monkeypatch.setattr(windows, "send", lambda *events: sent.extend(events))
    with pytest.raises(ValueError, match="lost_focus"):
        windows.inject("scroll", {"direction": "down"}, 122, None)
    assert not sent
    windows.inject("scroll", {"direction": "down"}, 123, None)
    assert sent[0].payload.mouse.data == (-120 & 0xffffffff)
    windows.inject("navigate", {"key": "page_down"}, 123, None)
    assert [e.payload.key.flags for e in sent[1:]] == [0, 2]


def test_activation_rechecks_window_and_restores_before_focus(monkeypatch):
    from openskidive import winapps
    win = Mock()
    win.IsIconic.return_value = True
    monkeypatch.setattr(winapps, "user", win)
    monkeypatch.setattr(winapps, "_matches", lambda hwnd, app: hwnd == 7)
    backend = winapps.WindowsApps()
    with pytest.raises(ValueError, match="app_window_changed"):
        backend.activate(None, 8)
    win.SetForegroundWindow.assert_not_called()
    backend.activate(None, 7)
    win.ShowWindowAsync.assert_called_once_with(7, 9)
    win.SetForegroundWindow.assert_called_once_with(7)


def test_launch_uses_only_indexed_executable(monkeypatch):
    from openskidive import winapps
    from openskidive.apps import App
    from pathlib import Path
    path = Path(sys.executable).resolve()
    launch = Mock()
    monkeypatch.setattr(winapps.subprocess, "Popen", launch)
    monkeypatch.setenv("GEMINI_API_KEY", "fixture")
    monkeypatch.setenv("RELAY_API_KEY", "fixture")
    winapps.WindowsApps.launch(App("test fixture", path))
    launch.assert_called_once()
    assert launch.call_args.args == ([str(path)],)
    assert not launch.call_args.kwargs["shell"]
    assert not {"GEMINI_API_KEY", "RELAY_API_KEY"}.intersection(launch.call_args.kwargs["env"])
