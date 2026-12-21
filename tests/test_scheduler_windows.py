"""Verify the executor boundary without creating a visible window or moving the mouse."""
import asyncio
import ctypes as c
from ctypes import wintypes as w
import sys

import pytest

from openskidive.metrics import clock
from test_scheduler import begin, make, running, until

if sys.platform != "win32":
    pytest.skip("Windows message-only test", allow_module_level=True)


def test_native_wheel_and_barge_in():
    from openskidive.audio import Chunk, SILENCE
    from types import SimpleNamespace
    api = c.WinDLL("user32", use_last_error=True)
    api.CreateWindowExW.restype = w.HWND
    api.CreateWindowExW.argtypes = [w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD, c.c_int, c.c_int,
                                     c.c_int, c.c_int, w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID]
    api.PeekMessageW.argtypes = [c.POINTER(w.MSG), w.HWND, w.UINT, w.UINT, w.UINT]
    api.PostMessageW.argtypes = [w.HWND, w.UINT, w.WPARAM, w.LPARAM]
    api.DestroyWindow.argtypes = [w.HWND]
    hwnd = api.CreateWindowExW(0, "STATIC", "scheduler-test", 0, 0, 0, 0, 0, w.HWND(-3), None, None, None)
    if not hwnd:
        raise c.WinError(c.get_last_error())

    async def run():
        s, r = make()
        def wheel(turn, fr, action):
            assert action.name == "scroll" and action.args["direction"] == "down"
            assert api.PostMessageW(hwnd, 0x020A, (-120 << 16) & 0xFFFFFFFF, 0)
        r.step = wheel
        s.vad.detector = SimpleNamespace(is_speech=lambda *_: True)
        async with running(s):
            t = begin(s, "向下滚动二十格")
            await until(lambda: t.steps == 1)
            msg = w.MSG()
            assert api.PeekMessageW(c.byref(msg), hwnd, 0x020A, 0x020A, 1)
            assert c.c_short(msg.wParam >> 16).value == -120
            for _ in range(2):
                s.feed(Chunk(SILENCE, clock()))
            assert t.status == "interrupted"
            await asyncio.sleep(.2)
            assert not api.PeekMessageW(c.byref(msg), hwnd, 0x020A, 0x020A, 1)
            assert t.steps == 1

    try:
        asyncio.run(run())
    finally:
        api.DestroyWindow(hwnd)
