"""Opt-in Windows integration test. Only the invisible fixture HWND can receive test actions.

From the project directory run python -B -m tests.native_probe.
"""
import asyncio
import ctypes as c
from ctypes import wintypes as w
import subprocess
import sys
import uuid


def fixture(title):
    user = c.WinDLL("user32", use_last_error=True)
    user.CreateWindowExW.restype = w.HWND
    user.CreateWindowExW.argtypes = [w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD, c.c_int, c.c_int,
                                     c.c_int, c.c_int, w.HWND, w.HMENU, w.HINSTANCE, c.c_void_p]
    user.SetLayeredWindowAttributes.argtypes = [w.HWND, w.DWORD, w.BYTE, w.DWORD]
    user.SetWindowLongPtrW.restype = c.c_ssize_t
    user.SetWindowLongPtrW.argtypes = [w.HWND, c.c_int, c.c_void_p]
    user.CallWindowProcW.restype = c.c_ssize_t
    user.CallWindowProcW.argtypes = [c.c_ssize_t, w.HWND, w.UINT, w.WPARAM, w.LPARAM]
    user.ShowWindow.argtypes = [w.HWND, c.c_int]
    user.SetTimer.argtypes = [w.HWND, c.c_size_t, w.UINT, c.c_void_p]
    # WS_EX_NOACTIVATE | WS_EX_LAYERED | WS_EX_TRANSPARENT. Do not steal focus or take clicks.
    h = user.CreateWindowExW(0x08080020, "STATIC", title, 0x00CF0000, 40, 40, 320, 220,
                             None, None, None, None)
    if not h or not user.SetLayeredWindowAttributes(h, 0, 0, 2):
        raise c.WinError(c.get_last_error())
    def control(kind, name, flags, y, identifier):
        handle = user.CreateWindowExW(0, kind, name, 0x50000000 | flags, 10, y, 180, 24,
                                      h, identifier, None, None)
        if not handle:
            raise c.WinError(c.get_last_error())
        return handle
    control("BUTTON", "Probe", 0x10000, 5, 101)
    control("BUTTON", "Option", 0x10003, 35, 102)
    control("STATIC", "Topic", 0, 65, 103)
    control("EDIT", "", 0x810000, 95, 104)

    @c.WINFUNCTYPE(c.c_ssize_t, w.HWND, w.UINT, w.WPARAM, w.LPARAM)
    def handler(hwnd, msg, wp, lp):
        if msg == 0x111 and wp == 101:  # exactly one button notification
            print("Button invoked", flush=True)
        if msg == 0x113:  # bound the lifetime even if the runner fails
            user.PostQuitMessage(2)
        if msg == 2:
            user.PostQuitMessage(0)
        return user.CallWindowProcW(old, hwnd, msg, wp, lp)
    old = user.SetWindowLongPtrW(h, -4, handler)
    if not old:
        raise c.WinError(c.get_last_error())
    user.SetTimer(h, 1, 20000, None)
    user.ShowWindow(h, 4)
    print(h, flush=True)
    msg = w.MSG()
    while user.GetMessageW(c.byref(msg), None, 0, 0) > 0:
        user.TranslateMessage(c.byref(msg))
        user.DispatchMessageW(c.byref(msg))


async def run():
    from unittest.mock import patch
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from test_general_tasks import replay
    from test_live_voice import sample
    from test_scheduler import running
    from openskidive import uia, winapps, native_windows
    from openskidive.__main__ import Desktop
    title = "Voice Studio test " + uuid.uuid4().hex
    # Avoid the Windows venv launcher stub. The child needs only the standard library.
    with subprocess.Popen([sys._base_executable, "-B", __file__, title],
                          creationflags=subprocess.CREATE_NO_WINDOW,
                          stdout=subprocess.PIPE, text=True) as child:
        try:
            hwnd = int(child.stdout.readline())
            def owned():
                return (child.poll() is None and winapps._pid(hwnd) == child.pid and
                        winapps.title(hwnd) == title)
            assert owned()
            # Simulate the fixture being active in this test process only. Do not change OS focus.
            with patch.object(uia, "foreground", return_value=hwnd), \
                    patch.object(native_windows, "foreground", return_value=hwnd):
                s, r = replay([], timeout=5)
                desk = Desktop(None, False)
                r.window = hwnd
                r.is_web_window = desk.is_web_window
                r.desktop_snapshot = desk.desktop_snapshot

                async def guarded(turn, snap, action, current, alive):
                    if (not owned() or len(snap.targets) != 1 or snap.targets[0].window.hwnd != hwnd
                            or snap.targets[0].window.pid != child.pid):
                        raise RuntimeError("Probe can only operate on its own child")
                    return await desk.desktop_action(turn, snap, action, lambda: owned() and current(), alive)
                r.desktop_action = guarded
                phrases = ("点击Probe", "切换开关Option", "在Topic输入框输入Test", "点当前窗口右上角关闭")
                async with running(s):
                    for phrase in phrases:
                        for enabled in (False, True):
                            assert owned()
                            desk.enabled = r.enabled = enabled
                            last = s.current
                            s.voice.final(sample(s), phrase)
                            async with asyncio.timeout(5):
                                while s.current is last or not s.done.is_set():
                                    await asyncio.sleep(.005)
                            t = s.current
                            print(t.name, t.status, t.steps, flush=True)
                            assert not r.requests and t.steps == int(enabled)
                            if enabled:
                                assert t.status == ("dispatched" if t.name == "invoke_element" else "verified")
                            else:
                                assert t.status == "preview"
            output = child.communicate(timeout=3)[0]
            assert output.splitlines() == ["Button invoked"] and child.returncode == 0
            print("Fixture received exactly one button invocation and closed normally.")
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=3)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        fixture(sys.argv[1])
    else:
        asyncio.run(run())
