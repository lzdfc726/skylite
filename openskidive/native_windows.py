"""Window-scoped Win32 operations. HWNDs and PIDs are never supplied by a model."""
import asyncio
import ctypes as c
from ctypes import wintypes as w
import os

from . import winapps
from .apps import BROWSER_NAMES, normalize
from .desktop_actions import Target, descriptive
from .metrics import clock
from .switching import matches_app
from .windows import user, foreground, escape_down

WM_CLOSE, WM_SYSCOMMAND = 0x10, 0x112
COMMAND = {"minimize": 0xF020, "maximize": 0xF030, "restore": 0xF120}
SWP = 0x4000 | 0x0010 | 0x0004  # async, no activation, no Z order change
user.GetWindow.argtypes = [w.HWND, w.UINT]
user.GetWindow.restype = w.HWND
user.IsWindow.argtypes = user.IsWindowEnabled.argtypes = user.IsZoomed.argtypes = [w.HWND]
user.GetWindowRect.argtypes = [w.HWND, c.POINTER(w.RECT)]
user.MonitorFromWindow.argtypes = [w.HWND, w.DWORD]
user.MonitorFromWindow.restype = w.HANDLE
user.GetMonitorInfoW.argtypes = [w.HANDLE, c.c_void_p]
user.SetWindowPos.argtypes = [w.HWND, w.HWND, c.c_int, c.c_int, c.c_int, c.c_int, w.UINT]


class MonitorInfo(c.Structure):
    _fields_ = [("size", w.DWORD), ("monitor", w.RECT), ("work", w.RECT), ("flags", w.DWORD)]


def _class(hwnd):
    buf = c.create_unicode_buffer(256)
    user.GetClassNameW(w.HWND(hwnd), buf, len(buf))
    return buf.value


def modal(hwnd):
    return not user.IsWindowEnabled(hwnd) or _class(hwnd) == "#32770"


def _eligible(window):
    h = window.hwnd
    return (window.pid and window.pid != os.getpid() and not modal(h)
            and not user.GetWindow(h, 4) and _class(h) not in
            ("Shell_TrayWnd", "Progman", "WorkerW", "Shell_SecondaryTrayWnd", "Windows.UI.Core.CoreWindow")
            and winapps.application_name(h).lower() not in
            ("shellexperiencehost", "startmenuexperiencehost", "lockapp", "logonui"))


def _state(h):
    return "minimized" if user.IsIconic(h) else "maximized" if user.IsZoomed(h) else "normal"


def _custom_window_close(h):
    """Some custom title bars omit WS_SYSMENU. Require a live, non-modal UIA window."""
    from .browser import _automation
    try:
        with _automation() as (m, api):
            root = api.ElementFromHandle(h)
            if (not root or root.CurrentNativeWindowHandle != h or not root.CurrentIsEnabled
                    or root.CurrentControlType != m.UIA_WindowControlTypeId):
                return False
            pattern = root.GetCurrentPattern(m.UIA_WindowPatternId)
            if not pattern:
                return False
            window = pattern.QueryInterface(m.IUIAutomationWindowPattern)
            return not window.CurrentIsModal and window.CurrentWindowInteractionState in (0, 2)
    except (ValueError, OSError):
        return False


def _capabilities(h):
    style = user.GetWindowLongW(h, -16)
    ops = []
    if style & 0x80000 or (style & 0xC00000 == 0xC00000 and _custom_window_close(h)):
        ops.append("close")
    if style & 0x20000:
        ops.append("minimize")
    if style & 0x10000:
        ops.append("maximize")
    if user.IsZoomed(h) or user.IsIconic(h):
        ops.append("restore")
    if style & 0x40000:  # WS_THICKFRAME
        ops.extend(("left", "right"))
    return tuple(ops)


def window_targets(windows, source, intent, catalog):
    query = intent.query
    app = catalog.resolve(query) if query and catalog and catalog.contains(query) else None
    vague = bool(query and not app and descriptive(query))
    matches = []
    for window in windows:
        h = window.hwnd
        if not query and h != source:
            continue
        if app and not winapps._matches(h, app):
            continue
        if not _eligible(window):
            continue
        proc = winapps.application_name(h)
        if query and not app and not vague:
            if query in BROWSER_NAMES:
                if not winapps.browser_window(h):
                    continue
            elif query != normalize(proc) and not matches_app(query, proc):
                continue
        if vague and (not proc or proc.casefold() == "applicationframehost"):
            continue
        label = app.label if app else proc
        matches.append(Target(window, label, _capabilities(h), state=_state(h)))
    if len(matches) > 24:
        raise ValueError("ambiguous_window")
    return tuple(matches)


def _rect(h):
    r = w.RECT()
    if not user.GetWindowRect(h, c.byref(r)):
        raise ValueError("target_changed")
    return r.left, r.top, r.right - r.left, r.bottom - r.top


def _half(h, op):
    info = MonitorInfo()
    info.size = c.sizeof(info)
    if not user.GetMonitorInfoW(user.MonitorFromWindow(h, 2), c.byref(info)):
        raise ValueError("window_unavailable")
    r = info.work
    mid = (r.right + r.left) // 2
    return ((r.left, r.top, mid-r.left, r.bottom-r.top) if op == "left"
            else (mid, r.top, r.right-mid, r.bottom-r.top))


def _send(h, op):
    if op in ("left", "right"):
        return user.SetWindowPos(h, None, *_half(h, op), SWP)
    if op == "close":
        # Request a graceful close. Do not retry, kill, or respond to a save prompt.
        return user.PostMessageW(h, WM_CLOSE, 0, 0)
    return user.PostMessageW(h, WM_SYSCOMMAND, COMMAND[op], 0)


def _verified(h, op):
    if op == "close":
        return not user.IsWindow(h)
    if op in ("left", "right"):
        return all(abs(a-b) <= 3 for a, b in zip(_rect(h), _half(h, op)))
    return _state(h) == {"minimize": "minimized", "maximize": "maximized", "restore": "normal"}[op]


async def execute(turn, target, operation, enabled, current, alive):
    wdw = target.window
    h = wdw.hwnd
    winapps.check_window(wdw)
    if not current() or escape_down():
        return "interrupted"
    if not _eligible(wdw) or operation not in _capabilities(h) or _state(h) != target.state:
        return "target_changed"
    if not enabled:
        return "preview"
    ops = [operation]
    if operation in ("left", "right") and _state(h) != "normal":
        ops.insert(0, "restore")
    for step in ops:
        if _verified(h, step):
            continue
        # A restore can move focus to the target, but never proceed in a third window.
        if not alive() or foreground() not in (turn.window, h) or escape_down():
            return "interrupted"
        winapps.check_window(wdw)
        if modal(h):
            return "window_dialog"
        sent = clock()
        if not _send(h, step):
            return "window_denied"
        turn.dispatch = turn.dispatch or sent
        turn.steps += 1
        while clock() - sent < 2:
            await asyncio.sleep(.035)
            if not alive() or escape_down():
                return "interrupted"
            if not user.IsWindow(h) or winapps._pid(h) != wdw.pid:
                if step != "close":
                    return "target_changed"
                break
            if modal(h):
                return "window_dialog"
            if _verified(h, step):
                break
        else:
            return "window_unverified"
    turn.window_ready = clock()
    return "verified"
