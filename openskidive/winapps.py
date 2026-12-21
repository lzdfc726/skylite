"""Windows discovery and activation for the local application catalog."""
import ctypes as c
from ctypes import wintypes as w
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import winreg

from .apps import App, Applications, Catalog, PACKAGE_ID, PROFILES, normalize
from .windows import user, escape_down, foreground, title
from .switching import Window


_LINKS = """
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Get-StartApps -ErrorAction SilentlyContinue | ForEach-Object {
    if ($_.AppID -like '*!*') {
        @{name=$_.Name; id=$_.AppID} | ConvertTo-Json -Compress
    }
}
$shell = New-Object -ComObject WScript.Shell
foreach ($folder in 'Programs','CommonPrograms') {
    $root = [Environment]::GetFolderPath($folder)
    if ($root) {
        Get-ChildItem -LiteralPath $root -File -Filter '*.lnk' -Recurse -ErrorAction SilentlyContinue |
            ForEach-Object {
                try {
                    $link = $shell.CreateShortcut($_.FullName)
                    if ($link.TargetPath -like '*.exe') {
                        @{name=$_.BaseName; path=$link.TargetPath; arguments=[bool]$link.Arguments} | ConvertTo-Json -Compress
                    }
                } catch {}
            }
    }
}
"""


def _child_env():
    return {k: v for k, v in os.environ.items() if not k.upper().endswith("API_KEY")}


def _candidates():
    # This fixed script never receives model input. Ignore all shortcut arguments.
    system = Path(os.environ["SystemRoot"]) / "System32"
    try:
        result = subprocess.run(
            [system / "WindowsPowerShell/v1.0/powershell.exe", "-NoProfile", "-NonInteractive",
             "-Command", _LINKS], capture_output=True, timeout=8,
            creationflags=subprocess.CREATE_NO_WINDOW, env=_child_env())
        for line in result.stdout.decode("utf-8-sig", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and isinstance(row.get("name"), str):
                yield row
    except (OSError, subprocess.TimeoutExpired):
        pass
    for base in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
            for exe in PROFILES:
                key = "Software\\Microsoft\\Windows\\CurrentVersion\\App Paths\\" + exe
                try:
                    with winreg.OpenKey(base, key, 0, winreg.KEY_READ | view) as h:
                        value, kind = winreg.QueryValueEx(h, None)
                        if kind in (winreg.REG_SZ, winreg.REG_EXPAND_SZ):
                            yield {"path": os.path.expandvars(value.strip('"'))}
                except OSError:
                    continue
    for root in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        if os.getenv(root):
            yield {"path": os.path.join(os.environ[root], "Tencent", "WeMeet", "wemeetapp.exe")}


def discover():
    targets, discovered = set(), set()
    for entry in _candidates():
        if "id" in entry:
            if PACKAGE_ID.fullmatch(entry["id"]):
                discovered.add(App(entry["name"], app_id=entry["id"]))
            continue
        path = Path(entry.get("path", ""))
        if not path.is_absolute() or len(path.drive) != 2 or path.suffix.casefold() != ".exe":
            continue
        try:
            resolved = path.resolve(strict=True)
            if (resolved.name.casefold() == path.name.casefold() and len(resolved.drive) == 2
                    and resolved.is_file()):
                if path.name.casefold() in PROFILES:
                    targets.add(resolved)
                # Never interpret a shortcut's argument string or execute the .lnk.
                if entry.get("name") and not entry.get("arguments", True):
                    discovered.add(App(entry["name"], resolved))
        except (OSError, RuntimeError, ValueError):
            continue
    return Catalog(targets, discovered)


kernel = c.WinDLL("kernel32", use_last_error=True)
kernel.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
kernel.OpenProcess.restype = w.HANDLE
kernel.QueryFullProcessImageNameW.argtypes = [w.HANDLE, w.DWORD, w.LPWSTR, c.POINTER(w.DWORD)]
kernel.CloseHandle.argtypes = [w.HANDLE]
kernel.GetApplicationUserModelId.argtypes = [w.HANDLE, c.POINTER(w.ULONG), w.LPWSTR]
user.GetWindowThreadProcessId.argtypes = [w.HWND, c.POINTER(w.DWORD)]
user.IsWindowVisible.argtypes = user.IsIconic.argtypes = user.SetForegroundWindow.argtypes = [w.HWND]
user.IsHungAppWindow.argtypes = [w.HWND]
user.ShowWindowAsync.argtypes = [w.HWND, c.c_int]
user.GetWindowLongW.argtypes = [w.HWND, c.c_int]
_ENUM = c.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
user.EnumWindows.argtypes = [_ENUM, w.LPARAM]


def _pid(hwnd):
    pid = w.DWORD()
    user.GetWindowThreadProcessId(hwnd, c.byref(pid))
    return pid.value


@dataclass(frozen=True)
class DialogExpectation:
    pid: int
    label: str
    existing: frozenset[int]

    def matches(self, original, active):
        # Some Qt applications create an unowned top-level window for a dialog.
        return bool(active and active != original and active not in self.existing
                    and _pid(original) == self.pid == _pid(active)
                    and user.IsWindowVisible(active) and not user.IsIconic(active)
                    and normalize(title(active)) == self.label)


def expect_dialog(window, label):
    """Capture only visible HWNDs for this process before a named native click."""
    pid, label = _pid(window), normalize(label)
    if not pid or not label:
        return None
    existing = set()

    @_ENUM
    def collect(hwnd, _):
        if user.IsWindowVisible(hwnd) and _pid(hwnd) == pid:
            existing.add(hwnd)
        return True

    if user.EnumWindows(collect, 0) and window in existing:
        return DialogExpectation(pid, label, frozenset(existing))


def _image(pid):
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        size = w.DWORD(32768)
        path = c.create_unicode_buffer(size.value)
        if kernel.QueryFullProcessImageNameW(handle, 0, path, c.byref(size)):
            return Path(path.value)
    finally:
        kernel.CloseHandle(handle)


def _process_app_id(pid):
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return ""
    try:
        size = w.ULONG(512)
        name = c.create_unicode_buffer(size.value)
        return name.value if kernel.GetApplicationUserModelId(handle, c.byref(size), name) == 0 else ""
    finally:
        kernel.CloseHandle(handle)


def _matches(hwnd, app):
    if not hwnd or not user.IsWindowVisible(hwnd):
        return False
    pid = _pid(hwnd)
    if not app.app_id:
        return bool(app.path and _image(pid) == app.path)
    if _process_app_id(pid) == app.app_id:
        return True
    # Some Windows versions host the package's view inside ApplicationFrameHost.
    host = _image(pid)
    if not host or host.name.casefold() != "applicationframehost.exe":
        return False
    found = False

    @_ENUM
    def child(view, _):
        nonlocal found
        child_pid = _pid(view)
        if child_pid != pid and user.IsWindowVisible(view) and _process_app_id(child_pid) == app.app_id:
            found = True
        return not found

    user.EnumChildWindows(w.HWND(hwnd), child, 0)
    return found


def application_name(window):
    image = _image(_pid(window))
    return image.stem if image else ""


def _activation_manager():
    import comtypes as com

    class Manager(com.IUnknown):
        _iid_ = com.GUID("{2E941141-7F97-4756-BA1D-9DECDE894A3D}")
        _methods_ = [com.COMMETHOD([], com.HRESULT, "ActivateApplication",
                                   (["in"], w.LPCWSTR, "appId"), (["in"], w.LPCWSTR, "arguments"),
                                   (["in"], w.DWORD, "options"), (["out"], c.POINTER(w.DWORD), "pid"))]

    return com.CoCreateInstance(com.GUID("{45BA127D-10A8-46EA-8AB7-56EA9078943C}"),
                                interface=Manager, clsctx=com.CLSCTX_LOCAL_SERVER)


def _launch_package(app_id):
    import comtypes as com
    if not PACKAGE_ID.fullmatch(app_id):
        raise ValueError("app_not_indexed")
    com.CoInitialize()
    try:
        manager = _activation_manager()
        try:
            manager.ActivateApplication(app_id, None, 0)
        finally:
            del manager
    except com.COMError as exc:
        raise ValueError("app_launch_failed") from exc
    finally:
        com.CoUninitialize()


def browser_window(hwnd, *, tabs=False):
    """Electron apps can have the same window class as a Chromium browser."""
    from .browser import is_browser
    path = _image(_pid(hwnd)) if is_browser(hwnd) else None
    if not path:
        return False
    name = path.name.casefold()
    return name in ("chrome.exe", "msedge.exe", "brave.exe", "vivaldi.exe", "opera.exe") or (
        not tabs and name == "firefox.exe")


def list_windows():
    """Top-level named windows on this desktop, including minimized windows."""
    windows = []

    @_ENUM
    def collect(hwnd, _):
        if (not user.IsWindowVisible(hwnd) or user.GetWindowLongW(hwnd, -20) & 0x80
                or user.IsHungAppWindow(hwnd)):
            return True
        cloaked = w.DWORD()
        c.windll.dwmapi.DwmGetWindowAttribute(w.HWND(hwnd), 14, c.byref(cloaked), c.sizeof(cloaked))
        pid, name = _pid(hwnd), title(hwnd)
        if not cloaked.value and pid and name.strip():
            windows.append(Window(hwnd, pid, name, browser_window(hwnd, tabs=True)))
        return True

    if not user.EnumWindows(collect, 0):
        raise ValueError("window_unavailable")
    return tuple(windows)


def check_window(window, *, same_title=True):
    hwnd = window.hwnd
    if (not user.IsWindowVisible(hwnd) or _pid(hwnd) != window.pid or user.IsHungAppWindow(hwnd)
            or same_title and title(hwnd) != window.title):
        raise ValueError("target_changed")


def activate_window(window, current):
    check_window(window)
    if not current() or escape_down():
        raise ValueError("lost_focus")
    if user.IsIconic(window.hwnd):
        user.ShowWindowAsync(window.hwnd, 9)
    if current() and not escape_down():
        user.SetForegroundWindow(window.hwnd)


class WindowsApps:
    escape = staticmethod(escape_down)
    minimized = staticmethod(user.IsIconic)

    @staticmethod
    def preferred_browser():
        key = r"Software\Microsoft\Windows\Shell\Associations\UrlAssociations\https\UserChoice"
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as handle:
                prog_id = winreg.QueryValueEx(handle, "ProgId")[0].casefold()
        except OSError:
            return None
        for prefix, exe in (("chromehtml", "chrome.exe"), ("msedgehtm", "msedge.exe"),
                            ("firefoxurl", "firefox.exe")):
            if prog_id.startswith(prefix):
                return exe

    @staticmethod
    def browse(app, url):
        from .search import validated_url
        if not app.path or app.path.name.casefold() not in ("chrome.exe", "msedge.exe", "firefox.exe"):
            raise ValueError("browser_required")
        if not validated_url(url):
            raise ValueError("invalid_site")
        if not app.path.is_file() or app.path.resolve() != app.path:
            raise ValueError("app_not_indexed")
        subprocess.Popen([str(app.path), url], cwd=app.path.parent, shell=False, env=_child_env())

    @staticmethod
    def find(app):
        handles = []

        @_ENUM
        def collect(hwnd, _):
            if not (user.GetWindowLongW(hwnd, -20) & 0x80) and _matches(hwnd, app):
                handles.append(hwnd)
            return True

        if not user.EnumWindows(collect, 0):
            raise OSError("Unable to enumerate windows")
        # EnumWindows visits top-level windows in Z order. Prefer a visible one.
        return min(handles, key=user.IsIconic, default=None)

    @staticmethod
    def ready(app):
        hwnd = foreground()
        return _matches(hwnd, app) and not user.IsIconic(hwnd) and not user.IsHungAppWindow(hwnd)

    @staticmethod
    def activate(app, hwnd):
        if not _matches(hwnd, app):
            raise ValueError("app_window_changed")
        if user.IsIconic(hwnd):
            user.ShowWindowAsync(hwnd, 9)  # SW_RESTORE
        user.SetForegroundWindow(hwnd)  # Windows can refuse, so verify separately.

    @staticmethod
    def launch(app):
        if app.app_id:
            return _launch_package(app.app_id)
        if not app.path.is_file() or app.path.resolve() != app.path:
            raise ValueError("app_not_indexed")
        subprocess.Popen([str(app.path)], cwd=app.path.parent, shell=False, env=_child_env())


def registry():
    return Applications(discover(), WindowsApps())
