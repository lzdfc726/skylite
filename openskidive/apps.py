"""Local application actions. Names are data, never command lines or paths."""
import asyncio
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
import unicodedata

from .metrics import clock


# Extra aliases for popular programs. Targets always come from Windows.
PROFILES = {
    "wemeetapp.exe": ("腾讯会议", "腾讯视频会议", "Tencent Meeting", "WeMeet"),
    "weixin.exe": ("微信", "WeChat", "Weixin"),
    "wechat.exe": ("微信", "WeChat"),
    "wxwork.exe": ("企业微信", "WeCom"),
    "feishu.exe": ("飞书", "Feishu"),
    "dingtalk.exe": ("钉钉", "DingTalk"),
    "qq.exe": ("QQ", "腾讯QQ"),
    "zoom.exe": ("Zoom", "Zoom Workplace"),
    "chrome.exe": ("Google Chrome", "Chrome", "谷歌浏览器", "Chrome 浏览器", "谷歌 Chrome",
                   "Google Chrome 浏览器", "Chrome browser", "Google Chrome browser"),
    "msedge.exe": ("Microsoft Edge", "Edge", "Edge浏览器"),
    "firefox.exe": ("Firefox", "火狐", "火狐浏览器"),
    "code.exe": ("Visual Studio Code", "VS Code"),
    "winword.exe": ("Word", "Microsoft Word"),
    "excel.exe": ("Excel", "Microsoft Excel"),
    "powerpnt.exe": ("PowerPoint", "Microsoft PowerPoint", "PPT"),
}


def normalize(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


BROWSERS = ("chrome", "edge", "firefox")
BROWSER_NAMES = {"browser", "webbrowser", "浏览器", "网页浏览器", "默认浏览器"}
KNOWN_NAMES = {normalize(alias) for aliases in PROFILES.values() for alias in aliases}
_PUBLIC_LABELS = {normalize(alias): code.removesuffix(".exe")
                  for code, aliases in {**PROFILES, "notepad": ("记事本", "Notepad"),
                                        "calculator": ("计算器", "Calculator"),
                                        "browser": BROWSER_NAMES}.items()
                  for alias in aliases}


def public_label(name):
    """Only emit constants. A Windows catalog label can be a private shortcut."""
    return _PUBLIC_LABELS.get(normalize(name), "other") if isinstance(name, str) else "other"


PACKAGE_ID = re.compile(r"[A-Za-z0-9.-]{1,50}_[a-z0-9]{13}![A-Za-z0-9.-]{1,64}")
MAINTENANCE = re.compile(r"卸载|移除程序|反安装|安装程序|修复程序|unins(?:tall)?\d*|"
                         r"setup|updater|uninstaller|msiexec|rundll32|regsvr32", re.I)


def check_name(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 64:
        raise ValueError("invalid_arguments")
    key = normalize(value)
    if (not re.fullmatch(r"[^\W_][\w+().-]*", key) or ".." in key or
            re.search(r"\.(?:exe|com|bat|cmd|ps1|lnk|msi|vbs)$", key)):
        raise ValueError("invalid_arguments")
    return value


def from_command(text):
    """Only accept a whole application command, never an arbitrary substring."""
    english = re.fullmatch(r"(?:please\s+)?(?:open|launch|start|switch to|switch back to|bring up)\s+(?:the )?(.+)",
                           text.casefold().strip().rstrip("。.!！?？"))
    if english:
        return check_name(normalize(english[1]))
    phrase = normalize(text).rstrip("。.!！")
    match = re.fullmatch(r"(?:请)?(?:帮我)?(?:打开|启动|切换到|切到|切回|唤起)(.+)", phrase)
    if not match:
        raise ValueError("not_an_app_command")
    return check_name(match[1])


@dataclass(frozen=True)
class App:
    label: str
    path: Path | None = None
    app_id: str = ""


class Catalog:
    def __init__(self, targets, discovered=()):
        self.by_name = defaultdict(set)
        self.labels = set()
        for path in targets:
            aliases = PROFILES.get(path.name.casefold())
            if not aliases:
                continue
            self._index(App(aliases[0], path), aliases)
        for app in discovered:
            if bool(app.path) == bool(app.app_id) or MAINTENANCE.search(app.label):
                continue
            if app.app_id:
                if not PACKAGE_ID.fullmatch(app.app_id):
                    continue
                # Windows provides a localized label and often an English package suffix.
                suffix = app.app_id.split("_")[0].split(".")[-1]
                aliases = (suffix, suffix.removeprefix("Windows"))
            else:
                if app.path.suffix.lower() != ".exe" or MAINTENANCE.search(app.path.stem):
                    continue
                aliases = PROFILES.get(app.path.name.casefold(), ())
                if aliases:
                    old_label = app.label
                    app = App(aliases[0], app.path)
                    aliases = (*aliases, old_label)
            self._index(app, (app.label, *aliases))

    def _index(self, app, aliases):
        for alias in aliases:
            try:
                key = normalize(check_name(alias))
            except ValueError:
                continue
            if key and not MAINTENANCE.search(key):
                self.by_name[key].add(app)
                self.labels.add(app.label)

    def contains(self, name):
        return bool(self.by_name.get(normalize(name)))

    def find(self, query, limit=8):
        """Only send labels that uniquely identify an entry. Never disclose paths."""
        key = normalize(check_name(query))
        matches = self.by_name.get(key)
        if matches and len(matches) > 1:
            raise ValueError("app_ambiguous")
        if not matches and len(key) >= 2:
            matches = {app for alias, entries in self.by_name.items() if key in alias for app in entries}
        names = {app.label for app in matches or ()
                 if self.by_name.get(normalize(app.label)) == {app}}
        if not names or len(names) > limit:
            raise ValueError("app_ambiguous" if matches else "app_not_indexed")
        return tuple(sorted(names))

    def resolve(self, name):
        candidates = self.by_name.get(normalize(check_name(name)))
        if not candidates:
            raise ValueError("app_not_indexed")
        if len(candidates) != 1:
            raise ValueError("app_ambiguous")
        return next(iter(candidates))


class Applications:
    """One local index per session. A pending launch survives voice interruption."""
    def __init__(self, catalog, backend, ready_timeout=8.0):
        self.catalog = catalog
        self.backend = backend
        self.ready_timeout = ready_timeout
        self.pending = {}

    def browser(self):
        # Keep a foreground browser (including one chosen by the previous step).
        # Only known local executables can receive a website argument.
        options = []
        for alias in BROWSERS:
            try:
                app = self.catalog.resolve(alias)
            except ValueError:
                continue
            if not app.path or app.path.name.casefold() not in ("chrome.exe", "msedge.exe", "firefox.exe"):
                continue
            if self.backend.ready(app):
                return app
            options.append(app)
        if not options:
            raise ValueError("app_not_indexed")
        preferred = getattr(self.backend, "preferred_browser", lambda: None)()
        return next((a for a in options if a.path.name.casefold() == preferred), options[0])

    async def open(self, name, turn, enabled, current, *, deadline):
        turn.app_route = None
        turn.app_info = dict(app_requested=public_label(name), app_resolved=None,
                             app_execute=bool(enabled), app_dispatched=False)
        browser = normalize(name) in BROWSER_NAMES
        app = self.browser() if browser else self.catalog.resolve(name)
        turn.app_info.update(app_resolved=public_label(app.label),
                             app_match="browser" if browser else
                             "exact" if normalize(name) == normalize(app.label) else "alias")
        backend = self.backend
        window = await asyncio.to_thread(backend.find, app)
        if not current() or backend.escape():
            return "interrupted"
        if clock() > deadline:
            return "outside_turn"
        if backend.ready(app):
            self.pending.pop(app, None)
            route = "foreground"
        elif window:
            self.pending.pop(app, None)
            route = "restore" if backend.minimized(window) else "activate"
        elif self.pending.get(app, 0) > clock():
            route = "pending"
        else:
            route = "launch"
        turn.app_route = route
        if not enabled:
            print(f"[preview] {app.label} / {route}", flush=True)
            return "preview"
        if route == "foreground":
            turn.window_ready = clock()
            return "app_already_active"
        if route != "pending":
            # Process creation can be slow. Leave the microphone and Esc monitor running.
            def dispatch():
                if not current() or backend.escape():
                    return "interrupted"
                if clock() > deadline:
                    return "outside_turn"
                if route == "launch":
                    backend.launch(app)
                else:
                    backend.activate(app, window)
                return None

            error = await asyncio.to_thread(dispatch)
            if error:
                return error
            turn.steps += 1
            turn.app_info["app_dispatched"] = True
            sent = clock()
            turn.dispatch = turn.dispatch or sent
            if route == "launch":
                self.pending[app] = sent + self.ready_timeout

        # Do not keep changing focus while waiting. A new utterance cancels the
        # wait, but cannot undo a launch already accepted by Windows.
        until = self.pending.get(app, clock() + min(1.5, self.ready_timeout))
        while current() and not backend.escape():
            if backend.ready(app):
                turn.window_ready = clock()
                self.pending.pop(app, None)
                return "app_ready"
            if clock() >= until:
                return "app_window_timeout" if route in ("pending", "launch") else "app_focus_denied"
            await asyncio.sleep(.04)
        return "interrupted"
