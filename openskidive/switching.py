"""Resolve user-named, already open destinations. OS identities stay local."""
from dataclasses import dataclass
import re

from .shortcuts import simplified
from .tasks import COMPOUND, HOST, SENSITIVE
from .apps import BROWSER_NAMES, PROFILES, normalize


_APP_NAMES = {}
for _exe, _aliases in PROFILES.items():
    for _alias in _aliases:
        _APP_NAMES.setdefault(normalize(_alias), set()).add(_exe.removesuffix(".exe"))


def app_identity(label):
    """Names with different sets of matching executables are not interchangeable."""
    return frozenset(_APP_NAMES.get(normalize(label), ()))


def matches_app(label, process):
    """Resolve registered aliases against executable names, never window titles."""
    return process.casefold() in app_identity(label)


def app_click(label):
    """Only whole, registered application names can mean 'activate a running app'."""
    name = normalize(label)
    if name in _APP_NAMES or name in BROWSER_NAMES:
        return {"query": name, "scope": "applications"}


@dataclass(frozen=True)
class Window:
    hwnd: int
    pid: int
    title: str
    browser: bool = False


@dataclass(frozen=True)
class Tab:
    index: int
    title: str
    identity: tuple
    selected: bool


@dataclass(frozen=True)
class Choice:
    window: Window
    tab: Tab | None = None

    @property
    def title(self):
        return self.tab.title if self.tab else self.window.title

    @property
    def label(self):
        return self.title[:160]

    @property
    def action(self):
        return "switch_tab" if self.tab else "switch_window"


SWITCH_TO = re.compile(
    r"(?:(?:请)?(?:帮我|给我|我想|我要)?(?:切换到|切换至|切到|切回到?|换到|转到|跳转到|跳到)"
    r"|(?:switch|jump|change) (?:back )?to (?:the )?)", re.I)


def request(text):
    match = SWITCH_TO.match(text)
    if not match or not 1 <= len(text) - match.end() <= 100 or "\n" in text:
        return None
    target = text[match.end():].strip()
    if COMPOUND.search(target) or re.search(r"并|接着|继续|搜索|点击|再去|再看|再找|再按|再输入", target):
        return None
    scope = "any"
    if explicit := re.fullmatch(r"(.+?)(?:的?窗口| window)", target):
        target, scope = explicit[1], "windows"
    if simplified(target) and not SENSITIVE.search(target):
        return {"query": target, "scope": scope}


def model_query(goal, name, args):
    query = args.get("query")
    if (set(args) != {"query"} or not isinstance(query, str) or not 1 <= len(query) <= 80
            or not simplified(query) or simplified(query) not in simplified(goal)
            or SENSITIVE.search(query) or not re.search(
                r"切|转到|换到|窗口|标签|选项卡|跳到|回到|已有|已打开|"
                r"\b(?:switch|change|return|tab|window|jump|already open)\b", goal, re.I)):
        raise ValueError("action_mismatch")
    return {"query": query, "scope": "tabs" if name == "list_tabs" else "windows"}


def find(device, source, query, scope, *, current_only=False):
    """Read titles locally. Return only matching candidates, never the whole desktop."""
    key = simplified(query)
    if not key or SENSITIVE.search(query) or scope not in ("tabs", "windows", "any", "applications"):
        raise ValueError("invalid_arguments")
    domain = query.casefold().removeprefix("www.")
    stem = simplified(domain.split(".")[0]) if HOST.fullmatch(domain) and domain.count(".") == 1 else ""

    def score(title, *, tab=False):
        text = simplified(title)
        if not text or SENSITIVE.search(title):
            return 0
        if text == key:
            return 4
        if tab and site_label(title) == key:
            return 3
        if key in text:
            return 2
        if tab and len(stem) >= 3 and stem in (text, site_label(title)):
            return 1
        return 0

    matches = []
    unavailable = False
    windows = sorted(device.list_windows(), key=lambda w: w.hwnd != source)
    app_name = getattr(device, "application_name", None)
    app_key = normalize(query)
    if scope != "tabs" and app_name and app_click(query):
        # A browser tab title mentioning an app is not a running copy of that app.
        eligible = []
        for window in windows:
            if device.focus() != source or device.quit():
                raise ValueError("lost_focus")
            if (window.browser if app_key in BROWSER_NAMES else
                    matches_app(app_key, app_name(window.hwnd))):
                eligible.append(Choice(window))
        if len(eligible) > 1:
            raise ValueError("ambiguous_switch")
        if eligible:
            return tuple(eligible)
        raise ValueError("switch_missing")
    if scope == "applications":
        raise ValueError("switch_missing")
    for window in windows:
        if current_only and window.hwnd != source:
            continue
        if device.focus() != source or device.quit():
            raise ValueError("lost_focus")
        tabs = []
        if window.browser and scope != "windows":
            try:
                tabs = [(rank, Choice(window, tab)) for tab in device.list_tabs(window.hwnd)
                        if (rank := score(tab.title, tab=True))]
            except ValueError as exc:
                if str(exc) != "tab_unavailable":
                    raise
                unavailable = True
        if tabs:
            matches.extend(tabs)
        elif scope != "tabs" and (rank := score(window.title)):
            matches.append((rank, Choice(window)))
    if not matches:
        raise ValueError("tab_unavailable" if unavailable else "switch_missing")
    best = max(rank for rank, _ in matches)
    chosen = tuple(item for rank, item in matches if rank == best)
    # A site-only request can be satisfied by any page with that exact
    # site suffix in one browser. Never infer this from a shared substring.
    if (len(chosen) > 1 and len({c.window.hwnd for c in chosen}) == 1
            and all(c.tab and site_label(c.title) == (stem or key) for c in chosen)):
        return (next((c for c in chosen if c.tab.selected), chosen[0]),)
    if len(chosen) > 24:
        raise ValueError("ambiguous_switch")
    return chosen


def site_label(title):
    parts = re.split(r"\s+(?:\||-|–|—|·)\s+", title)
    return simplified(parts[-1]) if len(parts) > 1 else ""
