"""Foreground-only Word and WPS Writer controls. Never guess a screen point."""
import asyncio
from pathlib import Path
import re

from .metrics import clock


TABS = {
    "home": ("开始", "主页", "Home"),
    "insert": ("插入", "Insert"),
    "draw": ("绘图", "Draw"),
    "design": ("设计", "Design"),
    "layout": ("布局", "页面布局", "Layout", "Page Layout"),
    "references": ("引用", "References"),
    "mailings": ("邮件", "Mailings"),
    "review": ("审阅", "Review"),
    "view": ("视图", "View"),
    "new": ("新建", "New"),
}
BLANK = ("空白文档", "Blank document")
LABELS = {**TABS, "blank": BLANK, "save": ("保存", "保存文档", "Save")}
WPS_TABS = {"home": "H", "insert": "N", "layout": "P", "references": "S",
            "review": "R", "view": "W"}


def command(text):
    """Match complete requests only. A matching Word window is still required."""
    key = re.sub(r"\s+", "", text).casefold().strip("。.!！")
    key = re.sub(r"^(?:请)?(?:帮我|给我)?(?:在(?:word|wps)(?:中|里面?)?)?", "", key)
    key = re.sub(r"^(点击|点一下|click)[,，。]+", r"\1", key)
    if re.fullmatch(r"(?:(?:新建|创建|打开|点击|点一下|点开|选择|点)(?:一个|一下)?(?:word)?空白(?:word)?文档"
                    r"|(?:(?:click(?:on)?|select|open|create)(?:a|the)?)?(?:new)?blank(?:word)?document)", key):
        return "blank"
    match = re.fullmatch(r"(?:点击|点一下|点开|选择|切换到|切到|点|click(?:on)?(?:the)?|select(?:the)?|switchto(?:the)?)"
                         r"(?:一下)?(?:(?:word|wps)的?)?(?:功能区的?)?(.+?)(?:选项卡|标签页|按钮|tab)?", key)
    if match:
        name = match[1].strip("「」“”\"'")
        for target, names in LABELS.items():
            if any(name == item.replace(" ", "").casefold() for item in names):
                return target


def editor(hwnd):
    from . import winapps, windows as win
    import ctypes as c
    from ctypes import wintypes as w
    cls = c.create_unicode_buffer(80)
    if not hwnd or not win.user.GetClassNameW(w.HWND(hwnd), cls, len(cls)):
        return
    if cls.value not in ("OpusApp", "KWordMainWindow"):
        return
    path = winapps._image(winapps._pid(hwnd))
    if not path:
        return
    name = path.name.casefold()
    if name == "winword.exe" and cls.value == "OpusApp":
        return "Word"
    # WPS reuses its top-level window for spreadsheets, PDFs and the start page.
    if name == "wps.exe" and re.fullmatch(
            r"\*?\s*(?:.+\.(?:docx?|docm|wps|rtf)|(?:文字文档|文档|Document)\s*\d+)"
            r"\s*[-–]\s*WPS (?:Office|文字|Writer)", win.title(hwnd), re.I):
        return "WPS"


def is_word(hwnd):
    return bool(editor(hwnd))


def _belongs(api, el, hwnd):
    from . import windows as win
    for _ in range(24):
        if not el:
            break
        native = el.CurrentNativeWindowHandle
        if native:
            return native == hwnd or win.user.GetAncestor(native, 2) == hwnd
        el = api.RawViewWalker.GetParentElement(el)
    return False


def _ribbon(m, api, root):
    # Word's navigation pane may expose another open window's descendants.
    # Start at the horizontal command bar, never the navigation pane.
    hwnd = root.CurrentNativeWindowHandle
    docks = root.FindAll(m.TreeScope_Children,
                         api.CreatePropertyCondition(m.UIA_ClassNamePropertyId, "MsoCommandBarDock"))
    for i in range(docks.Length):
        dock = docks.GetElement(i)
        b = dock.CurrentBoundingRectangle
        if b.right-b.left <= b.bottom-b.top or dock.CurrentIsOffscreen:
            continue
        pane = dock.FindFirst(m.TreeScope_Descendants,
                              api.CreatePropertyCondition(m.UIA_ClassNamePropertyId, "NetUIPanViewer"))
        if pane and not pane.CurrentIsOffscreen and _belongs(api, pane, hwnd):
            tab = pane.FindFirst(m.TreeScope_Children,
                                 api.CreatePropertyCondition(m.UIA_ClassNamePropertyId, "NetUIRibbonTab"))
            if tab:
                return pane


def _target(m, api, root, target):
    """Backstage and Ribbon both expose Home, and a group with that name."""
    hwnd = root.CurrentNativeWindowHandle
    ribbon = _ribbon(m, api, root)
    if ribbon and target == "blank":
        return None
    cond = None
    for name in LABELS[target]:
        test = api.CreatePropertyCondition(m.UIA_NamePropertyId, name)
        cond = test if cond is None else api.CreateOrCondition(cond, test)
    items = (ribbon or root).FindAll(m.TreeScope_Descendants, cond)
    found = []
    for i in range(items.Length):
        el = items.GetElement(i)
        if el.CurrentIsOffscreen or not el.CurrentIsEnabled:
            continue
        kind, cls = el.CurrentControlType, el.CurrentClassName
        if target == "blank":
            if kind != m.UIA_ListItemControlTypeId or cls != "NetUIListViewItem":
                continue
        elif (kind not in (m.UIA_TabItemControlTypeId, m.UIA_ListItemControlTypeId)
              or cls != "NetUIRibbonTab"):
            continue
        if _belongs(api, el, hwnd):
            found.append(el)
    if len(found) > 1:
        raise ValueError("ambiguous_target")
    return found[0] if found else None


def _selected(m, element):
    return bool(element and element.GetCurrentPropertyValue(m.UIA_SelectionItemIsSelectedPropertyId) is True)


def _send(hwnd, target, current, enabled):
    from . import browser, windows as win
    if not current() or not is_word(hwnd):
        raise ValueError("lost_focus")
    with browser._automation() as (m, api):
        root = api.ElementFromHandle(hwnd)
        element = _target(m, api, root, target)
        if not current():
            raise ValueError("interrupted")
        if element is None:
            if target != "blank" or not _ribbon(m, api, root):
                raise ValueError("word_control_missing")
            invoke = lambda: win.word_new(hwnd)
        elif target == "blank":
            # A gallery tile can already be selected before any document exists.
            pat = element.GetCurrentPattern(m.UIA_InvokePatternId)
            if not pat:
                raise ValueError("word_control_missing")
            invoke = pat.QueryInterface(m.IUIAutomationInvokePattern).Invoke
        else:
            if _selected(m, element) and current():
                return None, False
            pat = element.GetCurrentPattern(m.UIA_SelectionItemPatternId)
            if not pat:
                raise ValueError("word_control_missing")
            invoke = pat.QueryInterface(m.IUIAutomationSelectionItemPattern).Select
        if not current() or not is_word(hwnd) or win.escape_down():
            raise ValueError("interrupted")
        if not enabled:
            return None, False
        sent = clock()
        invoke()
        return sent, target == "blank" and element is not None


def _check(hwnd, target):
    from . import browser
    with browser._automation() as (m, api):
        root = api.ElementFromHandle(hwnd)
        if target == "blank":
            # The editor ribbon must have replaced the template gallery.
            return bool(_ribbon(m, api, root))
        return _selected(m, _target(m, api, root, target))


def _revision(document, win, hwnd):
    if document:
        path = Path(document)
        if win.document_active(hwnd, path):
            try:
                info = path.stat()
                return info.st_ino, info.st_size, info.st_mtime_ns
            except OSError:
                pass


async def _shortcut(device, turn, target, current, app, title, document):
    win, hwnd = device.win, turn.window
    if target not in ("save", "blank") and target not in WPS_TABS:
        raise ValueError("word_control_missing")
    if not device.enabled:
        return "preview"
    before = _revision(document, win, hwnd) if target == "save" else None
    if not current() or editor(hwnd) != app or win.title(hwnd) != title:
        raise ValueError("target_changed")
    sent = clock()
    win.office_key(hwnd, target)
    turn.dispatch = turn.dispatch or sent
    turn.steps += 1
    if target in WPS_TABS:
        # WPS leaves keyboard KeyTips active after Alt+N. Exit them before
        # the next dictation, never after switching apps, tabs or interrupting.
        await asyncio.sleep(.10)
        if not current() or win.title(hwnd) != title or editor(hwnd) != app:
            raise ValueError("interrupted")
        win.office_key(hwnd, "dismiss_tips")
        return "dispatched"
    deadline = clock() + (1.5 if before or target == "blank" else .70)
    while clock() < deadline:
        await asyncio.sleep(.075)
        active = device.focus()
        if not current(active):
            raise ValueError("interrupted")
        if active != hwnd:
            if target == "save" and win.owned_dialog(hwnd, active):
                return "save_prompt"
            raise ValueError("lost_focus")
        if target == "blank":
            if win.title(hwnd) != title and editor(hwnd) == app:
                return "verified"
        elif win.title(hwnd).lstrip("* ") != title.lstrip("* "):
            raise ValueError("target_changed")
        elif before and (after := _revision(document, win, hwnd)) and after != before:
            return "verified"
    return "dispatched"


async def execute(device, turn, target, current, *, document=None):
    from . import winapps
    hwnd = turn.window
    app = editor(hwnd)
    if not app:
        raise ValueError("lost_focus")
    title = device.win.title(hwnd)
    if getattr(turn, "voice_window_title", None) not in (None, title):
        raise ValueError("target_changed")
    if app == "WPS" or target == "save":
        return await _shortcut(device, turn, target, current, app, title, document)
    pid = winapps._pid(hwnd)
    sent, gallery = await asyncio.to_thread(_send, hwnd, target, current, device.enabled)
    if not device.enabled:
        return "preview"
    if sent is not None:
        turn.dispatch = turn.dispatch or sent
        turn.steps += 1
    deadline = clock() + (4 if target == "blank" else 1.5)
    while clock() < deadline:
        active = device.focus()
        if (not current(active) or not is_word(active) or winapps._pid(active) != pid
                or (active != hwnd and target != "blank")):
            raise ValueError("lost_focus")
        try:
            if await asyncio.to_thread(_check, active, target) and current(active):
                if target != "blank" or gallery or active != hwnd or title != device.win.title(active):
                    turn.window = active
                    return "verified"
        except ValueError as exc:
            if str(exc) != "label_unavailable":
                raise
        await asyncio.sleep(.08)
    return "word_unverified"
