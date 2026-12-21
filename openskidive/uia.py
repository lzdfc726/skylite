"""Read-only native UIA discovery and pattern invocation in the bound foreground window."""
import asyncio
from collections import Counter
import re
import time

from . import browser, winapps, native_windows
from .apps import normalize
from .desktop_actions import Target, Snapshot, safe_label, field_key, number_label
from .metrics import clock
from .windows import foreground, escape_down

# Limit discovery to actionable native controls. Do not mine document text or field values.
ROLES = ("Button", "MenuItem", "TabItem", "ListItem", "TreeItem", "ComboBox",
         "CheckBox", "RadioButton", "Edit", "SplitButton")
PATTERNS = {"invoke_element": ("Invoke", "Invoke"),
            "select_element": ("SelectionItem", "Select"),
            "expand_element": ("ExpandCollapse", "Expand"),
            "collapse_element": ("ExpandCollapse", "Collapse"),
            "toggle_element": ("Toggle", "Toggle"),
            "set_value": ("Value", "SetValue")}


def _pattern(m, el, op):
    name = PATTERNS[op][0]
    pat = el.GetCurrentPattern(getattr(m, "UIA_" + name + "PatternId"))
    if pat:
        return pat.QueryInterface(getattr(m, "IUIAutomation" + name + "Pattern"))


def _state(m, el, op):
    if op in ("toggle_element", "select_element", "expand_element", "collapse_element"):
        pattern = _pattern(m, el, op)
        if not pattern:
            raise ValueError("unsupported_control")
        if op == "select_element":
            return "selected" if pattern.CurrentIsSelected else "unselected"
        if op == "toggle_element":
            return str(pattern.CurrentToggleState)
        return str(pattern.CurrentExpandCollapseState)
    return ""


def _native_window(wdw):
    winapps.check_window(wdw)
    h = wdw.hwnd
    if foreground() != h or escape_down():
        raise ValueError("lost_focus")
    if (winapps.browser_window(h) or native_windows.modal(h) or
            winapps.application_name(h).lower() in
            ("cmd", "powershell", "pwsh", "windowsterminal", "conhost", "mintty", "consent", "logonui")):
        raise ValueError("unsupported_control")


def check_visual(window, point, label):
    """Veto overlays, editable content and contradictory controls on a drawn surface."""
    from .windows import under
    wdw = next((w for w in winapps.list_windows() if w.hwnd == window), None)
    if not wdw or under(*point) != window:
        raise ValueError("lost_focus")
    _native_window(wdw)
    with browser._automation() as (m, api):
        root = api.ElementFromHandle(window)
        node = api.ElementFromPoint(m.tagPOINT(*point))
        passive = {m.UIA_GroupControlTypeId, m.UIA_ImageControlTypeId, m.UIA_TextControlTypeId,
                   m.UIA_PaneControlTypeId, m.UIA_CustomControlTypeId}
        for depth in range(32):
            if not node or node.CurrentIsPassword or not node.CurrentIsEnabled or node.CurrentIsOffscreen:
                raise ValueError("unsafe_target")
            if api.CompareElements(node, root):
                if not depth or foreground() != window or under(*point) != window:
                    raise ValueError("target_changed")
                return
            kind = node.CurrentControlType
            name = (node.CurrentName or "").strip()
            if kind not in passive or (name and not safe_label(name)):
                raise ValueError("unsafe_target")
            if kind == m.UIA_TextControlTypeId and name and normalize(name) != normalize(label):
                raise ValueError("target_changed")
            node = api.RawViewWalker.GetParentElement(node)
        raise ValueError("target_changed")


def _belongs(m, api, el, root, *, app_menu=False):
    # Electron can expose the application menubar under its root Document.
    # Permit the menubar and its visible overflow menu, never editor content.
    menu = document = False
    overflow = False
    for depth in range(32):
        el = api.RawViewWalker.GetParentElement(el)
        if not el:
            return False
        if api.CompareElements(el, root):
            return True
        kind = el.CurrentControlType
        if app_menu and depth == 0:
            menu = kind == m.UIA_MenuBarControlTypeId
            overflow = kind == m.UIA_MenuControlTypeId
        elif overflow and depth == 1:
            overflow = (kind == m.UIA_MenuItemControlTypeId
                        and normalize(el.CurrentName or "") in ("more", "更多", "...", "…"))
        elif overflow and depth == 2:
            menu = kind == m.UIA_MenuBarControlTypeId
        if kind == m.UIA_DocumentControlTypeId:
            if not menu or document:
                return False
            document = True
        if kind in (m.UIA_TitleBarControlTypeId, m.UIA_WindowControlTypeId):
            return False
    return False


def _shortlist(rows, intent):
    """Keep ambiguous duplicates out of model-visible lists, even at the cutoff."""
    if intent.operation != "inspect" or len(rows) <= 24:
        return rows
    keys = Counter((role, normalize(name)) for role, name, _ in rows)
    unique = [r for r in rows if keys[r[0], normalize(r[1])] == 1]
    def priority(row):
        role, name, _ = row
        if intent.query and normalize(name) == normalize(intent.query):
            return 0
        if role in ("MenuItem", "TabItem", "RadioButton", "ComboBox", "SplitButton"):
            return 1
        return 3 if name.isnumeric() else 2
    return sorted(unique, key=priority)[:24]


_KEY = r"(?:(?:Ctrl|Alt|Shift|Windows|Win|Cmd|Command|Option|Meta)\+\S+|F(?:[1-9]|1\d|2[0-4]))"
_ACCELERATOR = re.compile(rf"(?:\s+{_KEY})+$", re.I)
_MENU_RISK = re.compile(r"还原文件|放弃更改|撤销更改|发布|上传|分享|共享|"
                        r"\b(?:revert|publish|upload|share|discard|reset)\b", re.I)


def _caption(name):
    """Strip only menu decorations. 'New File' must never match 'New Text File'."""
    name = _ACCELERATOR.sub("", name.strip())
    name = re.sub(r"\s*\(&[A-Za-z0-9]\)$", "", name.removesuffix("...").removesuffix("…"))
    return re.sub(r"(?<!&)&(?=\w)", "", name).replace("&&", "&").strip()


def _focused_menu(m, api, root):
    """Find the innermost application menu owning focus, including nested Electron menus."""
    el = api.GetFocusedElement()
    if el and el.CurrentControlType == m.UIA_MenuItemControlTypeId:
        el = api.RawViewWalker.GetParentElement(el)
    if not el or el.CurrentControlType != m.UIA_MenuControlTypeId:
        return None
    popup = el
    bar = document = False
    for _ in range(32):
        if not el or not el.CurrentIsEnabled or el.CurrentIsPassword:
            break
        if api.CompareElements(el, root):
            if bar or not document:
                return popup
            break
        kind = el.CurrentControlType
        if kind in (m.UIA_TitleBarControlTypeId, m.UIA_WindowControlTypeId):
            break
        if kind == m.UIA_DocumentControlTypeId:
            if not bar or document:
                break
            document = True
        if kind == m.UIA_MenuBarControlTypeId:
            bar = True
        if not bar and kind not in (m.UIA_MenuControlTypeId, m.UIA_MenuItemControlTypeId):
            break
        el = api.RawViewWalker.GetParentElement(el)
    raise ValueError("target_changed")


def _menu_targets(m, api, wdw, popup, intent):
    from .windows import under
    condition = api.CreatePropertyCondition(m.UIA_ControlTypePropertyId, m.UIA_MenuItemControlTypeId)
    children = popup.FindAll(m.TreeScope_Children, condition)
    if children.Length > 300:
        raise ValueError("ambiguous_target")
    wanted = normalize(_caption(intent.query))
    # Accept an explicit menu qualifier only if it names the actual open menu.
    parent = normalize(_caption(popup.CurrentName or ""))
    if parent:
        wanted = re.sub(rf"^{re.escape(parent)}(?:菜单)?(?:里面的|里的|中的|下的|的)", "", wanted)
    menu_id = tuple(popup.GetRuntimeId())
    bounds = browser._bounds(popup.CurrentBoundingRectangle)
    matches = []
    for i in range(children.Length):
        item = children.GetElement(i)
        name = _caption(item.CurrentName or "")
        if not wanted or normalize(name) != wanted:
            continue
        if (not safe_label(name) or _MENU_RISK.search(name)
                or not item.CurrentIsEnabled or item.CurrentIsPassword):
            raise ValueError("unsafe_target")
        # Some providers mark even the focused item offscreen. Require actual bounds
        # inside the focused popup and the bound foreground HWND instead of a pixel click.
        rect = browser._bounds(item.CurrentBoundingRectangle)
        l, t, r, b = rect
        x, y = (l+r)//2, (t+b)//2
        rid = tuple(item.GetRuntimeId())
        if (not menu_id or not rid or l >= r or t >= b or not bounds[0] <= x < bounds[2]
                or not bounds[1] <= y < bounds[3] or under(x, y) != wdw.hwnd):
            raise ValueError("target_changed")
        ops = ("expand_element", "invoke_element") if intent.operation in (
            "invoke_element", "select_element") else (intent.operation,)
        op = next((op for op in ops if _pattern(m, item, op)
                   and (op != "expand_element" or _state(m, item, op) != "3")), None)
        if not op:
            raise ValueError("unsupported_control")
        target = Target(wdw, name, (op,), "MenuItem", rid, _state(m, item, op), (menu_id, bounds, rect))
        matches.append((target, item))
    return matches


def _controls(m, api, wdw, intent, context=None):
    _native_window(wdw)
    root = api.ElementFromHandle(wdw.hwnd)
    popup = None
    if intent.query and intent.operation in ("invoke_element", "select_element", "expand_element"):
        popup = _focused_menu(m, api, root)
        if popup:
            matches = _menu_targets(m, api, wdw, popup, intent)
            if matches:
                return matches
    roles = {getattr(m, "UIA_" + role + "ControlTypeId"): role for role in ROLES}
    cond = None
    for role in roles:
        test = api.CreatePropertyCondition(m.UIA_ControlTypePropertyId, role)
        cond = test if cond is None else api.CreateOrCondition(cond, test)
    cache = api.CreateCacheRequest()
    for prop in (m.UIA_NamePropertyId, m.UIA_ControlTypePropertyId, m.UIA_IsEnabledPropertyId,
                 m.UIA_IsOffscreenPropertyId, m.UIA_IsPasswordPropertyId):
        cache.AddProperty(prop)
    items = root.FindAllBuildCache(m.TreeScope_Descendants, cond, cache)
    if items.Length > 1200:
        raise ValueError("ambiguous_target")
    wanted = normalize(intent.query)
    matches = []
    rows = []
    for i in range(items.Length):
        el = items.GetElement(i)
        if not el.CachedIsEnabled or el.CachedIsOffscreen or el.CachedIsPassword:
            continue
        name = (el.CachedName or "").strip()
        role = roles.get(el.CachedControlType)
        if not role or not safe_label(name):
            continue
        if popup and (role != "MenuItem" or normalize(name) != wanted
                      or api.RawViewWalker.GetParentElement(el).CurrentControlType != m.UIA_MenuBarControlTypeId):
            continue
        if context is not None and role in ("MenuItem", "TabItem", "TreeItem", "RadioButton", "CheckBox"):
            context.add((role, name))
        if intent.operation == "set_value":
            if role != "Edit":
                continue
            if wanted:
                if not field_key(name) or field_key(name) != field_key(intent.query):
                    continue
            elif (not number_label(name) or not intent.value.isascii() or not intent.value.isdigit()
                  or not el.CurrentHasKeyboardFocus or not api.CompareElements(el, api.GetFocusedElement())):
                continue
        elif wanted:
            label = normalize(name)
            if intent.operation == "match":
                if min(len(wanted), len(label)) < 2 or not (wanted in label or label in wanted):
                    continue
            elif (wanted not in label if intent.operation == "inspect" else wanted != label):
                continue
        if role == "Edit" and intent.operation != "set_value":
            continue
        rows.append((role, name, el))
    for role, name, el in _shortlist(rows, intent):
        if not _belongs(m, api, el, root, app_menu=role == "MenuItem" and intent.operation == "invoke_element"):
            continue
        if intent.operation in ("inspect", "match"):
            available = ("invoke_element", "select_element", "expand_element", "collapse_element")
        elif intent.operation == "invoke_element":
            available = ("invoke_element", "select_element", "expand_element", "toggle_element")
        else:
            available = (intent.operation,)
        ops = tuple(op for op in available if (op != "set_value" or role == "Edit")
                    and _pattern(m, el, op))
        if not ops:
            if intent.operation not in ("inspect", "match"):
                raise ValueError("unsupported_control")
            continue
        rid = tuple(el.GetRuntimeId())
        if not rid:
            continue
        matches.append((Target(wdw, name, ops, role, rid, _state(m, el, ops[0])), el))
        if len(matches) > 24:
            raise ValueError("ambiguous_target")
    if popup and not matches:
        # Do not let a miss fall through to a background editor label or OCR.
        raise ValueError("label_not_found")
    return matches


def snapshot(source, serial, intent, catalog):
    if foreground() != source or escape_down():
        raise ValueError("lost_focus")
    windows = winapps.list_windows()
    context = set()
    if intent.window:
        targets = native_windows.window_targets(windows, source, intent, catalog)
    else:
        wdw = next((w for w in windows if w.hwnd == source), None)
        if not wdw:
            raise ValueError("window_missing")
        with browser._automation() as (m, api):
            targets = tuple(t for t, _ in _controls(m, api, wdw, intent, context))
            if intent.operation == "select_element" and targets and targets[0].menu:
                from .desktop_actions import Intent
                intent = Intent("invoke_element", intent.query)
            if not targets and intent.operation == "invoke_element":
                # Only expose related safe labels, never fall back to a blind click.
                from .desktop_actions import Intent
                intent = Intent("match", intent.query)
                targets = tuple(t for t, _ in _controls(m, api, wdw, intent))
    if foreground() != source or escape_down():
        raise ValueError("lost_focus")
    return Snapshot(intent, source, serial, targets, tuple(sorted(context)))


def _menu_visible(m, api, el, window):
    condition = api.CreatePropertyCondition(m.UIA_ControlTypePropertyId, m.UIA_MenuControlTypeId)
    popup = el.FindFirst(m.TreeScope_Descendants, condition)
    return bool(popup and not popup.CurrentIsOffscreen and popup.CurrentIsEnabled
                and foreground() == window)


def _open_menu(m, api, el, turn, target, current, *, switching=False):
    """Some UIA providers expose a menu as a leaf even while its popup is visible."""
    from . import windows
    hwnd = target.window.hwnd
    if _menu_visible(m, api, el, hwnd):
        return "verified"
    left, top, right, bottom = browser._bounds(el.CurrentBoundingRectangle)
    point = (left+right)//2, (top+bottom)//2
    if (right <= left or bottom <= top or windows.under(*point) != hwnd
            or not api.CompareElements(el, api.ElementFromPoint(m.tagPOINT(*point)))):
        raise ValueError("target_changed")
    if not current() or escape_down():
        return "interrupted"
    turn.dispatch = turn.dispatch or clock()
    turn.steps += 1
    # Moving from an already open menu can open its neighbour by hover.
    # Do not toggle that new popup shut with an unconditional click.
    windows.inject("move", {}, hwnd, point)
    if switching:
        deadline = clock() + .18
        while current() and clock() < deadline and not escape_down() and foreground() == hwnd:
            if _menu_visible(m, api, el, hwnd):
                return "verified"
            time.sleep(.015)
    if _menu_visible(m, api, el, hwnd):
        return "verified"
    if (not current() or escape_down() or windows.cursor() != point or windows.under(*point) != hwnd
            or not api.CompareElements(el, api.ElementFromPoint(m.tagPOINT(*point)))):
        return "unverified_step"
    windows.inject("click", {}, hwnd, point)
    end = clock() + .55
    while current() and not escape_down() and foreground() == hwnd:
        if _menu_visible(m, api, el, hwnd):
            return "verified"
        if clock() >= end:
            break
        time.sleep(.025)
    return "unverified_step"


def _menu_receipt(m, api, target, op, current):
    """Confirm a menu transition only. Never retry a possibly dispatched command."""
    hwnd = target.window.hwnd
    end = clock() + .6
    while current() and foreground() == hwnd and not escape_down():
        popup = _focused_menu(m, api, api.ElementFromHandle(hwnd))
        if op == "invoke_element" and not popup:
            return "verified"
        if op == "expand_element" and popup and tuple(popup.GetRuntimeId()) != target.menu[0]:
            return "verified"
        if clock() >= end:
            break
        time.sleep(.025)
    return "unverified_step"


def _act(turn, snapshot, target, op, enabled, current):
    with browser._automation() as (m, api):
        context = set()
        controls = _controls(m, api, target.window, snapshot.intent, context)
        if snapshot.context != tuple(sorted(context)):
            raise ValueError("target_changed")
        matches = [(t, el) for t, el in controls if t.label == target.label and t.role == target.role]
        if len(matches) != 1 or matches[0][0] != target:
            raise ValueError("target_changed")
        _, el = matches[0]
        pattern = _pattern(m, el, op)
        name = (el.CurrentName or "").strip()
        if (not pattern or not el.CurrentIsEnabled or el.CurrentIsPassword
                or (el.CurrentIsOffscreen and not target.menu)
                or (_caption(name) if target.menu else name) != target.label):
            raise ValueError("target_changed")
        if op == "set_value" and (pattern.CurrentIsReadOnly or pattern.CurrentValue != ""):
            raise ValueError("unsafe_field")
        before = _state(m, el, op)
        if not current() or escape_down():
            return "interrupted"
        if not enabled:
            return "preview"
        if (op, before) in (("select_element", "selected"), ("expand_element", "1"), ("collapse_element", "0")):
            return "verified"
        _native_window(target.window)
        if (op == "expand_element" and target.role == "MenuItem"
                and snapshot.intent.operation == "invoke_element" and before == "3"):
            bar = api.RawViewWalker.GetParentElement(el)
            if bar.CurrentControlType == m.UIA_MenuBarControlTypeId:
                return _open_menu(m, api, el, turn, target, current,
                                  switching=_menu_visible(m, api, bar, target.window.hwnd))
        args = (snapshot.intent.value,) if op == "set_value" else ()
        if op == "set_value" and (pattern.CurrentIsReadOnly or pattern.CurrentValue != ""
                or not snapshot.intent.query and not api.CompareElements(el, api.GetFocusedElement())):
            raise ValueError("unsafe_field")
        if target.menu:
            popup = _focused_menu(m, api, api.ElementFromHandle(target.window.hwnd))
            if not popup or tuple(popup.GetRuntimeId()) != target.menu[0]:
                raise ValueError("target_changed")
        if not current() or escape_down():
            return "interrupted"
        turn.dispatch = turn.dispatch or clock()
        turn.steps += 1
        getattr(pattern, PATTERNS[op][1])(*args)
        if target.menu:
            return _menu_receipt(m, api, target, op, current)
        if op == "invoke_element":
            # Invoke has no completion receipt. Re-observe rather than replay.
            return "dispatched"
        if not current():
            return "unverified_step"
        if op == "set_value":
            actual = pattern.CurrentValue
            if number_label(target.label) and args[0].isascii() and args[0].isdigit():
                actual = "".join(actual.split())
            return "verified" if actual == args[0] else "unverified_step"
        after = _state(m, el, op)
        if op == "toggle_element":
            return "verified" if before != after else "unverified_step"
        expected = {"select_element": "selected", "expand_element": "1", "collapse_element": "0"}
        return "verified" if after == expected[op] else "unverified_step"


async def execute(turn, snapshot, name, args, enabled, current, alive):
    target = snapshot.bind(name, args)
    if snapshot.intent.window:
        return await native_windows.execute(turn, target, args["operation"], enabled, current, alive)
    # A provider may block in Invoke while showing a modal dialog. Never resend on timeout.
    active = True
    try:
        async with asyncio.timeout(3):
            return await asyncio.to_thread(_act, turn, snapshot, target, name, enabled,
                                           lambda: active and current())
    except TimeoutError:
        return "unverified_step"
    finally:
        active = False
