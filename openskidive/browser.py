"""Locate visible browser controls and select browser tabs through Windows UI Automation."""
import ctypes as c
from ctypes import wintypes as w
from contextlib import contextmanager
import re
import time
import unicodedata
from urllib.parse import parse_qs, unquote, urlsplit

from . import windows as win


def same_page(requested, actual):
    a, b = urlsplit(requested), urlsplit(actual)
    if b.scheme != "https" or a.netloc.removeprefix("www.") != b.netloc.removeprefix("www."):
        return False
    if a.path.rstrip("/") != b.path.rstrip("/"):
        return False
    if not a.query:
        return True
    expected, actual_params = parse_qs(a.query), parse_qs(b.query)
    return bool(expected) and all(actual_params.get(key) == value for key, value in expected.items())


def page_ready(window, requested):
    from .reading import _document
    try:
        with _document(window, accepts=lambda url: same_page(requested, url)) as (_, _, doc, url):
            title = (doc.CurrentName or "").strip()
            return bool(title and title != url and win.foreground() == window)
    except ValueError:
        return False


def document_address(window):
    """Local comparison only. Keep the full URL so same-page history changes count."""
    from .reading import _document
    try:
        with _document(window, accepts=bool) as (_, _, _, url):
            return url
    except ValueError as exc:
        if str(exc) == "lost_focus":
            raise
        return None


def confirm_detail(window, evidence, *, constraints=()):
    """Read-only corroboration. Do not return or log page contents, field values or URLs."""
    from . import search
    from .objectives import matches_body
    from .reading import _document

    with _document(window, accepts=search.host) as (m, api, doc, address):
        engine = search.provider_for(search.host(address))
        if engine:
            provider = search.PROVIDERS[engine]
            parsed = urlsplit(address)
            if (parsed.path == urlsplit(provider.endpoint).path
                    and provider.parameter in parse_qs(parsed.query)):
                return False
        kind = m.UIA_ControlTypePropertyId
        cond = api.CreateOrCondition(
            api.CreatePropertyCondition(kind, m.UIA_TextControlTypeId),
            api.CreatePropertyCondition(kind, m.UIA_HyperlinkControlTypeId))
        cache = api.CreateCacheRequest()
        for prop in (kind, m.UIA_NamePropertyId, m.UIA_IsOffscreenPropertyId):
            cache.AddProperty(prop)
        items = doc.FindAllBuildCache(m.TreeScope_Descendants, cond, cache)
        body, links = [], []
        for i in range(min(items.Length, 4096)):
            item = items.GetElement(i)
            if not item.CachedIsOffscreen:
                group = links if item.CachedControlType == m.UIA_HyperlinkControlTypeId else body
                group.append((item.CachedName or "")[:2048])
        if constraints:
            import re
            # Verify public metadata on the actual page, never from the search snippet.
            metadata = " ".join((doc.CurrentName or "", urlsplit(address).path, *body[:12]))
            if not all(re.search(r"(?<![A-Za-z0-9])" + re.escape(value) + r"(?![A-Za-z0-9])",
                                 metadata, re.I) for value in constraints):
                return False
        return (win.foreground() == window and matches_body(evidence, body, links)
                and address == doc.GetCurrentPropertyValue(m.UIA_ValueValuePropertyId))


def page_context(window):
    """Read only the focused role and document address. Never read a field's value."""
    from .reading import _document
    try:
        with _document(window, accepts=bool) as (m, api, doc, address):
            focused = api.GetFocusedElement()
            role = ""
            if focused and not focused.CurrentIsPassword:
                kinds = {m.UIA_EditControlTypeId: "edit", m.UIA_DocumentControlTypeId: "document",
                         m.UIA_ButtonControlTypeId: "button", m.UIA_HyperlinkControlTypeId: "link",
                         m.UIA_TabItemControlTypeId: "tab"}
                role = kinds.get(focused.CurrentControlType, "")
                if role == "edit" and focused.CurrentAriaRole == "searchbox":
                    role = "searchbox"
            if win.foreground() != window:
                raise ValueError("lost_focus")
            return address, role
    except ValueError as exc:
        if str(exc) == "lost_focus":
            raise
        return "", ""


def fill(window, text, current):
    """Write only into the focused, empty HTML edit. Never paste, hit Enter or use the omnibox."""
    from .metrics import clock
    from .reading import _document
    from .tasks import SENSITIVE, literal
    text = literal(text)
    with _document(window, accepts=lambda url: url.startswith("https://")) as (m, api, doc, url):
        edit = api.GetFocusedElement()
        if (not edit or edit.CurrentControlType != m.UIA_EditControlTypeId or edit.CurrentIsPassword
                or not edit.CurrentIsEnabled or edit.CurrentIsOffscreen
                or SENSITIVE.search(edit.CurrentName or "")):
            raise ValueError("unsafe_field")
        ancestor = edit
        walker = api.RawViewWalker
        for _ in range(48):
            ancestor = walker.GetParentElement(ancestor)
            if not ancestor:
                raise ValueError("unsafe_field")
            if api.CompareElements(ancestor, doc):
                break
        else:
            raise ValueError("unsafe_field")
        pattern = edit.GetCurrentPattern(m.UIA_ValuePatternId)
        if not pattern:
            raise ValueError("unsafe_field")
        value = pattern.QueryInterface(m.IUIAutomationValuePattern)
        if value.CurrentIsReadOnly or value.CurrentValue != "":
            raise ValueError("unsafe_field")
        if (doc.GetCurrentPropertyValue(m.UIA_ValueValuePropertyId) != url or
                not edit.CurrentHasKeyboardFocus or not current()):
            raise ValueError("target_changed")
        sent = clock()
        value.SetValue(text)
        return sent, bool(current() and value.CurrentValue == text)


def _writable(m, edit):
    from .tasks import SENSITIVE
    if (not edit or edit.CurrentControlType != m.UIA_EditControlTypeId or edit.CurrentIsPassword
            or not edit.CurrentIsEnabled or edit.CurrentIsOffscreen or SENSITIVE.search(edit.CurrentName or "")):
        return None
    pattern = edit.GetCurrentPattern(m.UIA_ValuePatternId)
    if pattern:
        value = pattern.QueryInterface(m.IUIAutomationValuePattern)
        if not value.CurrentIsReadOnly:
            return value


def search_site(window, expected, text, current):
    """Only submit to a unique empty semantic search field in the requested document."""
    from .metrics import clock
    from .reading import _document
    from .tasks import literal
    from .search import host
    query = literal(text)
    with _document(window, accepts=lambda url: host(url) and url == expected) as (m, api, doc, _):
        condition = api.CreatePropertyCondition(m.UIA_ControlTypePropertyId, m.UIA_EditControlTypeId)
        edits = doc.FindAll(m.TreeScope_Descendants, condition)
        candidates = []
        if edits.Length > 100:
            raise ValueError("ambiguous_target")
        for i in range(edits.Length):
            edit = edits.GetElement(i)
            if edit.CurrentIsOffscreen or edit.CurrentIsPassword or not edit.CurrentIsEnabled:
                continue
            semantic = (edit.CurrentAriaRole or "").casefold() == "searchbox"
            node = edit
            for _ in range(32):
                node = api.RawViewWalker.GetParentElement(node)
                if not node:
                    break
                if api.CompareElements(node, doc):
                    if semantic:
                        candidates.append(edit)
                    break
                if node.CurrentControlType == m.UIA_DocumentControlTypeId:
                    break  # an embedded document may belong to another origin
                semantic |= (node.CurrentAriaRole or "").casefold() == "search"
        if len(candidates) != 1:
            raise ValueError("ambiguous_target" if candidates else "search_unavailable")
        edit, = candidates
        value = _writable(m, edit)
        def valid():
            return (current() and win.foreground() == window and not win.escape_down()
                    and doc.GetCurrentPropertyValue(m.UIA_ValueValuePropertyId) == expected
                    and not edit.CurrentIsPassword and not edit.CurrentIsOffscreen and edit.CurrentIsEnabled)
        if not value or value.CurrentValue != "" or not valid():
            raise ValueError("unsafe_field")
        sent = clock()
        edit.SetFocus()
        if not valid() or not edit.CurrentHasKeyboardFocus or value.CurrentValue != "":
            return sent, False
        value.SetValue(query)
        if not valid() or not edit.CurrentHasKeyboardFocus or value.CurrentValue != query or not current():
            return sent, False
        win.inject("press_key", {"key": "enter"}, window, None)
        return sent, True


def fill_find_bar(window, text, current):
    """Find in page is browser chrome. Never write into a webpage or the address bar."""
    from .tasks import literal
    query = literal(text)
    with _automation() as (m, api):
        edit = api.GetFocusedElement()
        value = _writable(m, edit)
        if not value or not re.fullmatch(r"find(?: in (?:page|this page))?|查找|在(?:网页|页面)中查找",
                                         (edit.CurrentName or "").strip(), re.I):
            return None
        root = api.ElementFromHandle(window)
        node = edit
        for _ in range(32):
            node = api.RawViewWalker.GetParentElement(node)
            if not node or node.CurrentControlType == m.UIA_DocumentControlTypeId:
                return None
            if api.CompareElements(root, node):
                if win.foreground() != window or not edit.CurrentHasKeyboardFocus or not current():
                    return False
                value.SetValue(query)
                return current() and value.CurrentValue == query
        return None


def _bounds(rect):
    return rect.left, rect.top, rect.right, rect.bottom


def _element_at(m, api, window, point):
    """Walk only through non-interactive children of the actual hit element."""
    from .routing import BLOCK, clean
    from .tasks import SENSITIVE
    if win.foreground() != window:
        raise ValueError("lost_focus")
    if win.under(*point) != window:
        return None
    hit = api.ElementFromPoint(m.tagPOINT(*point))
    for _ in range(8):
        if not hit or hit.CurrentIsPassword or not hit.CurrentIsEnabled or hit.CurrentIsOffscreen:
            return None
        name = hit.CurrentName or ""
        if BLOCK.search(clean(name)) or SENSITIVE.search(name):
            return None
        if hit.CurrentControlType not in (
                m.UIA_ImageControlTypeId, m.UIA_TextControlTypeId, m.UIA_GroupControlTypeId):
            return hit
        hit = api.RawViewWalker.GetParentElement(hit)


def bind_click(window, point, args, *, navigation, label):
    """Turn a visual coordinate into an identifiable, bounded UIA control or stop."""
    from .control import NamedControl
    with _automation() as (m, api):
        hit = _element_at(m, api, window, point)
        if not hit:
            raise ValueError("unsafe_target")
        kind = hit.CurrentControlType
        kinds = (m.UIA_HyperlinkControlTypeId, m.UIA_EditControlTypeId,
                 m.UIA_TabItemControlTypeId, m.UIA_TreeItemControlTypeId)
        if not navigation:
            kinds += (m.UIA_ButtonControlTypeId, m.UIA_MenuItemControlTypeId, m.UIA_ListItemControlTypeId)
        if kind not in kinds:
            raise ValueError("unsafe_target")
        name, href = hit.CurrentName or "", _href(m, hit, kind)
        if not name or (kind == m.UIA_HyperlinkControlTypeId and not href):
            raise ValueError("unsafe_target")
        if not _name_matches(label or name, name, href):
            raise ValueError("target_changed")
        identity = tuple(hit.GetRuntimeId())
        bounds = left, top, right, bottom = _bounds(hit.CurrentBoundingRectangle)
        if not identity or not (left <= point[0] < right and top <= point[1] < bottom):
            raise ValueError("unsafe_target")
        return NamedControl(window, identity, kind, name, href, point, args["x"], args["y"], bounds)


def focused_field(window, point):
    try:
        with _automation() as (m, api):
            hit = _element_at(m, api, window, point)
            return bool(hit and hit.CurrentControlType == m.UIA_EditControlTypeId
                        and hit.CurrentHasKeyboardFocus and win.foreground() == window)
    except ValueError:
        return False


def is_browser(window):
    cls = c.create_unicode_buffer(128)
    win.user.GetClassNameW(w.HWND(window), cls, len(cls))
    return cls.value in ("Chrome_WidgetWin_1", "MozillaWindowClass")


def list_tabs(window):
    """Read browser chrome without activating or selecting anything."""
    return _tab_strip(window)


def select_tab(window, target, enabled, current):
    return _tab_strip(window, target, enabled, current)


def _tab_strip(window, target=None, enabled=False, current=None):
    """Only select in the foreground. Re-bind a snapshot to its native UIA identity."""
    import comtypes as com
    from comtypes.client import CreateObject, GetModule
    from .shortcuts import tab_index
    from .switching import Tab
    from .metrics import clock

    com.CoInitialize()
    try:
        if target is not None and (not current() or win.foreground() != window):
            raise ValueError("lost_focus")
        mod = GetModule("UIAutomationCore.dll")
        api = CreateObject(mod.CUIAutomation, interface=mod.IUIAutomation)
        root = api.ElementFromHandle(window)
        cond = api.CreateAndCondition(
            api.CreatePropertyCondition(mod.UIA_ControlTypePropertyId, mod.UIA_TabItemControlTypeId),
            api.CreateOrCondition(*(api.CreatePropertyCondition(mod.UIA_ClassNamePropertyId, name)
                                    for name in ("Tab", "TabView"))))
        # Chromium uses Tab or TabView depending on version. Also check
        # ancestors before selecting so we never operate on a page's ARIA tabs.
        # Fetch the full snapshot in one cross-process call, even for long strips.
        cache = api.CreateCacheRequest()
        for prop in (mod.UIA_NamePropertyId, mod.UIA_IsEnabledPropertyId,
                     mod.UIA_SelectionItemIsSelectedPropertyId, mod.UIA_RuntimeIdPropertyId):
            cache.AddProperty(prop)
        found = root.FindAllBuildCache(mod.TreeScope_Descendants, cond, cache)
        if not found.Length:
            # The first UIA query may only have enabled browser accessibility.
            time.sleep(.15)
            found = root.FindAllBuildCache(mod.TreeScope_Descendants, cond, cache)
        if not 0 < found.Length <= 400:
            raise ValueError("tab_unavailable")
        tabs, items = [], []
        for i in range(found.Length):
            item = found.GetElement(i)
            selected = item.GetCachedPropertyValue(mod.UIA_SelectionItemIsSelectedPropertyId)
            identity = item.GetCachedPropertyValue(mod.UIA_RuntimeIdPropertyId)
            if item.CachedIsEnabled and isinstance(selected, bool) and isinstance(identity, tuple):
                tabs.append(Tab(len(tabs), item.CachedName or "", identity, selected))
                items.append(item)
        active = [tab.index for tab in tabs if tab.selected]
        if len(active) != 1:
            raise ValueError("tab_unavailable")
        if target is None:
            return tuple(tabs)
        if isinstance(target, Tab):
            index = target.index
            if not 0 <= index < len(tabs) or tabs[index] != target or not target.identity:
                raise ValueError("target_changed")
        else:
            index = tab_index([tab.title for tab in tabs], active[0], target)

        def selection(element):
            pattern = element.GetCurrentPattern(mod.UIA_SelectionItemPatternId)
            if not pattern:
                raise ValueError("tab_unavailable")
            return pattern.QueryInterface(mod.IUIAutomationSelectionItemPattern)

        item = items[index]
        select = selection(item)
        ancestor = item
        walker = api.RawViewWalker
        for _ in range(24):
            ancestor = walker.GetParentElement(ancestor)
            if not ancestor or ancestor.CurrentControlType == mod.UIA_DocumentControlTypeId:
                raise ValueError("tab_unavailable")
            if api.CompareElements(ancestor, root):
                break
        else:
            raise ValueError("tab_unavailable")
        if not current() or win.foreground() != window:
            raise ValueError("lost_focus")
        if (not selection(items[active[0]]).CurrentIsSelected or item.CurrentName != tabs[index].title
                or not item.CurrentIsEnabled or not current() or win.foreground() != window or win.escape_down()):
            raise ValueError("target_changed")
        if not enabled or index == active[0]:
            return tabs[index].title, None
        sent = clock()
        select.Select()
        while clock()-sent < 1.5:
            if win.foreground() != window or not current():
                raise ValueError("lost_focus")
            if select.CurrentIsSelected:
                return item.CurrentName or tabs[index].title, sent
            time.sleep(.025)
        raise ValueError("tab_unverified")
    except (com.COMError, OSError, AttributeError) as exc:
        raise ValueError("tab_unavailable") from exc
    finally:
        com.CoUninitialize()


def _name_matches(query, name, href, *, tab=False):
    """Match complete names. A decorated or plural form must agree with the URL path."""
    from .routing import BLOCK, clean, label_key
    from .tasks import HOST, SENSITIVE, website

    if not name or len(name) > 320 or BLOCK.search(clean(name)) or SENSITIVE.search(name):
        return False
    wanted, actual = clean(query), clean(name)
    if not wanted:
        return False
    if href:
        try:
            url = urlsplit(href)
            if url.scheme != "https" or not url.netloc:
                return False
            website("https://" + url.netloc)
        except ValueError:
            return False
        if HOST.fullmatch(wanted) and url.hostname.removeprefix("www.") != wanted.removeprefix("www."):
            return False
    if actual == wanted:
        return True
    # Tab counters aren't part of the spoken label. Preserve numeric identifiers
    # for ordinary links/buttons and all non-numeric qualifiers everywhere.
    if tab or (href and url.fragment.casefold().startswith("tab-")):
        base = re.sub(r"\s*(?:\(\d+\+?\)|\[\d+\+?\])$", "", name.strip())
        if label_key(query) in (label_key(name), label_key(base)):
            return True
    if not href or HOST.fullmatch(wanted):
        return False

    # Ignore status and counter decorations only at the end of the accessible name.
    base = unicodedata.normalize("NFKC", name).strip().casefold()
    base = re.sub(r"(?:\s+|\s*[,·:–-]\s*|\s*(?=\())(?:\(?\d+\+?\)?(?:\s*(?:unread|new|条未读))?"
                  r"|(?:unread|new|未读)(?:\s*\(?\d+\+?\)?)?|\(\d+\s+(?:unread|new)\))$", "", base)
    key = clean(base)
    slug = clean(unquote(url.path.rstrip("/").rsplit("/", 1)[-1])).replace("-", "").replace("_", "")
    if not key or slug != key.replace("-", "").replace("_", ""):
        return False
    if key == wanted:
        return True
    short, long = sorted((key, wanted), key=len)
    return bool(re.fullmatch(r"[a-z]{4,}", short) and long == short + "s")


def _href(m, item, kind):
    if kind != m.UIA_HyperlinkControlTypeId:
        return ""
    value = item.GetCurrentPropertyValue(m.UIA_ValueValuePropertyId)
    return value if isinstance(value, str) else ""


def _document_parent(m, api, window, element):
    """Outermost document under this HWND, including controls in child frames."""
    # Skip intervening text, group and layout nodes inside UIA instead of making
    # a cross-process property read for each one.
    condition = api.CreateOrCondition(
        api.CreatePropertyCondition(m.UIA_ControlTypePropertyId, m.UIA_DocumentControlTypeId),
        api.CreatePropertyCondition(m.UIA_NativeWindowHandlePropertyId, window))
    walker = api.CreateTreeWalker(condition)
    doc = None
    for _ in range(16):
        if not element:
            break
        if element.CurrentNativeWindowHandle == window:
            return doc
        if element.CurrentControlType == m.UIA_DocumentControlTypeId:
            doc = element
        element = walker.GetParentElement(element)
    return None


def _focused_document(m, api, window):
    if api.RawViewWalker:
        return _document_parent(m, api, window, api.GetFocusedElement())


def _active_document(m, api, window, root):
    """Use one page identity for search, link binding and history verification."""
    doc = _focused_document(m, api, window)
    if doc:
        return doc
    # Focus can be in browser chrome. Accept a single visible outer document
    # only, never the first of several background renderers.
    cond = api.CreatePropertyCondition(m.UIA_ControlTypePropertyId, m.UIA_DocumentControlTypeId)
    docs = root.FindAll(m.TreeScope_Descendants, cond)
    if docs.Length == 1:
        only = docs.GetElement(0)
        return None if only.CurrentIsOffscreen else only
    active = None
    for i in range(docs.Length):
        candidate = docs.GetElement(i)
        if candidate.CurrentIsOffscreen:
            continue
        outer = _document_parent(m, api, window, candidate)
        if not outer or outer.CurrentIsOffscreen:
            continue
        if active and not api.CompareElements(active, outer):
            return None
        active = outer
    return active


def _controls(m, api, window, label, rect, navigation, *, same_site=True, page_only=True):
    """Read candidate bounds and names in one UIA call. Never move or click the pointer."""
    from .control import NamedControl
    from .routing import clean, label_key

    root = api.ElementFromHandle(window)
    focused = None
    kinds = [m.UIA_HyperlinkControlTypeId]
    if navigation:
        root = _active_document(m, api, window, root)
        if not root or root.CurrentIsOffscreen:
            return []
        page = root.GetCurrentPropertyValue(m.UIA_ValueValuePropertyId)
        if not isinstance(page, str) or not page.startswith("https://"):
            return []
    else:
        kinds.extend([m.UIA_ButtonControlTypeId, m.UIA_TabItemControlTypeId, m.UIA_MenuItemControlTypeId])
        focused = _focused_document(m, api, window) if page_only else None
        if focused:
            root = focused
    cond = api.CreatePropertyCondition(m.UIA_ControlTypePropertyId, kinds[0])
    for kind in kinds[1:]:
        cond = api.CreateOrCondition(cond, api.CreatePropertyCondition(m.UIA_ControlTypePropertyId, kind))
    cache = api.CreateCacheRequest()
    for prop in (m.UIA_ControlTypePropertyId, m.UIA_NamePropertyId, m.UIA_IsEnabledPropertyId,
                 m.UIA_IsOffscreenPropertyId, m.UIA_BoundingRectanglePropertyId):
        cache.AddProperty(prop)
    items = root.FindAllBuildCache(m.TreeScope_Descendants, cond, cache)
    matches = []
    left, top, width, height = (rect[k] for k in ("left", "top", "width", "height"))
    wanted = clean(label) if label else ""
    for i in range(items.Length):
        el = items.GetElement(i)
        if not el.CachedIsEnabled or el.CachedIsOffscreen:
            continue
        name = el.CachedName or ""
        actual = clean(name)
        if not actual or not label_key(actual).startswith(label_key(wanted).removesuffix("s") or wanted):
            continue
        bounds = el.CachedBoundingRectangle
        if bounds.right-bounds.left < 4 or bounds.bottom-bounds.top < 4:
            continue
        x, y = (bounds.left+bounds.right)//2, (bounds.top+bounds.bottom)//2
        if not (left <= x < left+width and top <= y < top+height):
            continue
        kind = el.CachedControlType
        href = _href(m, el, kind)
        if kind == m.UIA_HyperlinkControlTypeId and not href:
            continue
        if not _name_matches(label or name, name, href, tab=kind == m.UIA_TabItemControlTypeId) or el.CurrentIsOffscreen:
            continue
        if navigation and same_site and urlsplit(page).netloc.casefold() != urlsplit(href).netloc.casefold():
            continue
        identity = tuple(el.GetRuntimeId())
        if identity:
            matches.append(NamedControl(window, identity, kind, name, href, (x, y),
                                         min(999, round((x-left)*1000/width)),
                                         min(999, round((y-top)*1000/height)), _bounds(bounds)))
            if label is None and len(matches) >= 48:
                break
    if not matches and focused:
        # A browser toolbar or menu can be outside the page's document tree.
        return _controls(m, api, window, label, rect, navigation, same_site=same_site, page_only=False)
    return matches


def visible_links(window, rect, *, same_site):
    """Local handles only. No link names, hrefs or IDs leave the computer."""
    if win.foreground() != window:
        raise ValueError("lost_focus")
    with _automation() as (m, api):
        controls = _controls(m, api, window, None, rect, True, same_site=same_site)
        if win.foreground() != window:
            raise ValueError("lost_focus")
        return tuple(sorted(controls, key=lambda c: (c.point[1], c.point[0])))


def _check_hit(m, api, window, target):
    if window != target.window:
        raise ValueError("lost_focus")
    hit = _element_at(m, api, window, target.point)
    if (not hit or hit.CurrentControlType != target.kind or tuple(hit.GetRuntimeId()) != target.identity
            or hit.CurrentName != target.name or _href(m, hit, target.kind) != target.href
            or _bounds(hit.CurrentBoundingRectangle) != target.bounds
            or win.foreground() != window or win.under(*target.point) != window):
        raise ValueError("target_changed")
    # A background renderer can expose a native child HWND that even passes
    # ElementFromPoint. Require the focused document when both are page elements.
    focused = _focused_document(m, api, window)
    if focused:
        page = _document_parent(m, api, window, hit)
        if page and not api.CompareElements(page, focused):
            raise ValueError("target_changed")


@contextmanager
def _automation():
    import comtypes as com
    from comtypes.client import CreateObject, GetModule
    com.CoInitialize()
    try:
        m = GetModule("UIAutomationCore.dll")
        yield m, CreateObject(m.CUIAutomation, interface=m.IUIAutomation)
    except (com.COMError, OSError, AttributeError, TypeError) as exc:
        raise ValueError("label_unavailable") from exc
    finally:
        com.CoUninitialize()


def locate(window, label, rect, *, navigation=False):
    if win.foreground() != window:
        raise ValueError("lost_focus")
    with _automation() as (m, api):
        matches = _controls(m, api, window, label, rect, navigation)
        if win.foreground() != window:
            raise ValueError("lost_focus")
        if not matches:
            raise ValueError("label_not_found")
        # Chrome can expose cached controls from background tabs as on-screen.
        # Only the actual hit at each center can prove that identity is visible.
        if len(matches) > 16:
            raise ValueError("ambiguous_target")
        visible = None
        for target in matches:
            try:
                _check_hit(m, api, window, target)
            except ValueError as exc:
                if str(exc) != "target_changed":
                    raise
                continue
            if visible is not None:
                raise ValueError("ambiguous_target")
            visible = target
        if win.foreground() != window:
            raise ValueError("lost_focus")
        if visible is None:
            raise ValueError("target_changed")
        return visible


def check_control(window, target):
    with _automation() as (m, api):
        _check_hit(m, api, window, target)
