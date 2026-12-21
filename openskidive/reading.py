"""Read the current browser's accessible document without a debugging port."""
from dataclasses import dataclass
from contextlib import contextmanager
from urllib.parse import urlsplit
import re
import time

ACL_COLLECTION = "https://aclanthology.org/volumes/2025.acl-long/"


def open_acl(year):
    """Only allow the main ACL conference page, never a URL from speech or a model."""
    import os
    if not re.fullmatch(r"20[0-9]{2}", year):
        raise ValueError("invalid_site")
    tab = "main-conference" if int(year) >= 2026 else "accept-main"
    url = f"https://openreview.net/group?id=aclweb.org/ACL/{year}/Conference#tab-{tab}"
    os.startfile(url)
    return url


@dataclass(frozen=True)
class Link:
    name: str
    url: str


@dataclass(frozen=True)
class Page:
    url: str
    title: str
    links: tuple = ()
    body: str = ""


def allowed(url):
    return urlsplit(url).netloc.casefold() in ("openreview.net", "aclanthology.org") and url.startswith("https://")


@contextmanager
def _document(window, *, accepts=allowed):
    import comtypes as com
    from comtypes.client import CreateObject, GetModule
    from . import windows as win
    com.CoInitialize()
    try:
        if win.foreground() != window:
            raise ValueError("lost_focus")
        m = GetModule("UIAutomationCore.dll")
        u = CreateObject(m.CUIAutomation, interface=m.IUIAutomation)
        root = u.ElementFromHandle(window)
        from .browser import _active_document
        doc = _active_document(m, u, window, root)
        if not doc or doc.CurrentIsOffscreen:
            raise ValueError("page_loading")
        url = doc.GetCurrentPropertyValue(m.UIA_ValueValuePropertyId)
        if not isinstance(url, str) or not accepts(url):
            raise ValueError("unsupported_page")
        yield m, u, doc, url
    except (com.COMError, OSError, AttributeError) as exc:
        raise ValueError("page_loading") from exc
    finally:
        com.CoUninitialize()


def _links(m, u, doc, cond, cache, short):
    # A proceedings volume can expose >16,000 links. Walk the first few in
    # document order before paying to marshal an entire accessibility tree.
    if short:
        walker = u.CreateTreeWalker(cond)
        item = walker.GetFirstChildElementBuildCache(doc, cache)
        for _ in range(72):
            if not item:
                break
            yield item
            item = walker.GetNextSiblingElementBuildCache(item, cache)
    result = doc.FindAllBuildCache(m.TreeScope_Descendants, cond, cache)
    for i in range(min(result.Length, 20000)):
        yield result.GetElement(i)


def read(window, *, links=True, body=False, first_only=False):
    with _document(window) as (m, u, doc, url):
        items = []
        text = ""
        if body:
            pattern = doc.GetCurrentPattern(m.UIA_TextPatternId)
            if pattern:
                text = pattern.QueryInterface(m.IUIAutomationTextPattern).DocumentRange.GetText(64000)
        if links:
            cache = u.CreateCacheRequest()
            cache.AddProperty(m.UIA_NamePropertyId)
            cache.AddProperty(m.UIA_ValueValuePropertyId)
            cond = u.CreatePropertyCondition(m.UIA_ControlTypePropertyId, m.UIA_HyperlinkControlTypeId)
            short = first_only and url.startswith("https://aclanthology.org/volumes/")
            for item in _links(m, u, doc, cond, cache, short):
                target = item.GetCachedPropertyValue(m.UIA_ValueValuePropertyId)
                if isinstance(target, str) and allowed(target) and item.CachedName:
                    items.append(Link(item.CachedName.strip(), target))
                    if short and re.fullmatch(r"https://aclanthology.org/20\d\d\.[\w-]+\.[1-9]\d*/", target):
                        break
        if doc.GetCurrentPropertyValue(m.UIA_ValueValuePropertyId) != url:
            raise ValueError("page_loading")
        return Page(url, doc.CurrentName, tuple(items), text)


def follow(window, page, link, current, *, reveal=False):
    """Bound to a specific page, accessible name and URL. Never invoke arbitrary controls."""
    from . import windows as win
    if link not in page.links or not allowed(link.url):
        raise ValueError("target_changed")
    with _document(window) as (m, u, doc, url):
        if url != page.url:
            raise ValueError("target_changed")
        cond = u.CreateAndCondition(
            u.CreatePropertyCondition(m.UIA_ControlTypePropertyId, m.UIA_HyperlinkControlTypeId),
            u.CreatePropertyCondition(m.UIA_NamePropertyId, link.name))
        first = doc.FindFirst(m.TreeScope_Descendants, cond)
        if first and first.GetCurrentPropertyValue(m.UIA_ValueValuePropertyId) == link.url:
            matches = [first]
        else:
            found = doc.FindAll(m.TreeScope_Descendants, cond)
            matches = (found.GetElement(i) for i in range(found.Length))
        for item in matches:
            if item.GetCurrentPropertyValue(m.UIA_ValueValuePropertyId) != link.url:
                continue
            if reveal and not item.CurrentIsOffscreen:
                box = item.CurrentBoundingRectangle
                return (box.left+box.right)//2, (box.top+box.bottom)//2
            if reveal:
                pat = item.GetCurrentPattern(m.UIA_ScrollItemPatternId)
                if not pat:
                    return
                act = pat.QueryInterface(m.IUIAutomationScrollItemPattern).ScrollIntoView
            else:
                pat = item.GetCurrentPattern(m.UIA_InvokePatternId)
                if not pat or item.CurrentIsOffscreen or not item.CurrentIsEnabled:
                    raise ValueError("target_changed")
                act = pat.QueryInterface(m.IUIAutomationInvokePattern).Invoke
            if (not current() or win.escape_down() or win.foreground() != window
                    or doc.GetCurrentPropertyValue(m.UIA_ValueValuePropertyId) != page.url
                    or item.GetCurrentPropertyValue(m.UIA_ValueValuePropertyId) != link.url):
                raise ValueError("interrupted")
            act()
            if reveal:
                time.sleep(.10)
                if not item.CurrentIsOffscreen:
                    box = item.CurrentBoundingRectangle
                    return (box.left+box.right)//2, (box.top+box.bottom)//2
            return
        raise ValueError("target_changed")
