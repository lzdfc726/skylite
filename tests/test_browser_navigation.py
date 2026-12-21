"""Replay a spoken request through the scheduler and a synthetic UIA tree. No real input."""
import asyncio
from contextlib import nullcontext
import sys
from types import SimpleNamespace as NS

import pytest

from test_general_tasks import replay
from test_live_voice import sample
from test_scheduler import running, until


pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows browser adapter")


@pytest.mark.parametrize("query, name, path, expected", [
    ("notification", "Notifications unread", "notifications", True),
    ("notifications", "Notifications (9+)", "notifications/", True),
    ("message", "Messages, 3 unread", "me/messages", True),
    ("projects", "Projects", "dashboard", True),
    ("notification", "Notifications unread", "settings", False),
    ("notification", "Notification settings", "notifications", False),
    ("notification", "Notifications unread", "notification-settings", False),
    ("notification", "Notifications unread", "notifications-old", False),
    ("example.org", "example.org", "page", False),
])
def test_complete_name_or_path_confirmed_variant(query, name, path, expected):
    from openskidive import browser
    assert browser._name_matches(query, name, "https://site.test/" + path) is expected


@pytest.fixture
def page(monkeypatch):
    from openskidive import browser
    m = NS(TreeScope_Descendants=4, tagPOINT=lambda *xy: xy, UIA_ValueValuePropertyId=10,
           UIA_HyperlinkControlTypeId=50005, UIA_DocumentControlTypeId=50030,
           UIA_ButtonControlTypeId=50000, UIA_TabItemControlTypeId=50019, UIA_MenuItemControlTypeId=50011,
           UIA_EditControlTypeId=50004, UIA_TreeItemControlTypeId=50024, UIA_ListItemControlTypeId=50007,
           UIA_ImageControlTypeId=50006, UIA_TextControlTypeId=50020, UIA_GroupControlTypeId=50026,
           UIA_ControlTypePropertyId=1, UIA_NamePropertyId=2, UIA_IsEnabledPropertyId=3, UIA_NativeWindowHandlePropertyId=6,
           UIA_IsOffscreenPropertyId=4, UIA_BoundingRectanglePropertyId=5)
    box = NS(left=2109, top=201, right=2365, bottom=301)
    link = NS(CachedIsEnabled=True, CachedIsOffscreen=False, CachedControlType=50005,
              CachedName="Notifications unread", CachedBoundingRectangle=box,
              CurrentIsEnabled=True, CurrentIsOffscreen=False, CurrentIsPassword=False,
              CurrentControlType=50005, CurrentName="Notifications unread", CurrentBoundingRectangle=box,
              GetRuntimeId=lambda: (4, 17), href="https://site.test/notifications")
    link.GetCurrentPropertyValue = lambda _: link.href
    items = NS(Length=1, GetElement=lambda i: link)
    doc = NS(CurrentIsOffscreen=False, GetCurrentPropertyValue=lambda _: "https://site.test/home",
             FindAllBuildCache=lambda *_: items)
    root = NS(FindFirst=lambda *_: doc, FindAllBuildCache=lambda *_: items,
              FindAll=lambda *_: NS(Length=1, GetElement=lambda i: doc))
    api = NS(ElementFromHandle=lambda _: root, CreatePropertyCondition=lambda *args: args,
             CreateOrCondition=lambda *args: args, CreateCacheRequest=lambda: NS(AddProperty=lambda _: None),
             ElementFromPoint=lambda _: link, RawViewWalker=None)
    monkeypatch.setattr(browser, "_automation", lambda: nullcontext((m, api)))
    monkeypatch.setattr(browser.win, "foreground", lambda: 12)
    monkeypatch.setattr(browser.win, "under", lambda *xy: 12 if xy == (2237, 251) else 0)
    return NS(link=link, api=api, items=items, box=box,
              rect=dict(left=0, top=0, width=2880, height=1800))


@pytest.mark.parametrize("hidden_first", [True, False])
def test_hidden_tab_with_same_label_and_bounds_is_not_visible(page, hidden_first):
    from copy import copy
    from openskidive import browser
    ghost = copy(page.link)
    ghost.GetRuntimeId = lambda: (4, 99)
    links = [ghost, page.link] if hidden_first else [page.link, ghost]
    page.items.Length = 2
    page.items.GetElement = links.__getitem__
    target = browser.locate(12, "notifications", page.rect)
    assert target.identity == (4, 17)
    page.api.ElementFromPoint = lambda _: ghost
    with pytest.raises(ValueError, match="target_changed"):
        browser.check_control(12, target)


def test_hidden_renderer_can_pass_hit_test_but_does_not_own_focus(page, monkeypatch):
    from copy import copy
    from openskidive import browser
    root = NS(CurrentNativeWindowHandle=12)
    background, active = (NS(CurrentNativeWindowHandle=None, CurrentControlType=50030, parent=root)
                          for _ in range(2))
    ghost = copy(page.link)
    ghost.GetRuntimeId = lambda: (4, 99)
    ghost.CachedBoundingRectangle = ghost.CurrentBoundingRectangle = NS(
        left=1109, top=201, right=1365, bottom=301)
    ghost.CurrentNativeWindowHandle = page.link.CurrentNativeWindowHandle = None
    ghost.parent, page.link.parent = background, active
    active.FindAllBuildCache = lambda *_: NS(Length=1, GetElement=lambda _: page.link)
    page.items.Length = 2
    page.items.GetElement = [ghost, page.link].__getitem__
    page.api.GetFocusedElement = lambda: page.link
    page.api.RawViewWalker = NS(GetParentElement=lambda element: element.parent)
    page.api.CreateTreeWalker = lambda _: page.api.RawViewWalker
    page.api.CompareElements = lambda a, b: a is b
    page.api.ElementFromPoint = lambda xy: ghost if xy[0] < 1500 else page.link
    monkeypatch.setattr(browser.win, "under", lambda *xy: 12)
    target = browser.locate(12, "notifications", page.rect)
    assert target.identity == (4, 17)
    page.api.GetFocusedElement = lambda: ghost
    with pytest.raises(ValueError, match="target_changed"):
        browser.check_control(12, target)


@pytest.mark.parametrize("route, change, expected", [
    ("model", "while_deciding", "target_changed"),
    ("model", "while_moving", "target_changed"),
    ("model", "bounds", "target_changed"),
    ("model", "unnamed", "unsafe_target"),
    ("model", "button", "unsafe_target"),
    ("model", "unchanged", "goal_reached"),
    ("model", "elsewhere", "goal_reached"),
    ("index", "before_decision", "target_changed"),
    ("index", "wrong_label", "target_changed"),
    ("index", "unchanged", "goal_reached"),
    ("precomputed", "before_decision", "target_changed"),
    ("precomputed", "while_moving", "target_changed"),
    ("precomputed", "unchanged", "verified"),
])
def test_visual_click_checks_the_entire_control(monkeypatch, page, route, change, expected):
    from PIL import Image, ImageDraw
    from openskidive import browser
    from openskidive.__main__ import Desktop
    from openskidive.metrics import clock
    from openskidive.routing import Proposal, targets
    from openskidive.windows import Frame, Screen
    from test_scheduler import begin, make

    def view(label="Notifications"):
        image = Image.new("RGB", (1280, 800), "white")
        pen = ImageDraw.Draw(image)
        pen.rectangle((390, 360, 889, 439), outline="black", width=2)
        pen.text((408, 392), label, fill="black")
        return Frame(image, clock(), 12)

    async def run():
        s, r = make(precompute=route != "model")
        screen = Screen(15, dict(left=0, top=0, width=1280, height=800))
        desktop = Desktop(screen, False)
        screen.latest = view()
        page.box.left, page.box.top, page.box.right, page.box.bottom = 390, 360, 890, 440
        monkeypatch.setattr(browser.win, "under", lambda x, y: 12 if (x, y) == (640, 400) else 0)
        r.window = 12
        r.read = lambda: Frame(screen.latest.pixels, clock(), 12)
        r.bind_click = desktop.bind_click
        r.check_control = desktop.check_control
        record = r.step
        def guarded_step(turn, frame, action):
            assert desktop.target(turn, frame, action) == (640, 400)
            record(turn, frame, action)
        r.step = guarded_step
        def refresh():
            if change == "bounds":
                page.box.left += 1
            if change == "while_moving":
                screen.latest = view("Settings")
            else:
                screen.latest = r.read()
        screen.refresh = refresh
        s.observe(r.read())
        if route != "model":
            s.cache = s._snapshot(), targets([dict(label="Notifications", x=500, y=500)])
        if change == "before_decision":
            screen.latest = view("Settings")
        if change == "wrong_label":
            page.link.CurrentName = "Settings"
        if change == "unnamed":
            page.link.CurrentName = ""
        if change == "button":
            page.link.CurrentControlType = 50000
        async def decide(req, mark):
            r.requests.append(req)
            if r.events:
                return Proposal("done", {})
            if change == "while_deciding":
                screen.latest = view("Settings")
            if change == "elsewhere":
                screen.latest = view()
                screen.latest.pixels.paste("black", (20, 20, 80, 60))
            if route == "index":
                return Proposal("click_target", {"index": 0})
            return Proposal("click", {"x": 500, "y": 500})
        r.decide = decide
        async with running(s):
            t = begin(s, "Click notifications" if route == "precomputed" else "Find recent updates")
            await until(s.done.is_set)
            assert t.status == expected, r.logs
            assert len(r.events) == int(expected in ("verified", "goal_reached"))
            assert bool(r.requests) == (route != "precomputed")
            decision, = [row for kind, row in r.logs if kind == "decision"]
            assert decision["click_source"] == ("coordinate" if route == "model" else "candidate")
            if r.events:
                assert decision["check_frame_age_ms"] >= 0
    asyncio.run(run())


@pytest.mark.parametrize("phrase", ["看看我的 notification", "点击 notifications",
                                    "帮我看看我的 Notifications。", "Show me my notifications"])
def test_both_forms_find_and_recheck_the_same_link(phrase, page):
    from openskidive import browser
    async def run():
        s, r = replay([])
        r.window = 12
        r.research_page = lambda _: True
        r.locate_label = lambda w, label, **kw: browser.locate(w, label, page.rect, **kw)
        checked = []
        def recheck(window, control):
            browser.check_control(window, control)
            checked.append(control)
        r.check_control = recheck
        async with running(s):
            s.voice.final(sample(s), phrase)
            await until(lambda: s.current and s.done.is_set())
            assert s.current.status == "verified" and s.owner == "browser"
            assert [e[1] for e in r.events] == ["click"] and not r.requests
            control, = checked
            assert control.point == (2237, 251) and control.identity == (4, 17)
            assert control.href == page.link.href and control.href not in repr(r.logs)
    asyncio.run(run())


def test_native_center_survives_rounding_but_still_checks_the_latest_frame(page):
    from PIL import Image
    from openskidive import browser
    from openskidive.__main__ import Desktop
    from openskidive.control import Action
    from openskidive.metrics import clock
    from openskidive.windows import Frame, Screen
    control = browser.locate(12, "notifications", page.rect)
    screen = Screen(15, page.rect)
    ref = screen.latest = Frame(Image.new("RGB", (1280, 800)), clock(), 12)
    desktop = Desktop(screen, False)
    action = Action("click", dict(x=control.x, y=control.y), control=control)
    assert screen.point(ref, 12, control.x, control.y) != control.point
    assert desktop.target(NS(window=12), ref, action) == (2237, 251)
    screen.latest = Frame(Image.new("RGB", ref.pixels.size, "white"), clock(), 12)
    with pytest.raises(ValueError, match="target_changed"):
        desktop.target(NS(window=12), ref, action)


@pytest.mark.parametrize("failure, status", [
    ("clipped", "label_not_found"), ("offscreen", "label_not_found"),
    ("other_site", "label_not_found"), ("missing_url", "label_not_found"),
    ("duplicates", "ambiguous_target"), ("url_changed", "target_changed"),
    ("replaced", "target_changed"), ("covered", "target_changed"),
    ("disabled", "target_changed"), ("no_permission", "click_disabled"),
])
def test_unreliable_target_never_sends_input_or_requests_a_guess(failure, status, page):
    from openskidive import browser
    async def run():
        s, r = replay([], allow_click=failure != "no_permission")
        r.window = 12
        if failure == "clipped":
            page.box.top, page.box.bottom = -1080, -980
        elif failure == "offscreen":
            page.link.CurrentIsOffscreen = True
        elif failure == "other_site":
            page.link.href = "https://other.test/notifications"
        elif failure == "missing_url":
            page.link.href = ""
        elif failure == "duplicates":
            page.items.Length = 2
        r.locate_label = lambda w, label, **kw: browser.locate(w, label, page.rect, **kw)
        def recheck(window, control):
            if failure == "url_changed":
                page.link.href = "https://site.test/settings"
            elif failure == "replaced":
                page.link.GetRuntimeId = lambda: (5, 6)
            elif failure == "covered":
                page.api.ElementFromPoint = lambda _: None
            elif failure == "disabled":
                page.link.CurrentIsEnabled = False
            browser.check_control(window, control)
        r.check_control = recheck
        async with running(s):
            s.voice.final(sample(s), "看看我的 notification")
            await until(lambda: s.current and s.done.is_set())
            assert s.current.status == status
            assert not r.events and not r.requests and s.commands.empty()
    asyncio.run(run())
