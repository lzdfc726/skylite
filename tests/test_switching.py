"""Replay voice and task decisions without sending any desktop input."""
import asyncio
import json
import sys
from types import SimpleNamespace

import pytest

from openskidive.metrics import clock
from openskidive.providers import Vision
from openskidive.routing import Proposal
from openskidive.switching import Choice, Tab, Window
from test_general_tasks import replay
from test_live_voice import sample
from test_scheduler import running, until


CHROME = Window(12, 51342, "Unrelated foreground page - Chrome", True)
NOTES = Window(15, 89765, "Design Notes - Editor")


def desktop(titles, replies=(), *, active=0):
    s, r = replay(replies, allow_click=False)
    r.list_windows = lambda: (NOTES, CHROME)
    r.list_tabs = lambda hwnd: tuple(Tab(i, t, (41234, i), active == i)
                                      for i, t in enumerate(titles))

    async def switch(turn, choice, current):
        assert current()
        if not r.enabled:
            return "preview"
        r.events.append((turn.token, choice.action, choice, clock()))
        r.window = choice.window.hwnd
        assert current(r.window)
        turn.steps += 1
        return "verified"

    r.switch_choice = switch
    return s, r


async def speak(s, text):
    async with running(s):
        s.voice.final(sample(s), text)
        await until(lambda: s.current is not None and s.done.is_set())
        return s.current.status


@pytest.mark.parametrize("text, target", [
    ("帮我切到 open review", "Venues | OpenReview"),
    ("切换到 OpenReview 的标签页", "Venues | OpenReview"),
    ("我想切到 Open Review 的标签页", "Venues | OpenReview"),
    ("切回 openreview.net", "Venues | OpenReview"),
    ("我想切到光谱分析", "光谱分析 — 项目 A"),
    ("switch to Paper Trail", "PaperTrail - Project"),
    ("换到 design notes 窗口", NOTES.title),
])
def test_spoken_name_switches_across_windows_without_click_or_model(text, target):
    async def run():
        s, r = desktop(["Other", "Venues | OpenReview", "光谱分析 — 项目 A", "PaperTrail - Project"])
        assert await speak(s, text) == "verified", r.logs
        assert not r.requests and len(r.events) == 1
        assert r.events[0][2].title == target
        assert r.events[0][1] == ("switch_window" if target == NOTES.title else "switch_tab")
    asyncio.run(run())


@pytest.mark.parametrize("active,expected", [(0, 1), (2, 2)])
def test_site_name_alone_among_several_pages_of_same_site(active, expected):
    async def run():
        s, r = desktop(["OpenReview - Search Results", "Paper | OpenReview", "Venues | OpenReview",
                        "Venues | OpenReview"], active=active)
        assert await speak(s, "帮我切到 open review") == "verified"
        assert not r.requests and r.events[0][2].tab.index == expected
    asyncio.run(run())


def test_continuation_checks_the_destination_and_identical_titles_require_clarification():
    async def run():
        s, r = desktop(["Other", "Test Page"])
        assert await speak(s, "帮我切到 Test Page，然后向下滚动") == "verified"
        assert [e[1] for e in r.events] == ["switch_tab", "scroll"]
        s, r = desktop(["Test Page", "Test Page"])
        assert await speak(s, "切到 Test Page") == "ambiguous_switch"
        assert not r.events and not r.requests
    asyncio.run(run())


def test_missing_preview_and_unavailable_never_click():
    async def run():
        s, r = desktop(["Other"])
        assert await speak(s, "帮我切到 open review") == "switch_missing"
        assert not r.events and not r.requests
        s, r = desktop(["Other", "OpenReview"])
        r.enabled = False
        assert await speak(s, "帮我切到 open review") == "preview"
        assert not r.events and not r.requests
        def unavailable(hwnd):
            raise ValueError("tab_unavailable")
        s, r = desktop([])
        r.list_tabs = unavailable
        assert await speak(s, "帮我切到 open review") == "tab_unavailable"
        assert not r.events and not r.requests
    asyncio.run(run())


@pytest.mark.parametrize("reply, status", [
    (Proposal("switch_tab", {"index": 1}), "verified"),
    (Proposal("clarify", {}), "ambiguous_switch"),
    (Proposal("click", {"x": 17, "y": 2}), "invalid_proposal"),
    (Proposal("switch_window", {"index": 0}), "invalid_proposal"),
    (Proposal("switch_tab", {"index": False}), "invalid_proposal"),
    (Proposal("switch_tab", {"index": 2}), "invalid_proposal"),
    (Proposal("switch_tab", {"index": 0, "hwnd": 12}), "invalid_proposal"),
])
def test_model_can_only_choose_a_bound_match(reply, status):
    async def run():
        s, r = desktop(["Other", "Project A", "Project B"], [reply])
        assert await speak(s, "切到 Project") == status, r.logs
        assert [c.title for c in r.requests[0].choices] == ["Project A", "Project B"]
        if status == "verified":
            assert r.events[0][2].title == "Project B"
        else:
            assert not r.events
    asyncio.run(run())


@pytest.mark.parametrize("kind, query", [("tabs", "Open Review"), ("windows", "Design Notes")])
def test_model_first_looks_up_then_switches_with_fresh_request(kind, query):
    async def run():
        action = "switch_" + kind[:-1]
        s, r = desktop(["Venues | OpenReview"], [
            Proposal("list_" + kind, {"query": query}),
            Proposal(action, {"index": 0}), Proposal("done", {})])
        assert await speak(s, "执行任务 切到 " + query) == "goal_reached", r.logs
        assert [e[1] for e in r.events] == [action]
        assert len({req.serial for req in r.requests}) == 3
        assert r.requests[-1].frame.window == r.window and not r.requests[-1].choices
    asyncio.run(run())


def test_no_arbitrary_inventory_or_unbound_switch():
    async def run():
        for reply, status in [(Proposal("list_tabs", {"query": "Other"}), "action_mismatch"),
                              (Proposal("switch_tab", {"index": 0}), "invalid_proposal")]:
            s, r = desktop(["Other"], [reply])
            assert await speak(s, "执行任务 切到 Open Review") == status
            assert not r.events
    asyncio.run(run())


def test_only_matching_titles_reach_the_choice_prompt():
    async def run():
        s, r = desktop(["Other", "Project A", "Project B", "Project password"])
        vision = Vision(None, s.args)
        captured = []
        async def live(prepare, prompt, jpeg, serial, **kwargs):
            assert jpeg is None
            captured.append(prompt)
            return dict(request_id=serial, name="clarify", args={})
        vision._live = live
        s.brain = vision
        assert await speak(s, "切到 Project") == "ambiguous_switch"
        data = json.loads(captured[0].split("Current request:\n")[-1])
        assert data["choices"] == [dict(action="switch_tab", title="Project A"),
                                   dict(action="switch_tab", title="Project B")]
        for token in ("Other", "Unrelated", "51342", "41234", "Design Notes", "password"):
            assert token not in json.dumps(data)
    asyncio.run(run())


def test_new_speech_cancels_pending_lookup():
    import threading
    async def run():
        s, r = desktop(["OpenReview"])
        started, release = threading.Event(), threading.Event()
        def windows():
            started.set()
            release.wait(1)
            return (CHROME,)
        r.list_windows = windows
        async with running(s):
            s.voice.final(sample(s), "帮我切到 open review")
            await until(started.is_set)
            s.voice.final(sample(s), "向下滚动")
            release.set()
            await until(lambda: bool(r.events) and s.done.is_set())
            await asyncio.sleep(.03)
            assert [e[1] for e in r.events] == ["scroll"]
    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop backend")
@pytest.mark.parametrize("case, outcome, actions", [
    ("ok", "verified", ["foreground", "select"]),
    ("changed", "target_changed", []),
    ("interrupted", "lost_focus", ["foreground"]),
    ("drift", "lost_focus", ["foreground"]),
    ("preview", "preview", []),
])
def test_native_switch_checks_tab_before_activation_and_focus_before_selection(
        monkeypatch, case, outcome, actions):
    from openskidive import browser, winapps
    from openskidive.__main__ import Desktop
    device = Desktop(None, case != "preview")
    device.win = SimpleNamespace(user=SimpleNamespace(IsIconic=lambda hwnd: False))
    turn = SimpleNamespace(window=7, dispatch=None, steps=0)
    tab = Tab(1, "Project A", (8, 11), False)
    device.list_tabs = lambda hwnd: (Tab(1, tab.title, (8, 12), False) if case == "changed" else tab,)
    state = SimpleNamespace(focus=7, cancelled=False)
    device.focus = lambda: state.focus
    seen = []

    def current(window=7):
        return not state.cancelled and state.focus == window

    def activate(window, check):
        assert check()
        seen.append("foreground")
        state.focus = 99 if case == "drift" else window.hwnd
        state.cancelled = case == "interrupted"

    def select(hwnd, target, enabled, check):
        assert check() and enabled and hwnd == CHROME.hwnd and target == tab
        seen.append("select")
        return target.title, clock()

    monkeypatch.setattr(winapps, "check_window", lambda *args, **kwargs: None)
    monkeypatch.setattr(winapps, "activate_window", activate)
    monkeypatch.setattr(browser, "select_tab", select)
    assert asyncio.run(device.switch_choice(turn, Choice(CHROME, tab), current)) == outcome
    assert seen == actions


@pytest.mark.skipif(sys.platform != "win32", reason="Windows UI Automation")
@pytest.mark.parametrize("cls", ["Tab", "TabView"])
def test_native_strip_rebinds_by_runtime_id_and_excludes_document_tabs(monkeypatch, cls):
    import comtypes.client
    from openskidive import browser

    mod = comtypes.client.GetModule("UIAutomationCore.dll")
    selected = []
    def item(index, title):
        pattern = SimpleNamespace(CurrentIsSelected=index == 0)
        def select():
            selected.append(index)
            pattern.CurrentIsSelected = True
        pattern.Select = select
        props = {mod.UIA_RuntimeIdPropertyId: (42, index),
                 mod.UIA_SelectionItemIsSelectedPropertyId: index == 0}
        return SimpleNamespace(
            CurrentName=title, CachedName=title, CurrentIsEnabled=True, CachedIsEnabled=True,
            GetCachedPropertyValue=props.get,
            GetCurrentPattern=lambda _: SimpleNamespace(QueryInterface=lambda _: pattern))
    items = [item(0, "Other"), item(1, "Project A")]

    def find(scope, condition, cache):
        assert condition[0] == (mod.UIA_ControlTypePropertyId, mod.UIA_TabItemControlTypeId)
        assert (mod.UIA_ClassNamePropertyId, cls) in condition[1]
        return SimpleNamespace(Length=2, GetElement=items.__getitem__)

    root = SimpleNamespace(FindAllBuildCache=find, CurrentControlType=mod.UIA_WindowControlTypeId)
    api = SimpleNamespace(
        ElementFromHandle=lambda _: root, CreatePropertyCondition=lambda *args: args,
        CreateAndCondition=lambda *args: args, CreateOrCondition=lambda *args: args,
        CreateCacheRequest=lambda: SimpleNamespace(AddProperty=lambda prop: None),
        CompareElements=lambda a, b: a is b, RawViewWalker=SimpleNamespace(GetParentElement=lambda _: root))
    monkeypatch.setattr(comtypes.client, "CreateObject", lambda *args, **kwargs: api)
    monkeypatch.setattr(browser.win, "foreground", lambda: 12)
    monkeypatch.setattr(browser.win, "escape_down", lambda: False)
    actual = browser.list_tabs(12)[1]
    with pytest.raises(ValueError, match="target_changed"):
        browser.select_tab(12, Tab(1, actual.title, (99, 1), False), True, lambda: True)
    root.CurrentControlType = mod.UIA_DocumentControlTypeId
    with pytest.raises(ValueError, match="tab_unavailable"):
        browser.select_tab(12, actual, True, lambda: True)
    root.CurrentControlType = mod.UIA_WindowControlTypeId
    assert browser.select_tab(12, actual, False, lambda: True) == (actual.title, None)
    assert not selected
    assert browser.select_tab(12, actual, True, lambda: True)[0] == actual.title
    assert selected == [1]
