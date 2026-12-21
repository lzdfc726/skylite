"""Replay complete browser instructions through the voice scheduler, without OS input."""
import asyncio
from unittest.mock import AsyncMock

import pytest

from openskidive.metrics import clock
from openskidive.routing import commands, parse_commands
from openskidive.session import Environment
from openskidive.switching import Tab, Window
from test_intent_plan import actions, speak
from test_live_voice import sample
from test_scheduler import bound, running, until
from test_switching import CHROME, desktop


def local_browser(titles, *, allow_click=True):
    s, r = desktop(titles)
    s.args.allow_click = allow_click
    r.plan = AsyncMock(side_effect=AssertionError("unexpected planning call"))
    return s, r


def replay(s, r, text):
    async def run():
        async with running(s):
            await speak(s, text)
            r.plan.assert_not_called()
            assert not r.requests
            return s.current.status if s.current else None
    return asyncio.run(run())


@pytest.mark.parametrize("text,app,title", [
    ("打开浏览器切换到Overview", "browser", "Overview"),
    ("打开浏览器，切换到，Overview。", "browser", "Overview"),
    ("打开浏览器然后切换到 Overview 的标签页", "browser", "Overview"),
    ("请帮我打开浏览器切回 Open Review", "browser", "OpenReview"),
    ("打开浏览器跳到搜索结果的标签页", "browser", "搜索结果"),
    ("打开 Chrome 切换到 Paper Trail", "chrome", "Paper Trail"),
    ("Open the browser and switch to the Overview tab", "browser", "Overview"),
    ("Open Chrome and switch to the Search Results tab", "chrome", "Search Results"),
])
def test_local_tab_selection(text, app, title):
    s, r = local_browser(["Other", "OpenReview", "Overview", "搜索结果", "Paper Trail", "Search Results"],
                         allow_click=False)
    assert replay(s, r, text) == "verified", r.logs
    assert actions(r) == ["open_application", "switch_tab"]
    assert r.events[0][2] == {"name": app}
    assert r.events[1][2].tab.title == title


@pytest.mark.parametrize("text,previous,query,label", [
    ("打开浏览器切换到Overview搜索AI点击CVPR", ["open_application", "switch_tab", "web_search"], "AI", "cvpr"),
    ("打开浏览器切到 Overview，搜索 Blue Bird，点击 Settings",
     ["open_application", "switch_tab", "web_search"], "Blue Bird", "settings"),
    ("打开浏览器切换到Overview。点击。CVPR。", ["open_application", "switch_tab"], None, "cvpr"),
    ("打开浏览器点击设置", ["open_application"], None, "设置"),
    ("切换到 Overview 的标签页点击设置", ["switch_tab"], None, "设置"),
    ("打开浏览器切到Overview搜索一下，AI然后点击CVPR",
     ["open_application", "switch_tab", "web_search"], "AI", "cvpr"),
    ("打开浏览器搜索AI点击CVPR", ["web_search"], "AI", "cvpr"),
    ("打开浏览器搜索“点击 CVPR”然后点击 GitHub", ["web_search"], "“点击 CVPR”", "github"),
    ("打开浏览器访问OpenReview搜索AI点击CVPR", ["open_site", "web_search"], "AI", "cvpr"),
    ("Open Chrome and search for Blue Bird then click Settings",
     ["open_application", "web_search"], "Blue Bird", "settings"),
])
def test_click_is_located_only_after_previous_receipts(text, previous, query, label):
    s, r = local_browser(["Other", "Overview"])
    calls = []

    def locate(w, name, **kwargs):
        calls.append((w, name, actions(r)))
        return bound(w, name, 300, 400)

    r.locate_label = locate
    if "open_site" in previous:
        r.environment = lambda w: Environment(w, True, "https://openreview.net/")
    assert replay(s, r, text) == "verified", r.logs
    assert calls == [(CHROME.hwnd, label, previous)]
    assert actions(r) == [*previous, "click"]
    if query:
        assert r.events[-2][2]["query"] == query


def test_missing_tab_never_selects_window_similar_site_or_later_control():
    s, r = local_browser(["Other", "Venues | OpenReview"])
    r.list_windows = lambda: (Window(41, 2345, "Overview"), CHROME)
    assert replay(s, r, "打开浏览器切换到Overview点击设置") == "switch_missing"
    assert actions(r) == ["open_application"]


def test_explicit_browser_stays_in_its_verified_window():
    s, r = local_browser([])
    r.list_windows = lambda: (CHROME, Window(32, 4545, "Overview - Edge", True))

    def tabs(hwnd):
        assert hwnd == CHROME.hwnd
        return (Tab(0, "Home", (41234, 0), True),)

    r.list_tabs = tabs
    assert replay(s, r, "打开 Chrome 切换到 Overview") == "switch_missing"
    assert actions(r) == ["open_application"]


def test_no_partial_execution_when_click_is_disabled():
    s, r = local_browser(["Other", "Overview"], allow_click=False)
    replay(s, r, "打开浏览器切换到Overview点击设置")
    assert not r.events


@pytest.mark.parametrize("held,already_in_browser", [(True, False), (False, False), (False, True)])
def test_two_voice_segments_launch_once_and_keep_tab_scope(held, already_in_browser):
    async def run():
        s, r = local_browser(["Other", "Overview"])
        if already_in_browser:
            r.window = CHROME.hwnd
        r.list_windows = lambda: (Window(41, 2345, "Overview"), CHROME)
        async with running(s):
            first = sample(s)
            first.start, first.last = clock()-2, clock()-1.45
            if held:
                second = sample(s)
            s.voice.final(first, "打开浏览器。")
            if held:
                await asyncio.sleep(.035)
                assert not r.events
            else:
                await until(lambda: s.current is not None and s.done.is_set())
                assert actions(r) == ["open_application"]
                second = sample(s)
            s.voice.final(second, "切换到 Overview")
            await until(lambda: len(r.events) >= 2 and s.done.is_set())
            assert actions(r) == ["open_application", "switch_tab"]
            assert s.current.status == "verified" and not r.requests
            r.plan.assert_not_called()
    asyncio.run(run())


def test_interrupted_partial_does_not_open_or_click():
    async def run():
        s, r = local_browser(["Other", "Overview"])
        async with running(s):
            utterance = sample(s)
            s.voice.partial(utterance, "打开浏览器切到Overview点击设置")
            await asyncio.sleep(.035)
            s.voice.final(utterance, "停止")
            assert not r.events and not r.requests
            r.plan.assert_not_called()
    asyncio.run(run())


@pytest.mark.parametrize("text", [
    "打开浏览器切换到Overview然后不要点击CVPR",
    "打开浏览器切换到Overview不对改成OpenReview",
    "打开浏览器切到Overview改为OpenReview",
    "打开浏览器切换到Overview点击",
    "打开浏览器切换到Overview点击确认",
    "打开浏览器切换到Overview点击第一个按钮",
    "打开浏览器切换到标签页",
    "打开浏览器搜索“先点击设置然后点击CVPR",
])
def test_ambiguous_or_incomplete_suffix_blocks_the_whole_plan(text):
    with pytest.raises(ValueError):
        parse_commands(text)


def test_literal_queries_and_dictation_are_not_browser_actions():
    assert commands("输入 打开浏览器切换到Overview") == ["输入 打开浏览器切换到Overview"]
    assert commands("打开浏览器搜索如何点击按钮") == ["搜索如何点击按钮"]
    assert commands("打开浏览器搜索AI点击率") == ["搜索AI点击率"]
    assert commands("Open Chrome and search for how to click Settings") == [
        "打开chrome", "search for how to click Settings"]
    s, r = local_browser(["Other"])
    replay(s, r, "打开浏览器搜索「先打开然后点击 Settings」")
    assert actions(r) == ["web_search"]
    assert r.events[0][2] == {"query": "「先打开然后点击 Settings」"}
