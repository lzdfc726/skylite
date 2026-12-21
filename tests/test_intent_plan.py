"""Replay the real voice, scheduler and permission checks with a recording desktop."""
import asyncio

import pytest

from openskidive import tasks
from openskidive.metrics import clock
from openskidive.intent_plan import Plan
from openskidive.routing import Proposal, browser_label, commands, parse_commands
from test_general_tasks import replay
from test_live_voice import sample
from test_scheduler import bound, running, until


def actions(r):
    return [e[1] for e in r.events]


def board(r):
    return r.window == 12 and any(e[1] == "open_site" and
                                  e[2]["site"] == "https://play2048.co/" for e in r.events)


async def speak(s, text):
    s.voice.final(sample(s), text)
    await until(lambda: s.current is not None and s.done.is_set() or
                s.current is None and not s.voice.pending)


@pytest.mark.parametrize("text,app", [
    ("打开浏览器玩2048", None),
    ("打开浏览器玩 2048。", None),
    ("打开浏览器。玩 2048。", None),
    ("打开。浏览器，玩。2,048。", None),
    ("打开 Chrome。玩一下，2048。", "chrome"),
    ("Open the browser. Play. 2048.", None),
    ("请帮我打开浏览器，然后玩二零四八。", None),
    ("用浏览器玩 2,048", None),
    ("打开 Chrome 玩一下 2048", "chrome"),
    ("Open the browser and play twenty forty eight.", None),
    ("Open Chrome and play 2048.", "chrome"),
    ("Use Edge to play two zero four eight", "edge"),
])
def test_local_navigation_only_asks_for_a_move_after_observation(text, app):
    async def run():
        s, r = replay([Proposal("arrow", {"key": "left"}), Proposal("stop", {})])
        r.on_board = lambda w: w == 12 and board(r)
        async with running(s):
            await speak(s, text)
            assert actions(r) == (["open_application"] if app else []) + ["open_site", "arrow"]
            if app:
                assert r.events[0][2] == {"name": app}
            assert r.events[-2][2] == {"site": "https://play2048.co/"}
            assert len(r.requests) == 2 and all(not q.general and q.viewport for q in r.requests)
            assert r.requests[0].frame.at > r.events[-2][3]
            assert r.requests[1].frame.at > r.events[-1][3]
            assert not any(k == "fallback" for k, _ in r.logs)
            assert [v["actions"] for k, v in r.logs if k == "intent_plan"] == [
                (["open_application"] if app else []) + ["open_site", "execute_goal"]]
    asyncio.run(run())


@pytest.mark.parametrize("text", [
    "打开浏览器访问 OpenReview，然后点击 CVPR。",
    "打开浏览器。访问 OpenReview。点击。CVPR。",
    "打开浏览器。访问。OpenReview。然后，点击。C.V.P.R.。",
    "Open the browser. Visit OpenReview. Then, click on. CVPR.",
    "Open the browser and visit Open Review then click on CVPR.",
    "使用浏览器打开OpenReview并点击CVPR",
])
def test_site_then_label_uses_verified_window_and_exact_control(text):
    async def run():
        s, r = replay([])
        calls = []

        def locate(w, label, **kw):
            calls.append((w, label, actions(r)))
            return bound(w, label, 300, 400)
        r.locate_label = locate
        async with running(s):
            await speak(s, text)
            assert calls == [(12, "cvpr", ["open_site"])]
            assert actions(r) == ["open_site", "click"]
            assert r.events[0][2] == {"site": "https://openreview.net/"}
            assert not r.requests
    asyncio.run(run())


def test_new_catalog_entry_needs_no_command_specific_rule(monkeypatch):
    monkeypatch.setitem(tasks.SITES, "projectnotes", "notes.example.org")

    async def run():
        s, r = replay([])
        async with running(s):
            await speak(s, "Use the browser to visit Project Notes")
            assert actions(r) == ["open_site"] and not r.requests
            assert r.events[0][2] == {"site": "https://notes.example.org/"}
    asyncio.run(run())


@pytest.mark.parametrize("text", ["打开浏览器，搜索猫咪图片", "打开浏览器。搜索猫咪图片。",
                                 "打开浏览器, 搜索猫咪图片", "打开浏览器搜索猫咪图片",
                                 "打开浏览器。搜索。猫咪图片。", "打开浏览器，搜索， 猫咪图片"])
def test_search_pause_does_not_change_routing(text):
    async def run():
        s, r = replay([])
        async with running(s):
            await speak(s, text)
            assert actions(r) == ["web_search"] and not r.requests
            assert r.events[0][2]["query"] == "猫咪图片"
    asyncio.run(run())


@pytest.mark.parametrize("text,expected", [
    ("用浏览器访问 GitHub", ["open_site"]),
    ("Open Chrome and search for Blue Bird", ["open_application", "web_search"]),
    ("打开浏览器访问百度，然后按向下键", ["open_site", "press_key"]),
])
def test_other_local_capabilities(text, expected):
    async def run():
        s, r = replay([])
        async with running(s):
            await speak(s, text)
            assert actions(r) == expected
            if expected[-1] == "web_search":
                assert r.events[-1][2]["query"] == "Blue Bird"
            assert not r.requests
    asyncio.run(run())


@pytest.mark.parametrize("text", [
    "打开浏览器玩神秘游戏。", "打开 Chrome 玩20480", "用浏览器访问幽灵网站",
    "不要打开浏览器玩2048", "打开浏览器玩2048，算了", "打开浏览器玩 2048 吗？",
    "Open Chrome and play 2048 or something else", "打开浏览器访问GitHub然后提交",
    "打开浏览器访问OpenReview然后点击密码", "Open Chrome and play Mystery Game",
    "打开浏览器。玩。2.048。", "打开浏览器玩2048。别动。", "打开浏览器。停止。玩2048。",
    "打开浏览器。打开OpenReview。不要点击CVPR。",
])
def test_no_partial_navigation_for_ambiguous_or_blocked_request(text):
    async def run():
        s, r = replay([])
        async with running(s):
            await speak(s, text)
            assert not r.events and not r.requests
            assert any(k == "speech" and v["status"] == "ambiguous_or_blocked" for k, v in r.logs)
    asyncio.run(run())


def test_incomplete_caption_and_dictation_cannot_submit_browser_plan():
    async def run():
        s, r = replay([])
        async with running(s):
            p = sample(s)
            s.voice.partial(p, "打开浏览器玩2048")
            await asyncio.sleep(.035)
            assert not r.events and not r.requests
            s.voice.final(p, "停止")
            assert not r.events and not r.requests
            for text in ("输入打开浏览器玩2048", "搜索打开浏览器玩2048", "如何打开浏览器玩2048"):
                assert not isinstance(parse_commands(text), Plan)
    asyncio.run(run())


@pytest.mark.parametrize("result", ["page_unverified", "board_missing", "preview", "lost_focus"])
def test_failed_navigation_never_schedules_a_move_or_reopens(result):
    async def run():
        s, r = replay([])
        r.on_board = lambda w: False
        real = r.web_action

        async def web(turn, action, current):
            if result == "preview":
                r.enabled = False
            status = await real(turn, action, current)
            if result == "page_unverified":
                return result
            if result == "lost_focus":
                asyncio.get_running_loop().call_later(.03, setattr, r, "window", 17)
            return status
        r.web_action = web
        async with running(s):
            await speak(s, "打开浏览器玩2048")
            assert s.current.status == result
            assert actions(r) == ([] if result == "preview" else ["open_site"])
            assert not r.requests
    asyncio.run(run())


def test_stop_after_site_before_board_cancels_the_remainder():
    async def run():
        s, r = replay([])
        async with running(s):
            s.voice.final(sample(s), "打开浏览器玩2048")
            await until(lambda: actions(r) == ["open_site"])
            s.voice.final(sample(s), "Stop")
            await asyncio.sleep(.16)
            assert s.current.status == "stopped" and not r.requests
            assert actions(r) == ["open_site"] and s.commands.empty()
    asyncio.run(run())


def test_unavailable_browser_never_falls_back_to_another_browser():
    async def run():
        s, r = replay([])

        async def missing(*args, **kwargs):
            return "app_not_indexed"
        r.apps.open = missing
        async with running(s):
            await speak(s, "打开 Chrome 玩 2048")
            assert s.current.status == "app_not_indexed"
            assert not r.events and not r.requests
    asyncio.run(run())


def test_disabled_click_blocks_the_entire_plan():
    async def run():
        s, r = replay([], allow_click=False)
        async with running(s):
            await speak(s, "用浏览器访问OpenReview，然后点击 CVPR")
            assert s.current.status == "click_disabled" and not r.events and not r.requests
    asyncio.run(run())


@pytest.mark.parametrize("text,label", [
    ("点击。CVPR。", "cvpr"), ("点击， Notification。", "notification"),
    ("Click on. CVPR.", "cvpr"), ("点击 C. V. P. R.。", "cvpr"),
    ("点击。OpenReview.net。", "openreview.net"),
])
def test_punctuation_around_a_control_is_not_a_second_command(text, label):
    part, = commands(text)
    assert browser_label(part) == label


@pytest.mark.parametrize("text", [
    "输入Hello. World:", "type Version 3.14 is ready", "搜索 example.org",
    "Visit Example.org/Docs/API", "输入消息。下一句", "search for C. V. P. R",
])
def test_argument_punctuation_is_not_removed(text):
    assert commands(text) == [text]


@pytest.mark.parametrize("first,second", [
    ("打开浏览器。", "玩 2048。"),
    ("Open the browser.", "Play 2048."),
    ("打开 Chrome。", "玩一下2048"),
])
def test_vad_sentence_break_while_the_first_turn_is_held(first, second):
    async def run():
        s, r = replay([Proposal("stop", {})])
        r.on_board = lambda w: w == 12 and board(r)
        async with running(s):
            p, q = sample(s), sample(s)
            p.start, p.last = clock()-2, clock()-1.45
            s.voice.final(p, first)
            await asyncio.sleep(.035)
            assert not r.events
            s.voice.final(q, second)
            await until(s.done.is_set)
            assert actions(r) == (["open_application"] if "Chrome" in first else []) + ["open_site"]
            assert len(r.requests) == 1 and r.requests[0].viewport
    asyncio.run(run())


@pytest.mark.parametrize("reason", ["late", "focus", "cancelled"])
def test_no_browser_context_leak_across_boundaries(reason):
    async def run():
        s, r = replay([])
        async with running(s):
            p, q = sample(s), sample(s)
            p.start, p.last = clock()-5, clock()-(4 if reason == "late" else 1.45)
            s.voice.final(p, "打开浏览器。")
            if reason == "focus":
                q.window = 88
            elif reason == "cancelled":
                s.cancel("stopped")
            assert s.voice.follow_browser(q, "玩2048") is None
    asyncio.run(run())
