"""Replay browser history with synthetic pages and a recording input sink."""
import asyncio
import sys
from types import SimpleNamespace

import pytest

from openskidive.routing import Proposal, commands, route
from openskidive.speech import classify
from test_general_tasks import replay
from test_live_voice import sample
from test_scheduler import running, until


@pytest.mark.parametrize("text", [
    "后退", "返回", "后退一下", "帮我后退", "请帮我返回上一页。", "退回上一个网页",
    "回到之前的页面", "回到上一页", "浏览器后退", "点击后退", "点击浏览器的后退按钮",
    "再往回退一步", "back", "Go back.", "Go back to the previous page", "Alt+Left",
])
def test_back_is_one_local_action(text):
    assert classify(text) == "command"
    assert route(commands(text)[0], None, 1, ()) == (
        "local", Proposal("browser_history", {"direction": "back"}))


@pytest.mark.parametrize("text", ["前进", "浏览器前进", "帮我前进一下", "Go forward", "Alt+Right"])
def test_forward_is_one_local_action(text):
    assert route(commands(text)[0], None, 1, ()) == (
        "local", Proposal("browser_history", {"direction": "forward"}))


@pytest.mark.parametrize("text,action", [
    ("上一页", "navigate"), ("下一页", "navigate"), ("上一个标签页", "switch_tab"),
    ("切回 Open Review", "switch_target"), ("输入后退", "type_text"),
    ("搜索浏览器后退", "web_search"), ("按左键", "press_key"),
])
def test_other_commands_are_distinct(text, action):
    _, proposal = route(commands(text)[0], None, 1, ())
    assert proposal.name == action
    assert classify("不要后退") == "blocked"


async def speak(s, text):
    async with running(s):
        s.voice.final(sample(s), text)
        async with asyncio.timeout(4):
            while not s.current or not s.done.is_set():
                await asyncio.sleep(.002)
        return s.current.status


@pytest.mark.parametrize("text,direction,status", [
    ("执行任务 后退", "back", "goal_reached"),
    ("task go forward then scroll down", "forward", "goal_reached"),
    ("任务模式 返回上一页", "forward", "action_mismatch"),
    ("执行任务 搜索后退", "back", "action_mismatch"),
    ("任务模式 输入后退", "back", "action_mismatch"),
    ("执行任务 浏览器后退", "left", "action_mismatch"),
    ("执行任务 麻烦在这里帮我后退到刚才看的网页", "back", "goal_reached"),
    ("任务模式 怎么后退到上一页", "back", "action_mismatch"),
    ("任务模式 搜索如何后退一页", "back", "action_mismatch"),
    ("任务模式 后退还是前进", "back", "action_mismatch"),
    ("任务模式 我想回退两步", "back", "action_mismatch"),
])
def test_history_model_only_follows_the_requested_direction(text, direction, status):
    async def run():
        s, r = replay([Proposal("browser_history", {"direction": direction}), Proposal("done", {})])
        r.window = 12
        assert await speak(s, text) == status, r.logs
        assert len(r.events) == (1 if status == "goal_reached" else 0)
    asyncio.run(run())


@pytest.fixture
def history_device(monkeypatch):
    if sys.platform != "win32":
        pytest.skip("Windows browser backend")
    from openskidive import browser, winapps, windows
    from openskidive.__main__ import Desktop
    s, r = replay([], allow_click=False)
    r.window = 12
    desktop = Desktop(r, True)
    r.web_action = desktop.web_action
    r.check = desktop.check
    sent = []
    monkeypatch.setattr(winapps, "browser_window", lambda w: w == 12)
    monkeypatch.setattr(windows, "foreground", r.focus)
    monkeypatch.setattr(windows, "title", lambda w: "Synthetic tab")
    monkeypatch.setattr(windows, "user", SimpleNamespace(GetAsyncKeyState=lambda _: 0))
    monkeypatch.setattr(windows, "send", lambda *events: sent.append(
        [(e.payload.key.vk, e.payload.key.flags) for e in events]))
    monkeypatch.setattr(browser, "document_address", lambda w: "https://example.org/" + ("#new" if sent else ""))
    return s, r, desktop, browser, sent


@pytest.mark.parametrize("text, vk", [("后退", 37), ("返回上一页", 37), ("前进", 39)])
def test_voice_to_windows_verifies_same_title_url_change(history_device, text, vk):
    s, r, _, _, sent = history_device
    assert asyncio.run(speak(s, text)) == "verified"
    assert sent == [[(18, 0), (vk, 1), (vk, 3), (18, 2)]]
    assert s.current.steps == 1 and not r.requests
    assert s.current.dispatch < s.current.window_ready
    assert "example.org" not in str(r.logs)


@pytest.mark.parametrize("text, vk", [("后退", 37), ("前进", 39)])
def test_streamed_history_uses_one_native_shortcut_before_endpoint(history_device, text, vk):
    s, r, desktop, _, sent = history_device
    desktop.is_browser = r.is_browser
    r.win, r.on_web = desktop.win, desktop.on_web
    async def run():
        from openskidive.metrics import clock
        p = sample(s)
        p.endpoint = p.sent = None
        p.on_web, p.window_title = True, r.win.title(12)
        async with running(s):
            s.voice.partial(p, text)
            await until(lambda: sent)
            s.voice.partial(p, text + "。")
            p.endpoint = p.sent = clock()
            s.voice.final(p, text)
            await until(s.done.is_set)
            assert s.current.status == "verified" and s.current.dispatch < p.endpoint
            assert sent == [[(18, 0), (vk, 1), (vk, 3), (18, 2)]]
            assert [v["index"] for k, v in r.logs if k == "web_step"] == [1]
    asyncio.run(run())
    assert "example.org" not in str(r.logs)


def test_page_change_required_before_continuing(history_device):
    s, r, _, _, sent = history_device
    assert asyncio.run(speak(s, "帮我后退，然后向下滚动")) == "verified"
    assert len(sent) == 1 and [e[1] for e in r.events] == ["scroll"]


@pytest.mark.parametrize("address,status", [
    (None, "history_unverified"), ("https://example.org/", "history_unchanged")])
def test_no_blind_retry_or_continuation(history_device, monkeypatch, address, status):
    s, r, _, browser, sent = history_device
    monkeypatch.setattr(browser, "document_address", lambda w: address)
    assert asyncio.run(speak(s, "后退，然后向下滚动")) == status
    assert len(sent) == 1 and not r.requests and not r.events


@pytest.mark.parametrize("mode,status", [
    ("preview", "preview"), ("other_app", "browser_required"), ("drift", "lost_focus")])
def test_history_input_guards(history_device, monkeypatch, mode, status):
    s, r, desktop, browser, sent = history_device
    if mode == "preview":
        r.enabled = desktop.enabled = False
    elif mode == "other_app":
        r.window = 52
    else:
        def change_focus(window):
            r.window = 52
            return "https://example.org/"
        monkeypatch.setattr(browser, "document_address", change_focus)
    assert asyncio.run(speak(s, "后退")) == status
    assert not sent and not r.requests


def test_interrupt_before_dispatch(history_device, monkeypatch):
    import threading
    s, r, _, browser, sent = history_device
    started, release = threading.Event(), threading.Event()
    def blocked(window):
        started.set()
        release.wait(1)
        return "https://example.org/"
    monkeypatch.setattr(browser, "document_address", blocked)
    async def run():
        async with running(s):
            s.voice.final(sample(s), "后退")
            await until(started.is_set)
            s.voice.final(sample(s), "停一下")
            release.set()
            await until(s.done.is_set)
            await asyncio.sleep(.03)
            assert s.current.status == "stopped" and not sent
    asyncio.run(run())


@pytest.mark.parametrize("repeat", [
    "后退", "后退，后退。", "后退后退", "后退一个页面", "我想让浏览器后退一页", "再帮我后退一下吧",
])
def test_second_utterance_already_in_progress_when_first_final_arrives(history_device, repeat):
    s, r, _, _, sent = history_device
    async def run():
        async with running(s):
            first, second = sample(s), sample(s)
            first.start = second.start - 1.44
            first.last = first.start + .66
            first.endpoint = second.start - .30
            s.voice.final(first, "后退")
            await until(lambda: s.phase == "executing")
            previous = s.current
            assert not sent and not s.ready.is_set()
            s.voice.final(second, repeat)
            await until(s.done.is_set)
            assert previous is s.current and previous.status == "verified", r.logs
            assert len(sent) == 1 and sent[0][1] == (37, 1)
            assert not r.requests and s.ready.is_set()
            assert [v["status"] for k, v in r.logs if k == "speech"] == ["accepted", "repeat"]
    asyncio.run(run())


@pytest.mark.parametrize("followup,vk", [("前进", 39), ("停一下", None)])
def test_opposite_or_stop_replaces_paused_history(history_device, followup, vk):
    s, r, _, _, sent = history_device
    async def run():
        async with running(s):
            first, second = sample(s), sample(s)
            s.voice.final(first, "后退")
            await until(lambda: s.phase == "executing")
            s.voice.final(second, followup)
            await until(s.done.is_set)
            assert [row[1][0] for row in sent] == ([] if vk is None else [vk])
            assert not r.requests
    asyncio.run(run())


def test_repetition_after_success_is_a_new_step(history_device, monkeypatch):
    s, r, _, browser, sent = history_device
    monkeypatch.setattr(browser, "document_address", lambda _: f"https://example.org/{len(sent)}")
    async def run():
        async with running(s):
            for count in (1, 2):
                s.voice.final(sample(s), "后退")
                await until(lambda: len(sent) == count and s.done.is_set())
                assert s.current.status == "verified"
            assert len(sent) == 2 and not r.requests
    asyncio.run(run())


def test_review_can_resolve_a_rephrased_repeat_without_another_planning_round():
    async def run():
        s, r = replay([Proposal("intent", {"kind": "history_back"})])
        r.window = 12
        async with running(s):
            first, second = sample(s), sample(s)
            s.voice.final(first, "后退")
            await until(lambda: s.phase == "executing")
            current = s.current
            s.voice.final(second, "麻烦把这个网页往回退一页")
            await until(s.done.is_set)
            assert [req.fallback for req in r.requests] == ["unknown"]
            assert s.current is current
            assert [row[1:3] for row in r.events] == [("browser_history", {"direction": "back"})]
    asyncio.run(run())


@pytest.mark.parametrize("phrase", ["麻烦把网页前进一页", "我在想今天的天气", "我想知道怎么后退"])
def test_an_unrelated_utterance_cannot_be_turned_into_back(phrase):
    async def run():
        s, r = replay([Proposal("intent", {"kind": "history_back"})])
        r.window = 12
        async with running(s):
            s.voice.final(sample(s), phrase)
            await until(lambda: not s.voice.pending)
            assert not r.events and not s.current
    asyncio.run(run())
