"""Replays use the real scheduler and a recording desktop. No model or OS input."""
import asyncio
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from openskidive.apps import Applications, Catalog
from openskidive.metrics import clock
from openskidive.providers import Vision, stream_step
from openskidive.routing import Proposal, commands, route
from openskidive.speech import classify
from openskidive.tasks import website
from test_live_voice import sample
from test_providers import call, sockets
from test_scheduler import begin, cache, frame, make, running, until


@pytest.mark.parametrize("speech,name,arguments", [
    ("打开浏览器", "open_application", {"name": "browser"}),
    ("Open the browser", "open_application", {"name": "browser"}),
    ("打开 2,048", "open_site", {"site": "https://play2048.co/"}),
    ("打开二零四八游戏", "open_site", {"site": "https://play2048.co/"}),
    ("Visit Example.org/Docs/API", "open_site", {"site": "https://example.org/Docs/API"}),
    ("搜索 Open Source Tools", "web_search", {"query": "Open Source Tools"}),
    ("输入 Hello World", "type_text", {"text": "Hello World"}),
])
def test_fast_path(speech, name, arguments):
    assert classify(speech) == "command"
    goal, = commands(speech)
    assert route(goal, None, "t", ()) == ("local", Proposal(name, arguments))


@pytest.mark.parametrize("value", ["http://example.org", "user@example.org", "a.b/../c",
                                   "localhost", "127.0.0.1", "file:///C:/test", "example.org:8080",
                                   "a.internal", "https://example.org/ --flag", "javascript:alert(1)"])
def test_no_arbitrary_protocol_or_command_parameters(value):
    with pytest.raises(ValueError, match="invalid_site"):
        website(value)


def test_active_browser_wins_otherwise_use_default():
    backend = SimpleNamespace(ready=lambda _: False, preferred_browser=lambda: "msedge.exe")
    apps = Applications(Catalog([Path("chrome.exe"), Path("msedge.exe")]), backend)
    assert apps.browser().label == "Microsoft Edge"
    backend.ready = lambda app: app.path.name == "chrome.exe"
    assert apps.browser().label == "Google Chrome"


def replay(proposals, **kwargs):
    s, r = make(scheduler=True, precompute=False, **kwargs)
    replies = iter(proposals)
    r.read = lambda: frame((len(r.events)*55) % 256, r.window)
    r.is_browser = lambda window: window == 12
    r.game_region = lambda window: (0, 0, 192, 120)
    r.check_navigation = lambda t, f, a: None

    async def open_app(name, turn, enabled, current, *, deadline):
        assert current()
        r.events.append((turn.token, "open_application", {"name": name}, clock()))
        r.window = 12
        return "app_ready"

    async def web(turn, action, current):
        assert current()
        if not r.enabled:
            return "preview"
        r.step(turn, None, action)
        r.window = 12
        return "verified" if action.name == "type_text" else "page_ready"

    async def decide(req, mark):
        r.requests.append(req)
        return next(replies)

    r.apps = SimpleNamespace(open=open_app, catalog=Catalog([Path("chrome.exe")]))
    r.web_action, r.decide = web, decide
    return s, r


def test_voice_to_browser_to_game_local_steps_need_no_vision():
    async def run():
        s, r = replay([Proposal("arrow", {"key": "left"}), Proposal("stop", {})])
        async with running(s):
            s.voice.final(sample(s), "打开浏览器，然后打开2048，然后玩2048")
            await until(lambda: s.current is not None and s.done.is_set())
            assert s.current.status == "stopped"
            assert [e[1] for e in r.events] == ["open_application", "open_site", "arrow"]
            assert len(r.requests) == 2 and r.requests[0].frame.window == 12
            assert r.requests[0].history[-1][-1] == "page_ready"
            assert r.requests[1].frame.at > r.events[2][3]
    asyncio.run(run())


def test_missing_board_plans_first_then_uses_board_crop():
    async def run():
        s, r = replay([Proposal("open_site", {"site": "https://play2048.co/"}),
                       Proposal("arrow", {"key": "right"}), Proposal("stop", {})])
        r.on_board = lambda window: window == 12
        async with running(s):
            begin(s, "玩2048")
            await until(s.done.is_set)
            assert s.current.status == "stopped", r.logs
            assert [q.general for q in r.requests] == [True, False, False]
            assert r.requests[0].viewport is None and r.requests[1].viewport
            assert [e[1] for e in r.events] == ["open_site", "arrow"]
    asyncio.run(run())


def test_explicit_goal_preserves_all_clauses_and_still_blocks_sensitive_goals():
    async def run():
        s, r = replay([Proposal("stop", {})])
        goal = "执行任务，先找 Blue Flowers 的照片，然后打开第一张"
        async with running(s):
            s.voice.final(sample(s), goal)
            await until(lambda: s.current is not None and s.done.is_set())
            assert r.requests[0].general and r.requests[0].goal == goal
            assert not r.events
            assert begin(s, "任务模式，打开页面然后提交").status == "ambiguous_or_blocked"
    asyncio.run(run())


def test_unseen_goal_uses_outcomes_and_fresh_frames_across_windows():
    async def run():
        goal = "用浏览器帮我找 Night Heron 的观鸟资料"
        s, r = replay([Proposal("open_application", {"name": "browser"}),
                       Proposal("web_search", {"query": "Night Heron"}),
                       Proposal("scroll", {"direction": "down", "steps": 1}),
                       Proposal("click", {"x": 433, "y": 550}), Proposal("done", {})])
        async with running(s):
            s.voice.final(sample(s), goal)
            await until(lambda: s.current is not None and s.done.is_set())
            assert s.current.status == "goal_reached", r.logs
            assert [e[1] for e in r.events] == ["open_application", "web_search", "scroll", "click"]
            assert [req.frame.window for req in r.requests] == [7, 12, 12, 12, 12]
            assert all(req.goal == goal and req.general and not req.sites for req in r.requests)
            for req, event in zip(r.requests[1:], r.events):
                assert req.history[-1][-2].startswith(event[1])
                assert req.frame.at > event[3]
            assert "Heron" not in repr(r.logs)
    asyncio.run(run())


def test_natural_goal_can_choose_an_arrow_after_navigation():
    async def run():
        s, r = replay([Proposal("open_site", {"site": "https://play2048.co/"}),
                       Proposal("arrow", {"key": "up"}), Proposal("done", {})])
        async with running(s):
            begin(s, "打开浏览器，找到2048并玩一步")
            await until(s.done.is_set)
            assert s.current.status == "goal_reached", r.logs
            assert [e[1] for e in r.events] == ["open_site", "press_key"]
            assert r.events[-1][2]["key"] == "up"
    asyncio.run(run())


def test_cached_target_is_an_index_not_authority_to_click():
    async def run():
        s, r = replay([Proposal("click_target", {"index": 1}), Proposal("done", {})])
        r.read = lambda: frame()
        cache(s, "Biography", "Publications")
        inspected = []
        r.check_navigation = lambda t, f, a: inspected.append(a.args)
        async with running(s):
            begin(s, "帮我找到这个人的论文列表")
            await until(s.done.is_set)
            assert s.current.status == "goal_reached"
            assert len(r.requests[0].candidates) == 2 and not r.requests[1].candidates
            assert inspected == [{"x": 300, "y": 400}]
            assert r.events[0][1] == "click"
    asyncio.run(run())


def test_click_target_rejected_after_small_patch_change():
    async def run():
        s, r = make(precompute=False)
        cache(s, "Publications")
        begin(s, "帮我找到这个人的论文列表")
        req = s.pending
        r.current = frame()
        r.current.pixels.paste("white", (50, 45, 59, 52))
        from openskidive.scheduler import Event
        s.handle(Event("model", req, Proposal("click_target", {"index": 0})))
        assert s.current.status == "target_changed" and s.commands.empty()
    asyncio.run(run())


def test_live_sdk_uses_native_proposals_for_general_task(sockets):
    from google import genai
    async def run():
        s, r = replay([])
        async with genai.Client(api_key="offline").aio as client, running(s):
            s.brain = Vision(client, s.args)
            try:
                begin(s, "在网上帮我找玫瑰图片")
                await until(lambda: sockets and sockets[0].observations)
                wire = sockets[0]
                first = s.pending
                assert "web_search" in str(wire.sent)
                wire.put(call("propose", first.serial, name="web_search", args={"query": "玫瑰"}))
                wire.put({"serverContent": {"turnComplete": True}})
                await until(lambda: s.pending and s.pending is not first and len(wire.observations) == 2)
                assert "page_ready" in str(wire.sent)
                wire.put(call("propose", s.pending.serial, name="done", args={}))
                await until(s.done.is_set)
                assert s.current.status == "goal_reached" and len(r.events) == 1
            finally:
                await s.brain.close()
    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop backend")
def test_browser_adapter_checks_focus_url_and_preview(monkeypatch):
    from openskidive import browser
    from openskidive.__main__ import Desktop
    from openskidive.control import Action
    from openskidive.metrics import Turn
    desk = Desktop(None, False)
    calls = []
    desk.focus, desk.quit = lambda: 10, lambda: False
    desk.apps = SimpleNamespace(browser=lambda: "Chrome", backend=SimpleNamespace(
        browse=lambda app, url: calls.append((app, url)), ready=lambda app: True))
    monkeypatch.setattr(browser, "page_ready", lambda w, url: w == 10 and browser.same_page(
        url, "https://www.bing.com/search?form=Q&q=Blue%20Flowers"))
    assert not browser.same_page("https://example.org/", "https://fake.example.org/")
    assert not browser.same_page("https://example.org/a", "https://example.org/b")
    assert not browser.same_page("https://www.bing.com/search?q=a", "https://www.bing.com/search?q=b")
    turn = Turn("t", 0, 0, 7, 0)
    action = Action("web_search", {"query": "Blue Flowers"})
    assert asyncio.run(desk.web_action(turn, action, lambda: True)) == "preview"
    assert not calls and not turn.dispatch
    desk.enabled = True
    with pytest.raises(ValueError, match="interrupted"):
        asyncio.run(desk.web_action(turn, action, lambda: False))
    assert not calls
    assert asyncio.run(desk.web_action(turn, action, lambda: True)) == "page_ready"
    assert calls == [("Chrome", "https://www.bing.com/search?q=Blue+Flowers")]
    assert turn.steps == 1 and turn.dispatch <= turn.window_ready


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop backend")
def test_fill_only_empty_non_secret_focused_page_edits(monkeypatch):
    from openskidive import browser, reading
    doc = SimpleNamespace(GetCurrentPropertyValue=lambda _: "https://example.org/")
    value = SimpleNamespace(CurrentIsReadOnly=False, CurrentValue="")
    value.SetValue = lambda text: setattr(value, "CurrentValue", text)
    edit = SimpleNamespace(CurrentControlType=1, CurrentIsPassword=True, CurrentIsEnabled=True,
                           CurrentIsOffscreen=False, CurrentName="Search", CurrentHasKeyboardFocus=True,
                           GetCurrentPattern=lambda _: SimpleNamespace(QueryInterface=lambda _: value))
    m = SimpleNamespace(UIA_EditControlTypeId=1, UIA_ValuePatternId=2, IUIAutomationValuePattern=3,
                        UIA_ValueValuePropertyId=4)
    api = SimpleNamespace(GetFocusedElement=lambda: edit, CompareElements=lambda x, y: x is y,
                          RawViewWalker=SimpleNamespace(GetParentElement=lambda _: doc))
    @contextmanager
    def page(*args, **kwargs):
        yield m, api, doc, "https://example.org/"
    monkeypatch.setattr(reading, "_document", page)
    with pytest.raises(ValueError, match="unsafe_field"):
        browser.fill(7, "hello", lambda: True)
    edit.CurrentIsPassword = False
    with pytest.raises(ValueError, match="target_changed"):
        browser.fill(7, "hello", lambda: False)
    assert value.CurrentValue == ""
    assert browser.fill(7, "Hello 你好", lambda: True)[1]
    with pytest.raises(ValueError, match="unsafe_field"):
        browser.fill(7, "replace", lambda: True)
    assert value.CurrentValue == "Hello 你好"


@pytest.mark.parametrize("proposal,reason", [
    (Proposal("open_application", {"name": "Word"}), "action_mismatch"),
    (Proposal("open_site", {"site": "https://example.org/"}), "action_mismatch"),
    (Proposal("web_search", {"query": "unspoken information"}), "action_mismatch"),
    (Proposal("type_text", {"text": "execute"}), "action_mismatch"),
    (Proposal("click", {"x": 111, "y": 200}), "click_disabled"),
    (Proposal("press_key", {"key": "enter"}), "invalid_proposal"),
    (Proposal("arrow", {"key": "left"}), "invalid_proposal"),
    (Proposal("scroll", {"direction": "down", "steps": 18}), "action_mismatch"),
])
def test_model_cannot_expand_authority(proposal, reason):
    async def run():
        s, r = replay([proposal], allow_click=False)
        async with running(s):
            begin(s, "帮我在浏览器里找猫咪图片")
            await until(s.done.is_set)
            assert s.current.status == reason and not r.events
    asyncio.run(run())


def test_stop_discards_inflight_general_proposal():
    async def run():
        s, r = replay([])
        async def predict(req, mark):
            r.requests.append(req)
            if len(r.requests) == 1:
                return Proposal("open_application", {"name": "browser"})
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                return Proposal("web_search", {"query": "猫咪"})
        r.decide = predict
        async with running(s):
            # Keep this a general planning request even when simple web searches
            # are resolved locally, so the second in-flight reply can race stop.
            s.voice.final(sample(s), "任务模式，打开浏览器，搜索猫咪图片")
            await until(lambda: len(r.requests) == 2)
            s.voice.final(sample(s), "停一下")
            await until(lambda: not s.jobs)
            assert s.current.status == "stopped" and len(r.events) == 1
            assert s.commands.empty()
    asyncio.run(run())


def test_stalled_repeat_and_preview_cannot_continue():
    async def run():
        for enabled, expected, count in [(True, "task_stalled", 1), (False, "preview", 0)]:
            s, r = replay([Proposal("web_search", {"query": "cat"})]*2)
            r.enabled = enabled
            async with running(s):
                begin(s, "Find cat pictures in the browser")
                await until(s.done.is_set)
                assert s.current.status == expected and len(r.events) == count
    asyncio.run(run())


def deltas(qwen, chunks):
    for chunk in chunks:
        body = ({"choices": [{"delta": {"content": chunk}}]} if qwen else
                {"type": "response.output_text.delta", "delta": chunk})
        yield b"data: " + json.dumps(body).encode()


@pytest.mark.parametrize("backend", ["qwen", "gpt"])
def test_partial_stream_never_commits_and_first_complete_line_does(monkeypatch, backend):
    s, r = make(decision=backend)
    req = s._snapshot("找一张水鸟照片", general=True)
    qwen = backend == "qwen"
    monkeypatch.setenv("RELAY_BASE_URL", "https://fake.invalid")
    monkeypatch.setenv("RELAY_API_KEY", "fake")
    closed = []
    def lines(chunk_size):
        yield from deltas(qwen, [f"{req.serial} web_", 'search {"query":"水鸟"}', "\n"])
        pytest.fail("continued reading after complete instruction")
    def post(url, **kwargs):
        assert kwargs["stream"] is True and kwargs["json"]["stream"] is True
        return SimpleNamespace(status_code=200, headers={"Content-Type": "text/event-stream"},
                               iter_lines=lines, close=lambda: closed.append(True))
    monkeypatch.setattr("openskidive.providers.requests.post", post)
    brain = Vision(None, s.args)
    assert asyncio.run(brain.decide(req, None)) == Proposal("web_search", {"query": "水鸟"})
    assert closed == [True] and not r.events
    incomplete = SimpleNamespace(iter_lines=lambda **kw: deltas(qwen, ["42 open_site {"]))
    with pytest.raises(ValueError, match="partial_response"):
        stream_step(incomplete, qwen)
