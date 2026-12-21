"""Synthetic frames, offline Gemini sockets and a fake HTTP relay. No real input."""
import asyncio
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from google import genai

from openskidive.model_router import DecisionRouter, complex_goal
from openskidive.routing import Proposal
from test_live_voice import sample
from test_providers import call, sockets
from test_scheduler import begin, frame, make, running, until


@pytest.fixture(autouse=True)
def config(monkeypatch):
    monkeypatch.delenv("MY_OWN_BASE_URL", raising=False)
    monkeypatch.delenv("MY_OWN_API_KEY", raising=False)
    monkeypatch.setenv("RELAY_BASE_URL", "https://relay.example.invalid/v1")
    monkeypatch.setenv("RELAY_API_KEY", "offline-fixture")
    monkeypatch.setattr("openskidive.providers.requests.post",
                        lambda *a, **kw: pytest.fail("unexpected relay request"))


def setup(mode="auto", client=None):
    s, r = make(scheduler=True, precompute=False, decision=mode)
    s.brain = DecisionRouter(client, s.args, r, s.retry_allowed)
    return s, r


def routes(r):
    return [(v["provider"], v["reason"]) for k, v in r.logs if k == "model_route"]


@pytest.mark.parametrize("text,expected", [
    ("点击对比分析按钮", False), ("移动到蓝色的按钮", False), ("Find the third paper", False),
    ("点击右上角的按钮", False), ("分析这份报告并整理成表格", True),
    ("帮我润色这份 Word 文档", True), ("任务模式 先查看报价然后筛选出最低的", True),
    ("Compare the methods in these papers", True), ("Summarize this document", True),
])
def test_route_on_goal_only(text, expected):
    s, _ = setup()
    req = replace(s._snapshot(text), history=(("翻译并总结",),))
    assert complex_goal(req) is expected


@pytest.mark.parametrize("suffix", ["", "/", "/v1", "/v1/"])
def test_studio_loads_own_gpt_pair_without_changing_qwen_or_live(monkeypatch, tmp_path, suffix):
    from openskidive import launcher, relay
    from openskidive.providers import Vision
    from types import SimpleNamespace
    path = tmp_path / "voice.env"
    path.write_text(f"MY_OWN_BASE_URL=https://personal.invalid{suffix}\nMY_OWN_API_KEY=own-test-key\n")
    for key in ("MY_OWN_API_KEY", "MY_OWN_BASE_URL"):
        monkeypatch.setenv(key, "isolated")
        monkeypatch.delenv(key)
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setenv("OPENSKIDIVE_ENV_FILE", str(path))
    launcher.load_config()
    s, r = setup()
    assert s.brain.primary == "gemini" and s.brain.can_manage
    gpt = s.brain.backends["gpt"]
    assert gpt.url == "https://personal.invalid/v1" and gpt.key == "own-test-key"
    assert relay.Relay().url == "https://personal.invalid/v1/responses"
    qwen = Vision(None, SimpleNamespace(decision="qwen"))
    assert qwen.url == "https://relay.example.invalid/v1" and qwen.key == "offline-fixture"
    assert "own-test-key" not in repr(r.logs)
    asyncio.run(s.brain.close())


@pytest.mark.parametrize("url,key", [
    ("https://personal.invalid", ""), ("", "own-test-key"),
    ("http://personal.invalid", "own-test-key"), ("https://user@personal.invalid", "own-test-key"),
])
def test_config_does_not_mix_providers_when_own_pair_incomplete(monkeypatch, url, key):
    monkeypatch.setenv("MY_OWN_BASE_URL", url)
    monkeypatch.setenv("MY_OWN_API_KEY", key)
    with pytest.raises(ValueError, match="MY_OWN"):
        setup("gpt")
    s, r = setup()
    assert not s.brain.hybrid and set(s.brain.backends) == {"gemini"}
    assert "own-test-key" not in repr(r.logs)
    asyncio.run(s.brain.close())


def test_local_input_bypasses_both_providers():
    async def run():
        s, r = setup()
        async with running(s):
            s.voice.final(sample(s), "向下滚动一格")
            await until(lambda: s.current is not None and s.done.is_set())
            assert [e[1] for e in r.events] == ["scroll"]
            assert not routes(r)
    asyncio.run(run())


def test_complex_task_intake_before_one_managed_terra_request(monkeypatch):
    sent = []
    def post(url, **kw):
        body = kw["json"]
        sent.append((url, body))
        request = json.loads(body["input"][0]["content"][0]["text"].split("Current request:\n")[-1])
        assert request["progress"]["completed"] == 0
        obj = dict(request_id=request["request_id"], name="stop", args={},
                   plan=["阅读原文", "润色文字"], advance=False)
        return SimpleNamespace(status_code=200, json=lambda: dict(status="completed", output=[
            dict(type="message", content=[dict(type="output_text", text=json.dumps(obj))])]))
    monkeypatch.setattr("openskidive.providers.requests.post", post)
    async def run():
        s, r = setup()
        r.read = lambda: frame()
        async def intake(q):
            return dict(request_id=str(q.serial), kind="task", target="", outcome=q.goal, done_when="state")
        s.brain.backends["gemini"].plan_goal = intake
        async with running(s):
            s.voice.final(sample(s), "帮我润色这份 Word 文档")
            await until(lambda: s.current is not None and s.done.is_set())
            assert routes(r) == [("gemini", "task_intake"), ("gpt", "task_manager")]
            assert not r.events and s.current.status == "stopped"
        assert len(sent) == 1
        url, body = sent[0]
        assert url == "https://relay.example.invalid/v1/responses"
        assert not body.get("stream") and body["model"] == "gpt-6.1-terra"
        assert body["reasoning"] == {"effort": "none", "summary": None}
        assert not body["store"]
        assert "润色" not in repr(r.logs) and "offline-fixture" not in repr(r.logs)
    asyncio.run(run())


@pytest.mark.parametrize("delegate", [True, False])
def test_gemini_sdk_delegation_has_one_execution_owner(sockets, delegate):
    async def run():
        async with genai.Client(api_key="offline").aio as client:
            s, r = setup(client=client)
            move = Proposal("move", {"x": 400, "y": 550})
            mock = s.brain.backends["gpt"].decide = AsyncMock(return_value=move)
            try:
                async with running(s):
                    s.voice.final(sample(s), "移动到蓝色的按钮")
                    await until(lambda: sockets and sockets[0].observations)
                    assert "request_planning" in str(sockets[0].sent[0])
                    key = s.pending.serial
                    sockets[0].put(call("propose", key, name="request_planning" if delegate else "move",
                                        args={} if delegate else move.args))
                    await until(s.done.is_set)
                    assert [e[1] for e in r.events] == ["move"]
                    assert mock.await_count == int(delegate)
                    assert routes(r) == [("gemini", "interactive")] + (
                        [("gpt", "fallback_planning")] if delegate else [])
            finally:
                await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("failure", ["timeout", "connection", "unexpected_proposal", "session_expired"])
def test_failed_gemini_reuses_same_ticket_on_gpt(failure):
    async def run():
        s, r = setup()
        async def fail(*args):
            if failure == "timeout":
                await asyncio.sleep(10)
            if failure == "connection":
                raise ConnectionResetError()
            raise ValueError(failure)
        s.brain.budget = .02
        first = s.brain.backends["gemini"].decide = AsyncMock(side_effect=fail)
        second = s.brain.backends["gpt"].decide = AsyncMock(return_value=Proposal("move", {"x": 400, "y": 550}))
        async with running(s):
            begin(s, "移动到蓝色的按钮")
            await until(s.done.is_set)
            assert first.await_args == second.await_args
            assert routes(r) == [("gemini", "interactive"), ("gpt", "fallback_"+failure)]
            assert len(r.events) == 1
    asyncio.run(run())


@pytest.mark.parametrize("reason", ["wrong_request", "cancelled_proposal", "invalid_arguments",
                                     "stop", "clarify", "ignore", "cancelled", "lost_focus", "changed"])
def test_no_fallback_on_cancellation_rejection_or_scene_change(reason):
    async def run():
        s, r = setup()
        begin(s)
        req = s.pending = s._snapshot("移动到蓝色的按钮")
        async def fail(*_):
            if reason == "cancelled":
                raise asyncio.CancelledError
            if reason == "lost_focus":
                r.window += 1
                raise ConnectionResetError()
            if reason == "changed":
                r.current = frame(255, r.window)
                raise ConnectionResetError()
            if reason in ("stop", "clarify", "ignore"):
                return Proposal(reason, {})
            raise ValueError(reason)
        s.brain.backends["gemini"].decide = fail
        if reason in ("stop", "clarify", "ignore"):
            assert await s.brain.decide(req, None) == Proposal(reason, {})
        else:
            with pytest.raises(asyncio.CancelledError if reason == "cancelled" else ValueError):
                await s.brain.decide(req, None)
        assert routes(r) == [("gemini", "interactive")]
    asyncio.run(run())


def test_precompute_uses_gemini_and_paper_text_uses_gpt():
    async def run():
        s, r = setup()
        gpt = s.brain.backends["gpt"]
        gpt.summarize = AsyncMock(return_value="summary")
        gpt.contribution = AsyncMock(return_value="contribution")
        s.brain.backends["gemini"].prepare = AsyncMock(return_value=[])
        assert await s.brain.prepare(s._snapshot()) == []
        assert await s.brain.summarize("title", "abstract", False) == "summary"
        assert await s.brain.contribution("title", "abstract") == "contribution"
        assert routes(r) == [("gemini", "background"), ("gpt", "content"), ("gpt", "content")]
    asyncio.run(run())


@pytest.mark.parametrize("mode", ["gemini", "gpt", "qwen"])
def test_pinned_mode_never_switches(mode):
    s, r = setup(mode)
    s.brain.backends[mode].decide = AsyncMock(side_effect=ConnectionResetError())
    with pytest.raises(ConnectionResetError):
        asyncio.run(s.brain.decide(s._snapshot("帮我润色文档"), None))
    assert routes(r) == [(mode, "manual")]


def test_missing_relay_downgrades_only_auto(monkeypatch):
    monkeypatch.delenv("RELAY_API_KEY")
    s, r = setup()
    assert not s.brain.hybrid and not s.brain.backends["gemini"].can_delegate
    assert r.logs[-1][0] == "model_unavailable"
    s.brain.backends["gemini"].decide = AsyncMock(return_value=Proposal("stop", {}))
    asyncio.run(s.brain.decide(s._snapshot("帮我润色文档"), None))
    assert routes(r) == [("gemini", "gemini_only")]
    with pytest.raises(ValueError):
        setup("gpt")


def test_unknown_uses_one_text_only_planner_no_proposal(monkeypatch):
    async def run():
        s, r = setup()
        gemini = s.brain.backends["gemini"]
        calls = []
        async def plan(prompt, system, name, schema, *, image=None):
            data = json.loads(prompt)
            assert name == "plan_goal" and image is None and set(data) == {"request_id", "utterance"}
            calls.append(data["utterance"])
            return dict(request_id=data["request_id"], kind="ignore",
                        target="", outcome="", done_when="none")
        monkeypatch.setattr(gemini, "_content_json", plan)
        async with running(s):
            s.voice.final(sample(s), "我想打开知乎")
            await until(lambda: not s.voice.pending)
            assert routes(r) == [("gemini", "semantic")] and calls == ["我想打开知乎"]
            assert not r.events
        await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("failure", ["invalid", "slow"])
def test_unknown_plan_can_recover_with_a_valid_text_only_reply(failure):
    async def run():
        s, r = setup()
        router = s.brain
        router.budget = .035
        router.retry_allowed = lambda req: True
        req = replace(s._snapshot("我想打开知乎"), fallback="unknown")
        async def first(q):
            if failure == "slow":
                await asyncio.sleep(10)
            return {"request_id": "wrong"}
        valid = dict(request_id=str(req.serial), kind="ignore", target="", outcome="", done_when="none")
        router.backends["gemini"].plan_goal = first
        router.backends["gpt"].plan_goal = AsyncMock(return_value=valid)
        async with asyncio.timeout(.5):
            assert await router.plan(req) == valid
        assert routes(r) == [("gemini", "semantic"), ("gpt", "semantic_backup")]
        assert not r.events
        await router.close()
    asyncio.run(run())


def test_stop_during_gpt_handoff_discards_delayed_action():
    async def run():
        s, r = setup()
        s.brain.backends["gemini"].decide = AsyncMock(side_effect=TimeoutError())
        waiting = asyncio.Event()
        async def late(*args):
            waiting.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                return Proposal("move", {"x": 200, "y": 300})
        s.brain.backends["gpt"].decide = late
        async with running(s):
            begin(s, "移动到蓝色的按钮")
            await asyncio.wait_for(waiting.wait(), 1)
            s.cancel("stopped")
            await until(lambda: not s.jobs)
            assert not r.events and s.commands.empty()
            assert routes(r) == [("gemini", "interactive"), ("gpt", "fallback_timeout")]
    asyncio.run(run())


def test_failed_gpt_never_recurses():
    async def run():
        s, r = setup()
        for backend in s.brain.backends.values():
            backend.decide = AsyncMock(side_effect=ConnectionResetError())
        async with running(s):
            begin(s, "移动到蓝色的按钮")
            await until(s.done.is_set)
            assert s.current.status == "model_error" and not r.events
            assert routes(r) == [("gemini", "interactive"), ("gpt", "fallback_connection")]
    asyncio.run(run())


@pytest.mark.parametrize("reason", ["verify_only", "ambiguous_target"])
def test_locked_checks_never_retry(reason):
    s, r = setup()
    req = replace(s._snapshot("比较一下"), fallback=reason)
    s.brain.backends["gemini"].decide = AsyncMock(side_effect=TimeoutError())
    with pytest.raises(TimeoutError):
        asyncio.run(s.brain.decide(req, None))
    assert routes(r) == [("gemini", "guarded")]


def test_auto_is_default_and_all_four_panel_modes_map_to_cli():
    import sys
    if sys.platform != "win32":
        pytest.skip("Windows launcher")
    from openskidive import __main__ as cli
    from openskidive.launcher import flags, MODELS
    assert cli.options(["run", "--scheduler"]).decision == "auto"
    assert [cli.options(flags(model=i)).decision for i in range(len(MODELS))] == [
        "auto", "gemini", "qwen", "gpt"]
