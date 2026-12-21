"""Planner, actor and verifier integration. All desktop effects are intercepted."""
import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from openskidive import objectives, providers, tool_registry
from openskidive.intent_plan import inquiry
from openskidive.model_router import DecisionRouter
from openskidive.routing import Proposal
from openskidive.session import Environment
from test_live_voice import sample
from test_scheduler import running, until, bound, frame
from test_semantic_navigation import recording, say, actions


def plan(req, kind="lookup"):
    return dict(request_id=str(req.serial), kind=kind, target=req.query,
                outcome=req.query, done_when="detail" if kind == "lookup" else "results")


def recorded(*, end="detail", actor=None):
    s, r = recording([])
    r.environment = lambda w: Environment(w, w == 12, "https://example.org/view")
    r.visible_links = lambda w, **_: () if len(r.events) >= 2 else (
        bound(w, "Other link", 100, 400), bound(w, "Matching detail", 300, 500))
    def read():
        fr = frame(len(r.events)*45, r.window)
        fr.pixels.putpixel((15, 15), (255,)*3)
        return fr
    r.read = read
    r.plan = AsyncMock(side_effect=plan)
    r.decide = AsyncMock(return_value=actor or Proposal("follow_link", {"text": "Matching detail"}))
    r.verify_objective = AsyncMock(side_effect=lambda req: dict(
        request_id=str(req.serial), heading="Item title", state=end, evidence="Visible data in test frame"))
    return s, r


@pytest.mark.parametrize("text", ["搜索谷歌股票", "搜索谷歌的股票", "搜索星舟相机使用手册",
                                  "搜索星舟相机的使用手册", "Search for Vega owner's manual",
                                  "查询上海的天气", "Look up Luna prices", "打开浏览器搜索某公司的财报。"])
def test_one_plan_one_bound_selection_one_independent_verification(text):
    async def run():
        s, r = recorded()
        async with running(s):
            await say(s, text)
            assert s.current.status == "goal_reached", r.logs
            assert actions(r) == ["web_search", "click"]
            assert r.plan.await_count == r.decide.await_count == r.verify_objective.await_count == 1
            q = r.decide.await_args.args[0]
            check = r.verify_objective.await_args.args[0]
            assert q.objective.utterance == text and q.objective.scope == "lookup"
            assert q.objective.done_when == "detail" and q.objective.receipts[0][0] == "web_search"
            assert "web_search" not in tool_registry.offered(q, True)
            assert q.frame.at < r.events[-1][-1] < check.frame.at
            assert check.serial != q.serial and check.objective.receipts[-1][0] == "click"
            assert len([row for k, row in r.logs if k == "goal_verification" and row["confirmed"]]) == 1
            assert text not in repr(r.logs) and "Matching detail" not in repr(r.logs)
    asyncio.run(run())


def test_initial_search_is_not_blocked_by_slow_planning():
    async def run():
        s, r = recorded()
        release = asyncio.Event()
        async def late(req):
            await release.wait()
            return plan(req, "search")
        r.plan = late
        async with running(s):
            s.voice.final(sample(s), "搜索城市风光")
            await until(lambda: s.phase == "planning")
            assert actions(r) == ["web_search"] and not s.done.is_set()
            release.set()
            await until(s.done.is_set)
            assert s.current.status == "page_ready" and not r.decide.called and not r.verify_objective.called
    asyncio.run(run())


@pytest.mark.parametrize("phrase", ["搜索“星舟的相机”", "用谷歌搜索天气", "输入搜索谷歌股票", "向下滚动一格"])
def test_explicit_literals_and_local_controls_skip_planning(phrase):
    async def run():
        s, r = recorded()
        async with running(s):
            await say(s, phrase)
            assert not r.plan.called and not r.decide.called
            assert len(r.events) == 1
    asyncio.run(run())


@pytest.mark.parametrize("claim", ["unknown", "results", "state", "blank", "empty", "wrong_id", "action"])
def test_false_claims_cannot_finish_detail_request(claim):
    async def run():
        s, r = recorded(end=claim)
        if claim == "blank":
            r.read = lambda: frame(len(r.events)*45, r.window)
        if claim in ("empty", "wrong_id", "action"):
            def invalid(req):
                result = dict(request_id=str(req.serial), heading="Item title", state="detail", evidence="A phrase")
                if claim == "empty":
                    result["evidence"] = ""
                if claim == "wrong_id":
                    result["request_id"] = "0"
                if claim == "action":
                    result["name"] = "click"
                return result
            r.verify_objective = AsyncMock(side_effect=invalid)
        async with running(s):
            await say(s, "打开example.org找一条记录")
            assert actions(r) == ["open_site", "click"]
            assert s.current.status == "unverified_step", r.logs
            assert r.verify_objective.await_count == int(claim != "blank")
    asyncio.run(run())


def test_premature_done_reobserves_without_repeating_the_search():
    async def run():
        s, r = recorded()
        r.decide.side_effect = [Proposal("done", {}), Proposal("follow_link", {"text": "Matching detail"})]
        async with running(s):
            await say(s, "搜索新公司的财报")
            assert s.current.status == "goal_reached", r.logs
            assert actions(r) == ["web_search", "click"]
            assert r.decide.await_count == 2 and r.verify_objective.await_count == 1
            assert r.decide.await_args.args[0].previous_issue == "missing_detail"
    asyncio.run(run())


def test_bare_done_or_search_receipt_cannot_prove_a_detail():
    async def run():
        s, r = recording([Proposal("done", {})])
        async with running(s):
            await say(s, "搜索新公司的财报")
            assert not r.events and s.current.status == "unverified_step"
        s, r = recorded(actor=Proposal("done", {}))
        async with running(s):
            await say(s, "搜索新公司的财报")
            assert actions(r) == ["web_search"] and s.current.status == "unverified_step"
            assert not r.verify_objective.called
    asyncio.run(run())


@pytest.mark.parametrize("stage", ["plan", "decide", "verify_objective"])
def test_late_response_after_stop_never_advances_task(stage):
    async def run():
        s, r = recorded()
        arrived = asyncio.Event()
        async def late(req, *args):
            arrived.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                if stage == "plan":
                    return plan(req)
                if stage == "decide":
                    return Proposal("follow_link", {"text": "Matching detail"})
                return dict(request_id=str(req.serial), state="detail", evidence="Late result")
        setattr(r, stage, late)
        async with running(s):
            s.voice.final(sample(s), "搜索星舟相机手册")
            await asyncio.wait_for(arrived.wait(), 1)
            before = list(r.events)
            s.voice.final(sample(s), "停止")
            await until(lambda: not s.jobs)
            assert r.events == before and s.current.status == "stopped"
            assert not any(row["confirmed"] for k, row in r.logs if k == "goal_verification")
    asyncio.run(run())


@pytest.mark.parametrize("heading,phrase,expected", [
    ("Search results | Paper", "Abstract fragment", False),
    ("研究论文", "研究论文", False),
    ("论文页面", "摘要内容", True),
])
def test_heading_or_listing_cannot_substitute_for_body(heading, phrase, expected):
    obj = objectives.Objective("1", "找论文", "论文", "on_site", "detail")
    req = SimpleNamespace(objective=obj, serial=7)
    reply = dict(request_id="7", heading=heading, state="detail", evidence=phrase)
    assert objectives.verdict(req, reply) is expected


def test_local_body_must_confirm_and_exclude_link_only_evidence():
    assert objectives.matches_body("ABC 123", ["ABC", "123"], [])
    assert not objectives.matches_body("ABC 123", ["ABC", "123"], ["Buy ABC 123"])
    assert not objectives.matches_body("ABC 123", ["Different entity"], [])


def test_native_corroboration_vetoes_visual_success():
    async def run():
        s, r = recorded()
        r.confirm_detail = lambda w, evidence: False
        async with running(s):
            await say(s, "打开example.org找一条记录")
            assert s.current.status == "unverified_step" and r.verify_objective.called
    asyncio.run(run())


def test_duplicate_or_fabricated_link_rejected():
    choices = (bound(7, "Example One", 1, 2), bound(7, "Example One", 3, 4))
    for title in ("Example One", "https://example.org/", "Example", "Missing name", True):
        with pytest.raises(ValueError):
            objectives.select_link(choices, title)


@pytest.mark.parametrize("bad", [{"request_id":"77"}, {"kind":"click"}, {"target":"xyz"},
                                 {"done_when":"results"}, {"outcome":"invented"}, {"url":"x.com"}])
def test_planner_cannot_change_user_words_or_permissions(bad):
    s, _ = recording([])
    text = "搜索某物的价格"
    query, prefix = inquiry(text)
    q = replace(s._snapshot(text), query=query, prefix=prefix)
    with pytest.raises(ValueError):
        objectives.bind_plan(q, {**plan(q), **bad})


@pytest.mark.parametrize("mode", ["gpt", "qwen"])
def test_choice_prompt_one_encoding_and_capability_set(monkeypatch, mode):
    monkeypatch.setenv("RELAY_API_KEY", "offline")
    monkeypatch.setenv("RELAY_BASE_URL", "https://example.invalid")
    s, _ = recording([], decision=mode)
    v = providers.Vision(None, s.args)
    q = replace(s._snapshot("切换到日报", general=True),
                choices=(SimpleNamespace(label="Report", action="switch_tab"),))
    def mock(prompt, jpeg, *, stream):
        data = json.loads(prompt.split("Current request:\n")[-1])
        assert stream and jpeg is None
        assert 'Return {"name"' not in prompt and "17 scroll" not in prompt
        assert set(data["available_actions"]) == {"switch_tab", "stop", "clarify"}
        return dict(request_id=str(q.serial), name="scroll", args={"direction":"down", "steps":1})
    v._relay = mock
    with pytest.raises(ValueError, match="action_mismatch"):
        asyncio.run(v.decide(q, None))


def test_auto_uses_bounded_actor_and_separate_verifier(monkeypatch):
    monkeypatch.setenv("RELAY_API_KEY", "offline")
    monkeypatch.setenv("RELAY_BASE_URL", "https://example.invalid")
    async def run():
        s, r = recorded()
        s.args.decision = "auto"
        router = s.brain = DecisionRouter(None, s.args, r, s.retry_allowed)
        live = router.backends["gemini"]
        live.plan_goal, live.decide, live.verify_goal = r.plan, r.decide, r.verify_objective
        async with running(s):
            await say(s, "搜索某设备使用手册")
            assert s.current.status == "goal_reached"
            assert [(row["stage"], row["provider"]) for k,row in r.logs if k=="model_route"] == [
                ("plan_goal","gemini"), ("decide","gemini"), ("verify_goal","gemini")]
        await router.close()
    asyncio.run(run())
