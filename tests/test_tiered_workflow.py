"""Reproduce the spoken three-paper request through the real scheduler with no I/O."""
import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from google import genai

from openskidive import objectives, workflow
from openskidive.metrics import clock
from openskidive.model_router import DecisionRouter
from openskidive.routing import Proposal
from openskidive.voice_race import Ballot, LANES
from test_live_voice import sample
from test_model_router import config, routes
from test_providers import call, sockets
from test_scheduler import running, until
from test_workflow import actions, research, rig, reply, say

GOAL = "帮我找三篇自然语言处理相关的论文"
QUERY = "自然语言处理相关的论文"


def auto(client=None):
    s, r = rig(decision="auto", session_policy="active", timeout=10)
    s.brain = DecisionRouter(client, s.args, r, s.retry_allowed)
    return s, r, s.brain.backends["gemini"], s.brain.backends["gpt"]


def vote(s, text):
    p = sample(s)
    p.ended.set()
    p.sent = p.endpoint = clock()
    ballot = Ballot(s.voice, p, LANES)
    ballot.cutoffs[LANES[0]] = p.start
    for lane in LANES:
        ballot.update(lane, text, True, clock())
    decision = ballot.policy.decide(ballot.snapshot())
    assert decision.lane and not decision.requires_intent
    winner = ballot.by_name[decision.lane]
    text, p.sent, p.final_at = ballot.finals[winner]
    s.voice.final(p, text, require_intent=decision.requires_intent)


@pytest.mark.parametrize("text,kind", [
    (GOAL, "search"), ("嗯，" + GOAL, "lookup"), ("麻烦" + GOAL + "，", "task"),
    ("我想找三篇，" + QUERY, "search"), ("帮我 找 3 篇 " + QUERY, "task"),
])
def test_vote_live_then_managed_research(sockets, text, kind):
    async def run():
        async with genai.Client(api_key="offline").aio as client:
            s, r, _, gpt = auto(client)
            steps = []

            async def actor(req, mark):
                steps.append(req)
                if len(steps) == 1 and kind == "task":
                    return reply(req, "web_search", {"query": "自然语言处理相关 论文"})
                if req.work.done == 1 and not req.work.retries:
                    return reply(req, "follow_link", {"text": "No such title"})
                return research(req)

            gpt.decide = actor
            try:
                async with running(s):
                    vote(s, text)
                    await until(lambda: sockets and len(sockets[0].sent) >= 4)
                    wire, = sockets
                    turns = [v.get("realtimeInput", v.get("realtime_input", {})) for v in wire.sent[1:]]
                    assert not any("video" in turn or "audio" in turn for turn in turns)
                    payload, = [json.loads(turn["text"]) for turn in turns if "text" in turn]
                    assert payload == dict(request_id=str(s.pending.serial), utterance=text, query=QUERY)
                    end = dict(search="results", lookup="detail", task="state")[kind]
                    wire.put(call("plan_goal", payload["request_id"], kind=kind,
                                  target="" if kind == "task" else QUERY,
                                  outcome=text if kind == "task" else QUERY, done_when=end))
                    async with asyncio.timeout(5):
                        while not s.done.is_set():
                            await asyncio.sleep(.005)
                    assert s.current.status == "goal_reached", r.logs[-8:]
                    assert routes(r) == [("gemini", "task_intake")] + [
                        ("gpt", "task_manager")] * (10 + int(kind == "task"))
                    assert all(q.work.goal == text and q.work.count == 3 for q in steps)
                    assert sum(q.work.issue == "label_not_found" for q in steps) == 1
                    assert actions(r) == ["web_search", "click"] * 3
                    assert all(e[2]["query"] == QUERY for e in r.events[::2])
                    assert len(steps[-1].work.identities) == 3
                    assert len(r.answers()) == 1 and "[3] Test article 3" in r.answers()[0]
                    assert r.progress()[-1]["completed"] == 5
                    assert QUERY not in repr(r.logs)
            finally:
                await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("kind", ["ignore", "clarify", "timeout", "invalid"])
def test_intake_refusal_and_unavailable_provider(kind):
    async def run():
        s, r, live, gpt = auto()
        async def intent(q):
            if kind == "timeout":
                raise TimeoutError
            if kind == "invalid":
                return dict(request_id=str(q.serial), kind="search", target="广告",
                            outcome=QUERY, done_when="results")
            return dict(request_id=str(q.serial), kind=kind, target="", outcome="", done_when="none")
        live.plan_goal = intent
        gpt.decide = r.decide
        try:
            async with running(s):
                status = await say(s, GOAL)
                if kind in ("ignore", "clarify"):
                    assert status == "stopped" and not r.events
                    assert routes(r) == [("gemini", "task_intake")]
                else:
                    assert status == "goal_reached", r.logs[-8:]
                    assert routes(r) == [("gemini", "task_intake")] + [("gpt", "task_manager")] * 10
                    assert r.requests[0].work.query == QUERY
                    assert not r.requests[0].work.retries and not r.requests[0].work.receipts
                    assert actions(r) == ["web_search", "click"] * 3
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_unclassified_goal_delegates_to_persistent_manager():
    async def run():
        s, r, live, gpt = auto()
        goal = "任务模式 搜索人工智能"
        read = r.read
        def visible():
            frame = read()
            frame.pixels.paste("white", (12, 12, 90, 28))
            return frame
        r.read = visible
        live.decide = AsyncMock(return_value=Proposal("request_planning", {}))
        live.verify_goal = AsyncMock(side_effect=lambda req: dict(request_id=str(req.serial),
            heading="Results", state="state", evidence="Artificial Intelligence"))
        seen = []
        async def actor(q, mark):
            seen.append(q)
            if q.work.receipts:
                return reply(q, "done", advance=True)
            return reply(q, "web_search", {"query": "人工智能"}, plan=("搜索", "核实"))
        gpt.decide = actor
        try:
            async with running(s):
                assert await say(s, goal) == "goal_reached", r.logs[-10:]
                assert actions(r) == ["web_search"]
                assert routes(r) == [("gemini", "interactive"), ("gpt", "task_manager"),
                                     ("gpt", "task_manager"), ("gemini", "evidence")]
                assert [q.work.receipts for q in seen] == [0, 1]
                assert seen[0].work.goal == seen[1].work.goal == goal
                assert seen[0].frame.at < seen[1].frame.at
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("text", ["不要" + GOAL, "输入" + GOAL, "找三篇本地的论文",
                                  "点击三篇论文", "找三篇我的论文", "找三篇关于密码的论文"])
def test_plan_cannot_grant_a_public_search(text):
    s, _ = rig()
    req = s._snapshot(text)
    with pytest.raises(ValueError, match="invalid_contract"):
        objectives.bind_plan(req, dict(request_id=str(req.serial), kind="search", target="论文",
                                     outcome="论文", done_when="results"))


@pytest.mark.parametrize("http,detail,code", [
    (403, "用户额度不足，剩余额度 private-account-data", "relay_quota"),
    (403, "access denied", "relay_access"),
    (429, "too many requests", "relay_rate"),
    (503, "upstream unavailable", "relay_error"),
])
def test_failure_after_search_is_visible_and_never_replayed(monkeypatch, http, detail, code):
    from types import SimpleNamespace
    from openskidive.launcher import RESULTS
    from openskidive.overlay import progress_lines
    calls = []

    def fail(url, **kw):
        calls.append(url)
        return SimpleNamespace(status_code=http, json=lambda: dict(
            error=dict(type="dmx_api_error", message=detail)))

    monkeypatch.setattr("openskidive.providers.requests.post", fail)

    async def run():
        s, r, live, _ = auto()
        async def intake(q):
            return dict(request_id=str(q.serial), kind="search", target=q.query,
                        outcome=q.query, done_when="results")
        live.plan_goal = intake
        try:
            async with running(s):
                assert await say(s, GOAL) == code, r.logs[-8:]
                assert len(calls) == 1 and actions(r) == ["web_search"] and not r.answers()
                assert routes(r) == [("gemini", "task_intake"), ("gpt", "task_manager")]
                initial, *_, end = r.progress()
                assert (initial["provider"], end["provider"]) == ("gemini", "gpt")
                assert end["stage"] == "blocked" and end["reason"] == code
                assert (end["completed"], end["total"], end["revisions"]) == (1, 5, 0)
                assert progress_lines(end)[2] == RESULTS[code]
                assert "private-account-data" not in repr(r.logs)
                assert any(v["reason"] == code for k, v in r.logs if k == "provider_error")
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("kind", ["task", "lookup", "search"])
def test_disputed_voice_keeps_verified_count_without_repeating_live(kind):
    async def run():
        s, r, live, gpt = auto()
        async def review(q):
            assert q.query == QUERY
            phrase = "自然语言处理相关 论文" if kind == "search" else QUERY
            return dict(request_id=str(q.serial), kind=kind, target="" if kind == "task" else phrase,
                        outcome=phrase, done_when={"task": "state", "search": "results", "lookup": "detail"}[kind])
        live.plan_goal = review
        gpt.decide = r.decide
        try:
            async with running(s):
                s.voice.final(sample(s), "搜索三篇" + QUERY, require_intent=True)
                async with asyncio.timeout(4):
                    while s.voice.pending or (s.current and not s.done.is_set()):
                        await asyncio.sleep(.005)
                assert s.current and s.current.status == "goal_reached", r.logs[-6:]
                assert routes(r) == [("gemini", "semantic")] + [("gpt", "task_manager")] * 10
                assert actions(r) == ["web_search", "click"] * 3 and r.progress()[-1]["completed"] == 5
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("change", ["local", "global", "focus", "invalid"])
def test_text_review_distinguishes_local_repaint_and_stale_or_invalid_plan(change):
    async def run():
        s, r, live, gpt = auto()
        read = r.read
        changed = False
        def screen():
            fr = read()
            if changed and change in ("local", "global"):
                box = (92, 3, 125, 23) if change == "local" else (0, 0, 192, 120)
                fr.pixels.paste("white", box)
            return fr
        r.read = screen
        async def review(q):
            nonlocal changed
            changed = True
            if change == "focus":
                r.window = 88
            if change == "invalid":
                return {"request_id": "wrong"}
            return dict(request_id=str(q.serial), kind="ignore", target="", outcome="", done_when="none")
        live.plan_goal = gpt.plan_goal = review
        try:
            async with running(s):
                s.voice.final(sample(s), "我想打开知乎")
                await until(lambda: not s.voice.pending)
                errors = [v["reason"] for k, v in r.logs if k == "provider_error"]
                if change == "local":
                    assert not errors
                elif change == "invalid":
                    assert errors == ["invalid_contract"]
                else:
                    assert errors == ["stale_request"]
                assert not r.events
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_stop_during_intake_discards_late_handoff():
    async def run():
        s, r, live, gpt = auto()
        started = asyncio.Event()
        async def intake(q):
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                return dict(request_id=str(q.serial), kind="task", target="", outcome=q.goal, done_when="state")
        live.plan_goal = intake
        gpt.decide = AsyncMock(side_effect=AssertionError("cancelled delegation"))
        try:
            async with running(s):
                vote(s, GOAL)
                await asyncio.wait_for(started.wait(), 1)
                s.cancel("stopped")
                await until(lambda: not s.jobs)
                assert not r.events and not r.answers() and s.work is None
                assert routes(r) == [("gemini", "task_intake")]
                gpt.decide.assert_not_called()
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_article_rejects_repeated_search_then_reads_without_an_extra_click():
    def actor(q):
        if q.work.opened and not q.work.retries:
            offered = q.work.actions(q, True)
            assert "record_source" in offered and "web_search" not in offered
            prompt = workflow.instructions(q.work, offered)
            assert "Article phase" in prompt and "Search phase" not in prompt
            return reply(q, "web_search", {"query": q.work.query})
        if q.work.issue:
            assert q.work.issue == "invalid_proposal" and q.work.opened == "Test article 1"
        return research(q)

    async def run():
        s, r = rig(actor)
        async with running(s):
            assert await say(s, GOAL) == "goal_reached"
            assert actions(r) == ["web_search", "click"] * 3 and len(r.answers()) == 1
            assert sum(p["stage"] == "replanning" for p in r.progress()) == 1
    asyncio.run(run())


def test_skip_one_unusable_article_scroll_for_more_and_verify_three_distinct_sources():
    def actor(q):
        w = q.work
        if w.opened == "Test article 1":
            return reply(q, "skip_source", {"reason": "no_body"})
        if w.opened:
            return reply(q, "record_source", {"text": "Test method from " + w.opened})
        if w.synthesizing:
            return research(q)
        if "web_search" in w.actions(q, True):
            return reply(q, "web_search", {"query": w.query})
        if len(w.notes) == 2 and not q.link_points:
            return reply(q, "scroll", {"direction": "down", "steps": 1})
        return reply(q, "follow_link", {"text": "Test article " + str(w.attempts)})

    async def run():
        s, r = rig(actor, session_policy="active")
        visible = r.visible_links
        def links(window, **kw):
            if actions(r).count("web_search") == 4 and "scroll" not in actions(r):
                return ()
            return visible(window, **kw)
        r.visible_links = links
        async with running(s):
            assert await say(s, GOAL) == "goal_reached", r.logs[-8:]
            assert actions(r) == ["web_search", "click"] * 3 + ["web_search", "scroll", "click"]
            last = r.requests[-1].work
            assert last.avoided == ("Test article 1",) and len(last.notes) == 3
            assert [title for title, _ in last.notes] == [f"Test article {n}" for n in (2, 3, 4)]
            assert "Test article 1" not in r.answers()[0] and r.progress()[-1]["completed"] == 5
            assert [v["verified"] for k, v in r.logs if k == "source_skip_requested"] == [0]
    asyncio.run(run())


@pytest.mark.parametrize("args", [{}, {"reason": "anything"}, {"reason": "blocked", "query": "other"}])
def test_skip_cannot_change_a_query_or_supply_arbitrary_data(args):
    def actor(q):
        if q.work.opened:
            return reply(q, "skip_source", args)
        return research(q)

    async def run():
        s, r = rig(actor)
        async with running(s):
            assert await say(s, GOAL) == "invalid_proposal"
            assert actions(r) == ["web_search", "click"] and not r.answers()
    asyncio.run(run())
