"""Generic browser goals with no network or native input."""
import asyncio
from types import SimpleNamespace

import pytest

from openskidive import tasks
from openskidive.intent_plan import Plan
from openskidive.model_router import complex_goal, DecisionRouter
from openskidive.routing import Proposal, parse_commands
from test_general_tasks import replay
from test_live_voice import sample
from test_scheduler import bound, running, until


def recording(replies, **options):
    s, r = replay(replies, **options)
    r.scopes = []

    def links(w, *, same_site):
        r.scopes.append(same_site)
        return bound(w, "Other", 100, 400), bound(w, "Private mock name", 300, 500)
    r.visible_links = links
    return s, r


def actions(r):
    return [e[1] for e in r.events]


async def say(s, text):
    s.voice.final(sample(s), text)
    await until(lambda: s.current is not None and s.done.is_set())


@pytest.mark.parametrize("text,site,objective", [
    ("打开 OpenReview 找一篇论文。", "openreview.net", "找一篇论文"),
    ("打开OpenReview，找一篇论文", "openreview.net", "找一篇论文"),
    ("Open OpenReview and find a paper", "openreview.net", "find a paper"),
    ("打开 GitHub 找一个项目", "github.com", "找一个项目"),
    ("打开 example.org 查找 2023 年的文章", "example.org", "查找 2023 年的文章"),
    ("Visit sample.org and find an item", "sample.org", "find an item"),
])
def test_named_site_is_not_a_keyword_search(text, site, objective):
    async def run():
        s, r = recording([Proposal("follow_link", {"text": "Private mock name"}), Proposal("done", {})])
        async with running(s):
            await say(s, text)
            assert s.current.status == "goal_reached"
            assert actions(r) == ["open_site", "click"]
            assert r.events[0][2]["site"] == "https://" + site + "/"
            assert r.events[1][2] == {"x": 300, "y": 500}
            assert r.scopes == [True, True]
            assert all(q.web_goal == "on_site" and q.goal == objective and
                       q.link_points == ((100, 400), (300, 500)) and complex_goal(q)
                       for q in r.requests)
            assert r.requests[0].frame.at > r.events[0][-1]
            assert r.requests[1].frame.at > r.events[1][-1]
            assert "Private mock name" not in repr(r.logs)
    asyncio.run(run())


def test_unlisted_site_cannot_swallow_the_second_verb():
    phrase = "打开 ArcadiaPortal 找一篇报告"
    assert not tasks.destination(phrase)
    assert tasks.interpreted(phrase, Proposal("intent", {"kind": "website"})) == "任务模式 " + phrase
    with pytest.raises(ValueError, match="action_mismatch"):
        tasks.grounded(SimpleNamespace(goal=phrase), "web_search", {"query": "ArcadiaPortal 找一篇报告"})


@pytest.mark.parametrize("text,query", [
    ("搜索谷歌的股票", "谷歌 股票"),
    ("搜索某公司的财报", "某公司 财报"),
    ("查询上海的天气", "上海的天气"),
    ("Look up Luna prices", "Luna prices"),
])
def test_search_results_are_an_intermediate_observation(text, query):
    async def run():
        s, r = recording([Proposal("web_search", {"query": query}),
                          Proposal("follow_link", {"text": "Private mock name"}), Proposal("done", {})])
        async with running(s):
            await say(s, text)
            assert s.current.status == "goal_reached"
            assert actions(r) == ["web_search", "click"]
            assert r.events[0][2] == {"query": query}
            assert r.scopes == [False, False]
            assert len(r.requests) == 3 and all(complex_goal(q) for q in r.requests)
            assert all(q.web_goal == "lookup" and q.goal == text for q in r.requests)
    asyncio.run(run())


@pytest.mark.parametrize("text", ["用谷歌搜索股票", "在本站搜索谷歌的股票", "搜索港股",
                                  "搜索“谷歌的股票”", "搜索股票的关键词", "输入搜索谷歌的股票"])
def test_scoped_quoted_and_literal_requests_do_not_become_navigation(text):
    p = parse_commands(text)
    assert not isinstance(p, Plan) or not p.web_goal


@pytest.mark.parametrize("proposal", [
    Proposal("click", {"x": 30, "y": 20}),
    Proposal("click_target", {"index": 0}),
    Proposal("follow_link", {"text": "Unknown item"}),
    Proposal("click_target", {"index": -1}),
    Proposal("click_target", {"index": 2}),
    Proposal("click_target", {"index": True}),
    Proposal("type_text", {"text": "fake"}),
    Proposal("open_site", {"site": "https://example.org/"}),
    Proposal("web_search", {"query": "找一篇论文"}),
])
def test_model_cannot_escape_bound_link_choices(proposal):
    async def run():
        s, r = recording([proposal])
        async with running(s):
            await say(s, "打开OpenReview找一篇论文")
            assert actions(r) == ["open_site"]
            assert s.current.status in ("action_mismatch", "model_error", "invalid_proposal")
    asyncio.run(run())


def test_a_search_cannot_copy_words_from_page_content():
    async def run():
        s, r = recording([Proposal("web_search", {"query": "Other words from pixels"})])
        async with running(s):
            await say(s, "搜索月亮的颜色")
            assert s.current.status == "action_mismatch" and not r.events
    asyncio.run(run())


def test_stop_cancels_link_selection_and_late_reply():
    async def run():
        s, r = recording([])
        seen = asyncio.Event()
        async def late(req, mark):
            seen.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                return Proposal("follow_link", {"text": "Other"})
        r.decide = late
        async with running(s):
            s.voice.final(sample(s), "打开example.org查找一条记录")
            await until(seen.is_set)
            s.voice.final(sample(s), "停止")
            await until(lambda: not s.jobs)
            assert actions(r) == ["open_site"] and s.current.status == "stopped"
    asyncio.run(run())


def test_manual_gpt_receives_only_scoped_web_actions(monkeypatch):
    monkeypatch.setenv("RELAY_BASE_URL", "https://offline.invalid/v1")
    monkeypatch.setenv("RELAY_API_KEY", "fixture")
    async def run():
        s, r = recording([], decision="gpt")
        s.brain = DecisionRouter(None, s.args, r, s.retry_allowed)
        calls = []
        def capture(prompt, jpeg, *, stream):
            import json
            data = json.loads(prompt.split("Current request:\n")[-1])
            calls.append(data)
            assert "follow_link" in data["available_actions"]
            assert "click" not in data["available_actions"]
            assert stream and jpeg and "Private mock name" not in prompt
            assert "example.org/" not in prompt
            assert data["links"][-1] == {"index": 1, "x": 300, "y": 500}
            return {"request_id": data["request_id"], "name": "stop", "args": {}}
        s.brain.backends["gpt"]._relay = capture
        async with running(s):
            await say(s, "打开 GitHub 找一个项目")
            assert s.current.status == "stopped" and len(calls) == 1
            assert [(r["provider"], r["reason"]) for k, r in r.logs if k == "model_route"] == [
                ("gpt", "manual")]
        await s.brain.close()
    asyncio.run(run())
