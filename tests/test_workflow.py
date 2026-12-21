"""Replay the actual voice, scheduler, model contract, evidence and Studio paths."""
import asyncio
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from openskidive import workflow
from openskidive.model_router import DecisionRouter
from openskidive.routing import Proposal, parse_commands
from openskidive.scheduler import Request
from openskidive.session import Environment
from test_live_voice import sample
from test_scheduler import bound, frame, running, until
from test_semantic_navigation import recording, actions

GOAL = "帮我找三篇关于语音识别的论文，对比它们的方法"
BRIEF = workflow.discovery(GOAL)
TASK = "任务模式 搜索人工智能，然后核对结果"
PLAN = ("检索人工智能", "核对结果")


@pytest.mark.parametrize("text", ["这是常识，别打开", "帮我评分，别搜索", "语音识别，别找论文"])
def test_negation_after_punctuation_remains_blocked(text):
    with pytest.raises(ValueError, match="ambiguous_or_blocked"):
        parse_commands(text)


def reply(req, name, args=None, *, plan=None, advance=False):
    return workflow.bind(req, dict(request_id=str(req.serial), name=name, args=args or {},
                                   plan=list(plan or req.work.plan), advance=advance), True)


def research(req):
    work = req.work
    n = len(work.notes)
    if n == work.count:
        methods = ("局部卷积", "全局注意力", "时序建模", "特征融合", "对比学习")
        return reply(req, "report", {"text": "对比方法，" + "，".join(
            f"方法{i}侧重{methods[i-1]} [{i}]" for i in range(1, n+1))})
    if work.opened:
        return reply(req, "record_source", {"text": "Test method from article " + str(n+1)})
    if "web_search" in work.actions(req, True):
        return reply(req, "web_search", {"query": work.query})
    return reply(req, "follow_link", {"text": "Test article " + str(n+1)})


def rig(actor=research, **options):
    events = []
    s, r = recording([], speech_event=lambda k, v: events.append((k, v)), **options)
    r.can_manage = True
    r.environment = lambda w: Environment(w, w == 12, f"https://example.org/doc{len(r.events)}" if w == 12 else "")
    r.visible_links = lambda w, **kw: tuple(bound(w, f"Test article {i}", i*130, 300) for i in range(1, 6))
    r.confirm_detail = lambda w, q: w == 12 and q.startswith("Test method")

    async def decide(req, mark):
        r.requests.append(req)
        return actor(req)
    r.decide = decide
    r.progress = lambda: [v for k, v in events if k == "task_progress"]
    r.answers = lambda: [v for k, v in events if k == "answer"]
    return s, r


async def say(s, text=GOAL):
    s.voice.final(sample(s), text)
    async with asyncio.timeout(5):
        while not s.current or not s.done.is_set():
            await asyncio.sleep(.005)
    return s.current.status


def test_plain_topic_avoids_actor_and_keeps_query():
    async def run():
        s, r = rig()
        async with running(s):
            assert await say(s, "帮我找自然语言处理的论文") == "page_ready"
            assert actions(r) == ["web_search"] and r.events[0][2]["query"] == "自然语言处理的论文"
            assert not r.requests and not r.progress()
    asyncio.run(run())


def test_return_to_original_search_engine_after_reading(monkeypatch):
    monkeypatch.setenv("OPENSKIDIVE_SEARCH_ENGINE", "bing")
    async def run():
        s, r = rig()
        r.window = 12
        r.environment = lambda w: Environment(w, True, "https://www.google.com/" if not r.events
            else f"https://example.org/doc{len(r.events)}", focused_role="searchbox")
        async with running(s):
            assert await say(s) == "goal_reached"
            routes = [e["engine"] for k, e in r.logs if k == "search_route"]
            assert routes == ["google"] * 3 and not s.workflow_engine
    asyncio.run(run())


@pytest.mark.parametrize("goal,n", [(GOAL, 3), ("帮我找一篇关于机器学习的论文", 1),
                                     ("找五篇机器人规划论文并比较", 5)])
def test_research_closed_loop(goal, n):
    async def run():
        s, r = rig()
        async with running(s):
            assert await say(s, goal) == "goal_reached"
            assert actions(r) == ["web_search", "click"] * n
            assert len(r.requests) == 3*n+1
            assert all(q.goal == goal and q.work.goal == goal for q in r.requests)
            assert all(q.frame.at > prev.frame.at for prev, q in zip(r.requests, r.requests[1:]))
            assert [r.events[2*i+1][2]["x"] for i in range(n)] == [130*(i+1) for i in range(n)]
            assert [p["completed"] for p in r.progress()] == sorted(p["completed"] for p in r.progress())
            assert set(p["completed"] for p in r.progress()) == set(range(n+3))
            assert r.progress()[-1]["stage"] == "complete" and s.work is None
            assert len(r.answers()) == 1 and f"[{n}] Test article {n}" in r.answers()[0]
            assert not any(t in repr(r.logs) for t in (goal, "Test article", "Test method", "example.org/doc"))
    asyncio.run(run())


@pytest.mark.parametrize("failure,reason", [
    ("body", "missing_evidence"), ("repeat", "duplicate_source"),
    ("link", "label_not_found"), ("early", "invalid_proposal"), ("wrong", "action_mismatch"),
    ("cite", "missing_evidence"), ("raw_click", "invalid_proposal")])
def test_fail_closed_and_retry_only_before_input(failure, reason):
    def actor(req):
        w = req.work
        if failure == "early":
            return reply(req, "report", {"text": "The answer is [1] [2] [3]"})
        if failure == "wrong":
            return reply(req, "web_search", {"query": "unrequested terms"})
        if failure == "link" and w.done:
            return reply(req, "follow_link", {"text": "unseen title"})
        if failure == "repeat" and len(w.notes) == 1 and "follow_link" in w.actions(req, True):
            return reply(req, "follow_link", {"text": "Test article 1"})
        if failure == "cite" and len(w.notes) == 3:
            return reply(req, "report", {"text": "Missing source [1] [2]"})
        if failure == "raw_click":
            return reply(req, "click", {"x": 400, "y": 500})
        return research(req)

    async def run():
        s, r = rig(actor)
        if failure == "body":
            r.confirm_detail = lambda *a: False
        async with running(s):
            assert await say(s) == reason
            assert all(a.startswith("未完成任务") for a in r.answers())
            assert r.progress()[-1]["stage"] == "blocked"
            assert r.progress()[-1]["revisions"] == 2
            assert actions(r).count("click") == {"body": 1, "repeat": 1, "cite": 3}.get(failure, 0)
    asyncio.run(run())


def test_rejected_candidate_gets_fresh_context_and_recovers():
    def actor(req):
        if req.intent == 2:
            return reply(req, "follow_link", {"text": "missing link"})
        if req.intent == 3:
            assert req.work.issue == "label_not_found" and req.work.done == 1
        return research(req)

    async def run():
        s, r = rig(actor)
        async with running(s):
            assert await say(s) == "goal_reached"
            assert actions(r) == ["web_search", "click"]*3
            assert sum(p["stage"] == "replanning" for p in r.progress()) == 1
    asyncio.run(run())


ONE = "帮我找一篇关于机器学习的论文"


def test_search_results_repaint_during_both_actor_requests():
    """Replay the 21:24 incident in causal order, using barriers instead of 11s sleeps."""
    async def run():
        s, r = rig(session_policy="active")
        read, original = r.read, r.decide
        first, retry, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        observed = []
        phase = 0

        def dynamic_results():
            fr = read()
            if len(r.events) == 1:
                if phase >= 2:
                    fr.pixels.paste("gray", (0, 0, 192, 120))
                if phase in (1, 3):
                    fr.pixels.paste("white", (160, 5, 183, 25))
            return fr

        async def slow_model(req, mark):
            if req.intent == 2:
                observed.append(req)
                if len(observed) == 1:
                    first.set()
                    try:
                        await release.wait()
                    except asyncio.CancelledError:
                        # Even a late answer from the cancelled actor cannot click.
                        return reply(req, "follow_link", {"text": "Test article 5"})
                retry.set()
                await release.wait()
            return await original(req, mark)

        r.read, r.decide = dynamic_results, slow_model
        async with running(s):
            s.voice.final(sample(s), GOAL)
            await until(first.is_set)
            phase = 1
            s.tick()
            phase = 2
            s.tick()
            await until(retry.is_set)
            phase = 3
            s.tick()
            assert actions(r) == ["web_search"] and s.work.done == 1
            release.set()
            async with asyncio.timeout(5):
                await s.done.wait()
            assert [(v["facts"]["reason"], v["applied"]) for k, v in r.logs if k == "scene_policy"] == [
                ("local", "recheck"), ("global", "observe"), ("local", "recheck")]
            assert len(observed) == 2 and observed[0].work == observed[1].work
            assert actions(r) == ["web_search", "click"] * 3
            assert [e[2]["x"] for e in r.events if e[1] == "click"] == [130, 260, 390]
            assert r.progress()[-1]["completed"] == 5 and s.current.status == "goal_reached"
    asyncio.run(run())


@pytest.mark.parametrize("stage", [1, 2, 3, 4])
def test_unrelated_repaint_while_managing_one_article(stage):
    async def run():
        s, r = rig(session_policy="active")
        read = r.read
        checks = []
        r.check_control = lambda w, target: checks.append((w, target.name))

        def repaint():
            fr = read()
            if len(r.requests) >= stage:
                # The title is at (25,36) in this 192x120 frame.
                fr.pixels.paste("white", (160, 5, 183, 25))
            return fr

        r.read = repaint
        async with running(s):
            assert await say(s, ONE) == "goal_reached"
            assert [q.intent for q in r.requests] == [1, 2, 3, 4]
            assert actions(r) == ["web_search", "click"]
            assert checks == [(12, "Test article 1")]
            assert r.progress()[-1]["completed"] == 3
            assert any(k == "scene_policy" and v["applied"] == "recheck" for k, v in r.logs)
    asyncio.run(run())


@pytest.mark.parametrize("global_change", [False, True])
def test_changed_link_or_full_repaint_reobserves_only_the_pending_step(global_change):
    async def run():
        s, r = rig(session_policy="active")
        read = r.read
        def repaint():
            fr = read()
            if len(r.requests) >= 2 and len(r.events) == 1:
                fr.pixels.paste("white", (0, 0, 192, 120) if global_change else (15, 26, 35, 46))
            return fr
        r.read = repaint
        r.visible_links = lambda w, **kw: (bound(w, "Test article 1", 650 if len(r.requests) >= 2 else 130, 300),)
        async with running(s):
            assert await say(s, ONE) == "goal_reached"
            assert actions(r) == ["web_search", "click"] and r.events[1][2]["x"] == 650
            assert [q.intent for q in r.requests] == [1, 2, 2, 3, 4]
            first, second = r.requests[1:3]
            assert first.work == second.work and first.work.done == 1
            assert first.serial != second.serial and first.frame.at < second.frame.at
            assert first.parent == second.parent and first.revision == second.revision
            assert sum(k == "observation_retry" for k, _ in r.logs) == 1
    asyncio.run(run())


@pytest.mark.parametrize("change", ["document", "window", "tab", "identity", "revision"])
def test_local_repaint_does_not_override_identity_checks(change):
    async def run():
        s, r = rig(session_policy="active")
        read, original = r.read, r.decide
        def repaint():
            fr = read()
            if len(r.requests) >= 2:
                fr.pixels.paste("white", (160, 5, 183, 25))
            return fr
        r.read = repaint
        async def decide(req, mark):
            result = await original(req, mark)
            if req.intent == 2:
                if change == "document":
                    r.environment = lambda w: Environment(w, True, "https://example.org/different")
                elif change == "window":
                    r.window = 88
                elif change == "tab":
                    assert req.context[3] == "original tab"
                    s.ui_state = (0, 0, 0, 0, "another tab", None)
                elif change == "revision":
                    s.session.timeline.revision += 1
            return result
        r.decide = decide
        if change == "tab":
            def read_with_tab():
                if r.window == 12 and len(r.requests) == 1:
                    s.ui_state = (0, 0, 0, 0, "original tab", None)
                return repaint()
            r.read = read_with_tab
        if change == "identity":
            def reject(*_):
                raise ValueError("target_changed")
            r.check_control = reject
        async with running(s):
            assert await say(s, ONE) in ("stale_scene", "lost_focus", "target_changed")
            assert actions(r) == ["web_search"] and not r.answers()
            assert r.progress()[-1]["completed"] == 1
    asyncio.run(run())


def test_change_between_admission_and_native_click_cannot_use_old_point():
    async def run():
        s, r = rig(session_policy="active")
        read = r.read
        checks = []
        def repaint():
            fr = read()
            if checks:
                fr.pixels.paste("white", (15, 26, 35, 46))
            return fr
        r.read = repaint
        r.check_control = lambda w, target: checks.append(target.name)
        async with running(s):
            assert await say(s, ONE) == "target_changed"
            assert checks == ["Test article 1"] and actions(r) == ["web_search"]
            assert r.progress()[-1]["completed"] == 1
    asyncio.run(run())


def test_unbound_coordinate_uses_new_observation_even_for_small_repaint():
    async def run():
        def choose(req):
            if req.work.receipts:
                return reply(req, "stop", advance=True)
            return reply(req, "click", {"x": 180 if len(r.requests) == 1 else 640, "y": 350},
                         plan=("选择视图", "核对内容"))
        s, r = rig(choose, session_policy="active")
        read = r.read
        def repaint():
            fr = read()
            if r.requests:
                fr.pixels.paste("white", (160, 5, 183, 25))
            return fr
        r.read = repaint
        async with running(s):
            assert await say(s, "任务模式 查看详情然后核对内容") == "stopped"
            assert [q.intent for q in r.requests] == [1, 1, 2]
            assert actions(r) == ["click"] and r.events[0][2]["x"] == 640
    asyncio.run(run())


@pytest.mark.parametrize("result", ["dispatched", "unverified_step"])
@pytest.mark.parametrize("policy", ["legacy", "active"])
def test_uncertain_click_never_replayed(result, policy):
    async def run():
        s, r = rig(session_policy=policy)
        r.result = result
        async with running(s):
            assert await say(s) == "unverified_step"
            assert actions(r) == ["web_search", "click"] and not r.answers()
    asyncio.run(run())


def test_changed_page_during_body_check():
    async def run():
        s, r = rig()
        def confirm(*_):
            r.environment = lambda w: Environment(w, True, "https://example.org/other")
            return True
        r.confirm_detail = confirm
        async with running(s):
            assert await say(s) == "target_changed"
            assert r.progress()[-1]["completed"] == 1 and not r.answers()
    asyncio.run(run())


def test_new_speech_discards_old_work():
    async def run():
        s, r = rig()
        started = asyncio.Event()
        old = r.decide
        async def late(req, mark):
            if req.intent == 2:
                started.set()
                await asyncio.Event().wait()
            return await old(req, mark)
        r.decide = late
        async with running(s):
            s.voice.final(sample(s), GOAL)
            await until(started.is_set)
            assert await say(s, "向下滚动一格") == "verified"
            assert actions(r) == ["web_search", "scroll"]
            assert r.progress()[-1]["stage"] == "interrupted" and not r.answers() and not s.work
    asyncio.run(run())


def test_preview_does_not_count_as_success():
    async def run():
        s, r = rig()
        r.enabled = False
        async with running(s):
            assert await say(s) == "preview"
            assert not r.events and not r.answers() and not r.progress()[-1]["completed"]
    asyncio.run(run())


def test_nonpaper_page_analysis_requires_visible_quote():
    def actor(req):
        if not req.work.notes:
            return reply(req, "record_source", {"text": "Test method A uses a small model."},
                         plan=["核对网页", "归纳结果"])
        return reply(req, "report", {"text": "方法 A 使用了更小的模型 [1]"}, advance=True)

    async def run():
        s, r = rig(actor)
        r.window = 12
        async with running(s):
            assert await say(s, "帮我分析这个页面然后汇总要点") == "goal_reached"
            assert not actions(r) and len(r.requests) == 2
            assert r.progress()[-1]["completed"] == 2 and "[1]" in r.answers()[0]
    asyncio.run(run())


@pytest.mark.parametrize("confirmed", [True, False])
def test_generic_uses_independent_verifier(confirmed):
    def actor(req):
        if req.work.receipts:
            return reply(req, "done", advance=True)
        return reply(req, "web_search", {"query": "人工智能"}, plan=PLAN)

    async def run():
        s, r = rig(actor)
        read = r.read
        def visible():
            fr = read()
            fr.pixels.putpixel((1, 1), (255,)*3)
            return fr
        r.read = visible
        r.verify_objective = AsyncMock(side_effect=lambda req: dict(request_id=str(req.serial),
            heading="Results", state="state" if confirmed else "unknown", evidence="Artificial Intelligence"))
        async with running(s):
            assert await say(s, TASK) == ("goal_reached" if confirmed else "unverified_step")
            assert r.verify_objective.await_count == 1
            assert r.progress()[-1]["completed"] == (2 if confirmed else 1)
            assert actions(r) == ["web_search"]
    asyncio.run(run())


def test_cannot_invent_completed_steps_or_rewrite_verified_prefix():
    base = workflow.Run.start(TASK)
    request = Request(1, 1, 1, "1", 1, frame(), goal=TASK, general=True, work=base)
    with pytest.raises(ValueError, match="unverified_milestone"):
        reply(request, "done", plan=PLAN, advance=True)
    work = replace(base, plan=PLAN, done=1, receipts=1, checkpoint=1, issue="action_mismatch")
    req = replace(request, work=work)
    with pytest.raises(ValueError, match="invalid_contract"):
        reply(req, "stop", plan=["伪造历史", "调整剩余步骤"])
    revised = reply(req, "stop", plan=[PLAN[0], "调整剩余步骤"])
    assert revised.work.done == 1 and revised.work.plan[1] == "调整剩余步骤"


def test_identity_cannot_be_forged_by_tracking_parameter():
    first = replace(workflow.Run.start(GOAL, BRIEF), opened="Paper A")
    first = first.record("A distinctive first result", "https://example.org/paper?q=one")
    with pytest.raises(ValueError, match="duplicate_source"):
        replace(first, opened="Paper B").record("Another result", "https://example.org/paper?q=two#body")


@pytest.mark.parametrize("mode", ["auto", "gpt", "gemini", "qwen"])
def test_router_capability_and_protocol(monkeypatch, mode):
    monkeypatch.setenv("RELAY_BASE_URL", "https://relay.example.invalid/v1")
    monkeypatch.setenv("RELAY_API_KEY", "fake-only")
    async def run():
        s, r = rig(decision=mode)
        router = DecisionRouter(None, s.args, r, s.retry_allowed)
        try:
            assert router.can_manage == (mode in ("auto", "gpt"))
            if not router.can_manage:
                return
            req = Request(12, 1, 1, "1", 1, frame(), goal=GOAL, general=True,
                          work=replace(workflow.Run.start(GOAL, BRIEF), reviewed=True))
            def post(url, **kw):
                body = kw["json"]
                assert body["model"] == "gpt-6.1-terra" and not body.get("stream")
                input_data, = body["input"][0]["content"]
                prompt = input_data["text"]
                assert "record_source" in prompt and "Never output a batch" in prompt
                data = json.loads(prompt.split("Current request:\n")[-1])
                assert data["progress"]["required_sources"] == 3
                result = dict(name="web_search", args={"query": BRIEF.query},
                              request_id=data["request_id"], advance=False, plan=data["progress"]["plan"])
                return SimpleNamespace(status_code=200, json=lambda: dict(status="completed", output=[
                    dict(type="message", content=[dict(type="output_text", text=json.dumps(result))])]))
            monkeypatch.setattr("openskidive.providers.requests.post", post)
            assert (await router.decide(req, None)).name == "web_search"
            assert [v["reason"] for k, v in r.logs if k == "model_route"] == ["task_manager"]
        finally:
            await router.close()
    asyncio.run(run())


def test_ungrounded_first_candidate_cannot_cancel_valid_gpt(monkeypatch):
    monkeypatch.setenv("RELAY_BASE_URL", "https://relay.example.invalid/v1")
    monkeypatch.setenv("RELAY_API_KEY", "fake-only")
    async def run():
        s, r = rig(decision="auto")
        router = DecisionRouter(None, s.args, r, lambda _: True)
        req = Request(1, 1, 1, "t", 1, frame(), goal="帮我找语音识别的论文", general=True)
        router.backends["gemini"].decide = AsyncMock(return_value=Proposal("web_search", {"query": "无关关键词"}))
        valid = Proposal("web_search", {"query": "语音识别 论文"})
        router.backends["gpt"].decide = AsyncMock(return_value=valid)
        try:
            assert await router.decide(req, None) == valid
            assert router.backends["gpt"].decide.await_count == 1
            assert any(row["status"] == "ungrounded_candidate" for k, row in r.logs if k == "model_result")
        finally:
            await router.close()
    asyncio.run(run())


def test_mixed_chain_keeps_first_clause_and_receipts():
    text = "帮我打开浏览器然后找到最新发布的版本"
    def actor(req):
        assert req.work.goal == text and req.goal == text
        if not req.work.receipts:
            return reply(req, "open_application", {"name": "browser"}, plan=["打开浏览器", "查找最新发布"])
        assert req.history[-1][-1] == "app_ready" and req.frame.window == 12
        return reply(req, "stop", advance=True)

    async def run():
        s, r = rig(actor)
        async with running(s):
            assert await say(s, text) == "stopped"
            assert actions(r) == ["open_application"]
            assert r.progress()[-1]["completed"] == 1
    asyncio.run(run())


def test_summary_payload_excludes_desktop_and_past_input(monkeypatch):
    from openskidive.providers import Vision
    monkeypatch.setenv("RELAY_BASE_URL", "https://relay.example.invalid/v1")
    monkeypatch.setenv("RELAY_API_KEY", "fake-only")
    async def run():
        work = workflow.Run.start(GOAL, BRIEF).receipt("web_search", "page_ready")
        for i in range(3):
            work = work.receipt("click", "verified", f"Article {i}").record(
                f"Test method in article {i}", f"https://example.org/doc{i}")
        req = Request(1, 1, 1, "1", 1, frame(), goal=GOAL, general=True, work=work,
                      history=("private history",))
        vision = Vision(None, SimpleNamespace(decision="gpt", allow_click=True, timeout=1))
        def summarize(prompt, jpeg, system, **kw):
            assert jpeg is None and "private history" not in prompt and "example.org/doc" not in prompt
            assert system == workflow.SYNTHESIS and "Test method in article 2" in prompt
            return dict(request_id="1", plan=list(work.plan), advance=False, name="report",
                        args={"text": "局部卷积更关注邻域 [1]\n而注意力考虑全局 [2]，递归方法保留历史 [3]"})
        monkeypatch.setattr(vision, "_relay", summarize)
        try:
            assert (await vision.decide(req, None)).name == "report"
        finally:
            await vision.close()
    asyncio.run(run())


def test_progress_panel_and_overlay_render_without_showing_windows():
    import tkinter as tk
    from openskidive import launcher, overlay
    root = tk.Tk()
    root.withdraw()
    try:
        panel = object.__new__(launcher.Panel)
        panel.ui = SimpleNamespace(px=round)
        panel.root, panel.task_card, panel.progress = root, tk.Canvas(root), None
        notes = []
        panel.note = notes.append
        base = overlay.caption(1, True, "Working", GOAL, 0)
        for stage in ("planning", "running", "replanning", "blocked", "interrupted", "complete"):
            p = workflow.Run.start(GOAL, BRIEF).progress(stage, "missing_evidence" if stage=="replanning" else "")
            panel.show_progress(p)
            root.update_idletasks()
            x0, y0, x1, y1 = panel.task_card.bbox("all")
            assert 0 <= x0 < x1 <= 424 and 0 <= y0 < y1 <= 118
            image = overlay.caption(1, True, "Working", GOAL, 0, progress=p)
            assert image.height > base.height and image.width == base.width
        assert any("5/5" in n for n in notes) and any("阅读并核对第 3 篇" in n for n in notes)
        panel.show_progress(None)
        assert not panel.task_card.find_all()
    finally:
        root.destroy()


@pytest.mark.parametrize("mode", ["auto", "gpt"])
def test_http_protocol_through_all_ten_decisions(monkeypatch, mode):
    """Simulate Live delegation, the HTTP boundary and device, including marked links."""
    monkeypatch.setenv("RELAY_BASE_URL", "https://relay.example.invalid/v1")
    monkeypatch.setenv("RELAY_API_KEY", "fake-only")
    calls = []

    def post(url, **kw):
        body = kw["json"]
        parts = body["input"][0]["content"]
        data = json.loads(parts[0]["text"].split("Current request:\n")[-1])
        assert body["store"] is False and not body.get("stream")
        if "sources" in data:
            assert len(parts) == 1 and len(data["sources"]) == 3
            plan = data["plan"]
            name, args = "report", {"text": "局部卷积侧重邻域 [1]，注意力关注全局 [2]，递归方法保留历史 [3]"}
        else:
            step = data["progress"]
            plan = step["plan"]
            n = len(step["sources"])
            if not calls:
                assert len(parts) == 1
            else:
                assert parts[1]["type"] == "input_image"
            if step["opened_title"]:
                name, args = "record_source", {"text": f"Test method for article {n+1}"}
            elif "web_search" in data["available_actions"]:
                name, args = "web_search", {"query": step["search_query"]}
            else:
                assert len(data["links"]) == 5
                name, args = "follow_link", {"text": f"Test article {n+1}"}
        assert name in data.get("available_actions", ["report"])
        calls.append(name)
        obj = dict(request_id=data["request_id"], name=name, args=args, plan=plan, advance=False)
        return SimpleNamespace(status_code=200, json=lambda: dict(status="completed", output=[
            dict(type="message", content=[dict(type="output_text", text=json.dumps(obj))])]))

    monkeypatch.setattr("openskidive.providers.requests.post", post)

    async def run():
        s, r = rig(decision=mode, session_policy="active")
        s.brain = DecisionRouter(None, s.args, r, s.retry_allowed)
        if mode == "auto":
            async def intake(q):
                assert q.goal == GOAL and q.query == BRIEF.query
                return dict(request_id=str(q.serial), kind="task", target="", outcome=q.goal, done_when="state")
            s.brain.backends["gemini"].plan_goal = intake
        try:
            async with running(s):
                assert await say(s) == "goal_reached", r.logs[-8:]
                assert actions(r) == ["web_search", "click"]*3
                assert calls == ["web_search", "follow_link", "record_source"]*3 + ["report"]
                assert r.rows[-1]["relay_requests"] == len(calls)
                assert r.rows[-1]["end_to_finish_ms"] is not None
                assert r.progress()[-1]["completed"] == 5
                assert [v["provider"] for k, v in r.logs if k == "model_route"] == (
                    (["gemini"] if mode == "auto" else []) + ["gpt"]*10)
        finally:
            await s.brain.close()
    asyncio.run(run())
