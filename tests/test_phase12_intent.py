"""Cross-boundary tests for the active Windows Phase 1+2 path, with no live input."""
import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from docx import Document

from openskidive import workflow, routing
from test_model_router import config
from test_tiered_workflow import auto
from openskidive.audio import Chunk, SILENCE
from openskidive.metrics import clock
from openskidive.voice_race import Ballot, LANES
from test_scheduler import make, running
from test_workflow import GOAL, research, reply, rig, say


def speaking():
    s, r = make(scheduler=True, asr_lanes=4, precompute=False)
    s.voice.vad.detector = SimpleNamespace(is_speech=lambda pcm, rate: pcm != SILENCE)
    t = clock() - 1
    def push(n, data=SILENCE):
        nonlocal t
        for _ in range(n):
            t += .02
            s.feed(Chunk(data, t))
    push(15, b"\x08\x03"*320)
    speech = s.voice.queue.get_nowait()
    return s.voice, speech, Ballot(s.voice, speech, LANES), push


@pytest.mark.parametrize("gap", [140, 240, 380, 500, 600, 800])
def test_stop_rearms_on_acoustic_gap(gap):
    voice, old, ballot, push = speaking()
    push(5)
    ballot.update(LANES[3], "停止", False, None)
    assert old.stopped and old.discarded
    push(gap//20-5)
    push(19, b"\x08\x04"*320)
    push(60)
    new = voice.queue.get_nowait()
    assert new is not old and new.ended.is_set() and voice.pending == {new}
    assert not any(c.pcm == b"\x08\x03"*320 for c in new.review_audio)


@pytest.mark.parametrize("command", ["下一页", "向下滚动一格"])
def test_quick_endpoint_reversible_before_commit(command):
    voice, speech, ballot, push = speaking()
    for lane in LANES[:2]:
        ballot.update(lane, command, True, clock())
    assert speech.short_endpoint and voice.vad.silence == 10
    push(3)
    push(1, b"\x08\x04"*320)
    assert not speech.short_endpoint and voice.vad.silence >= 30
    ballot.update(LANES[2], "下一页然后", False, clock())
    assert not speech.short_endpoint and not speech.ended.is_set()


def test_single_resolution_and_revision(monkeypatch):
    spy = Mock(wraps=routing._parse)
    analyze = Mock(wraps=workflow.discovery)
    monkeypatch.setattr(routing, "_parse", spy)
    monkeypatch.setattr(workflow, "discovery", analyze)
    async def run():
        s, r = rig()
        async with running(s):
            assert await say(s) == "goal_reached"
        assert sum(c.args[0].text == GOAL for c in spy.call_args_list) == 1
        assert sum(c.args[0] == GOAL for c in analyze.call_args_list) == 1
        assert s.resolved is None
    asyncio.run(run())
    _, speech, _, _ = speaking()
    assert speech.resolve("创建一份周报").draft.weekly
    assert not speech.resolve("创建一份日报").draft.weekly


def test_research_constraints():
    for text in ("查找 CVPR 2026 上关于多模态 Agent 的三篇论文", "找三篇 2026 年的论文，只看 CVPR，对比它们的方法"):
        brief = workflow.discovery(text)
        assert brief.count == 3 and brief.venue == "CVPR" and brief.year == "2026"
        assert "CVPR" in brief.query and brief.query in text
    assert workflow.discovery("帮我找三篇关于语音识别的论文，整理成一份 Word 报告").delivery == "docx"


@pytest.mark.parametrize("opened,expected", [(True, "goal_reached"), (False, "copy_saved")])
def test_report_requires_valid_word_receipt(tmp_path, opened, expected):
    async def run():
        s, r = rig(notes_dir=tmp_path)
        async def open_doc(turn, path, current):
            assert current() and path.is_file()
            return "document_ready" if opened else "open_failed"
        r.open_document = open_doc
        async with running(s):
            assert await say(s, GOAL+"，并整理成一份 Word 报告") == expected, r.logs[-5:]
        assert len(list(tmp_path.glob("*.docx"))) == 1
        paragraphs = [p.text for p in Document(s.document).paragraphs]
        assert any("对比" in p for p in paragraphs)
        assert all(f"Test method from article {n}" in paragraphs for n in (1, 2, 3))
        assert r.progress()[-1]["total"] == 6
        assert (r.progress()[-1]["stage"] == "complete") == opened
    asyncio.run(run())


def test_placeholder_or_unsupported_artifact_never_completes():
    def actor(q):
        if q.work.synthesizing:
            return reply(q, "report", {"text": "这三篇文章的结果需要我们继续仔细阅读。[1] [2] [3]"})
        return research(q)
    async def run():
        s, r = rig(actor)
        async with running(s):
            assert await say(s) == "missing_evidence"
        s, r = rig()
        async with running(s):
            assert await say(s, "找两篇语音识别论文，对比方法，并做成一份 PPT") == "unsupported_delivery"
            assert not r.events
    asyncio.run(run())


@pytest.mark.parametrize("failure", [False, True])
def test_auto_navigation_reuses_original_query_and_binds_numbers(failure):
    async def run():
        s, r, live, gpt = auto()
        s.brain.fast_research = True
        live_calls, managed = [], []
        async def intake(q):
            return dict(request_id=str(q.serial), kind="search", target=q.query,
                        outcome=q.query, done_when="results")
        async def choose(prepare, prompt, jpeg, serial, **kw):
            assert jpeg and not prepare and "example.org/doc" not in prompt
            assert set(kw["allowed"]) == {"click_target", "scroll", "stop"}
            index = len(live_calls)
            live_calls.append(serial)
            return dict(request_id=serial, name="click_target", args={"index": -1 if failure else index})
        async def manager(q, mark):
            answer = research(q)
            managed.append(answer.name)
            return answer
        live.plan_goal, live._live, gpt.decide = intake, choose, manager
        try:
            async with running(s):
                assert await say(s) == "goal_reached", r.logs[-8:]
                assert len(live_calls) == 3
                assert managed.count("follow_link") == (3 if failure else 0)
                assert managed.count("record_source") == 3 and managed[-1] == "report"
                assert not managed.count("web_search")
                assert [e[2]["x"] for e in r.events if e[1] == "click"] == [130, 260, 390]
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_period_majority_preserves_a_complete_original():
    from test_command_consensus import ballot_for
    texts = ("创建一份研发日报", "帮我创建一份研发日报", "写一份研发日报", "新建研发周报")
    _, _, b = ballot_for(*texts)
    b.speech.ended.set()
    decision = b.policy.decide(b.snapshot())
    assert decision.rule == "operand_majority" and decision.action == "accept"
    assert b.finals[b.choose()][0] in texts[:3]


def test_pool_renews_an_idle_profile_without_blocking_foreground():
    from contextlib import asynccontextmanager
    from openskidive.live_decision import LivePool
    from test_scheduler import until
    async def run():
        @asynccontextmanager
        async def open_lane(key):
            yield object()
        key = ("propose", ("move", "stop"), False)
        pool = LivePool(open_lane)
        try:
            pool.maintain([key])
            await until(lambda: key in pool.idle)
            old = pool.idle[key]
            old.last_used -= 80
            pool.refresh()
            assert pool.idle[key] is old
            await until(lambda: pool.idle.get(key) is not old)
            lane = await pool.take(key)
            assert lane.source == "warm"
            pool.retire(lane)
        finally:
            await pool.close()
        assert not pool.work.tasks and not pool.opening and not pool.refreshing
    asyncio.run(run())


@pytest.mark.parametrize("text,short", [("向下滚动一格", True), ("打开 Word 文档输入00123", False),
                                      ("创建一份研发日报", False), ("下一页然后", False)])
def test_two_finals_only_shorten_complete_navigation(text, short):
    voice, speech, ballot, push = speaking()
    push(11)
    for lane in LANES[:2]:
        ballot.update(lane, text, True, clock())
    push(1)
    assert speech.ended.is_set() == short


def test_constraints_reach_local_evidence_check():
    async def run():
        s, r = rig()
        checks = []
        def check(window, quote, *, constraints):
            checks.append(constraints)
            return False
        r.confirm_detail = check
        async with running(s):
            assert await say(s, "找三篇 2026 年的论文，只看 CVPR，对比它们的方法") == "missing_evidence"
        assert checks and all(c == ("CVPR", "2026") for c in checks)
        assert not r.answers()
    asyncio.run(run())
