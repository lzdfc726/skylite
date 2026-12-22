"""Cross-version contracts. Simulated speech, private in-memory device, no network."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from openskidive import intake, launcher, workflow
from openskidive.__main__ import options
from openskidive.agent_browser import Article, article, ARXIV
from openskidive.agent_jobs import END, parse
from openskidive.intent import Intent
from openskidive.intent_plan import Plan, Step
from openskidive.metrics import clock
from openskidive.voice_race import Ballot, LANES
from test_live_voice import sample
from test_phase3 import GOAL, config, replace_services, setup
from test_scheduler import make, running, until


def test_skylite_entry_points(monkeypatch, capsys):
    import skylite
    from openskidive import __main__ as cli
    assert launcher.TITLE == "Skylite · Voice Studio"
    assert options(["run", "--auto"]).asr_lanes == 4
    assert options(["run", "--auto", "--no-background-tasks"]).background_tasks is False
    assert not options(["run", "--auto"]).execute
    assert options(["studio"]).command == "studio"
    with pytest.raises(SystemExit) as info:
        options(["run", "--help"])
    assert info.value.code == 0
    help_text = capsys.readouterr().out
    assert "skylite run" in help_text and "--auto" in help_text and "--unified" not in help_text
    opened = []
    monkeypatch.setattr(cli.sys, "argv", ["skylite", "studio"])
    monkeypatch.setattr(cli.sys, "platform", "win32")
    monkeypatch.setattr(launcher, "main", lambda: opened.append(True))
    monkeypatch.setattr(cli, "load_dotenv", lambda *_: None)
    assert skylite.main() == 0 and opened == [True]


def test_studio_auto_uses_the_combined_path():
    args = options(launcher.flags())
    assert args.unified
    assert options(["run", "--unified"]).asr_lanes == 4
    assert options(["run", "--unified", "--asr-lanes", "1"]).asr_lanes == 1
    assert args.scheduler and args.decision == "auto" and args.phase3
    assert args.asr_lanes == 4 and args.fast_research and not args.execute
    assert not options(launcher.flags(background=False)).background_tasks


def test_prebound_plan_wins_over_a_counted_research_phrase(monkeypatch):
    def forbidden(*args):
        pytest.fail("A bound plan cannot go back through discovery")
    monkeypatch.setattr(workflow, "discovery", forbidden)
    bound = Plan((Step("web_search", "搜索语音识别"),))
    scope = intake.foreground(Intent(GOAL), bound, managed=True, can_plan=True, unified=True)
    assert scope.commands is bound and not scope.research and not scope.search


@pytest.mark.parametrize("word", ["停", "停止", "取消", "stop", "cancel"])
def test_foreground_stop_does_not_cancel_detached_work(word):
    async def run():
        s, r, agents = setup()
        readers = replace_services(agents)
        try:
            async with running(s):
                first = sample(s)
                s.voice.final(first, GOAL)
                await until(lambda: readers.active == 3)
                assert first.trace["end_to_submit_ms"] >= 0
                s.voice.final(sample(s), "向下滚动一格")
                await until(lambda: s.current is not None and s.done.is_set())
                s.voice.final(sample(s), word)
                job = agents.jobs[1]
                assert job.rev == 1 and job.stage == "working"
                s.voice.final(sample(s), "任务一改成五篇")
                await until(lambda: job.rev == 2)
                readers.gate.set()
                await until(lambda: job.stage in END)
                assert job.stage == "complete" and len(job.notes) == 5
                assert len(agents.jobs) == 1 and [e[1] for e in r.events] == ["scroll"]
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("prefix, final", [("取消", "取消任务一"), ("cancel", "cancel task 1")])
def test_cancel_prefix_waits_for_explicit_scope(prefix, final):
    async def run():
        s, r, agents = setup()
        readers = replace_services(agents)
        try:
            agents.submit(parse(GOAL))
            agents.submit(parse(GOAL))
            await until(lambda: readers.active == 3)
            p = sample(s)
            assert not s.voice.partial(p, prefix)
            assert not p.stopped and all(j.stage not in END for j in agents.jobs.values())
            s.voice.final(p, final)
            await until(lambda: agents.jobs[1].stage == "cancelled")
            assert agents.jobs[2].stage not in END
            s.voice.final(sample(s), "cancel all tasks")
            assert agents.jobs[2].stage == "cancelled" and not r.events
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_english_multi_lane_cancel_conflict_has_no_side_effect():
    async def run():
        s, r, agents = setup()
        readers = replace_services(agents)
        try:
            agents.submit(parse(GOAL))
            agents.submit(parse(GOAL))
            await until(lambda: readers.active == 3)
            b = Ballot(s.voice, sample(s), LANES)
            b.update(LANES[0], "cancel", False, None)
            b.update(LANES[0], "cancel task 1", True, clock())
            assert b.task_stop(False) == "wait"
            b.update(LANES[1], "cancel all tasks", True, clock())
            assert b.task_stop(True) == "reject"
            assert all(j.stage not in END for j in agents.jobs.values())
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("change", ["revision", "permission", "timeout", "same"])
def test_previews_are_bounded_and_revalidated_after_wait(change):
    async def run():
        s, r = make(scheduler=True, asr_lanes=4, precompute=False)
        task = SimpleNamespace(rev=1, stage="complete")
        async def predict(req, draft):
            await asyncio.sleep(0)
            if change == "revision":
                task.rev += 1
            if change == "permission":
                s.args.allow_click = not s.args.allow_click
            if change == "timeout":
                await asyncio.Future()
            return {"kind": "lookup"}
        s.brain = SimpleNamespace(speculate=AsyncMock(side_effect=predict),
                                  agents=SimpleNamespace(jobs={1: task}, enabled=True))
        p = sample(s)
        s.preview_voice(p, "搜索谷歌股票")
        pending = p.preview.job
        result = await asyncio.wait_for(s.consume_preview("搜索谷歌股票", speech=p), .75)
        assert bool(result) == (change == "same")
        await asyncio.sleep(0)
        assert pending.done() and not r.events
    asyncio.run(run())


def test_background_requires_positive_venue_and_year_evidence():
    spec = parse("查找 CVPR 2026 上关于多模态 Agent 的三篇论文")
    assert spec.count == 3 and spec.year == 2026 and spec.venue == "CVPR"
    assert not spec.matches(Article("doc", "CVPR", "mentions CVPR", 2026))
    assert not spec.matches(Article("doc", "test", "example", 2025, "CVPR"))
    assert not spec.matches(Article("doc", "test", "example", 2026, "CVPRW"))
    page = ('<meta name="citation_title" content="Agents">'
            '<meta name="citation_date" content="2026/01/01">'
            '<meta name="citation_conference_title" content="Proceedings of CVPR">'
            '<blockquote class="abstract">' + "Grounded research. " * 6 + '</blockquote>')
    assert spec.matches(article(page, ARXIV + "/abs/2601.01234"))


def test_comparison_needs_distinct_claims():
    with pytest.raises(ValueError, match="missing_evidence"):
        workflow.verify_comparison("方法不同 [1] [2] [3]")
    workflow.verify_comparison("卷积侧重局部特征 [1]，而注意力考虑全局 [2]。")
