"""Phase 3 integration. Offline WebSocket + real SDK; mock desktop, HTTP and articles."""
import asyncio
from datetime import date
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from google import genai

from openskidive import launcher, workflow
from openskidive.__main__ import options
from openskidive.agent_browser import Article, article, links, canonical, permitted, ARXIV
from openskidive.agent_jobs import Job, parse, control, END
from openskidive.agent_tools import Evidence
from openskidive.phase3 import Phase3Router
from openskidive.routing import Proposal
from test_live_voice import sample
from test_providers import call, sockets
from test_scheduler import make, running, until, frame

GOAL = "帮我找三篇自然语言处理相关的论文，对比它们的方法"
TEXT = "并行分析端侧推理、云端推理"


@pytest.fixture(autouse=True)
def config(monkeypatch):
    monkeypatch.setenv("MY_OWN_BASE_URL", "https://relay.example.invalid/v1")
    monkeypatch.setenv("MY_OWN_API_KEY", "offline")
    monkeypatch.setattr("openskidive.providers.requests.post",
                        lambda *a, **kw: pytest.fail("unexpected HTTP call"))


def setup(client=None, enabled=True, *, background=True):
    events = []
    s, r = make(scheduler=True, phase3=True, background_tasks=background, precompute=False, decision="auto",
                speech_event=lambda k, v: events.append((k, v)))
    r.enabled = enabled
    s.brain = Phase3Router(client, s.args, r, s)
    r.events3 = events
    return s, r, s.brain.agents


class Library:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def search(self, subject, minimum):
        assert subject == "NLP"
        return ["doc" + str(i) for i in [1, 1, 2, 3, 4, 5, 6]]

    async def read(self, url):
        i = int(url[-1])
        return Article(url, "Synthetic study " + url, "A distinct abstract for " + url,
                       date.today().year - (3 if i == 1 else 0))


class Router:
    def __init__(self):
        self.tool_calls = []
        self.hold_update = asyncio.Event()
        self.hold_update.set()

    async def choose(self, serial, data, allowed, commit):
        self.tool_calls.append(allowed[0])
        if allowed[0] == "update_task":
            await self.hold_update.wait()
        commit(allowed[0], "NLP")
        return allowed[0]


class Readers:
    def __init__(self):
        self.gate = asyncio.Event()
        self.reads, self.active, self.peak = [], 0, 0
        self.closed = False

    def close(self):
        self.closed = True

    async def read(self, serial, goal, doc):
        self.reads.append(doc.url)
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await self.gate.wait()
            return Evidence(doc.title, doc.abstract, doc.title, doc.url, doc.year)
        finally:
            self.active -= 1

    async def analyze(self, serial, item):
        await self.gate.wait()
        return Evidence(item, "", "分析结果 " + item)

    async def summarize(self, serial, goal, notes, *, followup=False, previous_answer=""):
        return "Summary " + " ".join(f"[{i+1}]" for i in range(len(notes)))


def replace_services(agents, *, live=False):
    agents.gpt.close()
    agents.gpt, agents.library = Readers(), Library
    if not live:
        agents.dispatcher = Router()
    return agents.gpt


def test_studio_flags():
    assert options(launcher.flags()).phase3
    assert options(launcher.flags()).background_tasks
    assert not options(launcher.flags(mode=2, background=False)).background_tasks
    assert not options(launcher.flags()).execute
    assert options(launcher.flags(mode=2)).execute
    for i in range(1, len(launcher.MODELS)):
        assert not options(launcher.flags(model=i)).phase3
    assert not options(["run", "--scheduler"]).phase3
    with pytest.raises(SystemExit):
        options(["run", "--scheduler", "--phase3", "--decision", "gpt"])


@pytest.mark.parametrize("text", ["向上", "点击 openreview.net", "打开记事本", "帮我找我的三篇论文",
    "不要帮我找三篇相关论文", "帮我找六篇自然语言处理论文", "后台分析桌面截图", "帮我找三篇论文然后打开第一篇",
    "帮我找三篇自然语言处理的论文，然后发给同事", "并行分析文件、保存到桌面", "后台分析https://example.org"])
def test_no_detachment(text):
    assert not parse(text) and not control(text)


def test_sdk_voice_to_three_readers_during_foreground_scroll(sockets):
    async def run():
        async with genai.Client(api_key="offline").aio as client:
            s, r, a = setup(client)
            readers = replace_services(a, live=True)
            try:
                async with running(s):
                    s.voice.final(sample(s), GOAL)
                    await until(lambda: sockets and len(sockets[0].sent) >= 4)
                    wire = sockets[0]
                    assert "parallel_tasks" in str(wire.sent[0])
                    assert not wire.observations and "image/jpeg" not in repr(wire.sent)
                    wire.put(call("parallel_tasks", "p3-1", keywords="NLP"))
                    await until(lambda: readers.active == 3)
                    assert "task_id" in str(wire.sent[-1]) and "searching" in str(wire.sent[-1])
                    assert not s.current and not r.events
                    s.voice.final(sample(s), "向下滚动一格")
                    await until(lambda: s.current is not None and s.done.is_set())
                    assert [e[1] for e in r.events] == ["scroll"]
                    assert a.jobs[1].stage == "working"
                    readers.gate.set()
                    await until(lambda: a.jobs[1].stage in END)
                    j = a.jobs[1]
                    assert j.stage == "complete" and len(j.notes) == readers.peak == 3
                    assert [v["completed"] for k, v in r.events3 if k=="agent_task" and v["stage"]=="working"][-3:] == [1, 2, 3]
                    assert GOAL not in repr(r.logs)
            finally:
                await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("tool", ["delegate_task", "execute_action"])
def test_single_foreground_owner(sockets, tool):
    async def run():
        async with genai.Client(api_key="offline").aio as client:
            s, r, a = setup(client)
            move = Proposal("move", {"x": 400, "y": 550})
            mock = s.brain.backends["gpt"].decide = AsyncMock(return_value=move)
            try:
                async with running(s):
                    s.voice.final(sample(s), "移动到蓝色的按钮")
                    await until(lambda: sockets and sockets[0].observations)
                    schema = str(sockets[0].sent[0])
                    assert all(k in schema for k in ("delegate_task", "execute_action"))
                    assert "request_planning" not in schema
                    kwargs = dict(name="move", args=move.args) if tool == "execute_action" else {}
                    sockets[0].put(call(tool, s.pending.serial, **kwargs))
                    await until(s.done.is_set)
                    assert [e[1] for e in r.events] == ["move"]
                    assert mock.await_count == int(tool == "delegate_task")
                    assert not a.jobs
            finally:
                await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("choice", ["decline", "delegate_task"])
def test_only_gemini_can_start_foreground_work(sockets, choice):
    async def run():
        async with genai.Client(api_key="offline").aio as client:
            s, r, a = setup(client)
            r.read = lambda: frame()
            async def stop(req, mark):
                return workflow.Reply(req.work, "stop", {})
            mock = s.brain.backends["gpt"].decide = AsyncMock(side_effect=stop)
            try:
                async with running(s):
                    s.voice.final(sample(s), "帮我润色这份 Word 文档")
                    await until(lambda: sockets and len(sockets[0].sent) >= 4)
                    assert not mock.await_count and not r.events
                    sockets[0].put(call(choice, "desktop-" + str(s.pending.serial)))
                    await until(s.done.is_set)
                    assert mock.await_count == int(choice == "delegate_task")
                    assert not a.jobs and not r.events
            finally:
                await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("reply,why", [
    (call("parallel_tasks", "p3-1", keywords="NLP"), "preview"),
    (call("decline", "p3-1"), "declined"),
    (call("parallel_tasks", "p3-9", keywords="NLP"), "invalid_contract"),
    (call("parallel_tasks", "p3-1", keywords="http://example.org"), "invalid_contract"),
    (call("execute_action", "p3-1"), "unexpected_proposal")])
def test_disabled_background_never_calls_reader(sockets, reply, why):
    async def run():
        async with genai.Client(api_key="offline").aio as client:
            s, r, a = setup(client, True, background=False)
            readers = replace_services(a, live=True)
            try:
                s.voice.final(sample(s), GOAL)
                await until(lambda: sockets and len(sockets[0].sent) >= 4)
                sockets[0].put(reply)
                await until(lambda: a.jobs[1].stage in END)
                assert (a.jobs[1].error or a.jobs[1].stage) == why
                assert not readers.reads and not r.events
            finally:
                await s.brain.close()
    asyncio.run(run())


def test_update_reuses_verified_articles_and_status_never_restarts():
    async def run():
        s, r, a = setup()
        readers = replace_services(a)
        readers.gate.set()
        try:
            s.voice.final(sample(s), GOAL)
            j = a.jobs[1]
            await until(lambda: j.stage == "complete")
            s.voice.final(sample(s), "任务一进度")
            await until(lambda: any(k == "agent_notice" and "3/3" in v for k,v in r.events3))
            s.voice.final(sample(s), "再加一篇")
            await until(lambda: j.rev == 2 and j.stage == "complete")
            assert set(readers.reads) == {"doc1", "doc2", "doc3", "doc4"}
            assert len(readers.reads) == 4 and len(j.notes) == 4
            s.voice.final(sample(s), "只看最近两年的")
            await until(lambda: j.rev == 3 and j.stage == "complete")
            assert {n.url for n in j.notes} == {"doc2", "doc3", "doc4", "doc5"}
            assert len(readers.reads) == 5
            assert not r.events and not s.current
            assert a.dispatcher.tool_calls == ["parallel_tasks", "get_progress",
                                               "update_task", "parallel_tasks", "update_task", "parallel_tasks"]
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("text", ["把这三篇论文整理成一篇摘要。", "总结一下刚才的结果",
                                 "对比一下它们的方法", "把它们整理成表格"])
def test_result_refinement(text):
    assert control(text) == ("refine_result", 0, {})


@pytest.mark.parametrize("text", ["帮我把文档写成摘要", "帮我把文档，写成摘要。", "帮我把这三篇文章的摘要写成一个文档吧。",
                                "把这三篇的摘要写成一个文档", "刚查完的三篇论文，整理成新的 Word 摘要文档",
                                "把刚才查到的三篇论文整理成新的Word摘要文档", "把这三篇章的摘要写成一个文档吧。"])
def test_summary_to_word(text):
    assert control(text) == ("export_summary", 0, {})


@pytest.mark.parametrize("text", ["把摘要写到当前Word", "把摘要写到Word", "把论文写到Word", "不要把摘要写成一个文档",
                                "把三篇文章的摘要写成一个文档发给同事", "帮我把桌面上的文档写成摘要"])
def test_export_never_targets_an_existing_file_or_sends_mail(text):
    assert control(text) is None


@pytest.mark.parametrize("case", ["ok", "cancel", "revise", "bad_link", "disk_error", "disabled"])
def test_direct_export_uses_only_bound_evidence(case, tmp_path, monkeypatch):
    from openskidive import notes
    from docx import Document
    from pathlib import Path
    async def run():
        s,r,a = setup()
        readers = replace_services(a)
        readers.gate.set()
        try:
            s.voice.final(sample(s), GOAL)
            await until(lambda: a.jobs[1].stage=="complete")
            origin = a.jobs[1]
            origin.notes = [Evidence(n.title,n.quote,n.note,f"https://arxiv.org/abs/2612.{10000+i}",2026)
                            for i,n in enumerate(origin.notes)]
            if case=="bad_link":
                origin.notes[0] = Evidence("invalid","example","note","file:///local")
            a.save_report = lambda data: notes.save(data, tmp_path)
            if case=="disabled":
                a.enabled=False
            if case=="disk_error":
                a.save_report = lambda data: (_ for _ in ()).throw(OSError("disk_error"))
            if case in ("cancel","revise"):
                prepare = asyncio.Event()
                async def pause(*args, **kwargs):
                    prepare.set()
                    if case=="cancel":
                        a.cancel(2)
                    else:
                        origin.rev += 1
                    return b"discard"
                monkeypatch.setattr(asyncio, "to_thread", pause)
            s.voice.final(sample(s), "帮我把这三篇文章的摘要写成一个文档吧。")
            await until(lambda: 2 in a.jobs and a.jobs[2].stage in END)
            summary = a.jobs[2]
            assert a.dispatcher.tool_calls==["parallel_tasks"] and len(readers.reads)==3
            assert not r.events and not s.current and origin.stage=="complete"
            if case=="ok":
                doc = Document(Path(summary.document))
                assert [h.url for p in doc.paragraphs for h in p.hyperlinks]==[v.url for v in origin.notes]
                assert summary.stage=="complete" and len(list(tmp_path.iterdir()))==1
            else:
                if case in ("cancel","revise"):
                    assert prepare.is_set()
                assert summary.stage in ("cancelled","blocked") and not summary.document
                assert not list(tmp_path.iterdir())
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("text", ["帮我总结当前Word文档", "总结这篇论文", "总结网页", "总结文档再发送给同事",
                                 "把文档保存到桌面", "不要帮我把文档写成摘要", "输入帮我把文档写成摘要",
                                 "点击摘要", "总结我的文档", "总结一下这份本地材料"])
def test_never_use_research_as_local_or_negated_material(text):
    assert control(text) is None


def test_document_context_and_explicit_job_number():
    assert control("帮我把文档写成摘要", local_document=True) is None
    assert control("帮我把任务二的结果写成摘要", local_document=True) == ("refine_result", 2, {})
    assert control("任务一总结一下", local_document=True) == ("refine_result", 1, {})


@pytest.mark.parametrize("action", ["complete", "stop", "cancel_source", "change"])
def test_followup_waits_for_matching_revision_and_preserves_original(action):
    async def run():
        s, r, a = setup()
        readers = replace_services(a)
        try:
            s.voice.final(sample(s), GOAL)
            origin = a.jobs[1]
            await until(lambda: readers.active == 3)
            s.voice.final(sample(s), "帮我把结果写成摘要")
            child = a.jobs[2]
            await asyncio.sleep(.01)
            assert child.stage == "waiting" and not child.notes and not child.answer
            assert a.dispatcher.tool_calls == ["parallel_tasks"]
            if action == "stop":
                s.voice.final(sample(s), "取消全部任务")
            elif action == "cancel_source":
                a.cancel(1)
            elif action == "change":
                s.voice.final(sample(s), "任务一改成两篇")
                await until(lambda: origin.rev == 2)
            readers.gate.set()
            await until(lambda: child.stage in END and origin.stage in END)
            if action == "complete":
                assert child.stage == origin.stage == "complete" and child.source == (1, 1)
                assert child.notes == origin.notes and child.notes is not origin.notes
                assert a.dispatcher.tool_calls == ["parallel_tasks", "refine_result"]
                assert len(readers.reads) == 3
                s.voice.final(sample(s), "再加一篇")
                await until(lambda: origin.rev == 2 and origin.stage == "complete")
                assert len(origin.notes) == 4 and len(child.notes) == 3
            else:
                assert child.stage in ("cancelled","blocked") and not child.answer
                assert "refine_result" not in a.dispatcher.tool_calls
            assert not r.events and not s.current
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_named_followup_never_silently_substitutes_another_job():
    async def run():
        s,r,a = setup()
        readers = replace_services(a)
        readers.gate.set()
        try:
            a.submit(parse(GOAL))
            a.submit(parse(TEXT))
            await until(lambda: all(j.stage=="complete" for j in a.jobs.values()))
            s.voice.final(sample(s), "任务一把两篇论文整理成摘要")
            assert len(a.jobs)==2 and any(k=="agent_notice" and "篇数" in v for k,v in r.events3)
            s.voice.final(sample(s), "任务一把三篇论文整理成摘要")
            await until(lambda: a.jobs[3].stage in END)
            assert a.jobs[3].source == (1,1) and a.jobs[3].notes == a.jobs[1].notes
            assert not r.events and not s.current
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_stop_prevents_late_update_of_completed_work():
    async def run():
        s, r, a = setup()
        readers = replace_services(a)
        readers.gate.set()
        try:
            j = a.jobs[a.submit(parse(GOAL))]
            await until(lambda: j.stage == "complete")
            a.dispatcher.hold_update.clear()
            s.voice.final(sample(s), "再加一篇")
            await until(lambda: a.dispatcher.tool_calls[-1] == "update_task")
            s.voice.final(sample(s), "停止")
            a.dispatcher.hold_update.set()
            await until(lambda: not a.pending)
            assert j.rev == 1 and len(readers.reads) == 3 and j.stage == "complete"
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_inflight_update_ignores_stale_summary_and_keeps_valid_sources():
    async def run():
        s, r, a = setup()
        readers = replace_services(a)
        readers.gate.set()
        late = asyncio.Event()
        async def stale(serial, goal, notes):
            if len(notes) == 3:
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    await late.wait()
                    return "stale"
            return "new"
        readers.summarize = stale
        try:
            j = a.jobs[a.submit(parse(GOAL))]
            await until(lambda: j.stage == "summarizing")
            s.voice.final(sample(s), "改成两篇")
            await until(lambda: j.stage == "complete")
            late.set()
            await until(lambda: not a.pending)
            assert j.rev == 2 and j.answer == "new" and len(j.notes) == 2
            assert not any(v.get("answer") == "stale" for k,v in r.events3 if k=="agent_task")
        finally:
            late.set()
            await s.brain.close()
    asyncio.run(run())


def test_local_and_live_cancellation_with_busy_slots():
    async def run():
        s, r, a = setup()
        readers = replace_services(a)
        try:
            for goal in [GOAL, GOAL, TEXT]:
                s.voice.final(sample(s), goal)
            assert len(a.jobs)==3 and a.submit(parse(GOAL)) is None
            await until(lambda: readers.active == 3)
            s.voice.final(sample(s), "取消任务")
            assert "多个" in r.events3[-1][1] or any(k=="agent_notice" and "多个" in v for k,v in r.events3)
            s.voice.final(sample(s), "取消任务一")
            await until(lambda: a.jobs[1].stage == "cancelled")
            await until(lambda: len(readers.reads) == 6)
            assert a.dispatcher.tool_calls.count("cancel_task")==1 and readers.peak == 3
            s.voice.final(sample(s), "停止任务二")
            assert a.jobs[2].stage == "cancelled"
            assert a.jobs[3].stage == "working"
            s.voice.final(sample(s), "取消全部任务")
            assert all(j.stage == "cancelled" for j in a.jobs.values())
            await until(lambda: not a.pending)
            assert not readers.active and not r.events
        finally:
            await s.brain.close()
        assert readers.closed
    asyncio.run(run())


def test_missing_evidence_and_unreadable_pages_never_count_as_success():
    async def run():
        s, r, a = setup()
        readers = replace_services(a)
        async def no_evidence(*args):
            raise ValueError("missing_evidence")
        readers.read = no_evidence
        try:
            j = a.jobs[a.submit(parse(GOAL))]
            await until(lambda: j.stage in END)
            assert j.error == "missing_evidence" and not j.notes and not j.answer
            assert not r.events
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_relay_contract_checks_quotes_and_citations():
    async def run():
        s, r, a = setup()
        try:
            doc = await Library().read("doc1")
            def reply(prompt, jpeg, system, **kw):
                assert jpeg is None and kw["managed"]
                data = json.loads(prompt)
                assert "frame" not in data and "history" not in data
                if "abstract" in data:
                    return dict(request_id="r", relevant=True, note="some note", quote="invented text not in paper")
                return dict(request_id="s", text="unsupported extra source [1] [2]")
            a.gpt.vision._relay = reply
            with pytest.raises(ValueError, match="missing_evidence"):
                await a.gpt.read("r", GOAL, doc)
            with pytest.raises(ValueError, match="missing_citation"):
                await a.gpt.summarize("s", GOAL, [Evidence(doc.title, doc.abstract, "ok", doc.url)])
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_browser_link_identity_and_metadata():
    url = ARXIV + "/abs/2501.00001"
    page = '<li class="arxiv-result"><a href="'+url+'v3">ok</a><a href="'+url+'">same</a>' \
           '<a href="https://arxiv.org.evil/abs/2501.00002">x</a></li>'
    assert links(page, ARXIV) == [url]
    assert canonical(url + "v3") == url
    assert permitted(url) and not permitted(url+"?a=b")
    assert not permitted("https://arxiv.org@evil.invalid/search/?query=a")
    assert not permitted("file:///C:/test")
    info = '<meta name="citation_title" content="Title"><meta name="citation_date" content="2025/06/15">' \
           '<blockquote class="abstract">Abstract: ' + "example text "*10 + '</blockquote>'
    parsed = article(info, url)
    assert parsed.year == 2025 and parsed.title == "Title" and parsed.abstract.startswith("example")


def test_board_stream_remains_local_with_three_inflight_readers():
    from test_board_stream import finish, keys
    async def run():
        s, r, a = setup()
        readers = replace_services(a)
        r.on_board = lambda window: window == 7
        try:
            async with running(s):
                s.voice.final(sample(s), GOAL)
                await until(lambda: readers.active == 3)
                p = sample(s)
                p.on_board = True
                p.endpoint = p.sent = None
                s.voice.partial(p, "左下右")
                await until(lambda: s.phase == "board_wait")
                finish(s, p, "左下右上")
                await until(s.done.is_set)
                assert keys(r) == ["left", "down", "right", "up"]
                assert not any(k=="model_route" for k,v in r.logs)
                assert readers.active == 3 and a.jobs[1].stage == "working"
                s.voice.partial(sample(s), "停止")
                assert a.jobs[1].stage == "working"
                s.voice.final(sample(s), "取消全部任务")
                assert a.jobs[1].stage == "cancelled"
        finally:
            await s.brain.close()
        assert not a.pending and readers.active == 0
    asyncio.run(run())


@pytest.mark.parametrize("text,tool", [
    (GOAL, "parallel_tasks"), (TEXT, "parallel_tasks"),
    ("取消任务一", "cancel_task"), ("任务一进度", "get_progress"), ("再加一篇", "update_task")
])
def test_studio_four_lane_voice_to_detached_job(sockets, monkeypatch, text, tool):
    from openskidive import providers
    from openskidive.audio import Chunk, SILENCE
    from openskidive.metrics import clock
    from openskidive.voice_race import FAST_MODEL, LocalSpeech

    async def run():
        monkeypatch.setattr(LocalSpeech, "warm", AsyncMock())
        async with genai.Client(api_key="offline").aio as client:
            s, r = make(scheduler=True, phase3=True, decision="auto", precompute=False,
                        asr_lanes=4, transcribe_model=FAST_MODEL, session_policy="active")
            s.voice.vad.detector = SimpleNamespace(is_speech=lambda pcm, _: pcm != SILENCE)
            s.brain = Phase3Router(client, s.args, r, s)
            a = s.brain.agents
            readers = replace_services(a)
            if tool != "parallel_tasks":
                a.submit(parse(GOAL))
                await until(lambda: readers.active == 3)
                a.dispatcher.tool_calls.clear()
            async with running(s):
                job = asyncio.create_task(providers.transcribe(s, client))
                try:
                    await until(lambda: len(sockets) == 8)
                    start = clock()-1.6
                    for i, pcm in enumerate([SILENCE]*26+[b"\x00\x04"*320]*10+[SILENCE]*30):
                        s.feed(Chunk(pcm, start+i*.02))
                    await until(lambda: sum("activityEnd" in repr(w.sent) for w in sockets) == 4)
                    for w in list(sockets):
                        if "activityEnd" in repr(w.sent):
                            if tool == "cancel_task":
                                w.put({"serverContent": {"interimInputTranscription": {"text": "取消"}}})
                            w.put({"serverContent": {"inputTranscription": {"text": text + "。"}}})
                    await until(lambda: not s.voice.pending or a.dispatcher.tool_calls)
                    await asyncio.sleep(.03)
                    expected = [tool, "parallel_tasks"] if tool == "update_task" else [tool]
                    assert a.dispatcher.tool_calls == expected, [(k,v) for k,v in r.logs if k.startswith("asr_")]
                    assert len(a.jobs)==1 and not r.events
                    if tool == "cancel_task":
                        assert a.jobs[1].stage == "cancelled"
                    assert not s.voice.pending
                finally:
                    job.cancel()
                    await asyncio.gather(job, return_exceptions=True)
                    await s.brain.close()
    asyncio.run(run())


@pytest.fixture(scope="module")
def studio_root():
    # One Tcl interpreter per UI suite, as in the actual launcher.
    import gc
    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
    try:
        yield root
    finally:
        root.destroy()
        # Panel callbacks and widgets form cycles. Release Tcl variables on
        # the Tk thread before a later screenshot encoder triggers cyclic GC.
        gc.collect()


def test_three_papers_end_to_end_offline_studio(sockets, monkeypatch, tmp_path, studio_root):
    """Four streams, SDK dispatch, HTML parse, Responses HTTP, Tk results."""
    import tkinter as tk
    from openskidive import providers
    from openskidive.agent_browser import Library as Public
    from openskidive.audio import Chunk, SILENCE
    from openskidive.metrics import clock
    from openskidive.voice_race import FAST_MODEL, LocalSpeech

    hits = []
    calls = []
    followup = "帮我把结果写成摘要"

    async def page(self, url):
        hits.append(url)
        if "/search/" in url:
            return "".join(f'<li class="arxiv-result"><a href="/abs/2601.{i:05}">record</a></li>'
                           for i in range(1, 10))
        code = url.split("/")[-1]
        return (f'<meta name="citation_title" content="Study {code}">'
                '<meta name="citation_date" content="2026/01/01">'
                f'<blockquote class="abstract">Abstract: Document {code} supports synthetic analysis of '
                'a natural language processing problem using supervised training.</blockquote>')

    class OfflinePublic(Public):
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

    def post(url, **kw):
        assert url == "https://relay.example.invalid/v1/responses"
        body = kw["json"]
        assert body["model"]=="gpt-6.1-terra" and not body["store"]
        content = body["input"][0]["content"]
        assert len(content)==1 and content[0]["type"]=="input_text"
        data = json.loads(content[0]["text"])
        calls.append(data["request_id"])
        if "abstract" in data:
            reply = dict(relevant=True, quote=data["abstract"], note=data["title"])
        else:
            assert len(data["items"]) == 3 and len(set(x["title"] for x in data["items"])) == 3
            if followup in data["goal"]:
                assert data["previous_answer"] == "Local convolution [1] differs from global attention [2] and recurrence [3]"
                assert all("supports synthetic analysis" in x["evidence"] for x in data["items"])
                reply = dict(text="三篇研究都分析了自然语言处理问题 [1] [2] [3]。")
            else:
                reply = dict(text="Local convolution [1] differs from global attention [2] and recurrence [3]")
        reply["request_id"] = data["request_id"]
        obj = {"status":"completed", "output":[{"type":"message", "content":[
            {"type":"output_text", "text":json.dumps(reply)}]}]}
        return SimpleNamespace(status_code=200, json=lambda: obj)

    async def run(root):
        monkeypatch.setattr(OfflinePublic, "page", page)
        monkeypatch.setattr(launcher, "MODE_FILE", launcher.ROOT / "tests" / "nonexistent-studio-access.txt")
        monkeypatch.setattr(LocalSpeech, "warm", AsyncMock())
        monkeypatch.setattr("openskidive.providers.requests.post", post)
        panel = launcher.Panel(root)
        async with genai.Client(api_key="offline").aio as client:
            # Use exactly the new user's initial Studio settings. Do not enable
            # desktop input to make background work succeed.
            settings = options(launcher.flags(panel.model, panel.mode,
                                             background=panel.agent_panel.background.get()))
            assert settings.background_tasks and not settings.execute
            s, r = make(scheduler=settings.scheduler, phase3=settings.phase3, decision=settings.decision,
                        precompute=settings.precompute, asr_lanes=settings.asr_lanes,
                        background_tasks=settings.background_tasks, transcribe_model=settings.transcribe_model,
                        paper_exports=tmp_path,
                        session_policy=settings.session_policy, speech_event=lambda k,v: panel.messages.put((k,v)))
            r.enabled = settings.execute
            s.voice.vad.detector = SimpleNamespace(is_speech=lambda pcm, _: pcm != SILENCE)
            s.brain = Phase3Router(client, s.args, r, s)
            a = s.brain.agents
            a.library = OfflinePublic
            async with running(s):
                job = asyncio.create_task(providers.transcribe(s, client))
                try:
                    await until(lambda: len(sockets) == 8)
                    for i, pcm in enumerate([SILENCE]*26+[b"\x00\x04"*320]*10+[SILENCE]*30):
                        s.feed(Chunk(pcm, clock()-1.6+i*.02))
                    await until(lambda: sum("activityEnd" in repr(w.sent) for w in sockets) == 4)
                    for w in list(sockets):
                        if "activityEnd" in repr(w.sent):
                            w.put({"serverContent": {"inputTranscription": {"text": GOAL}}})
                    await until(lambda: any("parallel_tasks" in repr(w.sent) and len(w.sent)>=4 for w in sockets))
                    wire = next(w for w in sockets if "parallel_tasks" in repr(w.sent))
                    assert not calls and not hits
                    wire.put(call("parallel_tasks", "p3-1", keywords="natural language processing"))
                    await until(lambda: a.jobs[1].stage in END)
                    panel.poll()
                    root.update_idletasks()
                    assert root.state()=="withdrawn"
                    assert len(hits)==4 and len(set(calls))==len(calls)==4
                    assert "3/3" in panel.agent_panel.status["text"]
                    body = panel.agent_panel.body.get("1.0", "end")
                    assert body.count("https://arxiv.org/abs/") == 3 and "Local convolution [1] differs from global attention [2] and recurrence [3]" in body
                    assert a.jobs[1].stage=="complete" and not r.events
                    assert GOAL not in repr(r.logs) and "Document 2601" not in repr(r.logs)

                    # A second utterance after the first result is on screen.
                    # Count endpoints, since Live can reuse an existing socket.
                    before = {w: repr(w.sent).count("activityEnd") for w in sockets}
                    def second():
                        return [w for w in sockets if repr(w.sent).count("activityEnd") > before.get(w, 0)]
                    for i, pcm in enumerate([SILENCE]*26+[b"\x00\x04"*320]*10+[SILENCE]*30):
                        s.feed(Chunk(pcm, clock()-1.6+i*.02))
                    await until(lambda: len(second()) == 4)
                    for w in second():
                        w.put({"serverContent": {"inputTranscription": {"text": followup+"。"}}})
                    await until(lambda: s.current is not None or len(a.jobs)==2)
                    assert not s.current and not r.events
                    await until(lambda: any(followup in repr(w.sent) and len(w.sent)>=4 for w in sockets))
                    wire = next(w for w in sockets if followup in repr(w.sent))
                    assert "refine_result" in repr(wire.sent[0])
                    request = next(json.loads(m["realtime_input"]["text"]) for m in wire.sent
                                   if "text" in m.get("realtime_input",{}))
                    assert request["source_id"] == 1 and request["scope"] == "previous_result"
                    assert "Document 2601" not in str(request)
                    wire.put(call("refine_result", request["request_id"]))
                    await until(lambda: a.jobs[2].stage in END)
                    panel.poll()
                    root.update_idletasks()
                    assert a.jobs[2].stage == "complete" and a.jobs[1].answer.startswith("Local convolution")
                    assert panel.agent_panel.selected == 2 and a.jobs[2].notes == a.jobs[1].notes
                    body = panel.agent_panel.body.get("1.0", "end")
                    assert "三篇研究" in body and body.count("https://arxiv.org/abs/") == 3
                    assert len(hits)==4 and len(set(calls))==len(calls)==5
                    assert not r.events and not s.current and followup not in repr(r.logs)

                    # The exact spoken export is deterministic. No second
                    # synthesis, desktop turn or additional socket dispatch.
                    from docx import Document
                    from pathlib import Path
                    spoken = "把摘要放到 Word 文档里面。"
                    before = {w: repr(w.sent).count("activityEnd") for w in sockets}
                    for i, pcm in enumerate([SILENCE]*26+[b"\x00\x04"*320]*10+[SILENCE]*30):
                        s.feed(Chunk(pcm, clock()-1.6+i*.02))
                    await until(lambda: len(second()) == 4)
                    for w in second():
                        w.put({"serverContent": {"inputTranscription": {"text": spoken}}})
                    await until(lambda: 3 in a.jobs and a.jobs[3].stage in END)
                    panel.poll()
                    root.update_idletasks()
                    out = Path(a.jobs[3].document)
                    assert out.is_file() and out.parent==tmp_path and out.suffix==".docx"
                    assert "打开 Word"==panel.agent_panel.stop["text"]
                    assert str(out) in panel.agent_panel.body.get("1.0", "end")
                    doc = Document(out)
                    assert a.jobs[3].source == (2,1) and a.jobs[2].answer in [p.text for p in doc.paragraphs]
                    assert [h.url for p in doc.paragraphs for h in p.hyperlinks]==[v.url for v in a.jobs[1].notes]
                    assert all(v.note in [p.text for p in doc.paragraphs] for v in a.jobs[1].notes)
                    assert len(hits)==4 and len(calls)==5 and not r.events and not s.current
                    assert spoken not in repr(r.logs) and str(out) not in repr(r.logs)
                    # A second export must never overwrite the first document.
                    saved = out.read_bytes()
                    s.voice.final(sample(s), "帮我把文档写成摘要")
                    await until(lambda: 4 in a.jobs and a.jobs[4].stage in END)
                    assert Path(a.jobs[4].document) != out and out.read_bytes()==saved
                    assert len(list(tmp_path.glob("*.docx")))==2
                    panel.poll()
                    assert panel.agent_panel.selected == 4
                    panel.messages.put(("agent_output",3))
                    panel.poll()
                    assert panel.agent_panel.selected == 3
                    assert "打开 Word" == panel.agent_panel.stop["text"]
                    assert "预览模式已定位任务 #3" in panel.agent_panel.notice["text"]
                    assert str(out) in panel.agent_panel.body.get("1.0", "end")
                finally:
                    job.cancel()
                    await asyncio.gather(job, return_exceptions=True)
                    await s.brain.close()
    root = tk.Toplevel(studio_root)
    root.withdraw()
    try:
        asyncio.run(run(root))
    finally:
        root.destroy()


def test_single_word_cancel_prefix_cannot_cancel_other_jobs():
    from openskidive.voice_race import Ballot, LANES
    from openskidive.metrics import clock
    async def run():
        s,r,a = setup()
        readers = replace_services(a)
        try:
            a.submit(parse(GOAL))
            a.submit(parse(TEXT))
            await until(lambda: readers.active==3)
            p = sample(s)
            b = Ballot(s.voice, p, LANES)
            b.update(LANES[0], "取消", False, None)
            assert all(j.stage=="working" for j in a.jobs.values())
            b.update(LANES[0], "取消任务一", True, clock())
            assert b.task_stop(False) == "wait"
            b.update(LANES[1], "取消任务二", True, clock())
            assert b.task_stop(True) == "reject"
            assert all(j.stage=="working" for j in a.jobs.values())
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("background", [True, False])
@pytest.mark.parametrize("desktop", [True, False])
def test_read_only_access_is_independent_of_keyboard_and_mouse(background, desktop):
    async def run():
        s,r,a = setup(enabled=desktop, background=background)
        readers = replace_services(a)
        readers.gate.set()
        try:
            s.voice.final(sample(s), "帮我找自然语言处理的论文")
            await until(lambda: a.jobs and a.jobs[1].stage in END)
            j = a.jobs[1]
            assert j.stage == ("complete" if background else "preview")
            assert len(readers.reads) == (3 if background else 0)
            assert not r.events and not s.current
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("case", ["recover", "declined", "interrupted", "both_invalid", "focus_changed"])
def test_failed_plan_rechecks_original_text_and_turn_before_any_work(case):
    async def run():
        s,r,a = setup(enabled=False)
        readers = replace_services(a)
        readers.gate.set()
        r.read = lambda: frame(window=r.window)
        goal = "我想查找自然语言处理的论文。"
        calls = []
        async def first(q):
            assert q.goal == goal and q.fallback == "unknown"
            if case == "declined":
                return dict(request_id=str(q.serial), kind="ignore", target="", outcome="", done_when="none")
            if case == "focus_changed":
                r.window += 1
            return dict(request_id=str(q.serial), kind="search", target="unspoken phrase",
                        outcome=q.goal, done_when="results")

        async def second(prompt, system, name, schema, *, image=None):
            data = json.loads(prompt)
            assert image is None and name == "plan_goal"
            assert set(data)=={"request_id", "utterance", "query"}
            assert data["utterance"]==goal and data["query"]=="自然语言处理的论文"
            calls.append(data["request_id"])
            if case == "interrupted":
                await asyncio.Future()
            phrase = "invented" if case == "both_invalid" else data["query"]
            return dict(request_id=data["request_id"], kind="search", target=phrase,
                        outcome=phrase, done_when="results")

        s.brain.backends["gemini"].plan_goal=first
        s.brain.backends["gpt"]._content_json=second
        try:
            async with running(s):
                s.voice.final(sample(s), goal)
                if case=="interrupted":
                    await until(lambda: bool(calls))
                    s.voice.final(sample(s), "停止")
                await until(lambda: not s.voice.pending)
                if case=="recover":
                    await until(lambda: a.jobs and a.jobs[1].stage=="complete")
                    assert len(readers.reads)==3
                else:
                    assert not a.jobs and not readers.reads
                assert len(calls)==(0 if case in ("declined","focus_changed") else 1)
                assert not r.events
                if case!="declined":
                    assert any(k=="model_result" and v.get("check")=="research_query" for k,v in r.logs)
                assert goal not in repr(r.logs) and "unspoken phrase" not in repr(r.logs)
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("enabled", [True, False])
def test_indirect_website_uses_recovered_plan_with_only_one_foreground_owner(enabled):
    from test_general_tasks import replay
    async def run():
        s,r = replay([], decision="auto", phase3=True)
        r.enabled = enabled
        s.brain = Phase3Router(None, s.args, r, s)
        a = s.brain.agents
        async def plan(q, name):
            return dict(request_id=str(q.serial), kind="website", target=name, outcome=q.goal, done_when="state")
        s.brain.backends["gemini"].plan_goal = lambda q: plan(q,"zhihu.com")
        s.brain.backends["gpt"].plan_goal = lambda q: plan(q,"知乎")
        try:
            async with running(s):
                s.voice.final(sample(s), "我想看看知乎")
                await until(lambda: s.current is not None and s.done.is_set())
                assert [(v["provider"], v["status"]) for k,v in r.logs if k=="model_result"] == [
                    ("gemini", "invalid_contract"), ("gpt", "returned")]
                assert not a.jobs and [e[1] for e in r.events]==(["open_site"] if enabled else [])
                assert s.current.status == ("page_ready" if enabled else "preview")
                if enabled:
                    assert r.events[0][2]["site"] == "https://www.zhihu.com/"
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_hidden_panel_receives_progress_and_keeps_latest_revision(studio_root):
    import tkinter as tk
    from openskidive.agent_panel import AgentPanel
    root = tk.Toplevel(studio_root)
    root.withdraw()
    try:
        taps = []
        panel = AgentPanel(root, SimpleNamespace(px=round), taps.append)
        job = Job(1, parse(TEXT))
        old = job.snapshot()
        panel.update_job(old)
        panel.stop.invoke()
        assert taps == [1]
        job.rev, job.stage, job.answer = 2, "complete", "Results [1] [2]"
        panel.update_job(job.snapshot())
        panel.update_job(old)
        root.update_idletasks()
        assert panel.stop["state"] == "disabled"
        assert job.answer in panel.body.get("1.0", "end")
        assert root.state()=="withdrawn"
    finally:
        root.destroy()
