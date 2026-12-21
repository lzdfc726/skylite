"""Phase 3 follow-ups, independent of the desktop and of external services."""
import asyncio
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from docx import Document
from google import genai

from openskidive import notes
from openskidive.agent_jobs import END, Job, parse, session_command
from openskidive.agent_tools import Evidence
from openskidive.recovery import ExecutionResult
from test_live_voice import sample
from test_phase3 import GOAL, TEXT, replace_services, setup
from test_providers import call, sockets
from test_scheduler import begin, running, until


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("MY_OWN_BASE_URL", "https://relay.example.invalid/v1")
    monkeypatch.setenv("MY_OWN_API_KEY", "offline")
    monkeypatch.setattr("openskidive.providers.requests.post",
                        lambda *a, **k: pytest.fail("unexpected network request"))


async def research(folder):
    s, r, a = setup()
    readers = replace_services(a)
    readers.gate.set()
    a.save_report = lambda data: notes.save(data, folder)
    s.voice.final(sample(s), GOAL)
    await until(lambda: a.jobs[1].stage == "complete")
    origin = a.jobs[1]
    origin.notes = [replace(n, url=f"https://arxiv.org/abs/2612.0000{i}")
                    for i, n in enumerate(origin.notes, 1)]
    return s, r, a


@pytest.mark.parametrize("phrase", ["把摘要放到Word文档里面", "把任务二的摘要写入Word文档", "把摘要放进 Word 里"])
def test_spoken_chain(tmp_path, phrase):
    async def run():
        s, r, a = await research(tmp_path)
        try:
            speech = sample(s)
            speech.on_web, speech.window_title = True, "Ordinary browser"
            s.voice.final(speech, "写摘要")
            assert 2 in a.jobs
            await until(lambda: a.jobs[2].stage == "complete")
            a.jobs[2].answer = "第二轮实际正文 [1] [2] [3]"
            a.jobs[3] = Job(3, parse(TEXT), stage="cancelled")
            a.next_id = 3
            s.voice.final(sample(s), phrase)
            assert 4 in a.jobs
            await until(lambda: a.jobs[4].stage in END)
            result = a.jobs[4]
            assert result.stage == "complete" and result.source == (2, 1)
            assert list(tmp_path.iterdir()) == [Path(result.document)]
            doc = Document(result.document)
            assert a.jobs[2].answer in [p.text for p in doc.paragraphs]
            assert [h.url for p in doc.paragraphs for h in p.hyperlinks] == [n.url for n in result.notes]
            assert not r.events and not s.current and len(a.gpt.reads) == 3
            assert a.dispatcher.tool_calls == ["parallel_tasks", "refine_result"]
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_resolution_failure_rebinds_without_desktop(tmp_path):
    async def run():
        s, r, a = await research(tmp_path)
        try:
            begin(s, "把摘要放到Word文档里面")
            assert 2 in a.jobs
            await until(lambda: a.jobs[2].stage in END)
            assert a.jobs[2].stage == "complete" and not r.events
            assert any(k == "execution_recovery" and v["stage"] == "resolution"
                       and v["error"] == "unsupported_page" and v["route"] == "context"
                       and not v["executed"] for k, v in r.logs)
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("reply", ["live", "delegate", "invalid_live", "unsupported_page", "wrong_source", "invented",
                                   "stop", "cancel", "revised", "declined"])
def test_context_dispatch_sdk_and_relay(tmp_path, monkeypatch, sockets, reply):
    async def run():
        async with genai.Client(api_key="offline").aio as client:
            s, r, a = setup(client)
            a.save_report = lambda data: notes.save(data, tmp_path)
            a.next_id = 1
            src = a.jobs[1] = Job(1, parse(GOAL), stage="complete", answer="正文 [1] [2] [3]",
                notes=[Evidence(f"Title {i}", "Private quote", "Note", f"https://arxiv.org/abs/2612.0000{i}")
                       for i in range(1, 4)])
            calls = []

            def post(url, **kw):
                assert url == "https://relay.example.invalid/v1/responses"
                content = kw["json"]["input"][0]["content"]
                assert len(content) == 1 and content[0]["type"] == "input_text"
                data = json.loads(content[0]["text"])
                calls.append(data)
                out = dict(request_id=data["request_id"], action="stop" if reply=="stop" else "export_summary",
                           source_id=1, source_revision=2 if reply=="wrong_source" else 1)
                if reply == "invented":
                    out["path"] = "D:/override.docx"
                return SimpleNamespace(status_code=200, json=lambda: dict(status="completed", output=[
                    dict(type="message", content=[dict(type="output_text", text=json.dumps(out))])]))

            monkeypatch.setattr("openskidive.providers.requests.post", post)
            try:
                phrase = "请把刚才的摘要打包成一份 Word 给我"
                if reply == "unsupported_page":
                    phrase = "把刚才的摘要复制到Word文档里"
                    begin(s, phrase)
                    assert s.current.status == "context_submitted"
                else:
                    s.voice.final(sample(s), phrase)
                await until(lambda: sockets and len(sockets[0].sent) >= 4)
                wire = sockets[0]
                data = next(json.loads(m["realtime_input"]["text"]) for m in wire.sent
                            if "text" in m.get("realtime_input", {}))
                assert data["source_id"] == 1 and data["source_revision"] == 1
                error = "unsupported_page" if reply == "unsupported_page" else "context_unresolved"
                assert data["failure"]["error"] == error and data["failure"]["stage"] == "resolution"
                assert "Private quote" not in repr(data) and src.answer not in repr(data)
                assert "export_summary" in repr(wire.sent[0])
                if reply == "cancel":
                    s.voice.final(sample(s), "取消全部任务")
                if reply == "revised":
                    src.rev += 1
                tool = {"live":"export_summary", "declined":"decline", "invalid_live":"click"}.get(
                    reply, "request_planning")
                wire.put(call(tool, data["request_id"]))
                await until(lambda: a.jobs[2].stage in END)
                success = reply in ("live", "delegate", "invalid_live", "unsupported_page")
                assert (a.jobs[2].stage == "complete") == success
                assert len(list(tmp_path.glob("*.docx"))) == int(success)
                assert len(calls) == int(reply not in ("live", "cancel", "revised", "declined"))
                if calls:
                    assert calls[0]["allowed"] == ["export_summary"] and calls[0]["utterance"] == phrase
                    assert calls[0]["failure"] == data["failure"]
                    assert "Private quote" not in repr(calls)
                assert not r.events and (not s.current or s.current.steps == 0) and phrase not in repr(r.logs)
            finally:
                await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("sent", [False, True])
def test_paper_execution_recovery_respects_dispatch(tmp_path, sent):
    async def run():
        s, r, a = await research(tmp_path)
        try:
            r.is_browser = lambda _: True
            s._desktop_task = AsyncMock(return_value=ExecutionResult("read_paper", "unsupported_page",
                                                                   r.focus(), dispatched=sent))
            async with running(s):
                begin(s, "把摘要放到Word文档里面")
                await until(s.done.is_set)
                if not sent:
                    await until(lambda: 2 in a.jobs and a.jobs[2].stage in END)
                assert s._desktop_task.await_count == 1 and not r.events
                assert len(list(tmp_path.iterdir())) == int(not sent)
                assert any(k == "execution_recovery" and v["stage"] == "execution"
                           and v["route"] == ("verify" if sent else "context") for k,v in r.logs)
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("phrase", ["把摘要写入当前Word文档", "不要把摘要放到Word", "把这篇论文的摘要放到Word",
                                     "把摘要放到Word发给同事", "打开刚才的文档", "把摘要放到桌面的文件",
                                     "把刚才的摘要粘贴到Word", "把摘要保存到已有Word", "把任务一和任务二写入Word"])
def test_no_implicit_file_authority(phrase):
    assert session_command(phrase) is None


def test_never_guess_active_file_or_page():
    assert session_command("把摘要放到Word文档里面", local_document=True) is None
    assert session_command("把摘要放到Word文档里面", research_page=True) is None
    assert ExecutionResult("press_key", "unsupported_page", 3).kind == "stop"


@pytest.mark.parametrize("cancel", [True, False])
def test_speak_all_three_before_retrieval_finishes(tmp_path, cancel):
    async def run():
        s, r, a = setup()
        readers = replace_services(a)
        a.save_report = lambda data: notes.save(data, tmp_path)
        original_read = readers.read

        async def read(serial, goal, article):
            note = await original_read(serial, goal, article)
            return replace(note, url=f"https://arxiv.org/abs/2612.0000{article.url[-1]}")

        readers.read = read
        try:
            s.voice.final(sample(s), GOAL)
            await until(lambda: readers.active == 3)
            s.voice.final(sample(s), "写摘要")
            s.voice.final(sample(s), "把摘要放到Word文档里面")
            assert a.jobs[2].stage == a.jobs[3].stage == "waiting"
            assert a.jobs[3].source == (2,1) and not list(tmp_path.iterdir())
            if cancel:
                a.cancel(1)
            readers.gate.set()
            await until(lambda: all(j.stage in END for j in a.jobs.values()))
            assert len(list(tmp_path.iterdir())) == int(not cancel)
            if cancel:
                assert a.jobs[3].error == "source_changed"
                assert any(k=="execution_recovery" and v["stage"]=="background" and v["route"]=="stop"
                           for k,v in r.logs)
            else:
                assert a.jobs[3].stage == "complete" and len(readers.reads) == 3
            assert not r.events and not s.current
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_semantic_revision_has_previous_answer_and_no_file_authority(tmp_path):
    async def run():
        s, r, a = await research(tmp_path)
        try:
            src = a.jobs[1]
            a.gpt.summarize = AsyncMock(return_value="更口语化的改写 [1] [2] [3]")
            # A weak reference now reaches the general conversation planner
            # before any task is allocated. Explicitly select a rewrite here.
            async def select_revision(q):
                assert q.result_context["source_id"] == 1 and q.catalog
                assert list(a.jobs)==[1] and not r.events
                return dict(request_id=str(q.serial),kind="refine_result",target="",outcome=q.goal,done_when="state")
            s.brain.backends["gemini"].plan_goal=select_revision
            s.voice.final(sample(s), "刚才的摘要能更口语化一些吗")
            await until(lambda: 2 in a.jobs and a.jobs[2].stage in END)
            assert a.jobs[2].stage == "complete" and a.jobs[2].source == (1,1)
            assert a.gpt.summarize.await_args.kwargs["previous_answer"] == src.answer
            assert not list(tmp_path.iterdir()) and not r.events
            a.jobs[3] = Job(3, parse(TEXT), stage="blocked")
            a.next_id = 3
            s.voice.final(sample(s), "把任务三的摘要放到Word文档里面")
            assert len(a.jobs)==3 and not list(tmp_path.iterdir())
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_no_source_does_not_authorize_desktop_or_other_jobs(tmp_path):
    async def run():
        s, r, a = setup()
        replace_services(a)
        try:
            begin(s, "把摘要放到Word文档里面")
            assert s.current.status == "unsupported_page"
            assert not a.jobs and not r.events and not a.dispatcher.tool_calls
            assert [v["route"] for k, v in r.logs if k == "execution_recovery"] == ["no_candidate"]
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("phrase,case", [("再短一点","gemini"), ("通俗点","gpt"),
                                          ("能再短一点吗","changed"), ("更正式一点","bad_target")])
def test_implicit_revision_from_general_planner(tmp_path, phrase, case):
    async def run():
        s, r, a = await research(tmp_path)
        requests = []
        origin = a.jobs[1]
        a.gpt.summarize = AsyncMock(return_value="改写正文 [1] [2] [3]")

        def responder(provider):
            async def answer(prompt, system, name, schema):
                data = json.loads(prompt)
                requests.append((provider, data, schema))
                if provider == "gemini" and case == "gpt":
                    raise ValueError("missing_proposal")
                if case == "changed":
                    origin.rev += 1
                return dict(request_id=data["request_id"], kind="refine_result",
                            target="invented" if case == "bad_target" else "",
                            outcome=phrase, done_when="state")
            return answer

        for provider in ("gemini", "gpt"):
            s.brain.backends[provider]._content_json = responder(provider)
        try:
            assert session_command(phrase) is None
            s.voice.final(sample(s), phrase)
            await until(lambda: s.voice.reviewing is None)
            assert requests and requests[0][0] == "gemini"
            for name, data, schema in requests:
                assert data["previous_result"]["source_id"] == 1
                assert "refine_result" in schema["properties"]["kind"]["enum"]
                assert "export_summary" not in repr(schema) and origin.answer not in repr(data)
            assert not r.events and not s.current and not list(tmp_path.iterdir())
            if case in ("changed","bad_target"):
                assert len(a.jobs)==1 and not a.gpt.summarize.called
            else:
                await until(lambda: 2 in a.jobs and a.jobs[2].stage in END)
                assert a.jobs[2].source == (1,1) and a.jobs[2].stage == "complete"
                assert a.gpt.summarize.await_args.kwargs["previous_answer"] == origin.answer
                assert a.dispatcher.tool_calls == ["parallel_tasks", "refine_result"]
                assert [n for n,_,_ in requests] == (["gemini","gpt"] if case=="gpt" else ["gemini"])
        finally:
            await s.brain.close()
    asyncio.run(run())
