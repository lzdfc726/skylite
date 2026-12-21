"""Replay final speech through the real scheduler and verify local Word copies."""
import asyncio
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

from docx import Document
from google import genai
import pytest

from openskidive import drafts
from openskidive.model_router import DecisionRouter
from openskidive.providers import Vision
from openskidive.routing import commands
from openskidive.speech import classify
from test_live_voice import sample
from test_providers import sockets
from test_scheduler import make, running, until

WEEK = "在文档里面新建一个周报模板"
MEETING = {"title": "会议纪要", "fields": ["日期", "主持人"], "sections": [
    {"heading": "会议结论", "text": "填写已确认的事项。"},
    {"heading": "行动计划", "columns": ["任务", "负责人", "截止日期"]},
]}


@pytest.mark.parametrize("text", [WEEK, "请帮我打开一个文档，然后在里面新建一个周报模板。",
    "打开文档新建一个周报模板", "打开文档，然后新建一个周报模板", "帮我在文档里创建一份工作周报模版",
    "在 Word 里面帮我写一份项目周报", "打开 WPS 并在里面创建一个周报的模板", "新建周报模板"])
def test_create_wins_over_open(text):
    assert drafts.request(text).weekly
    assert len(commands(text)) == 1 and classify(text) == "command"


@pytest.mark.parametrize("text", ["打开周报模板文档", "打开文档", "新建一个空白文档", "查找周报模板",
    "输入新建一个周报模板", "搜索如何新建周报模板", "帮我把文档中的周报改成月报", "生成密码清单",
    "不要新建周报模板", "打开最新文档", "Open my weekly report document", "新建一个标签页"])
def test_creation_needs_explicit_intent(text):
    assert drafts.request(text) is None


def setup(folder, **kwargs):
    events = []
    s, r = make(scheduler=True, precompute=False, notes_dir=folder,
                speech_event=lambda *a: events.append(a), **kwargs)
    r.opened = []
    r.emitted = events
    r.draft = AsyncMock(return_value=deepcopy(drafts.WEEKLY))
    async def open_doc(turn, path, current):
        assert current() and path.is_absolute() and path.is_file()
        assert s.document == path and path.parent == folder
        r.opened.append(path)
        r.window = 88
        turn.steps += 1
        return "document_ready"
    r.open_document = open_doc
    return s, r


async def issue(s, text):
    s.voice.final(sample(s), text)
    await until(lambda: s.current is not None and s.done.is_set())


@pytest.mark.parametrize("text", [WEEK, "打开文档，然后在里面新建一个周报模板"])
def test_weekly_speech_to_real_docx_without_model(tmp_path, text):
    async def run():
        s, r = setup(tmp_path)
        async with running(s):
            await issue(s, text)
            assert s.current.status == "verified" and s.current.name == "create_document"
            r.draft.assert_not_called()
            assert r.opened == [s.document] and len(list(tmp_path.glob("*.docx"))) == 1
            doc = Document(s.document)
            assert len(doc.tables) == 3 and doc.tables[-1].cell(0, 2).text == "完成日期"
            assert not r.events and not r.requests
    asyncio.run(run())


def test_speech_to_terra_to_real_docx(monkeypatch, tmp_path):
    text = "在文档里面新建一个周报模板，需要有本周工作与成果、问题与支持需求、下周工作计划"
    calls = []
    def post(url, **kw):
        body = kw["json"]
        assert url == "https://relay.example.invalid/v1/responses"
        assert body["model"] == "gpt-6.1-terra" and not body["store"]
        content = body["input"][0]["content"]
        assert len(content) == 1 and content[0]["type"] == "input_text"
        calls.append(json.loads(content[0]["text"]))
        output = {"type": "output_text", "text": json.dumps(drafts.WEEKLY)}
        return SimpleNamespace(status_code=200, json=lambda: {
            "status": "completed", "output": [{"type":"message", "content":[output]}]})
    monkeypatch.setattr("openskidive.providers.requests.post", post)
    monkeypatch.setenv("RELAY_API_KEY", "fixture")
    monkeypatch.setenv("RELAY_BASE_URL", "https://relay.example.invalid/v1")
    async def run():
        s, r = setup(tmp_path, decision="auto")
        s.brain = DecisionRouter(None, s.args, r, s.retry_allowed)
        async with running(s):
            await issue(s, text)
            assert s.current.status == "verified" and s.current.name == "create_document"
            assert r.opened == [s.document] and len(calls) == 1 and not r.events
            assert len(list(tmp_path.glob("*.docx"))) == 1
            doc = Document(s.document)
            assert [p.text for p in doc.paragraphs if p.style.name == "Heading 1"] == [
                "本周工作与成果", "问题与支持需求", "下周工作计划"]
            assert len(doc.tables) == 3 and doc.tables[-1].cell(0, 2).text == "完成日期"
            assert any(k == "model_result" and v["stage"] == "draft" and v["provider"] == "gpt"
                       and v["status"] == "returned" for k,v in r.logs)
            assert "周报" not in repr(r.logs)
    asyncio.run(run())


def test_add_to_selected_document_by_copy(tmp_path):
    original = tmp_path / "source.docx"
    doc = Document()
    doc.add_paragraph("Do not disclose this paragraph.")
    doc.save(original)
    data = original.read_bytes()
    async def run():
        s, r = setup(tmp_path, document=original)
        r.draft.return_value = MEETING
        async with running(s):
            await issue(s, "在当前文档中创建一份会议纪要模板")
            assert s.current.status == "verified" and s.document != original
            assert original.read_bytes() == data
            doc = Document(s.document)
            assert doc.paragraphs[0].text == "Do not disclose this paragraph."
            assert doc.paragraphs[1].text == "会议纪要"
            assert doc.tables[0].cell(0, 1).text == "负责人"
            assert "disclose" not in repr(r.draft.await_args)
    asyncio.run(run())


def test_explicit_current_requires_a_source(tmp_path):
    async def run():
        s, r = setup(tmp_path)
        async with running(s):
            await issue(s, "在当前文档里创建一份周报模板")
            assert s.current.status == "choose_document" and not r.draft.await_count
            assert not list(tmp_path.iterdir())
    asyncio.run(run())


def test_local_weekly_with_unavailable_viewer(tmp_path):
    async def run():
        s, r = setup(tmp_path)
        r.draft.side_effect = AssertionError("Unexpected call")
        r.open_document = AsyncMock(side_effect=OSError())
        async with running(s):
            await issue(s, WEEK)
            assert s.current.status == "copy_saved" and len(Document(s.document).tables) == 3
            assert r.open_document.await_count == 1 and len(list(tmp_path.iterdir())) == 1
    asyncio.run(run())


@pytest.mark.parametrize("mode", ["preview", "interrupt", "changed", "focus", "invalid"])
def test_no_commit_on_interruption_or_invalid_plan(tmp_path, mode):
    async def run():
        s, r = setup(tmp_path)
        r.enabled = mode != "preview"
        async def generate(_):
            if mode == "interrupt":
                s.cancel("interrupted")
                await asyncio.sleep(.01)
            if mode == "changed":
                s.document = tmp_path / "another.docx"
            if mode == "focus":
                r.window = 33
            if mode == "invalid":
                return dict(MEETING, path="bad.docx")
            return MEETING
        if mode == "changed":
            s.document = tmp_path / "source.docx"
            Document().save(s.document)
        r.draft.side_effect = generate
        async with running(s):
            await issue(s, "在文档里创建一份会议纪要模板")
            assert s.current.status == {"preview":"preview", "interrupt":"interrupted",
                "changed":"document_changed", "focus":"lost_focus", "invalid":"draft_failed"}[mode]
            assert not r.opened and len(list(tmp_path.iterdir())) == int(mode == "changed")
            if mode == "preview":
                r.draft.assert_not_called()
    asyncio.run(run())


def test_manual_gemini_text_only_draft(sockets):
    async def run():
        s, _ = make()
        async with genai.Client(api_key="offline").aio as client:
            brain = Vision(client, s.args)
            job = asyncio.create_task(brain.draft("创建一个会议纪要模板"))
            await until(lambda: sockets and len(sockets[0].sent) >= 4)
            assert "image/jpeg" not in repr(sockets[0].sent)
            sockets[0].put({"toolCall": {"functionCalls": [
                {"id":"1","name":"document_draft","args":MEETING}]}})
            assert await job == MEETING
    asyncio.run(run())
