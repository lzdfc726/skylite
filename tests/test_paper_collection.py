"""Session-wide paper tasks. Real vote, IDs, citations and DOCX, isolated adapters."""
import asyncio
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock

from docx import Document
import pytest

from openskidive import notes
from openskidive.agent_browser import Article
from openskidive.agent_jobs import Job, Spec, session_command
from openskidive.agent_tools import Evidence, GPT
from openskidive.recovery import requested_outputs
from test_live_conflicts import deliver
from test_live_voice import sample
from test_phase3 import config, replace_services, setup, studio_root
from test_scheduler import running, until

NINE = "帮我把九篇论文整理成文档"


def url(n):
    return f"https://arxiv.org/abs/2612.{n:05d}"


def item(n):
    return Evidence(f"Study {n}", f"Verified abstract {n}", f"Reading note {n}", url(n), 2026)


def session(folder, count=3):
    s, r, a = setup()
    readers = replace_services(a)
    readers.gate.set()
    a.save_report = lambda data: notes.save(data, folder)
    for k in range(1, count+1):
        a.jobs[k] = Job(k, Spec(f"topic {k}", 3, f"subject {k}"), stage="complete",
                        notes=[item(i) for i in range(3*k-2, 3*k+1)],
                        answer=f"Summary {k} [1] [2] [3]", completed_at=float(k))
        a.next_id = k
    return s, r, a


async def say(s, a, phrase=NINE):
    i = a.next_id+1
    s.voice.final(sample(s), phrase)
    assert i in a.jobs and not s.current, phrase
    await asyncio.wait_for(a.jobs[i].finished.wait(), 4)
    return a.jobs[i]


@pytest.mark.parametrize("wait", [False, True])
def test_three_searches_four_lanes_to_one_word_document(tmp_path, wait):
    async def run():
        s, r, a = session(tmp_path, 0)
        s.args.asr_lanes = 4
        if wait:
            a.gpt.gate.clear()
        batches = iter(range(3))

        class Library:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            async def search(self, subject, minimum):
                start = next(batches)*3+1
                return [url(i) for i in range(start, start+3)]

            async def read(self, link):
                n = int(link.split(".")[-1])
                return Article(link, f"Study {n}", f"Evidence {n}", 2026)

        a.library = Library
        try:
            async with running(s):
                for i, subject in enumerate(("自然语言处理", "计算机视觉", "语音识别"), 1):
                    await deliver(s, r, (f"帮我找三篇{subject}相关的论文",)*4)
                    await until(lambda: i in a.jobs and a.jobs[i].stage in ("working", "complete"))
                if not wait:
                    await until(lambda: all(j.stage == "complete" for j in a.jobs.values()))
                await deliver(s, r, (NINE,)*4)
                assert 4 in a.jobs and not s.current
                j = a.jobs[4]
                if wait:
                    assert j.stage == "waiting"
                    a.gpt.gate.set()
                await asyncio.wait_for(j.finished.wait(), 4)
                assert j.stage == "complete", (j.error, r.logs[-5:])
                assert not r.events and len(a.gpt.reads) == 9
                assert a.dispatcher.tool_calls == ["parallel_tasks"]*3
                assert j.parents == ((1, 1), (2, 1), (3, 1))
                assert [v["stage"] for k, v in r.logs if k == "agent_state" and v["task"] == 4][-3:] == [
                    "collecting", "exporting", "complete"]
                doc = Document(j.document)
                assert [h.url for p in doc.paragraphs for h in p.hyperlinks] == [url(i) for i in range(1,10)]
                assert [p.text for p in doc.paragraphs if p.text.startswith("Summary")] == [
                    "Summary [1] [2] [3]", "Summary [4] [5] [6]", "Summary [7] [8] [9]"]
                assert all(n.note in [p.text for p in doc.paragraphs] for n in j.notes)
                assert len(list(tmp_path.glob("*.docx"))) == 1
                assert requested_outputs("任务二的文档", a.outputs.values()) == (j.output,)
                assert NINE not in repr(r.logs) and url(1) not in repr(r.logs)
                assert not any(k in ("model_route","task_handoff","decision") for k,v in r.logs)
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("phrase", [
    "把9篇论文整理成一个Word文档", "把刚才三组共九篇论文合并到一个文档",
    "请帮我把这九篇论文汇总成一份新的 Word 文档。", "把三个任务的论文合在一起整理成一份Word文档",
    "把任务1、2、3的论文整理成文档", "把之前搜索到的九篇论文整理成文档",
    "把刚才所有论文整理成文档", "把所有任务的结果合并为一份Word报告",
])
def test_collection_requests(phrase):
    name, _, query = session_command(phrase)
    assert name == "paper_collection" and query.export
    assert query.count == 9 or query.tasks == (1, 2, 3) or query.recent == 3 or query.all_papers


@pytest.mark.parametrize("text", [
    "把任务一和任务二写入Word", "把九篇论文整理成文档发给同事", "帮我把九篇论文写入当前文档",
    "不要帮我把九篇论文整理成文档", "把九篇论文追加到我的Word文档", "输入帮我把九篇论文整理成文档",
    "把本地九篇论文整理成文档", "打开九篇论文并整理成文档", "把九篇论文整理成文档保存到桌面",
    "把九篇论文整理成文档覆盖旧版", "帮我找九篇计算机视觉论文然后整理成文档",
    "找九篇论文整理成文档", "检索九篇论文汇总成Word文档",
    "把九篇论文整理成文档上传", "把九篇论文整理成文档并发送邮件", "帮我找六篇自然语言处理论文",
])
def test_no_collection_authority(text):
    assert not session_command(text)


@pytest.mark.parametrize("case", ["missing", "duplicate_url", "duplicate_title", "bad_url", "disabled",
                                  "source_changed", "cancel", "io_error", "missing_task"])
def test_failed_preconditions_never_emit_a_partial_file(case, tmp_path, monkeypatch):
    async def run():
        s, r, a = session(tmp_path, 2 if case == "missing" else 3)
        try:
            if case == "missing_task":
                s.voice.final(sample(s), "把任务一和任务九的论文整理成文档")
                assert len(a.jobs)==3 and not s.current and not r.events
                assert any(k=="execution_recovery" and v["error"]=="source_missing" for k,v in r.logs)
                return
            if case == "duplicate_url":
                a.jobs[2].notes[0] = replace(item(4), url=url(1)+"v2")
            if case == "duplicate_title":
                a.jobs[2].notes[0] = replace(item(4), title="  STUDY   1 ")
            if case == "bad_url":
                a.jobs[1].notes[0] = replace(item(1), url="file:///not_public")
            if case == "disabled":
                a.enabled = False
            if case == "io_error":
                a.save_report = Mock(side_effect=OSError("private detail"))
            if case in ("source_changed", "cancel"):
                async def pause(*args, **kwargs):
                    if case == "cancel":
                        a.cancel(4)
                    else:
                        a.jobs[2].rev += 1
                    return b"discard"
                monkeypatch.setattr(asyncio, "to_thread", pause)
            j = await say(s, a)
            assert j.stage in ("cancelled","blocked","preview")
            assert not r.events and not a.outputs and not list(tmp_path.iterdir())
            if case in ("missing","duplicate_url","duplicate_title"):
                assert j.error == "count_mismatch"
                assert ("6 篇" if case == "missing" else "8 篇") in j.snapshot()["error"]
            if case == "io_error":
                assert j.error == "export_failed" and a.save_report.call_count == 1
                assert "private detail" not in repr(r.logs)
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_prior_exports_are_not_counted_and_links_are_deduplicated_in_table(tmp_path):
    async def run():
        s, r, a = session(tmp_path)
        try:
            first = await say(s, a)
            a.jobs[3].notes[2] = replace(item(9), url=url(1)+"v2")
            second = await say(s, a, "把刚才所有论文整理成Word表格")
            assert second.stage == "complete" and len(second.notes) == 8
            assert Path(first.document).exists() and first.document != second.document
            doc = Document(second.document)
            rows = doc.tables[0].rows[1:]
            assert len(rows)==8 and [row.cells[2].text for row in rows] == [item(i).note for i in range(1,9)]
            assert "Summary 3 [7] [8] [1]" in [p.text for p in doc.paragraphs]
            assert [h.url for row in rows for h in row.cells[0].paragraphs[0].hyperlinks] == [url(i) for i in range(1,9)]
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("phrase,expected", [
    ("对比第一组和第三组论文", [1,2,3,7,8,9]),
    ("把任务一和任务三的论文整理成文档", [1,2,3,7,8,9]),
    ("帮我把刚才九篇论文写成一篇综述", list(range(1,10))),
    ("将之前的研究结果合并成一份综述", list(range(1,10))),
    ("从九篇里面挑出最相关的五篇", [7,5,4,8,1]),
    ("把刚才所有论文整理成表格", list(range(1,10))),
])
def test_bound_comparison_and_filtering(phrase, expected, tmp_path):
    async def run():
        s, r, a = session(tmp_path)
        try:
            a.gpt.select_papers = AsyncMock(return_value=expected)
            j = await say(s, a, phrase)
            assert j.stage=="complete", j.error
            assert [p.url for p in j.notes] == [url(i) for i in expected]
            assert bool(j.document) == ("文档" in phrase)
            assert not a.gpt.reads and not r.events
            if "挑出" in phrase:
                a.gpt.select_papers.assert_awaited_once()
            if "表格" in phrase:
                assert "编号\t论文" in j.answer
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("mode", ["delegate", "decline", "wrong_source", "invalid_summary", "changed"])
def test_collection_model_recovery_is_scoped(mode, tmp_path):
    async def run():
        s, r, a = session(tmp_path)
        async def route(serial, payload, allowed, commit):
            assert payload["sources"] == [[1,1],[2,1],[3,1]]
            assert "https" not in repr(payload)
            commit("decline" if mode == "decline" else "request_planning", "")
        a.dispatcher.choose = route
        gpt = GPT(None, r)
        a.gpt.resolve_result = gpt.resolve_result
        async def resolve(serial, system, **kw):
            if mode=="changed":
                a.jobs[1].rev += 1
            assert kw["allowed"] == ["refine_result"] and kw["delivery"] == ["export_summary"]
            return dict(request_id=serial, sources=[[1,1],[2,2],[3,1]] if mode=="wrong_source"
                        else kw["sources"], action="refine_result")
        gpt.ask = AsyncMock(side_effect=resolve)
        if mode=="invalid_summary":
            a.gpt.summarize = AsyncMock(side_effect=ValueError("missing_citation"))
        try:
            j = await say(s, a, "把九篇论文综合分析并整理成文档")
            assert not r.events and not a.gpt.reads
            assert gpt.ask.await_count == int(mode!="decline")
            assert bool(j.document) == (mode=="delegate")
            if mode=="invalid_summary":
                assert a.gpt.summarize.await_count == 2 and not j.document
            if mode=="changed":
                assert j.error=="source_changed"
            if mode=="wrong_source":
                assert j.error=="invalid_contract"
        finally:
            gpt.close()
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("indices", [[1,1], [True,2], [1,4], [1], "1,2"])
def test_invalid_model_indices_are_never_used(indices):
    gpt = GPT(None, Mock())
    gpt.ask = AsyncMock(return_value=dict(request_id="r", indices=indices))
    try:
        with pytest.raises(ValueError, match="invalid_selection"):
            asyncio.run(gpt.select_papers("r", "pick", [item(1),item(2),item(3)], 2))
    finally:
        gpt.close()


def test_hidden_studio_progress_and_word_button(studio_root, tmp_path):
    import tkinter as tk
    from types import SimpleNamespace
    from openskidive.agent_panel import AgentPanel

    async def run(root):
        s, r, a = session(tmp_path)
        try:
            panel = AgentPanel(root, SimpleNamespace(px=round), a.cancel)
            for j in a.jobs.values():
                panel.update_job(j.snapshot())
            states = []
            def receive(event, data):
                if event == "agent_task":
                    panel.update_job(data)
                    states.append(data["stage"])
            a.emit = receive
            result = await say(s, a)
            assert states == ["collecting", "exporting", "complete"]
            assert "9/9" in panel.status["text"] and panel.stop["text"] == "打开 Word"
            body = panel.body.get("1.0", "end")
            assert all(f"#{n} 第 1 版" in body for n in (1, 2, 3))
            assert result.document in body and body.count("https://arxiv.org/abs/") == 9
            assert root.state()=="withdrawn"
        finally:
            await s.brain.close()

    root = tk.Toplevel(studio_root)
    root.withdraw()
    try:
        asyncio.run(run(root))
    finally:
        root.destroy()


def test_without_history_do_not_start_a_desktop_task(tmp_path):
    async def run():
        s, r, a = session(tmp_path, 0)
        try:
            s.voice.final(sample(s), NINE)
            assert not a.jobs and not s.current and not r.events
            assert any(k=="execution_recovery" and v["error"]=="source_missing" for k,v in r.logs)
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_semantic_collection_confirmation_and_summary_repair(tmp_path):
    async def run():
        s, r, a = session(tmp_path)
        try:
            j = await say(s, a, "刚才找到的九篇论文，想要一份Word文档")
            assert j.stage=="complete" and j.document and a.dispatcher.tool_calls==["export_summary"]
            a.gpt.summarize = AsyncMock(side_effect=[ValueError("missing_citation"),
                                      "Synthesis " + " ".join(f"[{i}]" for i in range(1,10))])
            j = await say(s, a, "把九篇论文综合分析并整理成文档")
            assert j.stage == "complete" and len(j.notes)==9
            assert a.gpt.summarize.await_count == 2 and len(list(tmp_path.glob("*.docx"))) == 2
            assert any(k=="execution_recovery" and v["reason"]=="invalid_summary" for k,v in r.logs)
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_count_below_search_limit_can_also_span_jobs(tmp_path):
    async def run():
        s, r, a = session(tmp_path, 2)
        try:
            for j in a.jobs.values():
                j.notes = j.notes[:2]
                j.spec = replace(j.spec, count=2)
                j.answer = "Two sources [1] [2]"
            j = await say(s, a, "把四篇论文整理成文档")
            assert j.stage=="complete" and j.parents==((1,1),(2,1))
            assert [n.url for n in j.notes]==[url(i) for i in (1,2,4,5)]
        finally:
            await s.brain.close()
    asyncio.run(run())
