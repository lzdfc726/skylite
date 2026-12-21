"""Model-selected outcomes across sessions, using no desktop actions or remote APIs."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from docx import Document
import pytest

from openskidive import academic, notes, objectives
from openskidive.agent_jobs import Job, parse
from openskidive.agent_tools import Evidence
from openskidive.recovery import Output
from test_live_voice import sample
from test_phase3 import config, setup, GOAL, studio_root
from test_phase3_semantic_scope import say
from test_scheduler import running, until, frame

QUESTION = "你找到的第一篇论文的网址在哪儿？"


def result(task=1):
    return Job(task,parse(GOAL),stage="complete",answer="Original summary [1] [2] [3]",
               notes=[Evidence(f"Title {task}-{i}",f"Excerpt {i}",f"Reading note {i}",
                               f"https://arxiv.org/abs/2612.{task:02}{i:03}",2020+i) for i in [3,1,2]])


def env(*, with_result=True):
    s,r,a=setup()
    s.args.asr_lanes=4
    if with_result:
        a.next_id=1
        a.jobs[1]=result()
    r.read=Mock(side_effect=AssertionError("conversation must not fetch pixels"))
    r.open_document=AsyncMock(side_effect=AssertionError("no open"))
    for backend in s.brain.backends.values():
        backend.decide=AsyncMock(side_effect=AssertionError("no actor"))
    a.dispatcher.choose=AsyncMock(side_effect=AssertionError("no redispatch"))
    return s,r,a


def reply(q, *, target="r1v1", field="url", item="1"):
    return dict(request_id=str(q.serial),kind="read_result",target=target,
                outcome=q.goal,done_when="answer",field=field,item=item)


def answers(r):
    return [v for k,v in r.events3 if k=="answer"]


def no_action(s,r,a,*,background_capture=False):
    assert not r.events and not s.current and not r.open_document.called
    assert not a.dispatcher.choose.called
    if not background_capture:
        r.read.assert_not_called()
    assert not any(b.decide.called for b in s.brain.backends.values())


@pytest.mark.parametrize("surface",["word","browser","none"])
def test_query_after_export_uses_exact_published_order(tmp_path,surface):
    async def run():
        s,r,a=env()
        j=a.jobs[1]
        # The independent capture loop keeps ticking while the actor is idle.
        r.read=lambda:frame(window=r.window)
        path=notes.save(notes.paper_summary(j.answer,j.notes),tmp_path)
        j.output=Output(1,1,0,path,Output.stamp(path))
        a.outputs[1]=j.output
        j.document=str(path)
        urls=[link.url for p in Document(path).paragraphs for link in p.hyperlinks]
        if surface=="word":
            s.document=path
        calls=[]
        async def live(prompt,system,name,schema):
            data=json.loads(prompt)
            calls.append(data)
            assert name=="plan_goal" and "read_result" in schema["properties"]["kind"]["enum"]
            assert "A question seeking information" in system
            assert not any(v in prompt for v in (str(path),path.name,j.answer,j.notes[0].url,j.notes[0].title))
            entry,=data["catalog"]
            assert entry["selected_document"]==(surface=="word")
            assert "url" in entry["item_fields"] and entry["items"]==3
            if len(calls)==2:
                assert entry["last_read"]==dict(item=1,field="url")
            return dict(request_id=data["request_id"],kind="read_result",target=entry["id"],
                        **({"field":"url"} if len(calls)==1 else {}), item=str(len(calls)),
                        outcome=data["utterance"],done_when="answer")
        s.brain.backends["gemini"]._content_json=live
        try:
            async with running(s):
                for i,text in enumerate((QUESTION,"那第二篇呢？")):
                    p=sample(s)
                    p.on_web=surface=="browser"
                    p.window_title={"word":"Word","browser":"ACL Anthology","none":None}[surface]
                    s.voice.final(p,text)
                    await until(lambda:not s.voice.pending)
                    assert answers(r)[-1]==f"[{i+1}] {urls[i]}"
                    assert p.trace["route"]=="answer"
                assert len(calls)==2 and len(a.jobs)==1
                assert not any(x in repr(r.logs) for x in (QUESTION,urls[0],j.answer))
                assert list(tmp_path.iterdir())==[path]
                no_action(s,r,a,background_capture=True)
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("field,item,value",[
    ("title","2","Title 1-1"),("year","3","2022"),("note","1","Reading note 3"),
    ("quote","1","Excerpt 3"),("count","","3"),("summary","","Original summary"),
    ("url","","https://arxiv.org/abs/2612.01002")])
def test_same_words_can_select_different_projections(field,item,value):
    async def run():
        s,r,a=env()
        async def live(q):
            return reply(q,field=field,item=item)
        s.brain.backends["gemini"].plan_goal=live
        try:
            await say(s,"前面的那个呢？")
            await until(lambda:not s.voice.pending)
            assert value in answers(r)[0] and len(a.jobs)==1
            no_action(s,r,a)
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("case",["direct","delegate","repair","invalid","cancel","drift","second","changed"])
def test_decision_is_terminal_and_cannot_inject_input(case):
    async def run():
        s,r,a=env(with_result=case!="direct")
        if case=="second":
            a.jobs[2]=result(2)
        calls=[]
        async def live(q):
            calls.append("live")
            if case=="direct":
                return dict(request_id=str(q.serial),kind="answer",target="",outcome=q.goal,
                            text="打开记事本",done_when="answer")
            if case=="delegate":
                return dict(request_id=str(q.serial),kind="request_planning",target="",outcome="",done_when="none")
            if case=="cancel":
                raise ValueError("cancelled_proposal")
            if case=="drift":
                r.window+=1
            if case=="changed":
                a.jobs[1].rev+=1
            if case=="invalid":
                return reply(q,field="__dict__")
            return reply(q,item="100" if case=="repair" else "1",target="r2v1" if case=="second" else "r1v1")
        async def gpt(q):
            calls.append("gpt")
            if case=="invalid":
                return reply(q,target="unknown")
            return reply(q)
        s.brain.backends["gemini"].plan_goal=live
        s.brain.backends["gpt"].plan_goal=gpt
        try:
            await say(s,"你能做什么" if case=="direct" else QUESTION)
            await until(lambda:not s.voice.pending)
            assert calls==(["live","gpt"] if case in ("delegate","repair","invalid") else ["live"])
            if case in ("cancel","invalid"):
                assert not answers(r)
            elif case=="direct":
                assert answers(r)==["打开记事本"]
            elif case=="changed":
                assert "失效" in answers(r)[0] and not a.last_read
            else:
                assert a.jobs[2 if case=="second" else 1].notes[0].url in answers(r)[0]
            no_action(s,r,a)
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("case",["explain","malicious","interrupt","stale"])
def test_only_selected_evidence_reaches_the_read_only_worker(case):
    async def run():
        s,r,a=env()
        s.document="elsewhere.docx"
        entered=asyncio.Event()
        async def live(q):
            return dict(request_id=str(q.serial),kind="analyze_result",target="r1v1",outcome=q.goal,
                        done_when="answer",item="2")
        async def ask(serial,system,**data):
            entered.set()
            assert [v["index"] for v in data["records"]]==[2]
            assert not data["summary"] and "https://" not in repr(data)
            if case=="stale":
                a.jobs[1].rev+=1
            if case=="interrupt":
                await asyncio.Future()
            text="https://untrusted.invalid/" if case=="malicious" else "来自第二项的解释 [2]"
            return dict(request_id=serial,text=text)
        s.brain.backends["gemini"].plan_goal=live
        a.gpt.ask=ask
        try:
            await say(s,"帮我分析一下这几篇结果")
            await until(entered.is_set)
            if case=="interrupt":
                s.voice.final(sample(s),"停止")
            await until(lambda:not s.voice.pending)
            if case=="explain":
                assert answers(r)==["来自第二项的解释 [2]"]
            elif case=="interrupt":
                assert not answers(r)
            else:
                assert answers(r) and "https" not in repr(answers(r)) and not a.last_read
            assert len(a.jobs)==1
            no_action(s,r,a)
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_ordinal_is_not_a_search_quantity():
    assert academic.amounts(QUESTION)==[]
    assert academic.amounts("第 1 篇") == []
    assert academic.amounts("找三篇论文，比较第一篇和第二篇")==["三"]


@pytest.mark.parametrize("kind", ["read_result","analyze_result","answer"])
def test_same_utterance_cannot_force_a_desktop_decision(kind):
    async def run():
        s,r,a=env()
        async def live(q):
            assert {"answer","read_result","analyze_result","task"} <= set(
                objectives.planning_contract(q).kinds)
            data=dict(request_id=str(q.serial),kind=kind,outcome=q.goal,done_when="answer",target="r1v1")
            if kind=="read_result":
                data["field"]="year"
            if kind=="answer":
                data.update(target="",text="直接答复")
            return data
        s.brain.backends["gemini"].plan_goal=live
        a.gpt.answer=AsyncMock(return_value="综合答复")
        try:
            await say(s,"前面的那个呢？")
            await until(lambda:not s.voice.pending)
            assert a.gpt.answer.await_count==int(kind=="analyze_result")
            expected={"read_result":"2023", "analyze_result":"综合答复","answer":"直接答复"}[kind]
            assert expected in answers(r)[0]
            no_action(s,r,a)
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_echo_is_not_an_answer():
    async def run():
        s,r,a=env(with_result=False)
        async def echo(q):
            return dict(request_id=str(q.serial),kind="answer",target="",outcome=q.goal,
                        done_when="answer",text=q.goal)
        async def backup(q):
            assert q.previous_issue == "answer_content"
            assert set(objectives.planning_contract(q).kinds)=={"ignore","clarify","answer"}
            return dict(request_id=str(q.serial),kind="answer",target="",outcome=q.goal,
                        done_when="answer",text="可以根据已经完成的任务回答追问。")
        s.brain.backends["gemini"].plan_goal=echo
        s.brain.backends["gpt"].plan_goal=backup
        try:
            await say(s,"给我讲讲你能做什么")
            await until(lambda:not s.voice.pending)
            assert answers(r)==["可以根据已经完成的任务回答追问。"]
            no_action(s,r,a)
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_invalid_read_cannot_delegate_an_action():
    async def run():
        s,r,a=env()
        async def live(q):
            return reply(q,item="100")
        async def gpt(q):
            assert q.answer_only and "task" not in objectives.planning_contract(q).kinds
            return dict(request_id=str(q.serial),kind="task",target="",outcome=q.goal,done_when="state")
        s.brain.backends["gemini"].plan_goal=live
        backup=s.brain.backends["gpt"].plan_goal=AsyncMock(side_effect=gpt)
        try:
            await say(s,QUESTION)
            await until(lambda:not s.voice.pending)
            backup.assert_awaited_once()
            assert not answers(r)
            no_action(s,r,a)
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_panel_keeps_answer_on_same_revision_only(studio_root):
    import tkinter as tk
    from openskidive.agent_panel import AgentPanel
    root=tk.Toplevel(studio_root)
    root.withdraw()
    try:
        panel=AgentPanel(root,SimpleNamespace(px=round),lambda *_:None)
        job=result()
        panel.update_job(job.snapshot())
        panel.show_answer(dict(task=1,revision=1,text="Answer text"))
        assert panel.body.get("1.0","end").startswith("追问答复\nAnswer text")
        panel.update_job(job.snapshot())
        assert "Answer text" in panel.body.get("1.0","end")
        job.rev+=1
        panel.update_job(job.snapshot())
        panel.show_answer(dict(task=1,revision=1,text="Answer text"))
        assert "Answer text" not in panel.body.get("1.0","end")
    finally:
        root.destroy()
