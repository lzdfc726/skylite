"""Replay complete utterances from the ASR ballot to the guarded Word opener."""
import asyncio
import gc
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from docx import Document

from openskidive import academic, agent_browser, notes, objectives
from openskidive.metrics import clock
from openskidive.voice_race import Race
from openskidive.agent_jobs import END
from openskidive.scheduler import Request
from test_live_voice import sample
from test_phase3 import config, setup, replace_services
from test_phase3_semantic_scope import Public, PAGE, say
from test_scheduler import running, until, frame

SUBJECT = "计算机视觉"
SEARCH = "打开谷歌学术，帮我找三篇关于计算机视觉的论文"
DOC = "整理成新的Word摘要文档"
OPEN = "打开它"
FULL = SEARCH + "，然后" + DOC + "，最后" + OPEN


@pytest.fixture(scope="module", autouse=True)
def cleanup():
    yield
    gc.collect()


def answer(q, *, document=DOC, opening=OPEN, prior=False):
    return dict(request_id=str(q.serial), kind="paper_result" if prior else "research",
                target="" if prior else SUBJECT, outcome=q.goal, done_when="results",
                source=q.previous_papers["id"] if prior else "谷歌学术" if "谷歌学术" in q.goal else "",
                quantity="三", document_request=document, open_request=opening)


def env(tmp_path, *, live=True, enabled=True):
    s,r,a = setup(enabled=live,background=enabled)
    s.args.asr_lanes=4
    r.read=lambda: frame(window=r.window)
    r.open_document=AsyncMock(return_value="document_ready")
    readers=replace_services(a)
    readers.gate.set()
    a.save_report=lambda data:notes.save(data,tmp_path)
    return s,r,a,readers


@pytest.mark.parametrize("case", ["success","preview","repair","save_only","focus","interrupt","cancel","disabled","broken"])
def test_full_turn_and_real_word(tmp_path, case):
    async def run():
        s,r,a,readers=env(tmp_path,live=case!="preview",enabled=case!="disabled")
        lib=Public(PAGE)
        a.library=lambda:lib
        if case in ("focus","interrupt","cancel"):
            readers.gate.clear()
        if case=="broken":
            a.save_report=lambda _: (_ for _ in ()).throw(OSError("disk"))
        phrase = FULL if case!="save_only" else SEARCH+"，接着"+DOC
        calls=[]
        async def live(q):
            calls.append("live")
            assert q.goal==phrase and q.research_enabled
            return answer(q,document="" if case=="repair" else DOC,opening="" if case in ("save_only","repair") else OPEN)
        async def gpt(q):
            calls.append("gpt")
            assert q.previous_issue=="research_missing_delivery"
            return answer(q)
        s.brain.backends["gemini"].plan_goal=live
        s.brain.backends["gpt"].plan_goal=gpt
        try:
            async with running(s):
                await say(s,phrase)
                await until(lambda: a.jobs or not s.voice.pending)
                assert a.jobs, r.logs[-8:]
                assert calls==(["live","gpt"] if case=="repair" else ["live"])
                j=a.jobs[1]
                if case=="disabled":
                    await until(lambda:j.stage in END)
                    assert j.stage=="preview" and not lib.hits
                    assert not list(tmp_path.iterdir()) and not r.open_document.called
                    return
                if case in ("focus","interrupt","cancel"):
                    await until(lambda:readers.active>0)
                    if case=="focus":
                        r.window+=1
                    elif case=="interrupt":
                        s.voice.command_epoch+=1
                    else:
                        s.voice.final(sample(s),"取消全部任务")
                    readers.gate.set()
                await until(lambda:j.stage in END)
                if case in ("cancel","broken"):
                    assert j.stage in ("cancelled","blocked") and not a.outputs
                    assert not r.open_document.called and not list(tmp_path.iterdir())
                    return
                assert j.stage=="complete",j.error
                assert len(a.jobs)==len(a.outputs)==1 and len(j.notes)==3
                path=j.output.checked()
                assert list(tmp_path.glob("*.docx"))==[path]
                body=" ".join(p.text for p in Document(path).paragraphs)
                assert all(n.title in body for n in j.notes)
                assert "检索页片段" in body
                if case in ("focus","interrupt","save_only"):
                    if case!="save_only":
                        await until(lambda:any(k=="document_continuation" and v["status"]=="deferred" for k,v in r.logs))
                        assert j.opening == "deferred"
                    assert not r.open_document.called
                else:
                    await until(lambda:s.current and s.done.is_set())
                    if case=="preview":
                        assert s.current.status=="preview" and not r.open_document.called
                        assert ("agent_output",j.id) in r.events3
                    else:
                        r.open_document.assert_awaited_once()
                        assert r.open_document.await_args.args[1]==path
                        assert s.current.status=="document_ready"
                        await until(lambda:j.opening == "opened")
                assert not r.events
                assert phrase not in repr(r.logs) and path.name not in repr(r.logs)
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_prior_evidence_reused_without_research(tmp_path):
    async def run():
        s,r,a,readers=env(tmp_path)
        a.library=lambda:Public(PAGE)
        doc="总结成一份Word文档"
        phrase="把刚才查到的三篇论文"+doc+"，然后"+OPEN
        async def live(q):
            assert q.previous_papers==dict(id="papers-1-1",task=1,revision=1,count=3)
            return answer(q,prior=True,document=doc)
        s.brain.backends["gemini"].plan_goal=live
        try:
            async with running(s):
                await say(s,"在谷歌学术找三篇关于计算机视觉的论文")
                await until(lambda:a.jobs and a.jobs[1].stage in END)
                assert len(readers.reads)==3
                s.document=tmp_path/"other.docx"
                await say(s,phrase)
                await until(lambda:s.current and s.done.is_set() or len(a.jobs)>1 and a.jobs[2].stage=="blocked")
                assert a.jobs[2].stage=="complete" and len(readers.reads)==3, a.jobs[2].error
                assert a.jobs[2].source==(1,1) and a.jobs[2].notes==a.jobs[1].notes
                r.open_document.assert_awaited_once()
                assert r.open_document.await_args.args[1]==a.jobs[2].output.path
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("text,doc,opening", [
    (SEARCH,"",""),
    ("打开谷歌学术，挑三篇计算机视觉文章，然后比较方法","",""),
    ("找三篇计算机视觉论文，接着保存为Word文件","保存为Word文件",""),
    (FULL,DOC,OPEN),
    ("找三篇计算机视觉相关的论文，做成文档给我看看，然后打开这个文档","做成文档","打开这个文档"),
])
def test_control_words_do_not_block_public_search(text,doc,opening):
    q=Request(1,1,1,"review",0,None,goal=text,fallback="unknown",research_enabled=True)
    spec=objectives.bind_plan(q,answer(q,document=doc,opening=opening))
    assert spec.count==3 and spec.subject==SUBJECT
    assert ("export_summary" in spec.steps)==bool(doc)
    assert ("open_document" in spec.steps)==bool(opening)


@pytest.mark.parametrize("text,doc,opening", [
    (SEARCH,DOC,OPEN), (SEARCH+"然后"+DOC,DOC,"打开"),
    (FULL,"",""), (FULL,DOC,""), (FULL+"并发给别人",DOC,OPEN),
    (FULL.replace(OPEN,"打开计算器"),DOC,"打开计算器"),
    (FULL.replace(OPEN,"打开计算器"),DOC,"打开"),
    (FULL.replace(OPEN,"打开D:\\private.docx"),DOC,"打开"),
    ("不要"+FULL,DOC,OPEN),
])
def test_delivery_cannot_expand_permissions(text,doc,opening):
    q=Request(1,1,1,"review",0,None,goal=text,fallback="unknown",research_enabled=True)
    with pytest.raises(objectives.InvalidContract):
        objectives.bind_plan(q,answer(q,document=doc,opening=opening))


def test_rank_public_candidates_before_truncation():
    base = agent_browser.ARXIV
    def row(i,title="",abstract=""):
        return (f'<li class="arxiv-result"><a href="/abs/2612.{i:05}">record</a>'
                f'<p class="title is-5">{title}</p><p>{abstract}</p></li>')
    html = "".join(row(i,"Machine learning") for i in range(19))
    html += row(19,abstract="Machine translation") + row(20,"Machine Translation")
    html += row(21,"machine translation") + row(21,"duplicate")
    ranked = agent_browser.links(html,base,"machine translation")
    assert len(set(ranked)) == len(ranked) == 16
    assert ranked[:4] == [f"{base}/abs/2612.{i:05}" for i in (20,21,19,0)]


@pytest.mark.parametrize("text",["打开论文摘要文档","打开刚才生成的文档","请把刚才的摘要打包成一份 Word 给我"])
def test_single_scope_is_preserved(text):
    assert not academic.plan_candidate(text)


@pytest.mark.parametrize("case", ["read", "partial_only", "conflict", "write", "desktop", "clipped"])
def test_one_final_may_only_authorize_a_corroborated_public_read(tmp_path,case):
    async def run():
        s,r,a,_=env(tmp_path)
        s.args.timeout=10
        lib=Public(PAGE)
        a.library=lambda:lib
        text=FULL if case=="write" else ("帮我打开计算器" if case=="desktop" else SEARCH)
        calls=[]
        async def live(q):
            calls.append(q.goal)
            if case=="desktop":
                return dict(request_id=str(q.serial),kind="task",target="",outcome=q.goal,done_when="state")
            return answer(q) if case=="write" else answer(q,document="",opening="")
        s.brain.backends["gemini"].plan_goal=live
        s.brain.backends["gpt"].plan_goal=live
        race=Race(s.voice,None,None)
        p=sample(s)
        p.endpoint=p.sent=clock()-7.86
        p.last=p.acoustic=p.endpoint-.6
        p.start=p.last-4.945
        p.ended.set()
        async def fanout(ballot,inputs,results):
            if case=="clipped":
                ballot.cutoffs[race.lanes[-1]]=p.last-.1
        async def exchange(channel,lane,speech,frames,results):
            final=lane.name=="D" and case!="partial_only"
            words="换个话题" if case=="conflict" and lane.name=="A" else text
            results.put_nowait((lane,words,final,clock() if final else None))
            if not final:
                await asyncio.Future()
        race.fanout,race.exchange=fanout,exchange
        try:
            async with running(s):
                await asyncio.wait_for(race.process(p),1)
                await until(lambda:not s.voice.pending)
                if case=="read":
                    assert calls==[text] and a.jobs, r.logs
                    await until(lambda:a.jobs[1].stage in END)
                    assert a.jobs[1].stage=="complete" and len(a.jobs[1].notes)==3
                else:
                    assert not a.jobs and not lib.hits
                    if case=="write":
                        assert calls==[text]
                    if case in ("partial_only","conflict","clipped"):
                        assert not calls
                assert not r.events and not r.open_document.called and not list(tmp_path.iterdir())
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("noise", [True,False])
def test_retry_retains_ownership_only_for_transient_audio(tmp_path,noise):
    async def run():
        s,r,a,_=env(tmp_path)
        a.library=lambda:Public(PAGE)
        calls=[]
        other=[]
        async def live(q):
            p=sample(s)
            p.transient=noise
            p.queued=True
            p.sequence=42
            p.start=clock()
            other.append(p)
            return answer(q,document="",opening="")
        async def gpt(q):
            calls.append(q.previous_issue)
            return answer(q)
        s.brain.backends["gemini"].plan_goal=live
        s.brain.backends["gpt"].plan_goal=gpt
        try:
            async with running(s):
                await say(s,FULL)
                await until(lambda:other and not s.voice.reviewing)
                assert calls==(["research_missing_delivery"] if noise else []), r.logs
                assert bool(a.jobs)==noise
                if noise:
                    await until(lambda:a.jobs[1].stage in END)
                    assert a.jobs[1].stage=="complete"
                assert not r.open_document.called
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_fresh_query_with_pronoun_cannot_export_previous_job(tmp_path):
    async def run():
        s,r,a,readers=env(tmp_path)
        doc="整理成Word文档"
        utterance="帮我找三篇关于计算机视觉的论文然后把它们"+doc
        calls=[]
        async def live(q):
            calls.append(q.goal)
            return answer(q,document=doc,opening="")
        s.brain.backends["gemini"].plan_goal=live
        try:
            async with running(s):
                a.library=lambda:Public(PAGE)
                await say(s,"在谷歌学术找三篇关于语音识别的论文")
                await until(lambda:a.jobs and a.jobs[1].stage in END)
                rows="".join(f'<li class="arxiv-result"><a href="/abs/2612.{i:05}">record</a></li>'
                             for i in range(1,7))
                pages=[f'<meta name="citation_title" content="Study {i}"><blockquote class="abstract">'
                       +f"Article number {i} reports a new method for object detection in natural images.</blockquote>"
                       for i in range(1,4)]
                a.library=lambda:Public(rows,*pages)
                async def keywords(serial, data, allowed, commit):
                    assert data["utterance"] == utterance and data["topic"] == SUBJECT
                    assert data["delivery"] == ["export_summary"] and data["operations"] == ["read", "summarize"]
                    commit(allowed[0],"computer vision")
                a.dispatcher.choose=keywords
                await say(s,utterance)
                await until(lambda:not s.voice.pending)
                assert calls==[utterance] and len(a.jobs)==2, r.logs
                await until(lambda:a.jobs[2].stage in END)
                assert a.jobs[2].stage=="complete",a.jobs[2].error
                assert not a.jobs[2].source and len(readers.reads)==6
                assert a.jobs[2].spec.topic==SUBJECT and a.jobs[2].keywords=="computer vision"
                assert a.jobs[2].output.checked().is_file() and not r.open_document.called
        finally:
            await s.brain.close()
    asyncio.run(run())
