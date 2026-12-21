"""Final transcript -> planner -> task manager -> public evidence. No microphone or remote calls."""
import asyncio
import json
from unittest.mock import AsyncMock
from urllib.parse import quote_plus

import pytest

from openskidive import academic, agent_browser, tasks, search, objectives
from openskidive.agent_jobs import parse, END
from openskidive.agent_browser import Library, SCHOLAR, canonical
from openskidive.metrics import clock
from openskidive.routing import Proposal
from openskidive.scheduler import Request
from openskidive.voice_race import LANES, REVIEW, Race
from test_phase3 import setup, config, replace_services, studio_root
from test_providers import call, sockets
from test_scheduler import running, until, frame
from test_live_voice import sample

GOAL = "在谷歌学术里面找三篇文章"
TOPIC = "机器翻译"
FULL = "在谷歌学术里找三篇关于机器翻译的文章"
FREE = "我对机器翻译感兴趣，谷歌学术上挑三篇看看"
PAGE = "".join(f'<div class="gs_ri"><h3 class="gs_rt"><a href="https://untrusted.invalid/{i}">'
               f'Individual study number {i}</a></h3><div class="gs_a">Author - 2024</div>'
               f'<div class="gs_rs">An excerpt on machine translation from record {i}.</div></div>'
               for i in [1, 1, 2, 3, 4])


class Public(Library):
    def __init__(self, *pages):
        super().__init__()
        self.pages = list(pages) or [PAGE]
        self.hits = []

    async def page(self, url):
        self.hits.append(url)
        result = self.pages.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


async def say(s, raw):
    p = sample(s)
    p.sent = p.endpoint = clock()
    p.ended.set()
    race = Race(s.voice, None, None)

    async def exchange(channel, lane, speech, frames, results):
        assert lane is not REVIEW
        results.put_nowait((lane, raw, True, clock()))

    race.exchange = exchange
    await asyncio.wait_for(race.process(p), 2)
    return p


def rig(*pages):
    s, r, a = setup()
    r.read = lambda: frame(window=r.window)
    s.args.asr_lanes = 4
    replace_services(a).gate.set()
    public = Public(*pages)
    a.library = lambda: public
    return s, r, a, public


def research(req, **changes):
    return dict(dict(request_id=str(req.serial), kind="research", target=TOPIC,
                     outcome=req.goal, done_when="results", source="谷歌学术", quantity="三"), **changes)


@pytest.mark.parametrize("reply", ["机器翻译", "主题是机器翻译", "停止", "打开计算器"])
def test_missing_topic_is_scoped_to_one_reply(reply):
    async def run():
        s,r,a,lib = rig()
        try:
            async with running(s):
                await say(s, GOAL)
                assert s.voice.question and s.voice.question.paper.platform == "scholar"
                assert not a.jobs and not lib.hits and not r.events
                await say(s, reply)
                assert not s.voice.question
                if reply in ("停止", "打开计算器"):
                    assert not lib.hits and not a.jobs
                    return
                await until(lambda: a.jobs and a.jobs[1].stage in END)
                job = a.jobs[1]
                assert job.stage == "complete", job.error
                assert len(job.notes) == 3 and job.keywords == TOPIC
                assert lib.hits == [SCHOLAR+quote_plus(TOPIC)]
                assert all(canonical(n.url).startswith(SCHOLAR) for n in job.notes)
                assert job.context()["material"] == "includes_search_snippets"
                assert not r.events
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("text,case", [(FREE,"ok"), (FREE,"wrong_count"), (FREE,"dropped_source"),
    (FREE,"twice_bad"), (FREE,"ignore"), (FREE,"drift"), ("给我推荐三篇机器翻译的经典读物","unscoped"),
    ("劳烦帮我从谷歌学术挑三篇机器翻译方向的读物","ok"), ("给我推荐机器翻译的入门论文","implicit")])
def test_free_form_turn_is_reviewed_before_dispatch(text,case):
    async def run():
        s,r,a,lib=rig()
        seen=[]
        async def live(req):
            seen.append("gemini")
            assert req.research_enabled and req.goal == text
            if case == "ignore":
                return dict(request_id=str(req.serial),kind="ignore",target="",outcome="",done_when="none")
            if case == "drift":
                r.window += 1
            if case == "dropped_source":
                return research(req, source="")
            if case == "unscoped":
                return research(req, source="")
            if case == "implicit":
                return research(req, source="", quantity="")
            return research(req, quantity="三" if case == "ok" else "五")

        async def gpt(prompt, system, name, schema, *, image=None):
            data = json.loads(prompt)
            seen.append("gpt")
            assert data["utterance"] == text and image is None
            assert data["previous_issue"] in ("research_source","research_count")
            assert "research" in schema["properties"]["kind"]["enum"]
            return dict(request_id=data["request_id"],kind="research",target="编造的词" if case=="twice_bad" else TOPIC,
                        source="谷歌学术",quantity="三",outcome=text,done_when="results")
        s.brain.backends["gemini"].plan_goal = live
        s.brain.backends["gpt"]._content_json = gpt
        if case in ("unscoped","implicit"):
            replace_services(a).gate.set()
        try:
            async with running(s):
                await say(s, text)
                await until(lambda: not s.voice.pending)
                assert seen == (["gemini","gpt"] if case in ("wrong_count","twice_bad","dropped_source") else ["gemini"])
                assert not r.events
                if case in ("ignore","twice_bad","drift"):
                    assert not a.jobs and not lib.hits
                else:
                    await until(lambda: a.jobs and a.jobs[1].stage in END)
                    j=a.jobs[1]
                    assert j.spec.topic == TOPIC and j.stage == "complete", j.error
                    assert j.spec.platform == ("" if case in ("unscoped","implicit") else "scholar")
                    assert j.spec.count == 3 and len(j.notes)==3
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("change", [dict(quantity="二"),dict(source="PubMed"),dict(source=""),
    dict(target="语音识别"),dict(target="谷歌学术"),dict(outcome="打开浏览器"),dict(extra="input")])
def test_proposal_cannot_replace_operands(change):
    q=Request(1,1,1,"review",0,None,goal=FREE,fallback="unknown",research_enabled=True)
    with pytest.raises(objectives.InvalidContract):
        objectives.bind_plan(q,research(q,**change))


def test_scopes_and_direct_paths():
    assert not parse(FREE)
    assert parse(FULL).platform=="scholar"
    assert tasks.options(GOAL,None)[1]==("https://scholar.google.com/",)
    assert tasks.options("Google Scholar",None)[1]==("https://scholar.google.com/",)
    assert tasks.shortcut("打开谷歌学术")[1]["site"]=="https://scholar.google.com/"
    assert search.targeted("在谷歌学术里面搜索机器翻译")==("scholar",TOPIC)
    assert search.targeted("在谷歌搜索港股")==("google","港股")
    assert academic.bind("On PubMed I need three articles about MRI","PubMed","three","MRI").count==3
    assert not agent_browser.permitted(SCHOLAR+"query&other=x")
    assert len(agent_browser.scholar_results(PAGE))==4


def test_real_sdk_to_evidence_and_in_memory_document(sockets):
    """Keep actual SDK, planner, validation, GPT prompts and document serializer."""
    from google import genai
    from io import BytesIO
    from docx import Document
    from openskidive.notes import paper_summary

    async def run():
        async with genai.Client(api_key="offline").aio as client:
            s,r,a = setup(client)
            s.args.asr_lanes=4
            r.read=lambda: frame(window=r.window)
            lib=Public()
            a.library=lambda:lib
            stages=[]
            def relay(prompt,image,system,**kw):
                assert image is None
                data=json.loads(prompt)
                key=data["request_id"]
                if "utterance" in data:
                    assert data["previous_issue"]=="research_count" and data["utterance"]==FREE
                    stages.append("repair")
                    return dict(request_id=key,kind="research",target=TOPIC,outcome=FREE,
                                done_when="results",source="谷歌学术",quantity="三")
                if "snippet" in data:
                    assert "abstract" not in data and "snippet" in system
                    stages.append("read")
                    return dict(request_id=key,relevant=True,quote=data["snippet"],note="与机器翻译有关的检索片段")
                assert data["source_type"]=="includes_search_snippets"
                assert all(item["snippet"] for item in data["items"])
                stages.append("summary")
                return dict(request_id=key,text="三篇检索结果涉及机器翻译 [1] [2] [3]")
            s.brain.backends["gpt"]._relay=relay
            try:
                async with running(s):
                    speech=await say(s,FREE)
                    await until(lambda:sockets and len(sockets[0].sent)>=4)
                    assert "research" in repr(sockets[0].sent[0])
                    sockets[0].put(call("plan_goal",speech.trace["review_request"],
                        kind="research", target=TOPIC, outcome=FREE, done_when="results",
                        source="谷歌学术", quantity="五"))
                    await until(lambda:len(sockets)>1 and len(sockets[1].sent)>=4)
                    sockets[1].put(call("parallel_tasks","p3-1"))
                    await until(lambda:a.jobs[1].stage in END)
                    job=a.jobs[1]
                    assert job.stage=="complete",job.error
                    assert stages==["repair","read","read","read","summary"]
                    assert not r.events and all("image/jpeg" not in repr(w.sent) for w in sockets)
                    data=paper_summary(job.answer,job.notes)
                    assert "检索页片段" in "".join(p.text for p in Document(BytesIO(data)).paragraphs)
            finally:
                await s.brain.close()
    asyncio.run(run())


def test_panel_resume_never_uses_an_old_prompt(studio_root):
    from types import SimpleNamespace
    import tkinter as tk
    from openskidive.agent_panel import AgentPanel
    from openskidive.agent_jobs import Job
    root=tk.Toplevel(studio_root)
    root.withdraw()
    try:
        taps=[]
        panel=AgentPanel(root,SimpleNamespace(px=round),lambda *_:None,lambda *key:taps.append(key))
        job=Job(2,parse(FULL),stage="verification",error="source_verification",prompt=1,proceed=asyncio.Event())
        panel.update_job(job.snapshot())
        assert panel.proceed["text"]=="打开验证页"
        panel.proceed.invoke()
        job.stage,job.prompt="verifying",2
        panel.update_job(job.snapshot())
        assert panel.proceed["text"]=="继续读取"
        panel.proceed.invoke()
        assert taps==[(2,1,1),(2,1,2)]
        job.stage="cancelled"
        panel.update_job(job.snapshot())
        assert not panel.proceed.place_info()
    finally:
        root.destroy()


@pytest.mark.parametrize("reason", ["source_limited","source_verification","source_unavailable","cancel"])
def test_same_job_resume(reason):
    async def run():
        challenge = reason=="source_verification"
        s,r,a,lib=rig(*([ValueError("source_unavailable")]*2 if reason=="source_unavailable" else
                        ['<form id="captcha-form">check</form>' if challenge else ValueError("source_limited")]), PAGE)
        async def manual(url):
            assert url==lib.hits[0]
            await lib.assist("verifying","source_verification")
            return PAGE
        lib._verified_page = manual
        a.can_resume=True
        try:
            tid=a.submit(parse(FULL))
            j=a.jobs[tid]
            await until(lambda:j.proceed is not None)
            assert not a.resume(tid, j.rev+1, j.prompt)
            assert not a.resume(tid, j.rev, j.prompt-1)
            if reason=="cancel":
                a.cancel(tid)
                assert not a.resume(tid,j.rev,j.prompt)
                assert j.stage=="cancelled" and len(lib.hits)==1
                return
            assert a.resume(tid,j.rev,j.prompt)
            assert not a.resume(tid,j.rev,j.prompt)
            if challenge:
                await until(lambda:j.stage=="verifying")
                assert not a.resume(tid,j.rev,1)
                assert a.resume(tid,j.rev,j.prompt)
            await until(lambda:j.stage in END)
            assert j.stage=="complete",j.error
            assert set(lib.hits)=={SCHOLAR+quote_plus(TOPIC)}
            assert len(j.notes)==3 and len(a.jobs)==1
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("provider", ["scholar","arxiv","pubmed"])
def test_access_errors_preserve_scope(provider):
    async def run():
        for code in ("source_limited","source_denied","source_verification"):
            lib=Public(ValueError(code))
            with pytest.raises(ValueError,match=code):
                await lib.search(TOPIC,3,platform=provider)
            assert len(lib.hits)==1
            assert search.provider_for(search.host(lib.hits[0]))==provider
    asyncio.run(run())


@pytest.mark.parametrize("reason", ["source_limited", "source_denied", "source_verification"])
def test_mid_batch_block_does_not_discard_successful_articles(reason):
    async def run():
        from openskidive.agent_browser import links, ARXIV, PUBMED
        indices = "".join(f'<a class="docsum-title" href="/{i}/">paper</a>' for i in [1,2,3])
        indices += '<a class="docsum-title" href="https://arxiv.org/abs/2020.12345">unexpected</a>'
        assert links(indices, PUBMED)==[PUBMED+f"/{n}/" for n in (1,2,3)]
        assert not links('<li class="arxiv-result"><a href="https://pubmed.ncbi.nlm.nih.gov/2/">x</a></li>', ARXIV)
        def doc(i):
            return (f'<meta name="citation_title" content="Record {i}">'
                    f'<div id="enc-abstract"><p>Paper {i} reports a distinct result for the translation '
                    'of a particular set of test materials.</p></div>')
        s,r,a,lib=rig(indices,doc(1),ValueError(reason),doc(3),doc(2))
        async def manual(url):
            assert url==PUBMED+"/2/"
            await lib.assist("verifying",reason)
            return doc(2)
        lib._verified_page=manual
        a.can_resume=True
        try:
            j=a.jobs[a.submit(parse(FULL.replace("谷歌学术","PubMed")))]
            await until(lambda:j.proceed or j.stage in END)
            assert len(j.notes)==2 and j.error==reason
            if reason=="source_denied":
                assert j.stage=="blocked" and not j.answer
                return
            assert a.resume(j.id,j.rev,j.prompt)
            if reason=="source_verification":
                await until(lambda:j.stage=="verifying")
                assert a.resume(j.id,j.rev,j.prompt)
            await until(lambda:j.stage in END)
            assert j.stage=="complete",j.error
            assert len(j.notes)==3 and len(set(a.gpt.reads))==len(a.gpt.reads)==3
            assert all(lib.hits.count(PUBMED+f"/{n}/")==1 for n in [1,3])
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("code,page,expected",[
    (429,b"try later","source_limited"),
    (429,b'<form id="captcha-form">check</form>',"source_verification"),
    (403,b"access denied","source_denied"),
    (302,b"","invalid_source"),
    (200,b"x"*4000001,"source_too_large")])
def test_transport_restrictions(monkeypatch,code,page,expected):
    import requests
    from contextlib import contextmanager
    from types import SimpleNamespace
    url=SCHOLAR+"machine+translation"
    monkeypatch.setattr(agent_browser,"connection",lambda _: {})
    @contextmanager
    def fake(session, destination, **kwargs):
        assert not session.trust_env and destination==url
        assert not kwargs["allow_redirects"] and kwargs["stream"]
        yield SimpleNamespace(status_code=code, headers={"content-type":"text/html"},
                              is_redirect=code==302, url=url, iter_content=lambda _:iter([page]))
    monkeypatch.setattr(requests.Session,"get",fake)
    with pytest.raises(ValueError,match=expected):
        asyncio.run(Library().page(url))


@pytest.mark.parametrize("repair", ["valid","unsafe","fabricated","stale"])
def test_unbound_gemini_action_has_one_checked_review(repair):
    async def run():
        s,r,a,_=rig()
        original="帮我打开谷歌学术"
        site="https://scholar.google.com/"
        q=Request(88,1,1,"turn",0,frame(window=r.window),goal=original,utterance=original,
                  general=True,sites=(site,))
        bad=Proposal("open_site",{"site":"https://invented.invalid/"})
        fixed=Proposal("open_site",{"site":site})
        s.brain.retry_allowed=lambda req:repair!="stale"
        first=s.brain.backends["gemini"].decide=AsyncMock(return_value=bad)
        second=s.brain.backends["gpt"].decide=AsyncMock(return_value={
            "valid":fixed, "unsafe":Proposal("click",{"x":0,"y":0}),"fabricated":bad,"stale":fixed}[repair])
        try:
            if repair=="valid":
                assert await s.brain._interactive(q,None)==fixed
            else:
                with pytest.raises(ValueError,match="ungrounded_candidate"):
                    await s.brain._interactive(q,None)
            assert first.await_count==1 and second.await_count==int(repair!="stale")
            assert not r.events and not a.jobs
        finally:
            await s.brain.close()
    asyncio.run(run())
