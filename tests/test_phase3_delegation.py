"""Exercise the actual Phase 3 boundary, including the Live wire and Word writer."""
import asyncio
from dataclasses import replace
import json
from unittest.mock import AsyncMock

from docx import Document
from google import genai
import pytest

from openskidive import delegation, notes, objectives, workflow
from openskidive.agent_jobs import END, Spec, parse
from openskidive.agent_tools import Evidence
from test_phase3 import GOAL, Library, Readers, config, setup, replace_services
from test_phase3_paper_plan import FULL, OPEN, answer, env
from test_phase3_decisions import request
from test_phase3_semantic_scope import Public, PAGE, say
from test_providers import call, sockets
from test_scheduler import running, until


@pytest.mark.parametrize("selection", ["live_task", "delegate_task", "parallel_tasks", "decline", "cancel"])
@pytest.mark.parametrize("subject,platform", [("NLP", ""), ("自然语言处理", "arxiv")])
def test_same_compound_no_implicit_worker(tmp_path, selection, subject, platform):
    async def run():
        s,r,a = setup()
        gpt = replace_services(a)
        live = a.live = Readers()
        a.save_report = lambda data: notes.save(data, tmp_path)
        hits = []
        class Index(Library):
            async def search(self, words, count, **kw):
                hits.append((words, kw))
                return [f"https://arxiv.org/abs/2612.0000{i}" for i in (1, 2, 3)]
        a.library = Index
        enter, release = asyncio.Event(), asyncio.Event()
        async def route(serial, payload, offered, commit):
            assert payload["operations"] == ["read", "summarize"]
            assert payload["delivery"] == ["export_summary", "open_document"]
            assert payload["utterance"] == spec.goal
            assert set(offered) == {"live_task", "delegate_task", "parallel_tasks"}
            enter.set()
            await release.wait()
            commit(selection, "NLP")
        a.dispatcher.choose = route
        spec = Spec(GOAL + "，整理成Word文档并打开它", 3, subject, platform=platform,
                    steps=("export_summary", "open_document"))
        try:
            job = a.jobs[a.submit(spec)]
            await until(enter.is_set)
            assert not hits and not gpt.reads and not live.reads and not job.decision
            if selection == "cancel":
                a.cancel(job.id)
            release.set()
            if selection in ("decline", "cancel"):
                await until(lambda: job.stage in END)
                assert not hits and not gpt.reads and not live.reads and not list(tmp_path.iterdir())
                return
            worker = live if selection == "live_task" else gpt
            await until(lambda: worker.active == (3 if selection == "parallel_tasks" else 1))
            worker.gate.set()
            await until(lambda: job.stage in END)
            assert job.stage == "complete" and len(worker.reads) == 3 and len(hits) == 1, job.error
            assert not (gpt if worker is live else live).reads
            assert worker.peak == (3 if selection == "parallel_tasks" else 1)
            assert Document(job.output.checked()).paragraphs
            ops = [v for k,v in r.logs if k == "agent_operation"]
            assert [v["operation"] for v in ops] == ["read"] * 3 + ["summarize"]
            assert {v["provider"] for v in ops} == {"gemini" if worker is live else "gpt"}
            assert all(v["decision"] == job.decision.request for v in ops)
            assert not r.events
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("mode", ["direct", "missing", "wrong_quote", "cancelled", "irrelevant", "bad_summary"])
def test_sdk_live_worker_review_is_limited_to_failed_operation(sockets, mode):
    async def run():
        async with genai.Client(api_key="offline").aio as client:
            s,r,a=setup(client)
            a.library = Library
            a.gpt.read = AsyncMock(return_value=Evidence("T", "A distinct abstract for doc1", "verified", "doc1"))
            a.gpt.summarize = AsyncMock(return_value="GPT summary [1]")
            async def wire(i):
                await until(lambda: len(sockets)>i and len(sockets[i].sent)>=4)
                w=sockets[i]
                payload=next(json.loads(m["realtime_input"]["text"]) for m in w.sent
                             if "text" in m.get("realtime_input",{}))
                assert not w.observations and "image/jpeg" not in repr(w.sent)
                return w,payload
            async def single(*args):
                return ["doc1"]
            try:
                class One(Library):
                    search = staticmethod(single)
                a.library=One
                job=a.jobs[a.submit(Spec("找一篇自然语言处理论文", 1, "自然语言处理"))]
                w,data=await wire(0)
                assert "live_task" in repr(w.sent[0]) and "parallel_tasks" not in repr(w.sent[0])
                w.put(call("live_task",data["request_id"],keywords="NLP"))
                w,data=await wire(1)
                assert data["abstract"][0]["passage"] == "A distinct abstract for doc1"
                assert "execute_action" not in repr(w.sent[0])
                if mode=="cancelled":
                    w.put({"toolCallCancellation":{"ids":["id"]}})
                elif mode=="missing":
                    w.put({"serverContent":{"turnComplete":True}})
                else:
                    idx = {"irrelevant":0, "wrong_quote":99}.get(mode,1)
                    w.put(call("return_content",data["request_id"],passage_id=idx,note="已核实的笔记" if idx else ""))
                if mode not in ("cancelled","irrelevant"):
                    w,data=await wire(2)
                    w.put(call("return_content",data["request_id"],
                               text="A complete summary [2]" if mode=="bad_summary" else "A complete summary [1]"))
                await until(lambda: job.stage in END)
                assert (job.stage == "complete") == (mode not in ("cancelled","irrelevant")), job.error
                assert a.gpt.read.await_count == int(mode in ("wrong_quote","missing"))
                assert a.gpt.summarize.await_count == int(mode == "bad_summary")
                assert job.fallbacks == a.gpt.read.await_count + a.gpt.summarize.await_count
                assert not r.events and not a.outputs
            finally:
                await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("prior,worker", [(False,"parallel_tasks"), (False,"live_task"),
                                          (True,"delegate_task"), (True,"live_task")])
def test_one_planner_call_binds_worker_and_delivery(tmp_path,prior,worker):
    async def run():
        s,r,a,gpt = env(tmp_path)
        a.library=lambda:Public(PAGE)
        live=a.live=Readers()
        live.gate.set()
        try:
            async with running(s):
                if prior:
                    await say(s,"在谷歌学术找三篇关于计算机视觉的论文")
                    await until(lambda: a.jobs and a.jobs[1].stage=="complete")
                phrase = "把刚才查到的三篇论文总结成一份Word文档，然后"+OPEN if prior else FULL
                async def plan(q):
                    value = answer(q,prior=prior,document="总结成一份Word文档") if prior else answer(q)
                    return dict(value,worker=worker)
                s.brain.backends["gemini"].plan_goal=plan
                a.dispatcher.choose=AsyncMock(side_effect=AssertionError("reclassified an approved plan"))
                gpt.summarize=AsyncMock(wraps=gpt.summarize)
                live.summarize=AsyncMock(wraps=live.summarize)
                await say(s,phrase)
                await until(lambda: r.open_document.await_count == 1)
                job=a.jobs[2 if prior else 1]
                assert job.decision.request.startswith("plan-") and job.decision.tool==worker
                assert job.output.checked().is_file() and len(job.notes)==3
                assert live.summarize.await_count==int(worker=="live_task")
                assert gpt.summarize.await_count==int(worker!="live_task")
                assert not a.dispatcher.choose.called
                assert len(gpt.reads)+len(live.reads)==3
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("extra", [dict(worker="run_shell"), dict(worker="live_task",keywords="other"),
                                    dict(worker="parallel_tasks",path="C:/other")])
def test_worker_choice_cannot_extend_the_plan(extra):
    q=request(research_enabled=True)
    with pytest.raises(objectives.InvalidContract):
        objectives.bind_plan(q,dict(answer(q),**extra))


def test_a_revision_cannot_reuse_previous_worker():
    async def run():
        s,r,a=setup()
        gpt=replace_services(a)
        gpt.gate.set()
        live=a.live=Readers()
        live.gate.set()
        try:
            job=a.jobs[a.submit(parse(GOAL))]
            await until(lambda:job.stage=="complete")
            old=job.decision
            async def dispatch(serial, data, allowed, commit):
                if data["scope"]=="task_control":
                    commit("update_task","")
                else:
                    assert data["revision"]==2 and data["retained"]==3
                    assert data["bound_keywords"]=="NLP" and not data["delivery"]
                    commit("live_task","")
            a.dispatcher.choose=dispatch
            a.command(("update_task",1,dict(add=1)),"再加一篇")
            await until(lambda:job.rev==2 and job.stage=="complete")
            assert len(gpt.reads)==3 and len(live.reads)==1
            with pytest.raises(ValueError,match="source_changed"):
                await old.perform(a,job,"summarize",GOAL,job.notes)
            assert job.decision.tool=="live_task"
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_prior_issue_and_receipts_are_not_delegation():
    async def run():
        s,r,a=setup()
        try:
            work=replace(workflow.Run.start("整理表格"),issue="bad_step",receipts=1)
            assert s.brain.needs_intake(work)
            assert not s.brain.needs_intake(replace(work,reviewed=True))
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("failure", ["timeout","invalid","cancelled","valid"])
def test_content_helpers_only_review_clean_failure(failure):
    async def run():
        s,r,_=setup()
        try:
            order=[]
            async def primary(*args):
                order.append("gemini")
                if failure=="valid":
                    return "valid"
                if failure=="timeout":
                    raise TimeoutError
                raise ValueError("model_error" if failure=="invalid" else "cancelled_proposal")
            async def backup(*args):
                order.append("gpt")
                return "review"
            s.brain.backends["gemini"].summarize=primary
            s.brain.backends["gpt"].summarize=backup
            if failure=="cancelled":
                with pytest.raises(ValueError,match="cancelled_proposal"):
                    await s.brain.summarize("Sample","Evidence",True)
            else:
                text=await s.brain.summarize("Sample","Evidence",True)
                assert text==("valid" if failure=="valid" else "review")
            assert order == (["gemini","gpt"] if failure in ("timeout","invalid") else ["gemini"])
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_malformed_refusal_never_triggers_a_reviewer(sockets):
    async def run():
        async with genai.Client(api_key="offline").aio as client:
            s,r,a=setup(client)
            try:
                a.gpt.choose=AsyncMock()
                job=a.jobs[a.submit(parse(GOAL))]
                await until(lambda: sockets and len(sockets[0].sent)>=4)
                sockets[0].put(call("decline","p3-1",keywords="unused"))
                await until(lambda: job.stage in END)
                assert job.error=="declined" and not a.gpt.choose.called
                s.brain.backends["gemini"].plan_goal=AsyncMock(return_value={"kind":"clarify"})
                backup=s.brain.backends["gpt"].plan_goal=AsyncMock()
                s.brain.retry_allowed=lambda _: True
                with pytest.raises(objectives.InvalidContract) as exc:
                    await s.brain.plan(request(research_enabled=True))
                assert exc.value.check=="declined" and not backup.called
            finally:
                await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("tool,operation",[("export_summary","summarize"),("get_progress","read"),
                         ("invented","analyze"),("delegate_task","open_document"),("live_task","click")])
def test_no_worker_authority_for_local_actions(tool,operation):
    with pytest.raises(ValueError,match="unexpected_proposal"):
        delegation.Decision(1,1,"p3",tool,(operation,))


def test_worker_translation_and_concurrency_are_bound_to_plan():
    q=request(research_enabled=True,goal="找一篇关于计算机视觉的论文")
    data=dict(answer(q,document="",opening=""),quantity="一",keywords="computer vision",worker="delegate_task")
    result=objectives.bind_plan(q,data)
    assert result.assignment.keywords=="computer vision" and result.assignment.tool=="delegate_task"
    for bad in (dict(worker="parallel_tasks"),dict(keywords="https://invalid"),dict(worker="refine_result")):
        with pytest.raises(objectives.InvalidContract):
            objectives.bind_plan(q,dict(data,**bad))
