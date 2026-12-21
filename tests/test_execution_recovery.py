"""Replay a real export -> failed file reference -> bounded two-provider recovery.
The SDK, dispatcher, controller and DOCX writer run normally. No paid calls or OS input.
"""
import asyncio
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from google import genai

from openskidive import notes
from openskidive.agent_jobs import Job, parse
from openskidive.agent_tools import Evidence
from openskidive.phase3 import Phase3Router
from openskidive.recovery import ExecutionResult, Recovery, requested_outputs
from openskidive.routing import Proposal
from test_live_voice import sample
from test_providers import sockets, call
from test_scheduler import running, until, make, begin, frame

REFERENCE = "帮我打开刚才生成的那个文档"
GOAL = "帮我找三篇自然语言处理相关的论文"


@pytest.fixture(autouse=True)
def config(monkeypatch):
    monkeypatch.setenv("MY_OWN_BASE_URL", "https://relay.example.invalid/v1")
    monkeypatch.setenv("MY_OWN_API_KEY", "offline")
    monkeypatch.setattr("openskidive.providers.requests.post",
                        lambda *a, **kw: pytest.fail("unexpected network request"))


@pytest.fixture(scope="module", autouse=True)
def release_export_fixtures():
    # Real DOCX packages and scheduler test doubles contain reference cycles.
    # Reclaim them at teardown, outside other modules' timed event loops.
    import gc
    yield
    gc.collect()


async def setup(tmp_path, client=None, *, enabled=True):
    messages = []
    s, r = make(scheduler=True, phase3=True, decision="auto", precompute=False,
                speech_event=lambda k,v: messages.append((k,v)),
                timeout=10, document_dirs=(), notes_dir=tmp_path, paper_exports=tmp_path, session_policy="active")
    r.messages = messages
    r.enabled = enabled
    r.open_document = AsyncMock(return_value="document_ready")
    s.brain = Phase3Router(client, s.args, r, s)
    agents = s.brain.agents
    # The first turn has already verified the research. Use the actual second-turn export.
    agents.jobs[1] = Job(1, parse(GOAL), stage="complete", answer="论文的核心贡献 [1] [2] [3]",
                         notes=[Evidence(f"Paper {i}",f"Excerpt {i}",f"Note {i}",f"https://arxiv.org/abs/2612.0000{i}")
                                for i in [1,2,3]])
    agents.next_id = 1
    s.voice.final(sample(s), "帮我把这三篇文章的摘要写成一个文档吧。")
    await until(lambda: agents.jobs[2].stage=="complete")
    out = Path(agents.jobs[2].document)
    assert out.is_file() and not r.open_document.called
    return s,r,out


@pytest.mark.parametrize("reply,enabled", [("select",True), ("delegate",True), ("delegate",False),
                                           ("invented",True), ("stop",True), ("bad_gpt",True)])
def test_export_miss_recovers_by_id_through_real_sdk_and_relay(tmp_path, sockets, monkeypatch, reply, enabled):
    async def run():
        async with genai.Client(api_key="offline").aio as client:
            s,r,out = await setup(tmp_path,client,enabled=enabled)
            calls = []
            def post(url, **kw):
                content = kw["json"]["input"][0]["content"]
                assert len(content)==1 and content[0]["type"]=="input_text"
                data = json.loads(content[0]["text"])
                calls.append(data)
                answer = dict(request_id=data["request_id"], choice="doc-2-1")
                if reply=="bad_gpt":
                    answer["path"] = "D:/another.docx"
                body = {"status":"completed","output":[{"type":"message","content":[
                    {"type":"output_text","text":json.dumps(answer)}]}]}
                return SimpleNamespace(status_code=200,json=lambda:body)
            monkeypatch.setattr("openskidive.providers.requests.post",post)
            try:
                async with running(s):
                    s.voice.final(sample(s), REFERENCE)
                    await until(lambda: s.done.is_set() or sockets and len(sockets[0].sent)>=4)
                    assert sockets, r.logs
                    wire = sockets[0]
                    data = next(json.loads(m["realtime_input"]["text"]) for m in wire.sent
                                if "text" in m.get("realtime_input",{}))
                    assert data["utterance"]==REFERENCE
                    assert data["failure"]["error"]=="document_missing" and not data["failure"]["executed"]
                    assert data["items"][0]["id"]=="doc-2-1" and data["items"][0]["source_task"]==1
                    assert all(x not in str(data) for x in (str(out.parent),out.name,"Excerpt","Paper 1"))
                    assert "audio" not in repr(wire.sent[1:]) and "video" not in repr(wire.sent[1:])
                    choice = {"select":"doc-2-1","bad_gpt":"delegate"}.get(reply,reply)
                    wire.put(call("recover_target",data["request_id"],choice=choice))
                    await until(s.done.is_set)
                    assert calls == ([] if reply in ("select","stop") else [data])
                    if reply in ("stop","bad_gpt"):
                        assert not r.open_document.called
                        assert s.current.status == ("stopped" if reply=="stop" else "model_error")
                    elif enabled:
                        assert s.current.status=="document_ready",r.logs
                        r.open_document.assert_awaited_once()
                        assert r.open_document.await_args.args[1] == out
                    else:
                        assert not r.open_document.called and s.current.status=="preview"
                    assert [v for k,v in r.messages if k=="agent_output"] == ([] if enabled else [2])
                    assert len(list(tmp_path.glob("*.docx")))==1 and not r.events
                    assert out.name not in repr(r.logs) and REFERENCE not in repr(r.logs)
            finally:
                await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("change", ["cancel","focus","file","generation","repaint","timeout","repeat"])
def test_resume_requires_current_turn_and_same_artifact(tmp_path,change):
    async def run():
        s,r,out = await setup(tmp_path)
        stage = asyncio.Event()
        async def first(req):
            stage.set()
            if change=="timeout":
                await asyncio.Future()
            if change=="file":
                out.write_bytes(b"replaced")
            if change=="focus":
                r.window+=1
            if change=="generation":
                s.generation+=1
            if change=="cancel":
                s.cancel("interrupted")
            if change=="repaint":
                r.current=frame(5)
            return "delegate"
        gemini = s.brain.backends["gemini"].recover_target = AsyncMock(side_effect=first)
        gpt = s.brain.backends["gpt"].recover_target = AsyncMock(side_effect=lambda req:req.outputs[0])
        if change=="timeout":
            s.brain.budget = .04
        if change=="repeat":
            r.open_document.return_value = "document_missing"
        try:
            async with running(s):
                begin(s,REFERENCE)
                await until(s.done.is_set)
                assert stage.is_set() and gemini.await_count==1 and gpt.await_count<=1
                if change in ("focus","generation","cancel","file"):
                    assert not r.open_document.called
                    if change!="file":
                        assert not gpt.called
                else:
                    assert r.open_document.await_count==1,r.logs
                    if change=="repeat":
                        assert s.current.status=="document_missing"
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("phrase",["打开财报文档","打开密码文件","打开任务九的摘要文档"])
def test_unrelated_local_document_never_uses_session_output(tmp_path,phrase):
    async def run():
        s,r,out = await setup(tmp_path)
        s.brain.recover = AsyncMock()
        try:
            async with running(s):
                begin(s,phrase)
                await until(s.done.is_set)
                assert not r.open_document.called and not s.brain.recover.called and not r.events
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_result_policy_does_not_depend_on_registered_executor_codes():
    req=SimpleNamespace(goal="find panel",fallback="",choices=(),desktop=None,app_choices=(),key_scope="",work=None)
    def run(policy,result):
        return policy.route(result,req,local=True,guarded=False,current=True,enabled=True)
    miss = ExecutionResult("future_action","workspace_item_missing",7)
    assert not miss.success and miss.error=="workspace_item_missing"
    policy=Recovery()
    assert run(policy,miss)=="replan" and run(policy,miss)=="stop"
    assert run(Recovery(),replace(miss,status="new_code",category="lookup"))=="replan"
    assert run(Recovery(),replace(miss,inputs=1))=="verify"
    assert run(Recovery(),replace(miss,dispatched=True))=="verify"
    for status in ("unsafe_target","interrupted","lost_focus","invalid_document","unknown_os_error"):
        assert run(Recovery(),replace(miss,status=status))=="stop"
    assert run(Recovery(),replace(miss,status="preview"))=="continue"
    assert run(Recovery(),replace(miss,status="invalid_arguments"))=="replan"
    assert run(Recovery(),replace(miss,status="stale_scene"))=="refresh"


@pytest.mark.parametrize("reason,spoken", [
    ("app_not_indexed", "Open Firefox"), ("catalog_entry_missing","Open Firefox"),
    ("invalid_arguments","Open Firefox"), ("tab_missing","Switch to the next tab")])
def test_other_executors_share_the_same_failure_and_escalation(reason,spoken):
    from test_general_tasks import replay
    async def run():
        s,r = replay([],phase3=True,decision="auto",timeout=10)
        s.brain=Phase3Router(None,s.args,r,s)
        seen=[]
        async def missing(*args,**kwargs):
            seen.append(args)
            raise ValueError(reason)
        r.switch_tab=r.apps.open=missing
        async def propose(req,mark):
            assert req.failure.error==reason and not req.failure.executed
            assert req.utterance==spoken
            return Proposal("request_planning",{})
        g=s.brain.backends["gemini"].decide=AsyncMock(side_effect=propose)
        b=s.brain.backends["gpt"].decide=AsyncMock(return_value=Proposal("stop",{}))
        try:
            async with running(s):
                begin(s,spoken)
                await until(s.done.is_set)
                assert g.await_count==b.await_count==len(seen)==1,r.logs
                assert s.current.status=="stopped" and not r.events
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("reason",["delegate","action_mismatch"])
def test_repaired_application_finishes_at_the_first_verified_receipt(reason):
    from test_general_tasks import replay
    from openskidive.apps import App, Catalog

    async def run():
        s,r=replay([],phase3=True,decision="auto",timeout=10)
        s.brain=Phase3Router(None,s.args,r,s)
        r.apps.catalog=Catalog([],discovered=[App("Mozilla Firefox Beta",Path("beta.exe"))])
        initial=r.apps.open
        async def launch(name,*a,**kw):
            r.apps.catalog.resolve(name)
            return await initial(name,*a,**kw)
        r.apps.open=launch
        async def choose(req,mark):
            if req.app_choices:
                assert req.app_choices==("Mozilla Firefox Beta",)
                return Proposal("launch_app",{"index":0})
            if reason=="action_mismatch":
                raise ValueError(reason)
            return Proposal("request_planning",{})
        g=s.brain.backends["gemini"].decide=AsyncMock(side_effect=choose)
        b=s.brain.backends["gpt"].decide=AsyncMock(return_value=Proposal("find_app",{"query":"Firefox"}))
        try:
            async with running(s):
                begin(s,"Open Firefox")
                await until(s.done.is_set)
                assert s.current.status=="app_ready" and g.await_count==2 and b.await_count==1
                assert [(e[1],e[2]) for e in r.events]==[("open_application",{"name":"Mozilla Firefox Beta"})]
                assert not any(k=="task_handoff" for k,v in r.logs)
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_recovery_cannot_turn_a_failed_app_lookup_into_a_click():
    from test_general_tasks import replay
    async def run():
        s,r = replay([],phase3=True,decision="auto",timeout=10)
        s.brain=Phase3Router(None,s.args,r,s)
        r.apps.open=AsyncMock(side_effect=ValueError("app_not_indexed"))
        wrong = Proposal("click", {"x":100,"y":100})
        g=s.brain.backends["gemini"].decide=AsyncMock(return_value=wrong)
        b=s.brain.backends["gpt"].decide=AsyncMock(return_value=wrong)
        try:
            async with running(s):
                begin(s,"Open Firefox")
                await until(s.done.is_set)
                assert g.await_count==b.await_count==r.apps.open.await_count==1
                assert not r.events and s.current.status=="model_error"
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_adapter_cannot_hide_input_or_change_the_failed_action():
    receipt = ExecutionResult("move","app_not_indexed",12,category="lookup")
    observed = ExecutionResult.observe(receipt,action="open_application",window=9,inputs=1,
                                       dispatched=True,arguments={"name":"Firefox"})
    assert observed.action=="open_application" and observed.window==9
    assert observed.executed and observed.kind=="uncertain"
    assert "Firefox" not in repr(observed.feedback())


def test_side_effect_is_not_replayed_when_adapter_returns_a_lookup_failure():
    from test_general_tasks import replay
    async def run():
        s,r = replay([],phase3=True,decision="auto",timeout=10)
        async def uncertain(name,turn,*args,**kwargs):
            turn.steps+=1
            return "app_not_indexed"
        r.apps.open=AsyncMock(side_effect=uncertain)
        async with running(s):
            begin(s,"Open Firefox")
            await until(s.done.is_set)
            assert not r.requests and r.apps.open.await_count==1
            assert any(k=="execution_recovery" and v["route"]=="verify" and v["executed"] for k,v in r.logs)
    asyncio.run(run())


def test_session_and_numbered_outputs_survive_order_changes(tmp_path):
    from openskidive.recovery import Output
    a,b=Output(2,1,1,tmp_path/"a",()),Output(3,1,2,tmp_path/"b",())
    assert requested_outputs("任务一的摘要", reversed([a,b]))==(a,)
    assert requested_outputs("任务二的摘要", reversed([a,b]))==(a,)
    assert requested_outputs("刚才生成的那个", reversed([a,b]))==(b,)
    assert not requested_outputs("刚"*80+"财报", reversed([a,b]))


@pytest.mark.parametrize("phrase,expected",[
    ("打开刚才生成的文档","latest"),("打开当前文档","selected"),("打开选中的文档","selected"),
    ("打开刚才选择的文档","selected"),("打开文档","selected"),("打开最新的文档","latest")])
def test_reference_distinguishes_selected_file_and_latest_export(tmp_path,phrase,expected):
    async def run():
        s,r,out=await setup(tmp_path)
        try:
            previous=tmp_path/"older.docx"
            previous.write_bytes(out.read_bytes())
            s.document=previous
            s.brain.recover=AsyncMock()
            async with running(s):
                begin(s,phrase)
                await until(s.done.is_set)
                assert r.open_document.await_count==1 and not s.brain.recover.called
                assert r.open_document.await_args.args[1] == (out if expected=="latest" else previous)
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_plain_open_uses_the_export_and_no_model(tmp_path):
    async def run():
        s,r,out=await setup(tmp_path)
        try:
            # Another process can write newer notes. They are not this session's output.
            unrelated=tmp_path/"Note-20991212-111111-000000.docx"
            unrelated.write_bytes(b"other")
            s.brain.recover=AsyncMock()
            async with running(s):
                begin(s,"打开文档")
                await until(s.done.is_set)
                assert r.open_document.await_args.args[1]==out and not s.brain.recover.called
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("phrase", [
    "打开文档", "打开这个文档", "打开当前文档", "打开这份文档", "打开这个文件",
    "打开刚才生成的文档", "打开最新文档", "Open this document"])
def test_spoken_reference_after_export_uses_registered_output(tmp_path, phrase):
    from test_live_conflicts import deliver

    async def run():
        s, r, out = await setup(tmp_path)
        s.args.asr_lanes = 4
        s.brain.recover = AsyncMock()
        try:
            assert s.document is None
            assert s.brain.agents.documents()[0].path == out
            # A different note may be newer on disk and must not win.
            (tmp_path/"Note-20991212-111111-000000.docx").write_bytes(b"unrelated")
            async with running(s):
                await deliver(s, r, (phrase,)*4)
                await until(lambda: s.current is not None and s.done.is_set())
                assert s.current.status == "document_ready"
                r.open_document.assert_awaited_once()
                assert r.open_document.await_args.args[1] == out
                assert not s.brain.recover.called and not r.events
                output = next(v for k,v in r.logs if k=="agent_state" and v.get("output_id"))
                binding = next(v for k,v in r.logs if k=="document_binding")
                assert binding["output_id"] == output["output_id"] == "doc-2-1"
                assert binding["source"]=="session" and binding["candidates"]==1
                assert out.name not in repr(r.logs) and phrase not in repr(r.logs)
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("change", ["no_selection", "missing_selection", "replaced", "deleted", "none"])
def test_document_scope_cannot_switch_to_an_unrelated_file(tmp_path, change):
    async def run():
        s, r, out = await setup(tmp_path)
        s.brain.recover = AsyncMock()
        try:
            phrase = "打开这个文档"
            if change in ("no_selection", "missing_selection"):
                phrase = "打开选中的文档"
                if change == "missing_selection":
                    s.document = tmp_path/"missing.docx"
            elif change == "replaced":
                out.write_bytes(b"new contents")
            elif change == "deleted":
                out.unlink()
            else:
                # The file exists on disk but is no longer a result in this session.
                s.brain.agents.outputs.clear()
            async with running(s):
                s.voice.final(sample(s), phrase)
                await until(lambda: s.current and s.done.is_set())
                assert not r.open_document.called and not s.brain.recover.called
                assert s.current.status == {"no_selection":"choose_document",
                    "missing_selection":"document_missing","none":"choose_document"}.get(change, "target_changed")
                if change == "none":
                    assert any(k=="execution_recovery" and v["route"]=="no_candidate" for k,v in r.logs)
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("case", ["select", "delegate", "cancel", "replaced", "expired", "bad_id", "latest", "plain"])
def test_multiple_session_outputs_are_resolved_by_id_only(tmp_path, case):
    from openskidive.agent_jobs import Spec

    async def run():
        s,r,first = await setup(tmp_path)
        a = s.brain.agents
        try:
            second = a.submit(Spec("导出摘要", 3), source=a.jobs[1], export=True)
            await until(lambda: a.jobs[second].stage=="complete")
            newest = a.jobs[second].output.path
            assert first != newest and [o.path for o in a.documents()]==[newest,first]
            async def live(req):
                assert req.failure.error=="choose_document" and not req.failure.executed
                assert [o.path for o in req.outputs]==[newest,first]
                if case=="cancel":
                    s.cancel("interrupted")
                if case=="replaced":
                    first.write_bytes(b"changed")
                if case=="expired":
                    a.jobs[2].rev += 1
                return "delegate" if case in ("delegate", "bad_id") else req.outputs[1]
            async def relay(req):
                if case=="bad_id":
                    from openskidive.recovery import selection
                    return selection(req, dict(request_id=str(req.serial), choice="doc-99-1"))
                return req.outputs[0]
            gemini=s.brain.backends["gemini"].recover_target=AsyncMock(side_effect=live)
            gpt=s.brain.backends["gpt"].recover_target=AsyncMock(side_effect=relay)
            async with running(s):
                phrase = {"latest": "打开最新文档", "plain": "打开文档"}.get(case, "打开这个文档")
                s.voice.final(sample(s), phrase)
                await until(lambda: s.current and s.done.is_set())
                assert gemini.await_count==int(case!="latest")
                assert gpt.await_count==int(case in ("delegate","bad_id"))
                if case in ("cancel","expired","replaced","bad_id"):
                    assert not r.open_document.called
                else:
                    r.open_document.assert_awaited_once()
                    assert r.open_document.await_args.args[1] == (first if case in ("select","plain") else newest)
                    assert s.current.status=="document_ready"
                assert not r.events and first.name not in repr(r.logs) and newest.name not in repr(r.logs)
        finally:
            await s.brain.close()
    asyncio.run(run())
