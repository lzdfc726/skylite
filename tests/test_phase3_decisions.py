"""Check the prompt at the provider boundary and the owner at the executor boundary."""
import asyncio
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from openskidive import agent_tools, intake, objectives, workflow
from openskidive.agent_jobs import END, parse
from openskidive.model_router import review_reason
from openskidive.routing import Proposal
from openskidive.scheduler import Request
from openskidive.speech import classify
from test_phase3 import config, setup, GOAL, replace_services
from test_phase3_paper_plan import FULL, answer, env
from test_phase3_semantic_scope import Public, PAGE, say
from test_scheduler import running, until, frame


def request(**changes):
    return replace(Request(7,1,1,"review",0,frame(),goal=FULL,fallback="unknown"),**changes)


@pytest.mark.parametrize("changes,include,exclude", [
    (dict(query="港股",goal="搜索港股"),"lookup","website"),
    (dict(goal="打开浏览器"),"task","research"),
    (dict(research_enabled=True),"research","paper_result"),
    (dict(research_enabled=True,read_only_review=True),"research","task"),
    (dict(research_enabled=True,previous_papers=dict(id="papers-1-1")),"paper_result","refine_result"),
    (dict(research_enabled=True,result_context=dict(source_id=1,source_revision=1)),"refine_result","paper_result"),
])
def test_wire_contract_matches_planner_scope(changes,include,exclude):
    async def run():
        s,r,_=setup()
        try:
            q=request(**changes)
            for name in ("gemini","gpt"):
                backend=s.brain.backends[name]
                async def capture(prompt,system,tool,schema,*,image=None):
                    assert tool=="plan_goal" and image is None
                    assert json.loads(prompt)["utterance"]==q.goal
                    kinds=schema["properties"]["kind"]["enum"]
                    assert "Allowed kind values: "+", ".join(kinds)+"." in system
                    assert include in kinds and exclude not in kinds
                    assert ("request_planning" in kinds)==(name=="gemini")
                    assert "exactly\nrequest_id" not in system and "override the five-field" not in system
                    for k in ("document_request","open_request"):
                        assert (k in system)==(k in schema["properties"])==(q.research_enabled and not q.read_only_review)
                    assert ("previous_papers" in json.loads(prompt))==bool(q.previous_papers)
                    return dict(request_id="7",kind="ignore",target="",outcome="",done_when="none")
                backend._content_json=capture
                assert objectives.bind_plan(q,await backend.plan_goal(q)) is None
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("scope,names,excluded",[
    ("desktop",("delegate_task",),"export_summary"),
    ("public_papers",("parallel_tasks","delegate_task"),"request_planning"),
    ("resolve_result",("refine_result","request_planning"),"export_summary"),
    ("task_control",("cancel_task",),"parallel_tasks"),
])
def test_dispatcher_only_describes_offered_tools(scope,names,excluded):
    prompt=agent_tools.dispatch_prompt(dict(scope=scope),(*names,"decline"))
    assert excluded not in prompt and all(n in prompt for n in names)


@pytest.mark.parametrize("scenario",["delegate","refuse","cancel","bad_backup","missing"])
def test_semantic_review_never_reenters_local_recognizer(tmp_path,scenario,monkeypatch):
    async def run():
        s,r,a,_=env(tmp_path)
        a.library=lambda:Public(PAGE)
        calls=[]
        async def live(q):
            calls.append("live")
            monkeypatch.setattr("openskidive.agent_jobs.parse",lambda *_a,**_k:pytest.fail("reclassified"))
            if scenario=="cancel":
                raise ValueError("cancelled_proposal")
            if scenario=="missing":
                raise ValueError("missing_proposal")
            kind="ignore" if scenario=="refuse" else "request_planning"
            return dict(request_id=str(q.serial),kind=kind,target="",outcome="",done_when="none")
        async def gpt(q):
            calls.append("gpt")
            assert q.previous_issue==("missing_proposal" if scenario=="missing" else "delegated")
            value=answer(q)
            if scenario=="bad_backup":
                value["quantity"]="五"
            return value
        s.brain.backends["gemini"].plan_goal=live
        s.brain.backends["gpt"].plan_goal=gpt
        try:
            async with running(s):
                await say(s,FULL)
                await until(lambda:not s.voice.pending)
                assert calls==(["live"] if scenario in ("cancel","refuse") else ["live","gpt"])
                if scenario in ("delegate","missing"):
                    await until(lambda:r.open_document.await_count==1)
                    assert len(a.jobs)==1 and len(a.outputs)==1
                else:
                    assert not a.jobs and not r.open_document.called
                assert not r.events
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("mode",["recover","bad","decline","committed","cancel","disabled"])
def test_clean_failed_dispatch_gets_one_constrained_review(mode):
    async def run():
        s,r,a=setup(background=mode!="disabled")
        gpt=a.gpt
        readers=replace_services(a)
        readers.gate.set()
        calls=[]
        async def fail(serial,payload,allowed,commit):
            if mode=="decline":
                commit("decline","")
                return "decline"
            if mode=="committed":
                commit("parallel_tasks","NLP")
            if mode=="cancel":
                raise ValueError("cancelled_proposal")
            raise TimeoutError
        async def reply(serial,system,**fields):
            calls.append(fields["failure"]["error"])
            assert fields["utterance"]==GOAL and "export_summary" not in system
            return dict(request_id=serial,name="open_site" if mode=="bad" else "parallel_tasks",keywords="NLP")
        a.dispatcher.choose=fail
        gpt.ask=reply
        readers.choose=gpt.choose
        try:
            a.submit(parse(GOAL))
            await until(lambda:a.jobs[1].stage in END)
            assert calls==(["timeout"] if mode in ("recover","bad") else [])
            assert len(readers.reads)==(3 if mode in ("recover","committed") else 0)
            assert not r.events and not a.outputs
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("cause",["invalid_contract","missing_proposal","cancelled_proposal","stale_request","target_changed"])
def test_interactive_failure_cannot_expand_scope(cause):
    async def run():
        s,r,_=setup()
        q=request(goal="移动到蓝色按钮",fallback="")
        s.brain.backends["gemini"].decide=AsyncMock(side_effect=ValueError(cause))
        expected=Proposal("move",dict(x=120,y=420))
        gpt=s.brain.backends["gpt"].decide=AsyncMock(return_value=expected)
        s.brain.delegation_view=lambda req:req
        try:
            if cause in ("invalid_contract","missing_proposal"):
                assert await s.brain._interactive(q,None)==expected
                assert gpt.await_args.args[0] is q
                gpt.assert_awaited_once()
            else:
                with pytest.raises(ValueError,match=cause):
                    await s.brain._interactive(q,None)
                gpt.assert_not_awaited()
        finally:
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("reason",["declined","research_unsafe_scope","empty_or_protected","read_only_scope"])
def test_refusals_do_not_become_delegations(reason):
    assert not review_reason(objectives.InvalidContract(reason))


@pytest.mark.parametrize("text,owner",[
    ("打开谷歌学术","foreground"),("帮我点击 Notifications","foreground"),
    ("打开计算器","foreground"),("打开上次生成的文档","foreground"),
    ("在谷歌学术找三篇关于机器翻译的论文","background"),(FULL,"semantic"),
    ("取消任务一","session"),("不要执行","stop"),
])
def test_owner_is_chosen_before_execution(text,owner):
    s=SimpleNamespace(window_title=None,on_web=False,on_board=False)
    assert intake.choose(text,classify(text),s,has_results=True).owner==owner
