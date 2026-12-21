"""Real speech-to-scheduler bindings with synthetic images, SDK sockets and a recording device."""
import asyncio
from unittest.mock import AsyncMock

import pytest
from google import genai

from openskidive.metrics import clock
from openskidive.pointing import Timeline
from openskidive import workflow
from openskidive.routing import Proposal, references_pointer
from test_live_voice import sample
from test_phase3 import config, setup
from test_pointing import frame, stroke
from test_providers import call, sockets
from test_scheduler import make, running, until


def screen(update=""):
    view = frame(clock())
    if update == "panel":
        view.pixels.paste("black", (720, 425, 882, 495))
    elif update == "target":
        view.pixels.paste("black", (125, 100, 195, 141))
    elif update == "page":
        view.pixels.paste("black", (40, 40, 900, 550))
    view.jpeg = lambda: b"mock-frame"
    return view


def speak(s, r, phrase, kind="point", duration=3.35):
    r.window = 123
    r.current = screen()
    s.timeline = Timeline()
    s.tick()
    speech = sample(s)
    speech.start = speech.last - duration
    speech.sequence = 29
    # The pointer stayed still near speech onset. Keep a real shot and epoch.
    stroke(s.timeline, speech.start + .64, kind)
    speech.mark = s.timeline.resolve(123, speech.start, speech.last, 0)
    assert speech.mark.kind == kind
    s.voice.final(speech, phrase)


@pytest.mark.parametrize("duration,delay", [(3.35, .193), (2.60, .110)])
def test_phase3_incidental_dwell_during_general_goal(duration, delay):
    # Timings and scene facts from the two failures, synthetic text and images.
    async def run():
        s,r = make(scheduler=True, phase3=True, session_policy="active", precompute=False)
        release = asyncio.Event()
        seen = []
        r.check_navigation = lambda *a: None
        async def decide(req, mark):
            seen.append((req,mark))
            if len(seen)==1:
                await release.wait()
                return Proposal("click", {"x":166,"y":200})
            return Proposal("done", {})
        r.decide = decide
        async with running(s):
            speak(s, r, "帮我随便点开一篇ACL论文", duration=duration)
            await until(lambda: seen)
            await asyncio.sleep(delay)
            r.current = screen("panel")
            s.tick()
            policy = next(v for k,v in r.logs if k=="scene_policy")
            assert policy["facts"]["reason"]=="local"
            assert policy["applied"]=="recheck", policy
            assert policy["facts"]["dependency"]=="goal"
            assert s.pending.serial==seen[0][0].serial and not r.events
            release.set()
            await until(lambda: r.events or s.done.is_set())
            await until(lambda: s.waiting_frame or s.done.is_set())
            r.current = screen("panel")
            await until(s.done.is_set)
            assert s.current.status=="goal_reached",r.logs
            assert len(seen)==2 and all(not req.pointer and mark is None for req,mark in seen)
            assert [e[1] for e in r.events]==["click"]
    asyncio.run(run())


@pytest.mark.parametrize("tool",["execute_action","delegate_task"])
@pytest.mark.parametrize("change",["panel","target","focus"])
def test_sdk_point_proposal_needs_original_target_after_repaint(sockets,tool,change):
    async def run():
        async with genai.Client(api_key="offline").aio as client:
            s,r,_=setup(client)
            proposal = Proposal("click", {"x":166,"y":200})
            gpt = s.brain.backends["gpt"].decide = AsyncMock(return_value=proposal)
            try:
                async with running(s):
                    speak(s,r,"点击蓝色的按钮")
                    await until(lambda: sockets and sockets[0].observations)
                    req = s.pending
                    assert not req.pointer and "[pointer turn_id=" not in str(sockets[0].sent)
                    r.current = screen("panel" if change=="focus" else change)
                    if change=="focus":
                        r.window=77
                    s.tick()
                    fields = dict(name="click",args=proposal.args) if tool=="execute_action" else {}
                    sockets[0].put(call(tool,req.serial,**fields))
                    await until(s.done.is_set)
                    assert len(r.events)==int(change=="panel"),r.logs
                    if change=="panel":
                        assert s.current.status=="verified"
                        assert gpt.await_count==int(tool=="delegate_task")
                        if gpt.called:
                            fresh,mark=gpt.await_args.args
                            assert fresh.frame is r.current and not fresh.pointer and mark is None
                    elif change=="focus":
                        assert not gpt.called
                    else:
                        assert s.current.status=="target_changed",r.logs
            finally:
                await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("phrase", [
    "点击这里", "点一下这个", "点击这里的按钮", "移动到这儿", "帮我看看鼠标指向的内容",
    "点击光标下方的链接", "移动到我刚才指的地方", "点击鼠标悬停的图标",
    "Click here", "click this button", "show the item under my cursor", "look where my mouse is",
])
def test_spoken_position_uses_the_dwell(phrase):
    assert references_pointer(phrase)


@pytest.mark.parametrize("phrase", [
    "帮我看看这个页面的内容", "打开刚才生成的那个文档", "向左", "点击通知按钮",
    "移动到蓝色的按钮", "输入这里", "搜索这里", "move the mouse to Notifications",
    "open this document", "click the first link",
])
def test_named_commands_and_literal_text_are_not_pointer_references(phrase):
    assert not references_pointer(phrase)


@pytest.mark.parametrize("kind,phrase", [
    ("point","点击这里"),("point","click here"),("circle","点击刚才圈起来的地方"),
])
@pytest.mark.parametrize("changed", [False, True])
def test_explicit_marks_remain_local_and_cannot_move_to_replacement(kind,phrase,changed):
    async def run():
        s,r=make(scheduler=True,phase3=True,precompute=False)
        async with running(s):
            speak(s,r,phrase,kind=kind)
            if changed:
                # The control changed between the speech sample and admission.
                r.current=screen("target")
            await until(s.done.is_set)
            assert not r.requests
            assert len(r.events)==int(not changed),r.logs
            if not changed:
                assert s.current.mark_kind==kind and s.current.status=="verified"
                assert s.history[-1][-2]=="click_mark"
            else:
                assert s.current.status in ("unknown_mark","target_changed")
    asyncio.run(run())


@pytest.mark.parametrize("change", ["panel","page","input","cancel"])
def test_general_handoff_reobserves_only_the_same_turn(sockets,change):
    async def run():
        async with genai.Client(api_key="offline").aio as client:
            s,r,_=setup(client)
            async def stop(req, mark):
                assert not req.pointer and mark is None
                return workflow.Reply(req.work, "stop", {})
            gpt=s.brain.backends["gpt"].decide=AsyncMock(side_effect=stop)
            try:
                async with running(s):
                    speak(s,r,"帮我随便点开一篇ACL论文")
                    await until(lambda: sockets and sockets[0].observations)
                    req=s.pending
                    assert not req.pointer and req.general and not req.work
                    if change=="input":
                        s.session.timeline.dispatched(s.scene, 123, 0, clock())
                    elif change=="cancel":
                        s.cancel("interrupted")
                    r.current=screen("page" if change=="page" else "panel")
                    s.tick()
                    sockets[0].put(call("delegate_task", req.serial))
                    if change=="panel":
                        await until(lambda: s.waiting_frame or s.done.is_set())
                        r.current=screen("panel")
                        await until(s.done.is_set)
                        assert gpt.await_count==1 and gpt.await_args.args[0].frame is r.current,r.logs
                        assert gpt.await_args.args[0].work.reviewed and s.current.status=="stopped"
                    else:
                        await asyncio.sleep(.035)
                        assert not gpt.called and (s.done.is_set() or s.flow.refresh)
                    assert not r.events
            finally:
                await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("duration,delay",[(3.35,.193),(2.60,.110)])
def test_studio_preview_keeps_one_model_request_through_panel_updates(sockets,duration,delay):
    async def run():
        async with genai.Client(api_key="offline").aio as client:
            s,r,_=setup(client,enabled=False)
            r.check_navigation=lambda *a: None
            try:
                async with running(s):
                    speak(s,r,"帮我随便点开一篇ACL论文",duration=duration)
                    await until(lambda: sockets and sockets[0].observations)
                    req=s.pending
                    await asyncio.sleep(delay)
                    for n in range(7):
                        r.current=screen("panel" if n%2==0 else "")
                        s.tick()
                        assert s.pending is req and not s.done.is_set() and not r.events
                    sockets[0].put(call("execute_action",req.serial,name="click",args={"x":166,"y":200}))
                    await until(s.done.is_set)
                    assert s.current.status=="preview" and s.current.dispatch is None,r.logs
                    assert [e[1] for e in r.events]==["click"]
                    assert sum(k=="model_route" for k,v in r.logs)==1
                    assert all(v["applied"]=="recheck" for k,v in r.logs if k=="scene_policy")
                    assert any(k=="pointer_binding" and v["status"]=="incidental" for k,v in r.logs)
            finally:
                await s.brain.close()
    asyncio.run(run())


def test_delegation_checks_target_again_after_gpt_returns(sockets):
    async def run():
        async with genai.Client(api_key="offline").aio as client:
            s,r,_=setup(client)
            entered,finish=asyncio.Event(),asyncio.Event()
            async def delay(req,mark):
                entered.set()
                await finish.wait()
                return Proposal("click",{"x":166,"y":200})
            s.brain.backends["gpt"].decide=delay
            try:
                async with running(s):
                    speak(s,r,"点击蓝色的按钮")
                    await until(lambda: sockets and sockets[0].observations)
                    r.current=screen("panel")
                    s.tick()
                    sockets[0].put(call("delegate_task",s.pending.serial))
                    await until(entered.is_set)
                    r.current=screen("panel")
                    r.current.pixels.paste("white",(142,107,178,134))
                    finish.set()
                    await until(s.done.is_set)
                    assert s.current.status=="target_changed" and not r.events,r.logs
            finally:
                await s.brain.close()
    asyncio.run(run())
