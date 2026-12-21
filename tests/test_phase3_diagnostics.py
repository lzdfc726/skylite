"""Replay actual speech voting and JSONL output, without native input or network."""
import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest

from openskidive import diagnostics, launcher
from openskidive.__main__ import options
from openskidive.agent_tools import GPT, LiveDispatch, READER
from openskidive.apps import Applications, Catalog
from openskidive.metrics import Log
from openskidive.phase3 import Phase3Router
from openskidive.routing import Proposal
from test_general_tasks import replay
from test_live_conflicts import deliver
from test_live_voice import sample
from test_phase12 import catalog
from test_phase3 import GOAL, config, replace_services, setup, studio_root
from test_scheduler import running, until


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def capture(s, r, enabled=False):
    log = Log("scheduler-desktop", dict(phase3=True, execute=r.enabled, log_transcripts=enabled))
    s.args.log_transcripts = enabled
    r.write, r.finish = log.write, log.finish
    log.write("voice_session", dict(state="starting", generation=1))
    return log


def rows(log):
    events = list(map(json.loads, log.path.read_text(encoding="utf-8").splitlines()))
    assert [e["seq"] for e in events] == list(range(1, len(events)+1))
    assert all(e["at_local"] for e in events)
    return events


@pytest.mark.parametrize("execute,active,route,status,count", [
    (False, False, "restore", "preview", 0),
    (True, False, "restore", "app_ready", 1),
    (True, True, "foreground", "app_already_active", 0),
])
def test_application_receipt(execute, active, route, status, count):
    async def run():
        s, r = replay([], phase3=True, asr_lanes=4)
        r.enabled = execute
        log = capture(s, r)
        backend = Mock()
        backend.find.return_value = 876543
        backend.minimized.return_value = True
        backend.ready.side_effect = lambda _: active or backend.activate.called
        backend.escape.return_value = False
        r.apps = Applications(catalog(), backend)
        p = sample(s)
        p.sequence = 21
        async with running(s):
            await deliver(s, r, ("帮我打开记事本",)*4, p)
            await until(lambda: s.current is not None and s.done.is_set())
        events = rows(log)
        assert all(e["voice_generation"] == 1 for e in events[1:])
        winner, intake, decision, turn = [e for e in events if e["event"] in (
            "asr_winner", "speech", "decision", "turn")]
        assert {e["speech_id"] for e in (winner, intake, decision, turn)} == {21}
        assert intake["turn"] == turn["turn"] == decision["turn"]
        assert intake["route"] == "foreground" and intake["library_match"] == "alias"
        assert intake["library_app"] == decision["app_requested"] == decision["app_resolved"] == "notepad"
        assert decision["owner"] == "local" and decision["app_route"] == route
        assert decision["status"] == turn["status"] == status
        assert decision["app_execute"] == execute and decision["app_dispatched"] == bool(count)
        assert decision["input_count"] == backend.activate.call_count == count
        assert not backend.launch.called and not r.requests
        assert not any(e["event"] in ("execution_recovery", "fallback", "model_route") for e in events)
        assert not any(word in repr(events) for word in ("记事本", "WindowsNotepad", "876543", "asr_finals"))
    asyncio.run(run())


def test_opt_in_and_disputed_application():
    assert not options(launcher.flags()).log_transcripts
    assert options(launcher.flags(log_transcripts=True)).log_transcripts
    assert not options(launcher.flags(model=1, log_transcripts=True)).log_transcripts
    with pytest.raises(SystemExit):
        options(["run", "--scheduler", "--log-transcripts"])

    async def run():
        s, r = replay([], phase3=True, asr_lanes=4)
        log = capture(s, r, True)
        r.apps.catalog = catalog()
        async with running(s):
            await deliver(s, r, ("打开计算器", "打开记事本")*2)
            await until(lambda: s.current is not None and s.done.is_set())
        events = rows(log)
        winner, intake = [e for e in events if e["event"] in ("asr_winner", "speech")]
        assert set(intake["asr_finals"].values()) == {"打开计算器", "打开记事本"}
        assert intake["heard"] == intake["asr_finals"][winner["lane"]] == "打开记事本"
        assert len(r.events) == 1
    asyncio.run(run())


def test_hidden_studio_checkbox_applies_only_to_one_session(studio_root, monkeypatch, tmp_path):
    import tkinter as tk

    root = tk.Toplevel(studio_root)
    root.withdraw()
    monkeypatch.setattr(launcher, "MODE_FILE", tmp_path / "runs" / "studio-access.txt")
    monkeypatch.setattr(launcher, "Overlay", lambda _: None)
    monkeypatch.setattr(root, "after", lambda *_: None)
    try:
        panel = launcher.Panel(root)
        worker = Mock()
        monkeypatch.setattr(launcher.threading, "Thread", worker)
        box = panel.agent_panel.record
        assert not panel.agent_panel.transcripts.get()
        box.invoke()
        panel.start(False)
        assert options(worker.call_args.kwargs["args"][0]).log_transcripts
        assert box["state"] == "disabled" and panel.agent_panel.transcripts.get()
        panel.messages.put(("end", None))
        panel.poll()
        assert box["state"] == "normal" and not panel.agent_panel.transcripts.get()
        panel.start(False)
        assert not options(worker.call_args.kwargs["args"][0]).log_transcripts
        assert root.state() == "withdrawn"
    finally:
        root.destroy()


@pytest.mark.parametrize("enabled", [True, False])
def test_unresolved_destination_preserves_the_reason_for_no_input(enabled):
    async def run():
        s, r = replay([Proposal("stop", {})], phase3=True, asr_lanes=4)
        log = capture(s, r, enabled)
        r.apps.catalog = catalog()
        async with running(s):
            p = sample(s)
            p.sequence = 23
            await deliver(s, r, ("打开元素",)*4, p)
            await until(lambda: p.discarded)
        events = rows(log)
        intake, = [e for e in events if e["event"] == "speech"]
        assert ("打开元素" in repr(events)) is enabled
        assert intake["destination"] == "unresolved" and intake["route"] == "intent_review"
        assert "library_app" not in intake and not r.events
        review, = [e for e in events if e["event"] == "fallback"]
        error, = [e for e in events if e["event"] == "provider_error"]
        assert review["reason"] == "unknown" and review["speech_id"] == error["speech_id"] == 23
        assert review["request"] == error["request"] == intake["review_request"]
        assert error["reason"] == intake["review_error"]
        assert any(e["event"] == "execution_recovery" and e["speech_id"] == 23
                   and not e["executed"] and e["error"] == intake["status"] for e in events)
    asyncio.run(run())


def test_failed_agent_calls_close_the_request_without_logging_sdk_messages():
    async def run():
        log = Log("scheduler-desktop", {"phase3": True})
        client = Mock()
        client.live.connect.side_effect = TimeoutError("private message")
        client._relay.side_effect = ValueError("private message")
        gpt = GPT(client, log)
        try:
            with pytest.raises(TimeoutError):
                await LiveDispatch(client, "offline", log).choose("p3-1", {}, (), None)
            with pytest.raises(ValueError):
                await gpt.ask("p3-2", READER, goal="private goal")
        finally:
            gpt.close()
        events = rows(log)
        assert "private" not in repr(events)
        assert [(e["request"], e["provider"], e["status"]) for e in events if e["event"] == "agent_response"] == [
            ("p3-1", "gemini", "timeout"), ("p3-2", "gpt", "error")]
    asyncio.run(run())


@pytest.mark.parametrize("private", ["打开Word输入私人内容", "请帮我输入密码", "验证码 123456",
    "打开个人文件", "打开 https://example.com", r"打开 C:\Users\private", "邮件 a@example.org",
    "api key abc", "搜索我的病历", "打开记事本\n私人内容", "输入 123", "粘贴测试", "open sk-key-123456"])
def test_one_sensitive_lane_withholds_the_entire_ballot(private):
    trace = {}
    diagnostics.record_text(trace, lanes={"a": "打开元素", "b": private})
    diagnostics.record_text(trace, heard="打开元素")
    assert trace == {"text_withheld": True}
    trace = {}
    diagnostics.record_text(trace, lanes={"a": "打开元素"})
    diagnostics.record_text(trace, heard=private)
    assert trace == {"text_withheld": True}


def test_lookup_failure_links_to_actual_model_requests():
    async def run():
        s, r = replay([], phase3=True, decision="auto", timeout=10)
        log = capture(s, r)
        s.brain = Phase3Router(None, s.args, r, s)
        r.apps = Applications(Catalog([]), Mock())
        g = s.brain.backends["gemini"].decide = AsyncMock(return_value=Proposal("request_planning", {}))
        b = s.brain.backends["gpt"].decide = AsyncMock(return_value=Proposal("stop", {}))
        try:
            async with running(s):
                p = sample(s)
                p.sequence = 17
                s.voice.final(p, "Open Firefox")
                await until(lambda: s.current is not None and s.done.is_set())
            events = rows(log)
            receipt, = [e for e in events if e["event"] == "execution_recovery" and e["route"] == "replan"]
            fallback, = [e for e in events if e["event"] == "fallback"]
            assert receipt["error"] == "app_not_indexed" and receipt["reason"] == "lookup"
            assert receipt["speech_id"] == fallback["speech_id"] == 17 and not receipt["executed"]
            assert receipt["request"] == fallback["previous_request"]
            calls = [e for e in events if e["event"] == "model_route"]
            assert [e["provider"] for e in calls] == ["gemini", "gpt"]
            assert all(e["request"] == fallback["request"] and e["turn"] == receipt["turn"] for e in calls)
            assert g.await_count == b.await_count == 1 and not r.events
        finally:
            await s.brain.close()
    asyncio.run(run())


def test_background_requests_across_reconnect():
    async def run():
        s, r, agents = setup()
        log = capture(s, r)
        readers = replace_services(agents)
        try:
            async with running(s):
                p = sample(s)
                p.sequence = 9
                s.voice.final(p, GOAL)
                await until(lambda: readers.active == 3)
                log.write("voice_session", dict(state="starting", generation=2))
                readers.gate.set()
                await until(lambda: agents.jobs[1].stage == "complete")
            events = rows(log)
            intake, = [e for e in events if e["event"] == "speech"]
            assert intake["route"] == "background" and intake["speech_id"] == 9
            calls = [e for e in events if e["event"] == "agent_request"]
            assert [e["provider"] for e in calls] == ["gemini"] + ["gpt"]*4
            assert all(e["task"] == intake["task"] == 1 for e in calls)
            assert len({e["request"] for e in calls}) == len(calls)
            assert calls[0]["voice_generation"] == 1 and calls[-1]["voice_generation"] == 2
            assert GOAL not in repr(events)
        finally:
            await s.brain.close()
    asyncio.run(run())
