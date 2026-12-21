"""Exercise the file-backed logger used by Studio with a recording desktop."""
import asyncio
import json

import pytest

from openskidive.metrics import Log
from test_live_voice import sample
from test_objectives import recorded
from test_scheduler import running, until
from test_semantic_navigation import actions


def rows(log):
    return [json.loads(line) for line in log.path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("text,scope,first_action", [
    ("查询上海的天气", "lookup", "web_search"),
    ("搜索谷歌股票", "lookup", "web_search"),
    ("打开 example.org 找一条记录", "on_site", "open_site"),
    ("打开浏览器玩2048", "local", "open_site"),
])
def test_real_session_log_keeps_multistep_turn_and_next_command_alive(
        tmp_path, monkeypatch, text, scope, first_action):
    monkeypatch.chdir(tmp_path)

    async def run():
        s, r = recorded()
        s.log = s.flow.log = log = Log("scheduler-desktop", {"decision": "auto", "precompute": False})
        if scope == "local":
            from openskidive.routing import Proposal
            r.on_board = lambda w: w == 12
            r.decide.side_effect = [Proposal("arrow", {"key": "left"}), Proposal("stop", {})]
        async with running(s):
            speech = sample(s)
            speech.sequence = 25
            s.voice.final(speech, text)
            await until(lambda: s.current is not None and s.done.is_set())
            first = s.current
            assert first.status == ("stopped" if scope == "local" else "goal_reached")
            assert actions(r) == [first_action, "arrow" if scope == "local" else "click"]
            assert s.accepting
            follow = sample(s)
            follow.sequence = 26
            s.voice.final(follow, "向下滚动一格")
            await until(lambda: s.current is not first and s.done.is_set())
            assert actions(r)[2:] == ["scroll"]
            assert s.accepting and s.current.status == "verified"

        events = rows(log)
        assert all(e["mode"] == "scheduler-desktop" for e in events)
        plan, = (e for e in events if e["event"] == "intent_plan")
        assert plan["plan_mode"] == scope and plan["actions"][0] == first_action
        assert [e["status"] for e in events if e["event"] == "turn"] == [first.status, "verified"]
        assert text not in log.path.read_text(encoding="utf-8")

    asyncio.run(run())


def test_payload_cannot_replace_or_break_log_envelope(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    log = Log("scheduler-desktop", {})
    data = {"mode": "lookup", "event": "other", "request": 42}
    log.write("diagnostic", data)
    assert rows(log)[-1] == {"mode": "scheduler-desktop", "event": "diagnostic", "request": 42}
    assert data["mode"] == "lookup" and data["event"] == "other"
