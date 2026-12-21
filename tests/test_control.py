import asyncio
from contextlib import suppress
from types import SimpleNamespace

import pytest
from google.genai import types

from openskidive.audio import Chunk, SILENCE, Vad
from openskidive.control import Controller, validate
from openskidive.gemini import Live
from openskidive.metrics import clock


class Rig:
    enabled = True

    def __init__(self):
        self.events = []
        self.log = []
        self.sent = None

    def focus(self):
        return 123

    def finish(self, turn):
        self.log.append(turn.report())

    def write(self, event, data):
        pass

    def check(self, action):
        pass

    def step(self, turn, frame, action):
        self.events.append(turn.token)

    async def verify(self, turn):
        return "dispatched"

    async def reply(self, *args):
        pass


def system():
    rig = Rig()
    args = SimpleNamespace(silence_ms=500, vad=2, allow_click=False, timeout=10,
                           command="run", model="gemini-4-live")
    return Controller(args, rig, rig, rig), rig


def begin(ctrl):
    turn = ctrl.start(clock(), clock())
    turn.endpoint = turn.sent = clock()
    return {"turn_id": turn.token, "direction": "down", "steps": 10}


@pytest.mark.parametrize("name,args", [
    ("click", {"x": 250, "y": 50}),
    ("navigate", {"key": "enter"}),
    ("move", {"x": 1000, "y": 500}),
    ("move", {"x": 0, "y": -1}),
    ("move", {"x": 0, "y": True}),
    ("scroll", {"direction": "right", "steps": 2}),
    ("scroll", {"direction": "up", "steps": 2.5}),
    ("scroll", {"direction": "up", "steps": 21}),
    ("stop", {"extra": 1}),
    ("shell", {}),
])
def test_refuse_unbounded_input(name, args):
    with pytest.raises(ValueError):
        validate(name, args)


def test_boundaries():
    assert validate("click", {"x": 999.0, "y": 0}, True).args == {"x": 999, "y": 0}
    assert validate("navigate", {"key": "page_up"}).count == 1
    assert validate("stop", {}).count == 0


def test_reject_stale_early_and_duplicate():
    ctrl, rig = system()
    args = begin(ctrl)
    ctrl.current.sent = None
    assert ctrl.submit("early", "scroll", args) == "outside_turn"
    newer = begin(ctrl)
    assert ctrl.submit("late", "scroll", args) == "stale_turn"
    assert ctrl.submit("first", "scroll", newer) is None
    assert ctrl.submit("duplicate", "scroll", newer) == "already_handled"
    assert not rig.events


def test_vad_cutoff_and_preroll():
    vad = Vad(500)
    pattern = iter([False]*11 + [True]*2 + [False]*25)
    vad.detector = SimpleNamespace(is_speech=lambda *_: next(pattern))
    events = [vad.push(Chunk(SILENCE, i*.02)) for i in range(38)]
    assert events[11] is None
    assert events[12][0] == "start" and len(events[12][1]) == 10
    assert events[-2][0] == "silence" and events[-1][0] == "end"


@pytest.mark.parametrize("interrupt", ["voice", "server", "shutdown"])
def test_barge_in_stops_steps(interrupt):
    async def run():
        ctrl, rig = system()
        args = begin(ctrl)
        assert ctrl.submit("active", "scroll", args) is None
        job = asyncio.create_task(ctrl.execute(rig))
        await asyncio.sleep(.02)
        assert rig.events == ["1"]
        if interrupt == "voice":
            ctrl.vad.detector = SimpleNamespace(is_speech=lambda *_: True)
            for _ in range(2):
                ctrl.feed(Chunk(SILENCE, clock()))
        if interrupt == "server":
            msg = types.LiveServerMessage(tool_call_cancellation={"ids": ["active"]})
            await Live(ctrl, None).handle(msg)
        if interrupt == "shutdown":
            ctrl.cancel("session_closed")
        await asyncio.sleep(.18)
        job.cancel()
        with suppress(asyncio.CancelledError):
            await job
        assert rig.events == ["1"]
        assert rig.log[0]["steps"] == 1
        assert rig.log[0]["status"] in {"interrupted", "server_cancelled", "session_closed"}
    asyncio.run(run())


def test_timeout_blocks_late_action():
    ctrl, rig = system()
    args = begin(ctrl)
    ctrl.current.sent = ctrl.current.endpoint = clock()-11
    assert ctrl.submit("old", "scroll", args) == "outside_turn"
    assert not rig.events
