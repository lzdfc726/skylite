"""Scheduler races use a synthetic screen and a recording device. No desktop input."""
import asyncio
from contextlib import asynccontextmanager
import random
import threading
from types import SimpleNamespace

import pytest
from PIL import Image

from openskidive.control import NamedControl
from openskidive.metrics import clock
from openskidive.routing import Proposal, targets
from openskidive.scheduler import Scheduler, Event


def frame(color=0, window=7):
    return SimpleNamespace(window=window, pixels=Image.new("RGB", (192, 120), (color,)*3),
                           at=clock(), jpeg=lambda: b"mock-frame")


def bound(window, label, x, y):
    return NamedControl(window, (1, 2), 50005, label, "https://example.org/" + label,
                        (x, y), x, y, (x-10, y-10, x+10, y+10))


class Rig:
    enabled = True
    window = 7
    result = "verified"

    def __init__(self):
        self.current = frame()
        self.events = []
        self.rows = []
        self.logs = []
        self.prepares = []
        self.requests = []
        self.release = asyncio.Event()
        self.prepared = asyncio.Event()

    def focus(self):
        return self.window

    def safe_video(self, fr):
        return True

    def quit(self):
        return False

    def check(self, action):
        pass

    def check_control(self, window, control):
        assert self.window == window == control.window

    def bind_click(self, turn, frame, action, *, navigation):
        if navigation:
            self.check_navigation(turn, frame, action)
        label = action.candidate[0] if action.candidate else "link"
        return bound(turn.window, label, **action.args)

    def read(self):
        return self.current

    def write(self, kind, row):
        self.logs.append((kind, row))

    def finish(self, turn):
        self.rows.append(turn.report())

    def step(self, turn, fr, action):
        self.events.append((turn.token, action.name, action.args, clock()))

    async def verify(self, turn):
        return self.result

    async def prepare(self, req):
        self.prepares.append(req)
        await self.prepared.wait()
        return [dict(label="CVPR", x=300, y=400)]

    async def decide(self, req, mark):
        self.requests.append(req)
        await self.release.wait()
        return Proposal("move", {"x": 400, "y": 550})


def make(**kwargs):
    r = Rig()
    args = SimpleNamespace(command="run", silence_ms=500, vad=2, allow_click=True, timeout=2,
                           precompute=True, early_move=False, model="gemini-4-live",
                           transcribe_model="gemini-3.5-transcribe-live", decision="gemini")
    vars(args).update(kwargs)
    ctrl = Scheduler(args, r, r, r, r)
    ctrl.tick()
    return ctrl, r


def begin(ctrl, text=None):
    t = ctrl.start(clock(), clock())
    t.endpoint = t.sent = clock()
    if text:
        ctrl.handle(Event("final", t.token, text))
    return t


def cache(ctrl, *labels):
    ctrl.cache = ctrl._snapshot(), targets([dict(label=k, x=300, y=400) for k in labels])


async def until(condition):
    async with asyncio.timeout(1):
        while not condition():
            await asyncio.sleep(.001)


@asynccontextmanager
async def running(ctrl):
    tasks = [asyncio.create_task(fn()) for fn in (ctrl.dispatch, ctrl.execute)]
    try:
        yield
    finally:
        for t in tasks:
            t.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for r in results:
            if not isinstance(r, asyncio.CancelledError):
                raise r


def test_precomputed_duplicate_and_ambiguous():
    async def run():
        s, r = make()
        cache(s, "CVPR")
        async with running(s):
            t = begin(s)
            for _ in range(10):
                s.transcript(t.token, "点击 CVPR", final=True)
            await until(s.done.is_set)
            assert s.owner == "precomputed" and s.cache is None
            assert len(r.events) == 1 and r.events[0][1] == "click"
            assert not r.requests
            assert "CVPR" not in repr(r.logs)
            cache(s, "CVPR", "cvpr")
            async def clarify(req, mark):
                r.requests.append(req)
                return Proposal("clarify", {})
            r.decide = clarify
            duplicate = begin(s, "点击 CVPR")
            await until(s.done.is_set)
            assert duplicate.status == "ambiguous_target"
            assert r.requests[-1].fallback == "ambiguous_target" and not r.requests[-1].candidates
            assert len(r.events) == 1
    asyncio.run(run())


@pytest.mark.parametrize("text", ["不要点击 CVPR", "别点这里", "点击 CVPR，不对", "点击删除", "发送文件"])
def test_negative_is_never_an_action(text):
    s, r = make()
    cache(s, "CVPR")
    assert begin(s, text).status == "ambiguous_or_blocked"
    assert s.commands.empty()


def test_mark_and_target_guards():
    s, r = make(allow_click=False)
    assert begin(s, "点击这里").status == "unknown_mark"
    cache(s, "CVPR")
    assert begin(s, "点击 CVPR").status == "click_disabled"
    r.current = frame()
    r.current.pixels.paste("white", (50, 45, 59, 52))
    assert begin(s, "移动到 CVPR").status == "target_changed"
    assert s.commands.empty()


def test_early_move_only_and_transcript_revisions():
    async def run():
        s, r = make(early_move=True)
        cache(s, "CVPR")
        async with running(s):
            t = s.start(clock(), clock())
            s.transcript(t.token, "点击CVPR")
            await asyncio.sleep(.025)
            assert s.phase == "listening"
            s.transcript(t.token, "移动到CVPR")
            await until(s.done.is_set)
            assert t.endpoint is None and r.events[0][1] == "move"
            s.transcript(t.token, "点击CVPR", final=True)
            await asyncio.sleep(.02)
            assert len(r.events) == 1
    asyncio.run(run())


def test_model_timeout_and_two_identical_replies():
    async def run():
        s, r = make()
        async with running(s):
            t = begin(s, "移动到蓝色的按钮")
            req = s.pending
            response = Event("model", req, Proposal("move", {"x": 102, "y": 66}))
            s.post(response)
            s.post(response)
            await until(s.done.is_set)
            assert len(r.events) == 1 and s.owner == "model"
            r.release.set()
            t = begin(s, "找蓝色按钮")
            t.endpoint -= 3
            s.tick()
            assert t.status == "scheduler_timeout"
            assert len(r.events) == 1
    asyncio.run(run())


def test_screen_change_during_inference_and_after_commit():
    async def run():
        s, r = make()
        t = begin(s, "移动到蓝色的按钮")
        req = s.pending
        await asyncio.sleep(0)
        r.current = frame(255)
        s.handle(Event("model", req, Proposal("move", {"x": 50, "y": 50})))
        assert t.status == "stale_scene" and s.commands.empty()
        cache(s, "CVPR")
        t2 = begin(s, "点击CVPR")
        assert s.committed
        r.current = frame(0)
        async with running(s):
            await until(s.done.is_set)
            assert t2.status == "stale_scene" and not r.events
    asyncio.run(run())


def test_only_latest_scene_after_preemption():
    async def run():
        s, r = make()
        s.changed_at = 0
        s.tick()
        await asyncio.sleep(0)
        assert len(r.prepares) == 1
        old = r.prepares[0]
        for c in (120, 0, 120, 255):
            r.current = frame(c)
            s.tick()
        await asyncio.sleep(.01)
        s.handle(Event("prepare", old, ("stale",)))
        assert s.cache is None
        s.next_prepare = s.changed_at = 0
        r.prepared.set()
        async with running(s):
            await until(lambda: s.cache)
            assert len(r.prepares) == 2 and r.prepares[-1].scene == s.scene
            assert r.prepares[-1].frame is r.current
            t = begin(s, "下一页")
            await until(s.done.is_set)
            assert t.status == "verified" and s.owner == "local"
            assert r.events[0][1] == "navigate"
    asyncio.run(run())


def test_cancellation_resistant_worker_and_fresh_history():
    async def run():
        s, r = make()
        async def late(req, mark):
            r.requests.append(req)
            if len(r.requests) == 1:
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    await r.release.wait()
            return Proposal("move", {"x": 1, "y": 2})
        r.decide = late
        async with running(s):
            old = begin(s, "移动到蓝色按钮")
            await until(lambda: r.requests)
            newer = begin(s, "上一页")
            await until(s.done.is_set)
            r.release.set()
            await until(lambda: not s.jobs)
            s.transcript(old.token, "下一页", final=True)
            await asyncio.sleep(.02)
            assert old.status == "interrupted" and [v[0] for v in r.events] == [newer.token]
            begin(s, "移动到绿色按钮")
            assert s.waiting_frame and s.pending is None
            r.current = frame()
            await until(s.done.is_set)
            assert r.requests[-1].frame is r.current
            assert r.requests[-1].history[-1][-2:] == ("navigate", "verified")
            assert len(r.events) == 2
    asyncio.run(run())


@pytest.mark.parametrize("result,expected", [("verified", 2), ("dispatched", 1), ("preview", 1)])
def test_steps_wait_for_verification_and_fresh_frame(result, expected):
    async def run():
        s, r = make()
        r.result = result
        async with running(s):
            t = begin(s, "下一页，然后上一页")
            await until(lambda: s.done.is_set() or s.waiting_frame)
            assert len(r.events) == 1
            r.current = frame(170)
            await until(s.done.is_set)
            assert len(r.events) == expected
            if result == "dispatched":
                assert t.status == "unverified_step"
    asyncio.run(run())


def test_switch_window_between_submission_and_dispatch():
    async def run():
        s, r = make()
        t = begin(s, "下一页")
        r.window = 88
        async with running(s):
            await until(s.done.is_set)
            assert t.status == "lost_focus" and not r.events
    asyncio.run(run())


def test_model_failure_no_retry():
    async def run():
        s, r = make()
        async def broken(req, mark):
            raise ValueError("sensitive-xyz")
        r.decide = broken
        async with running(s):
            t = begin(s, "移动到蓝色按钮")
            await until(s.done.is_set)
            assert t.status == "model_error"
            assert "sensitive-xyz" not in repr(r.logs)
            assert not r.events
    asyncio.run(run())


def test_pointing_is_resolved_locally_and_cannot_be_replayed():
    from openskidive.pointing import Timeline
    from test_pointing import stroke, frame as pointing_frame
    async def run():
        s, r = make()
        r.window = 123
        s.timeline = Timeline()
        now = clock()
        stroke(s.timeline, now-.05)
        r.current = pointing_frame(now)
        s.tick()
        t = begin(s, "点击刚才圈起来的地方")
        assert t.mark_kind == "circle"
        assert s.owner == "local" and not r.requests
        assert s.submit("late", "click", dict(turn_id=t.token, x=1, y=1)) == "missing_scheduler_ticket"
        async with running(s):
            await until(s.done.is_set)
            assert s.history[-1][-2] == "click_mark"
            assert begin(s, "点击这里").status == "unknown_mark"
    asyncio.run(run())


def test_scene_blinks_do_not_starve_requests_and_invalid_commands_stop():
    async def run():
        s, r = make()
        async with running(s):
            t = begin(s, "复制 CVPR 链接")
            req = s.pending
            r.current = frame()
            r.current.pixels.putpixel((20, 10), (200, 200, 200))
            s.tick()
            assert s.pending is req
            s.handle(Event("model", req, Proposal("click", {"x": 51, "y": 53})))
            assert t.status == "click_not_requested" and not r.events
    asyncio.run(run())


def test_randomized_races():
    async def run():
        s, r = make()
        rng = random.Random(505)
        old = []
        proposal = Proposal("move", {"x": 18, "y": 23})
        async with running(s):
            for _ in range(300):
                r.current = frame()
                t = begin(s, "移动到上方的蓝色按钮")
                req = s.pending
                old.append(req)
                events = [Event("model", rng.choice(old), proposal) for _ in range(5)]
                events.extend([Event("model", req, proposal)] * 2)
                events.append(Event("final", t.token, "下一页"))
                rng.shuffle(events)
                interrupted = rng.random() < .5
                if interrupted:
                    events.insert(rng.randrange(len(events)+1), None)
                for e in events:
                    if e:
                        s.handle(e)
                    else:
                        s.cancel("interrupted")
                if not interrupted:
                    await until(s.done.is_set)
                assert sum(x[0] == t.token for x in r.events) == int(not interrupted)
            assert len(r.rows) == 300
    asyncio.run(run())


@pytest.mark.parametrize("background", [False, True])
def test_capture_started_before_input_cannot_feed_next_decision(background):
    async def run():
        s, r = make(precompute=background)
        requests = []
        r.request_frame = lambda: requests.append(s.input_at)
        async with running(s):
            begin(s, "下一页")
            await until(s.done.is_set)
            assert requests == [s.input_at] and s.input_at >= r.events[-1][3]
            r.current = frame()
            r.current.started_at = s.input_at - .01
            assert r.current.at > s.input_at
            s.changed_at = s.next_prepare = 0
            if not background:
                begin(s, "移动到绿色按钮")
            s.tick()
            await asyncio.sleep(.03)
            assert not r.prepares and not r.requests and s.cache is None
            r.current = frame()
            await until(lambda: r.prepares or r.requests)
            req, = r.prepares if background else r.requests
            assert req.frame is r.current and req.frame.at > s.input_at
    asyncio.run(run())


def test_speech_can_interrupt_the_final_control_check():
    async def run():
        s, r = make(precompute=False)
        started, release = threading.Event(), threading.Event()
        def recheck(*_):
            started.set()
            release.wait(1)
        r.check_control = recheck
        cache(s, "Notifications")
        async with running(s):
            old = begin(s, "Click notifications")
            await until(started.is_set)
            new = begin(s, "下一页")
            release.set()
            await until(s.done.is_set)
            assert old.status == "interrupted" and old.steps == 0
            assert [event[:2] for event in r.events] == [(new.token, "navigate")]
    asyncio.run(run())
