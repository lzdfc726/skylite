"""Replays use synthetic pixels and a shared audio/pointer clock. No desktop input."""
import asyncio
import math
import sys
from types import SimpleNamespace

from PIL import Image, ImageDraw
import pytest

from openskidive.audio import Chunk, SILENCE
from openskidive.gemini import config
from openskidive.metrics import clock
from openskidive.pointing import Timeline
from test_control import system


def frame(at, pixels=None, window=123):
    if pixels is None:
        pixels = Image.new("RGB", (960, 600), "white")
        ImageDraw.Draw(pixels).rectangle((130, 105, 190, 135), fill="navy")
    return SimpleNamespace(at=at, pixels=pixels, window=window)


def stroke(track, now, kind="circle"):
    for i in range(31):
        t = i/30
        x, y = 160, 120
        if kind == "circle":
            x += round(60*math.cos(2*math.pi*t))
            y += round(40*math.sin(2*math.pi*t))
        elif kind != "point":
            x += round(160*t-80)
            y += round(90*t-45) if kind == "box" else 0
        at = now-.6+.02*i
        track.sample(at, 123, x, y, kind in ("box", "line"))
        if i%4 == 2:
            track.remember(frame(at))


@pytest.mark.parametrize("kind", ["circle", "line", "box", "point"])
def test_gesture_survives_pointer_departure_and_silent_tail(kind):
    track = Timeline()
    stroke(track, 10, kind)
    for i in range(32):
        track.sample(10.02+i*.02, 123, 700, 500)
    mark = track.resolve(123, 9.6, 10, 0)
    assert mark.kind == kind and mark.center == (160, 120)
    assert abs(mark.at-mark.shot.at) <= .08
    assert mark.shot.tile.size == (512, 384)
    assert mark.shot.overview.size == (384, 240)
    before = mark.shot.overview.copy()
    annotated, box = mark.annotate(mark.shot.overview)
    assert (box is None) == (kind == "point")
    assert before == mark.shot.overview and annotated != before
    mark.validate(frame(10.5), track.epoch, 10.5)


def test_no_accidental_swipe_and_no_cross_window_or_cross_turn_reuse():
    track = Timeline()
    stroke(track, 10, "transit")
    assert track.resolve(123, 9.5, 10, 0) is None
    stroke(track, 11)
    mark = track.resolve(123, 11.2, 11.4, 0)
    assert mark.kind == "circle"
    assert track.resolve(123, 11.2, 11.4, 11.01) is None
    track.sample(11.5, 99, 160, 120)
    track.sample(11.55, 123, 160, 120)
    assert not track.images
    with pytest.raises(ValueError, match="stale_mark"):
        mark.validate(frame(12), track.epoch, 12)


def test_age_and_content_guards():
    track = Timeline()
    stroke(track, 10)
    mark = track.resolve(123, 10.1, 10.4, 0)
    fresh = frame(11)
    ImageDraw.Draw(fresh.pixels).rectangle((150, 110, 170, 130), fill="red")
    with pytest.raises(ValueError, match="target_changed"):
        mark.validate(fresh, track.epoch, 11)
    with pytest.raises(ValueError, match="scene_changed"):
        mark.validate(frame(11, Image.new("RGB", (960, 600))), track.epoch, 11)
    with pytest.raises(ValueError, match="stale_mark"):
        mark.validate(frame(16), track.epoch, 16)
    track.sample(13.01, 123, 60, 60)
    assert len(track.points) == 1 and not track.images


def test_pointer_tool_exposure():
    def names(**kwargs):
        return {f.name for f in config(**kwargs).tools[0].function_declarations}
    assert "move_to_mark" not in names()
    assert "move_to_mark" in names(pointing=True)
    assert "click_mark" not in names(pointing=True)
    assert "click_mark" in names(pointing=True, click=True)
    assert names(pointing=True, click=True, bench=True) == {"scroll"}


class Wire:
    def __init__(self):
        self.events = []

    async def start(self, token):
        self.events.append(("start", token))

    async def audio(self, pcm):
        pass

    async def video(self, jpeg):
        self.events.append(("video", jpeg))

    async def pointer(self, hint):
        self.events.append(("pointer", hint))

    async def end(self, token):
        self.events.append(("end", token))


@pytest.mark.skipif(sys.platform != "win32", reason="Uses the desktop Frame adapter")
@pytest.mark.parametrize("recent", [False, True])
def test_vad_to_mark_to_preview(monkeypatch, recent):
    from openskidive import windows
    from openskidive.__main__ import Desktop

    async def run():
        ctrl, rig = system()
        screen = windows.Screen(15, dict(left=10, top=5), pointing=True)
        ctrl.device = Desktop(screen, False)
        ctrl.screen, ctrl.timeline = screen, screen.timeline
        monkeypatch.setattr(windows, "foreground", lambda: 123)
        monkeypatch.setattr(windows, "inject", lambda *args: pytest.fail("preview injected"))
        now = clock()
        stroke(ctrl.timeline, now-.94)
        screen.latest = screen.sent = windows.Frame(frame(now).pixels, now, 123)
        if recent:
            ctrl.video_at = now
        voice = iter([True]*20+[False]*25)
        ctrl.vad.detector = SimpleNamespace(is_speech=lambda *_: next(voice))
        for i in range(45):
            stamp = now-.9+i*.02
            ctrl.timeline.sample(stamp, 123, 730, 510)
            ctrl.feed(Chunk(SILENCE, stamp))
        wire = Wire()
        job = asyncio.create_task(ctrl.send_audio(wire))
        try:
            async with asyncio.timeout(1):
                while not ctrl.current.sent:
                    await asyncio.sleep(.005)
            assert [k for k, _ in wire.events] == (["start", "pointer", "end"] if recent
                                                    else ["start", "video", "pointer", "end"])
            hint = wire.events[-2][1]
            assert "mark_id=1 kind=circle" in hint and "center=166,200" in hint
            assert f"zoom={int(not recent)}" in hint
            if not recent:
                with pytest.raises(ValueError, match="inset_not_interactive"):
                    screen.point(screen.sent, 123, 940, 930)
            assert ctrl.submit("id", "move_to_mark", {"turn_id": "1", "mark_id": "1"}) is None
            t, ref, action, _ = ctrl.commands.get_nowait()
            assert screen.mark_point(action.mark, t.window) == (170, 125)
            assert await ctrl._perform(t, ref, action) == "preview"
            assert t.report()["mark_kind"] == "circle"
            assert "center" not in str(t.report())
            screen.latest = windows.Frame(Image.new("RGB", (960, 600)), clock(), 123)
            with pytest.raises(ValueError, match="scene_changed"):
                await ctrl._perform(t, ref, action)
            ctrl.start(clock(), clock())
            assert await ctrl._perform(t, ref, action) == "interrupted"
            assert ctrl.mark is None and ctrl.candidate is None
        finally:
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)
    asyncio.run(run())


@pytest.mark.parametrize("name,mark_id,reason", [
    ("click_mark", "1", "click_disabled"),
    ("move_to_mark", "old", "unknown_mark"),
    ("move_to_mark", "1", "unknown_mark"),
])
def test_missing_or_unpublished_marker_cannot_execute(name, mark_id, reason):
    ctrl, rig = system()
    ctrl.start(clock(), clock())
    ctrl.current.sent = ctrl.current.endpoint = clock()
    assert ctrl.submit("id", name, dict(turn_id="1", mark_id=mark_id)) == reason
    assert ctrl.commands.empty()


def test_motion_before_and_after_a_circle():
    track = Timeline()
    for i in range(10):
        track.sample(9.2+i*.02, 123, 540-i*32, 120)
    stroke(track, 10)
    for i in range(1, 16):
        track.sample(10+i*.02, 123, 220+i*25, 120)
    mark = track.resolve(123, 9.6, 10.3, 0)
    assert mark.kind == "circle"
    assert mark.center == (160, 120)


def test_history_is_bounded_even_at_high_capture_rate():
    track = Timeline()
    im = Image.new("RGB", (32, 24))
    for i in range(480):
        at = i/100
        track.sample(at, 123, 10, 10)
        track.remember(frame(at, im))
    assert 295 <= len(track.points) <= 301
    assert 40 <= len(track.images) <= 46
    assert track.images[0].at >= at-3


@pytest.mark.skipif(sys.platform != "win32", reason="Uses the desktop Frame adapter")
def test_preencoding_cancelled_on_resumed_speech_and_on_interrupt():
    from openskidive import windows

    async def run():
        ctrl, rig = system()
        ctrl.screen = windows.Screen(15, pointing=True)
        ctrl.timeline = ctrl.screen.timeline
        rig.safe_video = lambda _: True
        now = clock()
        stroke(ctrl.timeline, now-.6)
        ctrl.screen.latest = windows.Frame(frame(now).pixels, now, 123)
        turn = ctrl.start(now-.5, now-.4)
        ctrl._prepare(turn, now)
        assert ctrl.prepared is not None
        ctrl.vad.active = True
        ctrl.vad.detector = SimpleNamespace(is_speech=lambda *_: True)
        ctrl.feed(Chunk(SILENCE, now))
        assert ctrl.prepared is None
        ctrl._prepare(turn, now+.4)
        assert ctrl.prepared is not None
        ctrl.start(now+.5, now+.52)
        assert ctrl.prepared is None
        wire = Wire()
        await ctrl._end_scene(wire, turn)
        assert not wire.events
    asyncio.run(run())


def test_changed_target_drops_mark_before_sending():
    async def run():
        ctrl, rig = system()
        ctrl.timeline = Timeline()
        now = clock()
        stroke(ctrl.timeline, now-.2)
        t = ctrl.start(now-.1, now)
        assert ctrl.candidate.kind == "circle"
        rig.read = lambda: frame(now, Image.new("RGB", (960, 600)))
        rig.safe_video = lambda _: True
        ctrl.video_at = now
        wire = Wire()
        await ctrl._end_scene(wire, t)
        assert wire.events == [] and ctrl.mark is None and t.mark_kind == "expired"
        t.sent = t.endpoint = now
        assert ctrl.submit("id", "move_to_mark", {"turn_id": "1", "mark_id": "1"}) == "scene_changed"
    asyncio.run(run())
