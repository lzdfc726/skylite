"""Cumulative direction transcripts on a recording device, no native input."""
import asyncio
from contextlib import contextmanager
import sys
from types import SimpleNamespace

import pytest
from google import genai

from openskidive.audio import Chunk, SILENCE
from openskidive.__main__ import Desktop
from openskidive.metrics import clock
from openskidive.providers import transcribe
from openskidive.speech import board_directions
from test_live_voice import sample
from test_providers import sockets
from test_scheduler import make, running, until


def board():
    ctrl, rig = make(scheduler=True, precompute=False)
    rig.on_board = lambda window: window == 7
    speech = sample(ctrl)
    speech.on_board = True
    speech.endpoint = speech.sent = None
    return ctrl, rig, speech


def keys(rig):
    return [event[2]["key"] for event in rig.events]


def finish(ctrl, speech, text):
    speech.endpoint = speech.sent = clock()
    ctrl.voice.final(speech, text)


def test_stream_demo_before_endpoint_cumulative_duplicates_and_final_tail():
    async def run():
        s, r, p = board()
        async with running(s):
            s.voice.partial(p, "前进。")
            assert s.current is None and not s.ready.is_set()
            tokens = ["往左", "向 下", "往右", "向上", "向左", "往下", "往右", "向上"]
            for i in range(1, 8):
                text = "。 ".join(tokens[:i]) + "。"
                s.voice.partial(p, text)
                s.voice.partial(p, text)
                await until(lambda: s.phase == "board_wait")
                assert len(r.events) == i and p.endpoint is None
            finish(s, p, "左，下，右，上，左，下，右，上。")
            await until(s.done.is_set)
            assert keys(r) == ["left", "down", "right", "up"] * 2
            assert len(r.rows) == 1 and not r.requests and s.ready.is_set()
            assert [v["index"] for k, v in r.logs if k == "board_key"] == list(range(1, 9))
    asyncio.run(run())


@pytest.mark.parametrize("result", ["verified", "board_stalled"])
def test_distinct_repeated_keys_and_final_during_verification(result):
    async def run():
        s, r, p = board()
        release = asyncio.Event()
        async def verify(turn):
            await release.wait()
            return result
        r.verify = verify
        async with running(s):
            s.voice.partial(p, "Left.")
            await until(lambda: r.events)
            s.voice.partial(p, "left left")
            s.voice.partial(p, "往左、向左、往")
            finish(s, p, "向左 向左 right")
            assert keys(r) == ["left"]
            release.set()
            await until(s.done.is_set)
            assert keys(r) == ["left", "left", "right"]
            assert s.current.status == ("verified" if result == "verified" else "direction_unchanged")
    asyncio.run(run())


@pytest.mark.parametrize("text", ["向右", "向左，不对", "停止", "向左，停一下", "向左，打开网页"])
def test_correction_or_stop_cancels_pending_and_final_cannot_replay(text):
    async def run():
        s, r, p = board()
        async with running(s):
            s.voice.partial(p, "向左")
            await until(lambda: s.phase == "board_wait")
            s.voice.partial(p, "向左，向下")
            s.voice.partial(p, text)
            finish(s, p, "向左，向下，向右")
            await asyncio.sleep(.03)
            assert keys(r) == ["left"] and s.done.is_set() and s.ready.is_set()
    asyncio.run(run())


@pytest.mark.parametrize("text", ["不要向左", "向下滚动", "上一页", "向左两次", "right now",
                                  "播放2048", "点击向下", "向左，然后后退", "leftover"])
def test_direction_grammar_is_exclusive(text):
    assert not board_directions(text)


def test_non_board_never_executes_an_interim_direction():
    async def run():
        s, r, p = board()
        p.on_board = False
        async with running(s):
            s.voice.partial(p, "向右")
            assert not r.events and s.current is None
            finish(s, p, "向右")
            await until(s.done.is_set)
            assert keys(r) == ["right"]
    asyncio.run(run())


def test_final_only_sequence_and_preview():
    async def run():
        s, r, p = board()
        r.enabled = False
        async with running(s):
            finish(s, p, "left left up down right up right left")
            await until(s.done.is_set)
            assert s.current.status == "preview"
            assert s.current.dispatch is None and not r.requests
            assert keys(r) == ["left", "left", "up", "down", "right", "up", "right", "left"]
            assert not any(k == "board_key" for k, _ in r.logs)
    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows browser adapter")
def test_confirm_game_document_and_edit_focus(monkeypatch):
    from openskidive import browser, reading
    from contextlib import nullcontext
    @contextmanager
    def document(window, *, accepts):
        if not accepts(url):
            raise ValueError("unsupported_page")
        yield m, ui, doc, url
    monkeypatch.setattr(reading, "_document", document)
    monkeypatch.setattr(browser, "_automation", lambda: nullcontext((m, ui)))
    url = "https://play2048.co/"
    m = SimpleNamespace(UIA_DocumentControlTypeId=50030, UIA_EditControlTypeId=50004, UIA_ValueValuePropertyId=1,
                        UIA_AriaRolePropertyId=2, UIA_ClassNamePropertyId=3,
                        UIA_IsOffscreenPropertyId=4, TreeScope_Descendants=5)
    doc = SimpleNamespace(CurrentControlType=50030, CurrentIsEnabled=True, CurrentIsOffscreen=False,
                          GetRuntimeId=lambda: (13, 27), GetCurrentPropertyValue=lambda _: url,
                          FindFirst=lambda *_: overlay)
    overlay = False
    field = doc
    ui = SimpleNamespace(GetFocusedElement=lambda: field, CompareElements=lambda a, b: a is b,
                         CreatePropertyCondition=lambda *args: args, CreateOrCondition=lambda *args: args,
                         CreateAndCondition=lambda *args: args)
    device = Desktop(None, False)
    device.focus = lambda: 7
    identity = device.confirm_board(7)
    assert device.recheck_board(7, identity) == identity == (13, 27)
    with pytest.raises(ValueError, match="board_document_changed"):
        device.recheck_board(7, (13, 28))
    overlay = True
    with pytest.raises(ValueError, match="board_overlay"):
        device.recheck_board(7, identity)
    overlay = False
    field = SimpleNamespace(CurrentControlType=50004)
    with pytest.raises(ValueError, match="board_input_focused"):
        device.confirm_board(7)
    with pytest.raises(ValueError, match="board_input_focused"):
        device.recheck_board(7, identity)
    field = doc
    url = "https://example.org/?q=2048"
    with pytest.raises(ValueError, match="unsupported_page"):
        device.confirm_board(7)
    with pytest.raises(ValueError, match="unsupported_page"):
        device.recheck_board(7, identity)


@pytest.mark.parametrize("change", ["window", "tab", "unsupported"])
def test_board_rechecked_at_dispatch(change):
    async def run():
        s, r, p = board()
        def confirm(window):
            if change == "unsupported":
                raise ValueError("unsupported_page")
            if change == "tab":
                r.on_board = lambda _: False
            else:
                r.window = 8
        r.confirm_board = confirm
        async with running(s):
            s.voice.partial(p, "向右")
            await until(s.done.is_set)
            finish(s, p, "向右")
            assert not r.events and not r.requests
    asyncio.run(run())


def test_new_speech_holds_old_board_input_and_cancels_unfinished_stream():
    async def run():
        s, r, p = board()
        async with running(s):
            s.voice.partial(p, "向左")
            await until(lambda: s.phase == "board_wait")
            new = sample(s)
            new.on_board = True
            assert not s.ready.is_set()
            s.voice.partial(p, "向左向下")
            finish(s, p, "向左向下")
            s.voice.partial(new, "向上")
            await until(lambda: s.phase == "board_wait")
            finish(s, new, "向上")
            await until(s.done.is_set)
            assert keys(r) == ["left", "up"]
    asyncio.run(run())


@pytest.mark.parametrize("in_game", [True, False])
def test_gemini_wire_first_direction_before_audio_end_only_in_game(sockets, in_game):
    async def run():
        s, r = make(scheduler=True, precompute=False)
        r.on_board = lambda window: in_game
        r.confirm_board = lambda window: (7, 42)
        async with genai.Client(api_key="offline").aio as client, running(s):
            job = asyncio.create_task(transcribe(s, client))
            try:
                if in_game:
                    await until(lambda: sockets and sockets[0].sent)
                    assert len(sockets[0].sent) == 1 and "setup" in sockets[0].sent[0]
                else:
                    await asyncio.sleep(.02)
                    assert not sockets
                activity = iter([False]*20 + [True]*6 + [False]*25)
                s.voice.vad.detector = SimpleNamespace(is_speech=lambda *_: next(activity))
                for i in range(26):
                    s.feed(Chunk(SILENCE if i < 20 else b"\x00\x04"*320, clock()))
                await until(lambda: sockets and len(sockets[0].sent) >= (10 if in_game else 16))
                wire = sockets[0]
                assert "activityEnd" not in repr(wire.sent)
                wire.put({"serverContent": {"interimInputTranscription": {"text": "往右"}}})
                if in_game:
                    await until(lambda: s.voice.active.tentative == ["right"])
                    assert not r.events
                    wire.put({"serverContent": {"interimInputTranscription": {"text": "向右。"}}})
                    await until(lambda: keys(r) == ["right"])
                    assert s.voice.active is not None
                else:
                    await asyncio.sleep(.02)
                    assert not r.events
                for _ in range(25):
                    s.feed(Chunk(SILENCE, clock()))
                await until(lambda: "activityEnd" in repr(wire.sent))
                wire.put({"serverContent": {"inputTranscription": {"text": "向右。"}}})
                await until(lambda: not s.voice.pending and s.done.is_set())
                assert len(sockets) == 1 and keys(r) == ["right"]
                result, = [v for k, v in r.logs if k == "speech"]
                assert result["asr_queue_ms"] >= 0 and result["asr_end_to_final_ms"] >= 0
            finally:
                job.cancel()
                await asyncio.gather(job, return_exceptions=True)
    asyncio.run(run())


GRID = (46, 10, 146, 110)


def grid_frame(changed=False, window=7):
    """A synthetic 4x4 signal with space for independent side-panel repaints."""
    from test_scheduler import frame
    result = frame(128, window)
    for row in range(4):
        for col in range(4):
            x, y = 46 + col*26, 10 + row*26
            shade = 55 if changed and not row and not col else 211
            result.pixels.paste((shade,)*3, (x, y, x+22, y+22))
    return result


@pytest.mark.parametrize("manual,change,expected,bounds", [
    (True, True, "verified", (.09, .18)),
    (True, False, "board_stalled", (.36, .40)),
    (False, True, "verified", (.29, .45)),
    (False, False, "board_stalled", (1.15, 1.20)),
    (True, None, "unverified_step", (.36, .40)),
])
def test_streamed_direction_verification_budget(monkeypatch, manual, change, expected, bounds):
    from openskidive import visual, board_view
    now = 0.
    async def advance(dt):
        nonlocal now
        now += dt
    monkeypatch.setattr(visual, "clock", lambda: now)
    monkeypatch.setattr(visual, "asyncio", SimpleNamespace(sleep=advance))
    box = (0, 0, 192, 120)
    def read():
        fresh = grid_frame(change)
        fresh.at = int(now*15)/15 if change is not None else 0
        return fresh
    device = SimpleNamespace(quit=lambda: False, focus=lambda: 7, region=lambda _: box,
                             win=SimpleNamespace(title=lambda _: "2048"),
                             screen=SimpleNamespace(read=read))
    t = SimpleNamespace(interrupted=False, window=7, streaming_board=manual)
    original = board_view.sample(grid_frame().pixels, GRID)
    assert asyncio.run(visual.verify(device, t, "arrow", (box, original, GRID), 0)) == expected
    assert bounds[0] <= now <= bounds[1]
    assert (getattr(t, "visible", None) is not None) == (expected == "verified")
