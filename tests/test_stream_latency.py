"""Short Gemini onset audio and correction handling without a live device."""
import asyncio
from types import SimpleNamespace

import pytest

from openskidive import speech
from openskidive.audio import Chunk, SILENCE
from openskidive.metrics import clock
from test_board_stream import board, finish, keys
from test_live_voice import sample
from test_scheduler import running, until
from test_web_stream import actions, browser, utterance


@pytest.mark.parametrize("target,model,frames,early", [
    ("board", speech.GEMINI_MODEL, 4, True),
    ("web", speech.GEMINI_MODEL, 10, False),
    ("other", speech.GEMINI_MODEL, 10, False),
    ("web", "other", 10, False),
    ("board", "other", 16, False),
])
def test_audio_history_and_two_frame_noise(target, model, frames, early):
    s, r = browser()
    r.on_board = lambda _: target == "board"
    r.on_web = lambda _: target == "web"
    s.args.transcribe_model = model
    s.voice.vad.detector = SimpleNamespace(is_speech=lambda pcm, *_: pcm != SILENCE)
    for pcm in [SILENCE]*20 + [b"\x00\x04"*320]*2:
        s.feed(Chunk(pcm, clock()))
    p = s.voice.active
    assert p.queued == early
    assert len(p.audio.get_nowait()[1]) == frames
    if early:
        assert s.voice.queue.get_nowait() is p
        s.voice.partial(p, "向右" if target == "board" else "前进")
    for _ in range(25):
        s.feed(Chunk(SILENCE, clock()))
    if early:
        s.voice.final(p, "向右" if target == "board" else "前进")
    assert s.current is None and not r.events and not s.voice.pending


def test_single_early_guess_revised_before_vad_end(monkeypatch):
    async def run():
        s, r, p = board()
        p.quick = True
        now = p.last + .09
        monkeypatch.setattr(speech, "clock", lambda: now)
        async with running(s):
            s.voice.partial(p, "向上")
            assert s.current is None
            now = p.last + .21
            s.voice.partial(p, "向左")
            await until(lambda: keys(r) == ["left"])
            assert p.endpoint is None
            finish(s, p, "向左")
            await until(s.done.is_set)
            assert keys(r) == ["left"]
    asyncio.run(run())


def test_held_guess_never_fires_on_its_own_or_after_stop():
    async def run():
        s, r, p = board()
        p.quick, p.last = True, clock()
        async with running(s):
            s.voice.partial(p, "往右")
            s.voice.partial(p, "停止")
            assert p.stopped
            finish(s, p, "往右")
            assert not r.events
    asyncio.run(run())


def test_continuous_directions_do_not_wait_for_silence():
    async def run():
        s, r, p = board()
        p.quick = True
        async with running(s):
            for text in ("左", "左下", "左下下", "左下下右"):
                p.last = clock()
                s.voice.partial(p, text)
                await until(lambda: len(r.events) == len(text)-1)
            assert keys(r) == ["left", "down", "down"] and p.endpoint is None
            finish(s, p, "左下下右")
            await until(s.done.is_set)
            assert keys(r) == ["left", "down", "down", "right"]
    asyncio.run(run())


@pytest.mark.parametrize("changed", [True, False])
def test_web_final_replaces_guarded_guess_and_rechecks_tab(changed):
    async def run():
        s, r = browser()
        p = utterance(s)
        p.quick, p.last = True, clock()
        async with running(s):
            s.voice.partial(p, "Forward.")
            assert s.current is None
            if changed:
                r.title = "Another page"
            finish(s, p, "返回上一页")
            if not changed:
                await until(s.done.is_set)
            assert actions(r) == ([] if changed else ["back"])
    asyncio.run(run())


@pytest.mark.parametrize("old_final_first", [False, True])
def test_board_queue_spans_utterances_without_waiting_for_late_final(old_final_first):
    async def run():
        s, r, p = board()
        p.quick = True
        release = asyncio.Event()
        async def verify(t):
            await release.wait()
            return "verified"
        r.verify = verify
        async with running(s):
            s.voice.partial(p, "左下")
            await until(lambda: keys(r) == ["left"])
            p.endpoint = p.sent = clock()
            q = sample(s)
            q.quick = q.on_board = True
            q.endpoint = q.sent = None
            if old_final_first:
                s.voice.final(p, "左下右")
            s.voice.partial(q, "上上")
            assert s.parts == ["left", "down", "up", "up"]
            assert s.ready.is_set()
            release.set()
            await until(lambda: len(r.events) == 4)
            if not old_final_first:
                # Final from the previous segment may not append a stale key.
                s.voice.final(p, "左下右")
            finish(s, q, "上上")
            await until(s.done.is_set)
            assert keys(r) == ["left", "down", "up", "up"]
            assert [v["index"] for k, v in r.logs if k == "board_key"] == [1, 2, 3, 4]
    asyncio.run(run())


def test_stop_clears_entire_board_queue_across_utterances():
    async def run():
        s, r, p = board()
        p.quick = True
        release = asyncio.Event()
        async def verify(t):
            await release.wait()
            return "verified"
        r.verify = verify
        async with running(s):
            s.voice.partial(p, "左下")
            await until(lambda: keys(r) == ["left"])
            p.endpoint = p.sent = clock()
            q = sample(s)
            q.quick = q.on_board = True
            s.voice.partial(q, "向上")
            s.voice.partial(q, "停止")
            release.set()
            s.voice.final(p, "左下")
            finish(s, q, "向上")
            await until(s.done.is_set)
            assert not s.parts and not s.stream_times
            assert keys(r) == ["left"]
    asyncio.run(run())
