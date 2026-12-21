"""Speech gating, interruption and feedback. No native inputs or network."""
import asyncio
from types import SimpleNamespace

import pytest
from google import genai

from openskidive.audio import Chunk, SILENCE
from openskidive.metrics import clock
from openskidive.providers import transcribe
from openskidive.routing import Proposal
from openskidive.speech import Speech, classify
from test_providers import sockets
from test_scheduler import begin, cache, frame, make, running, until


def sample(ctrl):
    now = clock()
    speech = Speech(now-.8, now-.4, ctrl.device.focus(), endpoint=now-.01, sent=now)
    ctrl.voice.pending.add(speech)
    ctrl.voice.update_hold()
    return speech


def utterance(ctrl, count):
    activity = iter([True]*count + [False]*25)
    ctrl.voice.vad.detector = SimpleNamespace(is_speech=lambda *_: next(activity))
    for i in range(count+25):
        ctrl.feed(Chunk(b"\x00\x04"*320 if i < count else SILENCE, clock()))


@pytest.mark.parametrize("command", ["PageUp.", "PageDown", "ScrollDown", "Click on CVPR",
                                     "Play 2048", "Play twenty forty-eight", "帮我玩2048",
                                     "帮我打开Chrome", "帮我随便点开一篇ACL论文",
                                     "Replace Monday with Friday in the document."])
def test_accept_intents(command):
    assert classify(command) == "command"


def test_full_report_voice_duration_and_upper_bound():
    from openskidive.speech import MAX_UTTERANCE_SECONDS
    for seconds in (16, MAX_UTTERANCE_SECONDS + 1):
        s, r = make(scheduler=True, precompute=False)
        s.voice.vad.detector = SimpleNamespace(is_speech=lambda *_: True)
        start = clock()
        for i in range(seconds * 50):
            s.feed(Chunk(b"\x00\x04"*320, start+i*.02))
        if seconds == 16:
            assert s.voice.pending and not s.voice.active.discarded
        else:
            assert not s.voice.pending and s.voice.active.discarded
            assert any(row["status"] == "speech_too_long" for kind, row in r.logs if kind == "speech")


def test_reuse_socket_and_ignore_transient(sockets):
    async def run():
        s, r = make(scheduler=True, precompute=False)
        utterance(s, 2)
        assert s.voice.queue.empty() and s.ready.is_set()
        async with genai.Client(api_key="offline").aio as client, running(s):
            reader = asyncio.create_task(transcribe(s, client))
            try:
                for i, words in enumerate(("PageUp", "Scroll down."), 1):
                    utterance(s, 6)
                    await until(lambda: sockets and sum("activityEnd" in repr(x)
                                                        for x in sockets[0].sent) == i)
                    sockets[0].put({"serverContent": {"inputTranscription": {"text": words}}})
                    await until(lambda: len(r.rows) == i)
                assert [e[1] for e in r.events] == ["navigate", "scroll"]
                assert len(sockets) == 1
                hints = sockets[0].sent[0]["setup"]["inputAudioTranscription"]
                assert hints["language_codes"] == ["cmn-Hans-CN", "en-US"]
                terms = set(hints["custom_vocabulary"])
                assert {"OpenReview", "CVPR", "ICLR", "NeurIPS", "前进", "后退", "点击", "click"} <= terms
                assert {"2048", "向上", "向下", "向左", "向右", "up", "down", "left", "right"} <= terms
            finally:
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)
    asyncio.run(run())


@pytest.mark.parametrize("sound", ["um", "嗯", "hello", "everybody", "Stop."])
def test_pause_then_resume_or_stop(sound):
    async def run():
        s, r = make(scheduler=True, precompute=False)
        async def ignore(req, mark):
            r.requests.append(req)
            return Proposal("ignore", {})
        r.decide = ignore
        async with running(s):
            turn = begin(s, "Scroll down five steps")
            await until(lambda: r.events)
            p = sample(s)
            await asyncio.sleep(.12)
            assert len(r.events) == 1 and not s.ready.is_set()
            s.voice.partial(p, sound)
            stopped = sound == "Stop."
            if stopped:
                assert s.done.is_set() and turn.status == "stopped"
            s.voice.final(p, "Scroll down." if stopped else sound)
            await until(s.done.is_set)
            assert s.current is turn and s.ready.is_set()
            assert len(r.events) == (1 if stopped else 5)
            assert [q.fallback for q in r.requests] == (["unknown"] if sound == "everybody" else [])
    asyncio.run(run())


def test_complete_prefix_no_interim_input():
    async def run():
        messages = []
        s, r = make(scheduler=True, speech_event=lambda *a: messages.append(a))
        cache(s, "CVPR")
        async with running(s):
            s.voice.final(sample(s), "Click on")
            assert not s.current and not s.ready.is_set()
            p = sample(s)
            s.voice.partial(p, "CVP")
            assert not r.events
            s.voice.final(p, "CVPR.")
            await until(s.done.is_set)
            assert ("heard", "Click on CVPR.") in messages
            assert len(r.events) == 1 and "CVPR" not in repr(r.logs)
    asyncio.run(run())


def test_stalled_board_reobserved_and_blocked_move_not_replayed():
    async def run():
        s, r = make(scheduler=True, precompute=False)
        r.game_region = lambda _: (0, 0, 192, 120)
        r.read = lambda: frame()
        keys = iter(["down", "down", "right", None])
        replies = iter(["board_stalled", "verified"])

        async def predict(req, mark):
            r.requests.append(req)
            key = next(keys)
            return Proposal("arrow", {"key": key}) if key else Proposal("stop", {})

        async def verify(turn):
            return next(replies)

        r.decide, r.verify = predict, verify
        async with running(s):
            begin(s, "Play 2048")
            await until(s.done.is_set)
            assert [v[2]["key"] for v in r.events] == ["down", "right"]
            assert r.requests[1].history[-1][-2:] == ("arrow down", "board_stalled")
            assert r.requests[2].avoid == ("down",) and not r.requests[3].avoid
            assert len({q.frame.at for q in r.requests}) == 4 and s.current.status == "stopped"
    asyncio.run(run())
