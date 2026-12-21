"""Offline Gemini SDK, synthetic VAD and a recording desktop."""
import asyncio
from contextlib import asynccontextmanager

import pytest
from google import genai
from google.genai import live as sdk

from openskidive import live_asr
from openskidive.metrics import clock
from openskidive.providers import transcribe
from test_live_voice import utterance
from test_providers import sockets
from test_scheduler import begin, cache, make, running, until


@asynccontextmanager
async def listening(**options):
    s, r = make(scheduler=True, precompute=False, **options)
    async with genai.Client(api_key="offline").aio as client, running(s):
        job = asyncio.create_task(transcribe(s, client))
        try:
            yield s, r
            assert not job.done()
        finally:
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)
            if not job.cancelled():
                job.result()


def sent(wires, index, count=1):
    return len(wires) > index and sum("activityEnd" in repr(v)
                                     for v in wires[index].sent) == count


def answer(wire, text, *, interim=False):
    key = "interimInputTranscription" if interim else "inputTranscription"
    wire.put({"serverContent": {key: {"text": text}}})


def outcomes(r):
    return [v["status"] for kind, v in r.logs if kind == "speech"]


def keys(r):
    return [e[2].get("key") for e in r.events]


def test_warm_primary_and_spare_without_duplicating_audio(sockets, monkeypatch):
    monkeypatch.setattr(live_asr, "SPARE_DELAY", .01)

    async def run():
        async with listening() as (s, r):
            await until(lambda: sockets and sockets[0].sent)
            assert len(sockets) == 1 and list(sockets[0].sent[0]) == ["setup"]
            utterance(s, 6)
            await until(lambda: sent(sockets, 0) and len(sockets) == 2 and sockets[1].sent)
            assert len(sockets[1].sent) == 1 and "setup" in sockets[1].sent[0]
            answer(sockets[0], "Page down.")
            await until(lambda: r.rows)
            utterance(s, 6)
            await until(lambda: sent(sockets, 0, 2))
            answer(sockets[0], "上一页")
            await until(lambda: len(r.rows) == 2)
            assert keys(r) == ["page_down", "page_up"]
            assert len(sockets) == 2 and len(sockets[1].sent) == 1
    asyncio.run(run())


def test_slow_first_cannot_block_or_overwrite_faster_command(sockets):
    async def run():
        async with listening() as (s, r):
            utterance(s, 6)
            await until(lambda: sent(sockets, 0))
            old, = s.voice.pending
            utterance(s, 8)
            await until(lambda: sent(sockets, 1))
            answer(sockets[0], "Go back", interim=True)
            answer(sockets[1], "下一页")
            await until(lambda: r.rows)
            assert old.discarded and old.first_partial is None
            answer(sockets[0], "Page up")
            utterance(s, 6)
            await until(lambda: sent(sockets, 1, 2))
            answer(sockets[1], "Page up")
            await until(lambda: len(r.rows) == 2)
            assert keys(r) == ["page_down", "page_up"]
            assert outcomes(r) == ["superseded", "accepted", "accepted"]
            data = [v for k, v in r.logs if k == "speech"]
            assert [v["asr_channel"] for v in data] == [0, 1, 1]
            assert all(v["asr_queue_ms"] < 500 and "start_to_first_send_ms" in v for v in data)
    asyncio.run(run())


@pytest.mark.parametrize("word", ["Stop.", "停止"])
def test_stop_preempts_a_hung_final_and_a_paused_scroll(sockets, word):
    async def run():
        async with listening() as (s, r):
            turn = begin(s, "Scroll down twenty steps")
            await until(lambda: r.events)
            utterance(s, 6)
            assert not s.ready.is_set()
            count = len(r.events)
            await until(lambda: sent(sockets, 0))
            utterance(s, 7)
            await until(lambda: sent(sockets, 1))
            answer(sockets[1], word, interim=True)
            await until(lambda: not s.voice.pending)
            answer(sockets[0], "Page down")
            answer(sockets[1], "Page up")
            await asyncio.sleep(.10)
            assert turn.status == "stopped" and s.ready.is_set()
            assert len(r.events) == count
            assert outcomes(r) == ["superseded", "stopped"]
            assert not any(k == "asr_error" for k, _ in r.logs)
    asyncio.run(run())


@pytest.mark.parametrize("stage", ["connect", "final"])
def test_timeout_includes_setup_and_recovers(sockets, monkeypatch, stage):
    monkeypatch.setattr(live_asr, "FINAL_WAIT", .08)
    original = sdk.ws_connect
    entered = []

    @asynccontextmanager
    async def connect(*args, **kwargs):
        entered.append(1)
        if len(entered) == 1 and stage == "connect":
            await asyncio.Event().wait()
        async with original(*args, **kwargs) as wire:
            yield wire

    monkeypatch.setattr(sdk, "ws_connect", connect)

    async def run():
        async with listening() as (s, r):
            utterance(s, 6)
            await until(lambda: outcomes(r))
            assert outcomes(r) == ["asr_timeout"]
            assert [v["stage"] for k, v in r.logs if k == "asr_error"] == [stage]
            assert not r.events and s.ready.is_set()
            monkeypatch.setattr(live_asr, "FINAL_WAIT", 1.)
            utterance(s, 6)
            await until(lambda: sent(sockets, 0 if stage == "connect" else 1))
            answer(sockets[-1], "Page up")
            await until(lambda: r.rows)
            assert keys(r) == ["page_up"]
    asyncio.run(run())


def test_old_timeout_does_not_cancel_new_turn(sockets, monkeypatch):
    monkeypatch.setattr(live_asr, "FINAL_WAIT", .12)

    async def run():
        async with listening() as (s, r):
            utterance(s, 6)
            await until(lambda: sent(sockets, 0))
            await asyncio.sleep(.03)
            monkeypatch.setattr(live_asr, "FINAL_WAIT", 1.)
            utterance(s, 8)
            await until(lambda: sent(sockets, 1))
            await until(lambda: outcomes(r))
            assert outcomes(r) == ["superseded"] and not s.ready.is_set()
            answer(sockets[1], "Page down")
            await until(lambda: r.events)
            assert keys(r) == ["page_down"] and s.ready.is_set()
    asyncio.run(run())


def test_third_utterance_replaces_oldest_instead_of_waiting(sockets):
    async def run():
        async with listening() as (s, r):
            for i in range(3):
                utterance(s, 6)
                await until(lambda: sent(sockets, i))
            assert len(s.voice.pending) == 2 and outcomes(r) == ["superseded"]
            answer(sockets[2], "Page up")
            await until(lambda: r.events)
            assert keys(r) == ["page_up"]
            assert outcomes(r) == ["superseded", "superseded", "accepted"]
            assert not s.voice.pending
    asyncio.run(run())


def test_split_click_target_can_arrive_before_prefix(sockets):
    async def run():
        async with listening() as (s, r):
            cache(s, "CVPR")
            utterance(s, 6)
            await until(lambda: sent(sockets, 0))
            utterance(s, 6)
            await until(lambda: sent(sockets, 1))
            answer(sockets[1], "CVPR.")
            await asyncio.sleep(.02)
            assert not r.events
            answer(sockets[0], "Click on")
            await until(lambda: r.events)
            assert outcomes(r) == ["prefix", "accepted"]
            assert [e[1] for e in r.events] == ["click"]
    asyncio.run(run())


def test_filler_cannot_discard_real_speech(sockets):
    async def run():
        async with listening() as (s, r):
            utterance(s, 6)
            await until(lambda: sent(sockets, 0))
            utterance(s, 6)
            await until(lambda: sent(sockets, 1))
            answer(sockets[1], "嗯")
            await until(lambda: outcomes(r))
            assert not s.ready.is_set()
            answer(sockets[0], "下一页")
            await until(lambda: r.events)
            assert keys(r) == ["page_down"]
            assert outcomes(r) == ["noise", "accepted"]
    asyncio.run(run())


def test_overlapping_2048_directions_do_not_replay_a_late_tail(sockets):
    async def run():
        async with listening() as (s, r):
            r.on_board = lambda _: True
            utterance(s, 6)
            await until(lambda: sent(sockets, 0))
            old, = s.voice.pending
            old.last = clock() - .5
            answer(sockets[0], "向左", interim=True)
            await until(lambda: keys(r) == ["left"])
            utterance(s, 6)
            await until(lambda: sent(sockets, 1))
            answer(sockets[1], "向右")
            await until(lambda: len(r.events) >= 2)
            answer(sockets[0], "向左，向上")
            await asyncio.sleep(.05)
            assert keys(r) == ["left", "right"]
            assert not s.voice.pending and s.ready.is_set()
    asyncio.run(run())


def test_previous_final_before_new_stop_cannot_dispatch(sockets):
    async def run():
        async with listening() as (s, r):
            utterance(s, 6)
            await until(lambda: sent(sockets, 0))
            utterance(s, 6)
            await until(lambda: sent(sockets, 1))
            answer(sockets[0], "Page down.")
            await until(lambda: outcomes(r))
            await asyncio.sleep(.06)
            assert not r.events and not s.ready.is_set()
            answer(sockets[1], "Stop.")
            await until(lambda: not s.voice.pending)
            await asyncio.sleep(.04)
            assert not r.events and s.ready.is_set() and outcomes(r)[-1] == "stopped"
    asyncio.run(run())


def test_preheated_handshake_can_time_out_without_killing_reader(sockets, monkeypatch):
    first = asyncio.Event()
    original = sdk.ws_connect

    @asynccontextmanager
    async def connect(*args, **kwargs):
        if not first.is_set():
            first.set()
            await asyncio.Event().wait()
        async with original(*args, **kwargs) as wire:
            yield wire

    monkeypatch.setattr(sdk, "ws_connect", connect)
    monkeypatch.setattr(live_asr, "FINAL_WAIT", .08)

    async def run():
        async with listening() as (s, r):
            await until(first.is_set)
            utterance(s, 6)
            await until(lambda: outcomes(r))
            assert outcomes(r) == ["asr_timeout"]
            monkeypatch.setattr(live_asr, "FINAL_WAIT", 1.)
            utterance(s, 6)
            await until(lambda: sent(sockets, 0))
            answer(sockets[0], "Page up")
            await until(lambda: r.events)
            assert keys(r) == ["page_up"]
    asyncio.run(run())


def test_retry_dropped_socket_once_without_duplicate_input(sockets):
    async def run():
        async with listening() as (s, r):
            utterance(s, 6)
            await until(lambda: sent(sockets, 0))
            sockets[0].put({"goAway": {}})
            await until(lambda: sent(sockets, 1))
            answer(sockets[1], "Page down")
            await until(lambda: r.events)
            assert [v for v in sockets[0].sent if "audio" in str(v)] == [
                v for v in sockets[1].sent if "audio" in str(v)]
            assert keys(r) == ["page_down"]
            assert len([k for k, _ in r.logs if k == "asr_retry"]) == 1
    asyncio.run(run())


def test_loss_after_first_key_does_not_repeat_input(sockets):
    async def run():
        async with listening() as (s, r):
            r.on_board = lambda _: True
            utterance(s, 6)
            await until(lambda: sent(sockets, 0))
            old, = s.voice.pending
            old.last = clock() - .5
            answer(sockets[0], "向左", interim=True)
            await until(lambda: keys(r) == ["left"])
            sockets[0].put({"goAway": {}})
            await until(lambda: not s.voice.pending)
            assert outcomes(r) == ["asr_error"] and keys(r) == ["left"]
            assert not any(k == "asr_retry" for k, _ in r.logs)
    asyncio.run(run())
