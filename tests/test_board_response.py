"""Offline board latency regressions. Use synthetic hypotheses and a recording desktop."""
import asyncio
from unittest.mock import AsyncMock

import pytest
from google import genai

from openskidive import voice_race
from openskidive.audio import Chunk, SILENCE
from openskidive.local_speech import BOARD_CUES
from openskidive.metrics import clock
from openskidive.routing import Proposal
from openskidive.speech import board_directions
from openskidive.voice_race import LANES, REVIEW, Race
from test_board_latency import A, B, C, D, setup
from test_board_stream import finish, keys
from test_general_tasks import replay
from test_intent_plan import board, speak
from test_model_router import setup as router_setup, config
from test_providers import sockets
from test_scheduler import running, until


@pytest.mark.parametrize("zh,key", list(zip("上下左右", ("up", "down", "left", "right"))))
@pytest.mark.parametrize("phrase", ["向{}走", "向{}移一下", "向{}边", "往{}移动", "朝{}走一步"])
def test_scoped_direction_aliases(zh, key, phrase):
    text = phrase.format(zh)
    assert board_directions(text) == [key]
    for other in ("不要" + text, text + "两次", text + "然后点击", "解释" + text, text + "？别动"):
        assert not board_directions(other)


@pytest.mark.parametrize("pending", ["向左走", "向左移动", "向左移一下", "向左边", "向", "嗯", "像左"])
def test_two_finals_dispatch_and_finish_without_waiting_for_other_sockets(pending):
    # Reproduce the two finals + one streaming direction + one pending lane
    # shape. The original utterances are not saved in the run log.
    async def run():
        s, r, p, _ = setup()
        race = Race(s.voice, None, None)
        p.ended.set()
        stalled = set()
        ready = asyncio.Event()

        async def exchange(channel, lane, speech, frames, results):
            if lane in (B, C):
                results.put_nowait((lane, pending if lane == C else "左", False, None))
                stalled.add(lane)
                if len(stalled) == 2:
                    ready.set()
                await asyncio.Future()
            else:
                await ready.wait()
                results.put_nowait((lane, "向左" if lane == A else "往左", True, clock()))

        race.exchange = exchange
        async with running(s):
            p.endpoint = clock()
            await asyncio.wait_for(race.process(p), .25)
            await until(s.done.is_set)
            assert keys(r) == ["left"] and not r.requests
            assert not any(slot.job for slot in race.slots)
            assert [v["rule"] for k, v in r.logs if k == "asr_decision"] == ["board_agreement"]
    asyncio.run(run())


@pytest.mark.parametrize("local", [True, False])
def test_first_quiet_signal_is_enough_with_a_short_fragment(local):
    async def run():
        s, r, p, b = setup()
        p.acoustic = b.quiet_at = clock() - .080
        async with running(s):
            b.update(C, "嗯", False, None)
            b.update(A, "向左走", False, None)
            assert not p.stream_units
            if local:
                race = Race(s.voice, None, None)
                race.local.recognize = AsyncMock(return_value=("向左", 924, 486))
                await race.keyword(b, b"", p.acoustic)
            else:
                b.update(B, "左", False, None)
            await until(lambda: s.phase == "board_wait")
            assert keys(r) == ["left"] and p.endpoint is None
            finish(s, p, "往左走")
            await until(s.done.is_set)
            assert keys(r) == ["left"] and not r.requests
    asyncio.run(run())


def test_new_local_phrase_only_confirms_a_matching_cloud_direction():
    async def run():
        s, r, p, b = setup()
        race = Race(s.voice, None, None)
        assert "向右走" in BOARD_CUES
        race.local.recognize = AsyncMock(return_value=("向右走", 999, 999))
        async with running(s):
            await race.keyword(b, b"", p.acoustic)
            assert not b.local_board and not p.stream_units
            b.update(A, "左", False, None)
            assert not p.stream_units
            b.update(A, "往右", False, None)
            await until(lambda: s.phase == "board_wait")
            finish(s, p, "向右")
            await until(s.done.is_set)
            assert keys(r) == ["right"]
    asyncio.run(run())


@pytest.mark.parametrize("other", ["向右", "向左两次", "向左然后向下", "向下滚动", "别按", "输入", "点击设置"])
def test_incompatible_evidence_blocks_board_quorum(other):
    _, r, p, b = setup()
    p.ended.set()
    p.endpoint = clock()
    b.update(C, other, False, None)
    b.update(A, "向左走", True, clock())
    b.update(D, "左", True, clock())
    assert b.policy.decide(b.snapshot()).action == "wait"
    assert not p.stream_units and not r.events


@pytest.mark.parametrize("reply,expected", [("向右走", ["right"]), ("向左", []), ("向右两次", []), ("停止", [])])
def test_one_stalled_direction_can_only_be_confirmed_by_matching_full_audio(monkeypatch, reply, expected):
    monkeypatch.setattr(voice_race, "STABLE_INTERIM", .035)
    monkeypatch.setattr(voice_race, "FINAL_WAIT", .24)

    async def run():
        s, r, p, _ = setup()
        p.ended.set()
        p.review_audio = [Chunk(SILENCE, p.last)]
        race = Race(s.voice, None, None)
        calls = []

        async def exchange(channel, lane, speech, frames, results):
            if lane is REVIEW:
                calls.append(lane)
                assert not r.events and await frames.get() == p.review_audio
                results.put_nowait((lane, reply, True, clock()))
            else:
                if lane is LANES[0]:
                    results.put_nowait((lane, "向右", False, None))
                await asyncio.Future()

        race.exchange = exchange
        async with running(s):
            p.endpoint = clock()
            await asyncio.wait_for(race.process(p), .8)
            if expected:
                await until(s.done.is_set)
            assert calls == [REVIEW]
            if reply == "停止":
                assert p.stopped
            assert keys(r) == expected and not r.requests
            assert not any(slot.job for slot in race.slots)
    asyncio.run(run())


def test_automatic_move_socket_is_prepared_while_opening_the_game():
    async def run():
        s, r = replay([Proposal("arrow", {"key": "left"}), Proposal("stop", {})])
        r.on_board = lambda w: w == 12 and board(r)
        snapshots = []
        r.prewarm_game = lambda: snapshots.append(list(r.events))
        async with running(s):
            await speak(s, "打开浏览器玩2048")
            assert snapshots == [[]]
            assert [event[1] for event in r.events] == ["open_site", "arrow"]
    asyncio.run(run())


def test_game_prewarm_uses_only_the_matching_sdk_profile(sockets):
    async def run():
        async with genai.Client(api_key="offline").aio as client:
            s, _ = router_setup(client=client)
            router = s.brain
            pool = router.backends["gemini"].pool
            try:
                router.prewarm_game()
                router.prewarm_game()
                await until(lambda: not pool.opening)
                assert len(sockets) == 1 and len(sockets[0].sent) == 1
                assert list(pool.idle) == [("propose", ("arrow", "stop"), True)]
            finally:
                await router.close()
    asyncio.run(run())
