"""Replay the vote patterns of Phase 3 turns 252, 387 and 515 with synthetic text.
No cloud, microphone, user window or real input.
"""
import asyncio
from types import SimpleNamespace

import pytest

from openskidive.metrics import clock
from openskidive.voice_race import Ballot, LANES, Race
from test_live_voice import sample
from test_scheduler import make

A, B, C, D = LANES
COMMAND = "帮我找三篇自然语言处理相关的论文"


def session(duration=3.118, age=0):
    s, r = make(scheduler=True, asr_lanes=4, timeout=10, precompute=False, phase3=True)
    submitted = []
    r.agents = SimpleNamespace(jobs={}, submit=submitted.append, cancel=lambda target: None)
    p = sample(s)
    p.endpoint = p.sent = clock() - age
    p.acoustic = p.last = p.endpoint - .6
    p.start = p.last - duration
    p.ended.set()
    return s, r, p, submitted


def test_live_vote_timing_patterns():
    # Keep the actual 3 s boundary. Missing responses in the log are replaced
    # by controlled late responses or permanently silent lanes.
    async def case(identifier, duration, clipped, finals, partials):
        s, r, p, submitted = session(duration)
        race = Race(s.voice, None, None)
        sent = clock()
        finished = set()

        async def cuts(ballot, inputs, results):
            for lane in clipped:
                ballot.cutoffs[lane] = p.acoustic - .1

        async def exchange(channel, lane, speech, frames, results):
            try:
                if lane in partials:
                    results.put_nowait((lane, partials[lane], False, None))
                if lane not in finals:
                    await asyncio.Future()
                delay = finals[lane]
                if delay is None:
                    results.put_nowait((lane, None, True, None))
                    return
                await asyncio.sleep(delay)
                results.put_nowait((lane, COMMAND, True, sent))
            finally:
                finished.add(lane)

        race.fanout, race.exchange = cuts, exchange
        await asyncio.wait_for(race.process(p), 7)
        elapsed = clock() - sent
        assert [x.goal for x in submitted] == [COMMAND], (identifier, r.logs)
        assert not r.events and not s.voice.pending and finished == set(LANES)
        assert sum(k=="asr_winner" for k,v in r.logs)==1
        assert not any(k=="asr_rejected" for k,v in r.logs)
        assert elapsed < max(d for d in finals.values() if d) + .55
        print(f"turn {identifier} accepted once in {elapsed:.3f}s")

    async def run():
        await asyncio.gather(
            case(252, 1.725, (A,), {A:1.75, B:3.60, C:None, D:2.35}, {}),
            case(387, 3.085, (A,B), {C:5.25, D:3.45}, {}),
            case(515, 3.118, (A,), {A:1.42, B:2.404, D:1.43}, {C:"帮我找三篇自然语言"}),
        )
    asyncio.run(run())


@pytest.mark.parametrize("duration", [2, 6])
def test_timeout_at_eight_seconds_without_final_text(duration):
    async def run():
        s,r,p,submitted = session(duration, age=7.85)
        race = Race(s.voice, None, None)
        async def stalled(channel, lane, speech, frames, results):
            results.put_nowait((lane, COMMAND, False, None))
            await asyncio.Future()
        race.exchange = stalled
        await asyncio.wait_for(race.process(p), 1)
        assert 7.99 <= clock()-p.endpoint < 8.6
        assert not submitted and not r.events
        assert [v["status"] for k,v in r.logs if k=="speech"] == ["asr_timeout"]
    asyncio.run(run())


@pytest.mark.parametrize("pair", [(A,B), (B,D), (C,D)])
@pytest.mark.parametrize("partial", ["", COMMAND, "帮我找三篇"])
def test_two_full_finals_are_enough_even_at_deadline(pair, partial):
    s, r, p, _ = session()
    ballot = Ballot(s.voice, p, LANES)
    for lane in LANES:
        ballot.update(lane, COMMAND if lane in pair else partial, lane in pair, clock())
    for expired in (False, True):
        assert ballot.choose(expired=expired) in pair


@pytest.mark.parametrize("late", ["不要找了", "帮我找两篇自然语言处理相关的论文", COMMAND+"然后打开第一篇",
                                   "打开记事本", "帮我查一下密码"])
def test_partial_correction_or_changed_operand_is_not_a_silent_lane(late):
    s,r,p,submitted = session()
    ballot = Ballot(s.voice, p, LANES)
    ballot.update(A, COMMAND, True, clock())
    ballot.update(B, COMMAND, True, clock())
    ballot.update(C, late, False, None)
    assert ballot.choose() is None
    assert ballot.choose(expired=True) is False
    assert not submitted and not r.events


def test_already_queued_correction_is_considered_before_commit():
    async def run():
        s,r,p,submitted = session()
        race = Race(s.voice, None, None)
        async def exchange(channel, lane, speech, frames, results):
            results.put_nowait((lane, "不要找了" if lane is C else COMMAND, True, clock()))
        race.exchange = exchange
        await asyncio.wait_for(race.process(p), 1)
        assert not submitted and not r.events
        assert any(k=="asr_decision" and row["reason"]=="correction" for k,row in r.logs)
    asyncio.run(run())


def test_clipped_interim_and_pre_endpoint_are_not_votes():
    s,r,p,_ = session()
    ballot = Ballot(s.voice, p, LANES)
    p.ended.clear()
    ballot.update(A, COMMAND, True, clock())
    ballot.update(B, COMMAND, True, clock())
    assert ballot.choose() is None
    ballot.cutoffs[A] = p.acoustic - .1
    ballot.update(D, COMMAND, False, None)
    p.ended.set()
    assert ballot.choose() is None
    assert ballot.choose(expired=True) is False
