"""Replay whole ballots at the speech/scheduler boundary. All desktop inputs are recorded."""
import asyncio

import pytest

from openskidive.asr_decision import Policy
from openskidive.metrics import clock
from openskidive.voice_race import Ballot, LANES, REVIEW, Race
from test_board_stream import board, keys
from test_command_consensus import ballot_for
from test_scheduler import running, until


def test_stability_can_resolve_a_tie_without_creating_a_new_transcript():
    s, _, b = ballot_for()
    for lane in LANES:
        b.update(lane, "Click File" if lane.name in "AD" else "Click Help", False, None)
    for lane in LANES:
        b.update(lane, "点击 File。" if lane.name in "AD" else "点击 Edit", True, clock())
    b.speech.ended.set()
    decision = b.policy.decide(b.snapshot())
    assert decision.reason == "weighted"
    assert b.finals[b.choose()][0] == "点击 File。"
    assert not b.review_candidates()
    s.args.asr_lanes = 4
    custom = Race(s.voice, None, None, policy=Policy(tie_margin=.5, select_conflicts=False))
    assert custom.policy.decide(b.snapshot()).action == "review"


@pytest.mark.parametrize("names", [
    ("搜索机器学习论文", "搜索机器学习论文", "搜索机器学习论文", "搜索机器人论文"),
    ("点击 File", "点击 File", "点击 File", "点击 Edit"),
])
def test_three_to_one_safe_original_is_accepted(names):
    _, _, ballot = ballot_for(*names)
    ballot.speech.ended.set()
    assert ballot.finals[ballot.choose()][0] == names[0]


def test_board_sound_is_not_a_global_alias():
    s, _, p = board()
    b = Ballot(s.voice, p, LANES)
    for lane in LANES:
        b.update(lane, "向左" if lane.name != "D" else "像左", True, clock())
    p.ended.set()
    assert b.policy.decide(b.snapshot()).rule != "board_choice"
    p.quick = True
    assert b.policy.decide(b.snapshot()).rule == "board_choice"
    assert b.choose() in LANES[:3]


@pytest.mark.parametrize("texts,expected", [
    (("向右", "向左", "左", "打开计算器"), ["left"]),
    (("右", "左下", "左", "向左"), ["left"]),
    (("左", "右", "左", "右"), ["right"]),
    (("左", "右", "上", "下"), ["down"]),
    (("右", "左下", "上", "向左向下"), ["left", "down"]),
    (("下", "按一下左方向键", "左", "右"), ["left"]),
    (("右", "向左两次", "向左两次", "上"), ["left", "left"]),
    (("像左", "像右", "上", "其他"), ["up"]),
])
def test_game_conflicts_pick_one_complete_original_without_review(texts, expected):
    async def run():
        s, r, p = board()
        s.args.asr_lanes = 4
        p.quick = True
        p.ended.set()
        p.sent = p.endpoint = clock()
        race = Race(s.voice, None, None)

        async def exchange(channel, lane, speech, frames, results):
            assert lane is not REVIEW
            results.put_nowait((lane, texts[LANES.index(lane)], True, clock()))

        race.exchange = exchange
        async with running(s):
            await asyncio.wait_for(race.process(p), 1)
            await until(s.done.is_set)
            assert keys(r) == expected
            assert not r.requests and not s.voice.pending
            assert not any(k in ("asr_review", "asr_clarify", "asr_rejected") for k, _ in r.logs)
            assert [v["rule"] for k, v in r.logs if k == "asr_decision"] == ["board_choice"]
    asyncio.run(run())


@pytest.mark.parametrize("texts,outcome", [
    (("向左", "向左", "向左", "像左"), "accept"),
    (("向左", "向右", "向左", "向右"), "settle"),
    (("向左", "向左", "向左", "不要向左"), "settle"),
    (("向右", "向右", "向右", "向左"), "settle"),
])
def test_late_disagreement_never_replays_or_erases_an_acknowledged_key(texts, outcome):
    async def run():
        s, r, p = board()
        p.quick = True
        s.args.asr_lanes = 4
        async with running(s):
            s.stream_update(p, ["left"], final=False)
            await until(lambda: s.phase == "board_wait")
            assert s.current.status == "verified" and keys(r) == ["left"]
            p.ended.set()
            p.sent = p.endpoint = clock()
            race = Race(s.voice, None, None)

            async def exchange(channel, lane, speech, frames, results):
                assert lane is not REVIEW
                results.put_nowait((lane, texts[LANES.index(lane)], True, clock()))

            race.exchange = exchange
            await asyncio.wait_for(race.process(p), 1)
            await until(s.done.is_set)
            assert keys(r) == ["left"] and len(r.rows) == 1
            assert r.rows[0]["status"] == "verified" and not s.voice.pending
            assert [v["outcome"] for k, v in r.logs if k == "asr_decision"] == [outcome]
            assert not any(k == "asr_rejected" for k, _ in r.logs)
    asyncio.run(run())


def test_conflict_while_key_is_being_verified_keeps_one_outstanding_action():
    async def run():
        s, r, p = board()
        p.quick = True
        s.args.asr_lanes = 4
        release = asyncio.Event()

        async def verify(turn):
            await release.wait()
            return "verified"

        async def exchange(channel, lane, speech, frames, results):
            results.put_nowait((lane, "上" if lane.name in "AB" else "右", True, clock()))

        r.verify = verify
        async with running(s):
            s.stream_update(p, ["left"], final=False)
            await until(lambda: keys(r) == ["left"])
            p.ended.set()
            p.sent = p.endpoint = clock()
            race = Race(s.voice, None, None)
            race.exchange = exchange
            await asyncio.wait_for(race.process(p), 1)
            assert not s.done.is_set() and not s.voice.pending
            assert [v["rule"] for k, v in r.logs if k == "asr_decision"] == ["board_committed"]
            assert not any(k == "asr_clarify" for k, _ in r.logs)
            release.set()
            await until(s.done.is_set)
            assert s.current.status == "verified" and keys(r) == ["left"]
    asyncio.run(run())
