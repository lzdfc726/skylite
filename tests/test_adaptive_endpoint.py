"""Short-utterance tests use the real scheduler and a recording device only."""
import asyncio
from types import SimpleNamespace

import pytest

from openskidive.audio import Chunk, MS, SILENCE
from openskidive.metrics import clock
from openskidive.voice_race import Ballot, LANES, Race, STABLE_INTERIM
from test_scheduler import make, running, until

A, B, C, D = LANES
LOUD = b"\x08\x03"*320


def desktop():
    ctrl, rig = make(scheduler=True, asr_lanes=4, precompute=False, phase3=True, timeout=10)
    ctrl.voice.vad.detector = SimpleNamespace(is_speech=lambda pcm, rate: pcm != SILENCE)
    now = clock()-1.

    def push(n, pcm=SILENCE):
        nonlocal now
        for _ in range(n):
            now += MS/1000
            ctrl.feed(Chunk(pcm, now))

    push(15, LOUD)
    s = ctrl.voice.queue.get_nowait()
    return ctrl, rig, s, Ballot(ctrl.voice, s, LANES), push


@pytest.mark.parametrize("one,two,ms", [
    ("下一页", "向下翻一页", 200), ("向上翻页", "往上翻一页", 200),
    ("向下滚动一格", "向下滚动一格", 200), ("点击工具栏", "点击工具栏", 240),
    ("打开计算器", "打开计算器", 320), ("切换到 Chrome", "切换到 Chrome", 320),
    ("点击保存", "点击保存", 600), ("打开Word", "打开Word", 600),
    ("下一页", "上一页", 600), ("向下滚动两格", "向下滚动一格", 600),
    ("下一页然后", "下一页然后", 600), ("点击删除", "点击删除", 600),
    ("创建一份日报", "创建一份日报", 600), ("输入会议号 1234", "输入会议号 1234", 600),
    ("打开浏览器然后切换到OpenReview", "打开浏览器然后切换到OpenReview", 600),
])
def test_actual_silence_boundary(one, two, ms):
    ctrl, rig, s, b, push = desktop()
    b.update(A, one, True, clock())
    assert not s.short_endpoint
    b.update(C, two, True, clock())
    assert ctrl.voice.vad.silence*MS == ms
    push(ms//MS-1)
    assert not s.ended.is_set()
    push(1)
    assert s.ended.is_set() and not rig.events


def test_cross_family_stability_only_changes_silence_and_a_continuation_revokes_it():
    ctrl, rig, s, b, push = desktop()
    for lane in (A, C):
        b.update(lane, "下一页", False, None)
        b.changed_at[lane] -= STABLE_INTERIM + 1
    b.shorten()
    assert not s.short_endpoint
    b.update(D, "向下翻一页", False, None)
    assert not s.short_endpoint
    b.changed_at[D] -= STABLE_INTERIM + 1
    b.shorten()
    assert s.short_endpoint and b.choose() is None
    push(7)
    push(2, LOUD)
    b.shorten()
    assert not s.short_endpoint and ctrl.voice.vad.silence*MS == 600
    b.update(C, "不对改成上一页", False, None)
    push(12)
    assert not s.ended.is_set() and not rig.events


@pytest.mark.parametrize("interim", ["上一页", "下一页然后", "不要翻页", "输入 abc"])
def test_late_revision_takes_back_early_boundary(interim):
    ctrl, rig, s, b, push = desktop()
    for lane in (A, B):
        b.update(lane, "向下翻页", True, clock())
    assert s.short_endpoint
    b.update(D, interim, False, None)
    push(12)
    assert not s.short_endpoint and not s.ended.is_set() and not rig.events


def test_short_wait_only_for_unambiguous_short_commands():
    _, _, s, b, _ = desktop()
    b.update(A, "下一页", True, clock())
    assert b.short_ms(deadline=True)
    s.start -= 4
    assert not b.short_ms(deadline=True)
    s.start += 4
    b.update(B, "下一页然后打开计算器", False, None)
    assert not b.short_ms(deadline=True)


def test_stuck_detector_on_zero_frames_cannot_extend_the_tail_indefinitely():
    ctrl, rig, s, b, push = desktop()
    ctrl.voice.vad.detector = SimpleNamespace(is_speech=lambda *_: True)
    push(10)
    push(1, LOUD)
    push(42)
    assert not s.ended.is_set()
    push(1)
    assert s.ended.is_set()
    push(25)
    assert ctrl.voice.active is None and not rig.events


def test_partial_prefix_can_limit_post_endpoint_timeout_but_not_end_speech():
    ctrl, _, s, b, _ = desktop()
    b.update(A, "向下", False, None)
    b.update(D, "向下翻一页", True, clock())
    assert b.short_ms(deadline=True) == 200
    assert b.short_ms() == 0 and not s.short_endpoint
    b.update(C, "向下翻一页然后打开计算器", False, None)
    assert not b.short_ms(deadline=True)


@pytest.mark.parametrize("partial,allowed", [
    ("向下", True), ("向下翻", True), ("向上", False), ("向下翻两页", False),
    ("向下翻一页然后", False), ("不要翻页", False), ("输入向下", False),
])
def test_stalled_prefix_requires_two_long_navigation_finals(partial, allowed):
    _, rig, s, b, _ = desktop()
    b.update(A, partial, False, None)
    b.update(C, "向下翻一页", True, clock())
    s.ended.set()
    assert b.choose() is None
    b.update(D, "向下翻一页", True, clock())
    decision = b.policy.decide(b.snapshot())
    assert (decision.rule == "navigation_full_prefix") == allowed
    if allowed:
        assert decision.action == "accept" and decision.lane in ("C", "D")
    else:
        assert decision.action != "accept"
    assert not rig.events


def test_short_lanes_cannot_overrule_long_incomplete_evidence():
    _, _, s, b, _ = desktop()
    b.update(D, "向下", False, None)
    for lane in (A, B, C):
        b.update(lane, "向下翻一页", True, clock())
    s.ended.set()
    assert b.choose() is None


@pytest.mark.parametrize("lane,quick,ended,padded", [
    (A, False, False, True), (B, False, False, True),
    (C, False, False, False), (D, False, False, False),
    (A, True, False, False), (B, False, True, False),
])
def test_end_padding_is_confined_to_early_streams(lane, quick, ended, padded):
    async def run():
        ctrl, rig, s, b, _ = desktop()
        s.quick = quick
        if ended:
            s.ended.set()
        race = Race(ctrl.voice, None, None)
        ch = race.lease(lane)
        sent = []

        async def send(**kwargs):
            sent.append(kwargs)

        async def receive():
            final = SimpleNamespace(text="下一页", finished=True)
            content = SimpleNamespace(input_transcription=final, interim_input_transcription=None)
            yield SimpleNamespace(go_away=False, server_content=content)

        ch.last_use = clock()
        ch.session = SimpleNamespace(send_realtime_input=send, receive=receive)
        actual = s.acoustic
        frames, results = asyncio.Queue(), asyncio.Queue()
        frames.put_nowait([Chunk(LOUD, actual)])
        frames.put_nowait(None)
        await race.exchange(ch, lane, s, frames, results)
        assert results.get_nowait()[:3] == (lane, "下一页", True)
        assert [x["audio"].data for x in sent if "audio" in x] == (
            [LOUD, SILENCE*16] if padded else [LOUD])
        assert s.acoustic == actual and not rig.events
    asyncio.run(run())


def test_rejoin_replaces_old_socket_and_stale_stop_cannot_steal_a_turn():
    async def run():
        ctrl, rig, s, _, push = desktop()
        race = Race(ctrl.voice, None, None)
        race.local = SimpleNamespace(idle=False)
        for ch in race.slots:
            ch.session, ch.last_use = object(), clock()
        seen, pending = [], []

        async def exchange(ch, lane, speech, frames, results):
            chunks = []
            while (batch := await frames.get()) is not None:
                chunks.extend(batch)
            seen.append((lane.name, chunks))
            if lane is A or lane is B:
                pending.append((lane, results))
                await asyncio.Future()
            results.put_nowait((lane, "下一页", True, clock()))

        race.exchange = exchange
        async with running(ctrl):
            task = asyncio.create_task(race.process(s))
            push(13)  # word-internal gap
            await asyncio.sleep(.01)
            assert not seen
            push(35, LOUD)
            push(12)
            await until(lambda: len(pending) == 2)
            push(5, LOUD)
            push(5)
            await until(lambda: sum(k == "asr_rejoin" for k, _ in rig.logs) == 2)
            for lane, results in pending:
                results.put_nowait((lane, "停止", True, clock()))
            push(30)
            await asyncio.wait_for(task, 1)
            await until(lambda: bool(rig.events))
            assert not s.stopped and len(rig.events) == 1
            assert rig.events[0][2]["key"] == "page_down"
            for lane in ("A", "B"):
                old, new = [frames for name, frames in seen if name == lane]
                assert sum(f.pcm == LOUD for f in new) > sum(f.pcm == LOUD for f in old)
                assert all(x.end < y.end for x, y in zip(new, new[1:]))
            assert all(not ch.job for ch in race.slots)
    asyncio.run(run())
