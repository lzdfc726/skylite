"""Audio clock, admission control and model isolation. No microphone or desktop."""
import asyncio
import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from google import genai

from openskidive import launcher, providers
from openskidive.__main__ import options
from openskidive.audio import Chunk, SILENCE, InputBarrier
from openskidive.metrics import clock
from openskidive.model_router import DecisionRouter
from openskidive.voice_race import Ballot, FAST_MODEL, LANES, LocalSpeech, Race, signature
from test_board_stream import board, keys
from test_live_voice import sample
from test_providers import sockets
from test_scheduler import make, running, until
from test_web_stream import browser, utterance

A, B, C, D = LANES


def test_studio_and_manual_cli_are_distinct():
    studio = options(launcher.flags())
    assert studio.asr_lanes == 4 and studio.transcribe_model == FAST_MODEL
    assert options(["run", "--scheduler"]).asr_lanes == 1
    assert options(["run", "--scheduler", "--asr-lanes", "2"]).asr_lanes == 2
    for extra in ([], ["--scheduler", "--early-move"], ["--scheduler", "--transcribe-model", "other"]):
        with pytest.raises(SystemExit):
            options(["run", "--asr-lanes", "4", *extra])


def test_fast_veto_does_not_depend_on_the_loop_or_release_a_newer_onset():
    async def run():
        gate = InputBarrier()
        gate.detector = SimpleNamespace(is_speech=lambda pcm, _: any(pcm))
        gate.set()
        pcm = b"\x80\x04"*160
        gate.inspect(pcm, .01)
        assert gate.is_set()
        gate.inspect(pcm, .02)
        assert not gate.is_set()
        waiter = asyncio.create_task(gate.wait())
        await asyncio.sleep(.005)
        assert not waiter.done()
        for i in range(10):
            gate.inspect(bytes(320), .03 + i*.01)
        gate.inspect(pcm, .13)
        gate.inspect(pcm, .14)
        gate.consumed(.12, True)
        assert not gate.is_set()
        gate.consumed(.28, False)
        await asyncio.wait_for(waiter, .1)
        gate.clear()
        gate.consumed(.4, False)
        assert not gate.is_set()
    asyncio.run(run())


def test_stop_preempts_a_preview_and_later_finals():
    s, r, p = board()
    p.quick = True
    b = Ballot(s.voice, p, LANES)
    b.update(A, "向右", False, None)
    assert not r.events
    b.update(D, "stop!", False, None)
    b.update(B, "向右", True, clock())
    assert p.stopped and p.discarded and not r.events and not s.voice.pending


@pytest.mark.parametrize("local", [True, False])
def test_two_sources_dispatch_once_before_global_end(local):
    async def run():
        s, r, p = board()
        p.quick = True
        b = Ballot(s.voice, p, LANES)
        p.acoustic = b.quiet_at = clock()
        async with running(s):
            b.update(A, "向左", False, None)
            assert not r.events and not p.stream_units
            if local:
                b.local = (p.acoustic, ("left",))
                b.fast_path()
            else:
                b.update(B, "left.", False, None)
            await until(lambda: keys(r) == ["left"])
            assert p.endpoint is None
            for lane in LANES:
                b.update(lane, "向左。", True, clock())
            assert b.choose() is None
            p.endpoint = p.sent = clock()
            p.ended.set()
            s.voice.final(p, b.finals[b.choose()][0])
            await until(s.done.is_set)
            assert keys(r) == ["left"]
    asyncio.run(run())


@pytest.mark.parametrize("finals", ["CD", "ABC", "ACD", "BCD"])
@pytest.mark.parametrize("text", ["下一页", "点击 File"])
@pytest.mark.parametrize("partial", [False, True])
def test_slow_lanes_do_not_discard_matching_finals(finals, text, partial):
    s, r = make(scheduler=True, asr_lanes=4)
    p = sample(s)
    ballot = Ballot(s.voice, p, LANES)
    for lane in LANES:
        if lane.name in finals:
            ballot.update(lane, text, True, clock())
        elif partial:
            ballot.update(lane, text, False, None)
    assert ballot.choose() is None
    p.ended.set()
    # Two long, identical click finals can already pass _ready when every
    # remaining channel is silent. A nonempty interim still needs the deadline.
    wait_for_deadline = len(finals) == 2 and text == "点击 File" and partial
    if wait_for_deadline:
        assert ballot.choose() is None
    result = ballot.policy.decide(ballot.snapshot(expired=wait_for_deadline))
    assert result.action == "accept" and result.lane in finals
    if len(finals) == 2:
        if text == "下一页":
            assert result.rule == "navigation_finals"
        else:
            assert result.rule == ("deadline_agreement" if partial else "")
            assert result.reason == "agreement"
    else:
        assert result.rule == "three_finals"
    assert result.ranking[0].votes == len(finals)
    assert not r.events


@pytest.mark.parametrize("text,partial", [
    ("下一页", "不要翻页"), ("下一页", "上一页"), ("下一页", "下一页然后"),
    ("点击设置", "点击设置然后切换账户"), ("点击保存", ""), ("保存", ""),
    ("输入会议号 001234", ""), ("输入 abc", ""), ("关闭计算器", ""),
    ("创建一份日报", ""), ("搜索我的密码", ""),
])
def test_slow_lane_cannot_bypass_a_correction_or_protected_operand(text, partial):
    s, r = make(scheduler=True, asr_lanes=4)
    p = sample(s)
    ballot = Ballot(s.voice, p, LANES)
    for lane in (A, B, C):
        ballot.update(lane, text, True, clock())
    if partial:
        ballot.update(D, partial, False, None)
    p.ended.set()
    assert ballot.choose() is None
    assert ballot.choose(expired=True) is False
    assert not r.events


@pytest.mark.parametrize("count,timeout", [(2, 1), (2, 10), (3, 10)])
def test_real_arbiter_releases_slow_sockets_and_dispatches_once(count, timeout):
    async def run():
        s, r = make(scheduler=True, asr_lanes=4, precompute=False, timeout=timeout)
        p = sample(s)
        p.ended.set()
        p.endpoint = clock()
        race = Race(s.voice, None, None)
        slow = set()
        async def exchange(channel, lane, speech, frames, results):
            if lane in LANES[:count]:
                results.put_nowait((lane, "向下滚动一格", True, clock()))
            else:
                results.put_nowait((lane, "向下滚动一格", False, None))
                try:
                    await asyncio.Event().wait()
                finally:
                    slow.add(lane)
        race.exchange = exchange
        # Do not backdate the endpoint. Two matching scroll finals must
        # complete before either the short or the default deadline.
        async with running(s):
            await asyncio.wait_for(race.process(p), .6)
            await until(lambda: s.current is not None and s.done.is_set())
            assert slow == set(LANES[count:])
            assert [v[1] for v in r.events] == ["scroll"] and not r.requests
            assert not any(ch.job for ch in race.slots)
            decision, = [v for k, v in r.logs if k == "asr_decision"]
            assert decision["rule"] == ("navigation_finals" if count == 2 else "three_finals")
    asyncio.run(run())


def test_queued_stop_overrides_three_finals():
    async def run():
        s, r = make(scheduler=True, asr_lanes=4, precompute=False)
        p = sample(s)
        p.ended.set()
        race = Race(s.voice, None, None)
        async def exchange(channel, lane, speech, frames, results):
            if lane == A:
                for source in (A, B, C):
                    results.put_nowait((source, "下一页", True, clock()))
                results.put_nowait((D, "停止", False, None))
        race.exchange = exchange
        await asyncio.wait_for(race.process(p), .5)
        assert p.stopped and not r.events and not s.current
    asyncio.run(run())


def test_continuation_retires_clipped_endpoints_even_if_three_agree():
    s, r = make(scheduler=True, asr_lanes=4)
    p = sample(s)
    b = Ballot(s.voice, p, LANES)
    for lane in (A, B, C):
        b.cutoffs[lane] = p.last
        b.update(lane, "创建一份周报", True, clock())
    p.last += .2
    p.ended.set()
    assert b.choose() is None
    b.update(D, "创建一份日报", True, clock())
    assert b.choose() == D and not r.events


def test_tied_directions_wait_for_endpoint_then_select_one_original():
    s, r, p = board()
    p.quick = True
    b = Ballot(s.voice, p, LANES)
    b.update(A, "向下", False, None)
    b.update(B, "向上", False, None)
    for lane in LANES:
        b.update(lane, "向下" if lane in (A, C) else "向上", True, clock())
    assert b.choose() is None and not p.stream_units and not r.events
    p.ended.set()
    assert b.choose() == D and not p.stream_units and not r.events
    assert signature("点击 CVPR。") == signature("点击CVPR")
    assert signature("GOOG") != signature("GOOGL")


def test_sensitive_and_negative_speech_never_speculates():
    s, r = make(scheduler=True, asr_lanes=4)
    p = sample(s)
    s.brain = SimpleNamespace(speculate=AsyncMock())
    for text in ("不要搜索谷歌股票", "搜索我的密码", "向左", "停"):
        s.preview_voice(p, text)
    s.brain.speculate.assert_not_called()


@pytest.mark.parametrize("board_scope,score,check,expected", [
    (True, 995, 980, True), (True, 995, 400, False), (True, 999, 0, False),
    (False, 995, 980, False),
])
def test_local_recognizer_cannot_act_outside_the_game(board_scope, score, check, expected):
    async def run():
        s, r, p = board()
        s.args.asr_lanes = 4
        race = Race(s.voice, None, None)
        p.quick = True
        p.on_board, p.on_web = board_scope, not board_scope
        ballot = Ballot(s.voice, p, LANES)
        p.acoustic = ballot.quiet_at = clock()
        word = "向左" if board_scope else "向下滚动"
        race.local.recognize = AsyncMock(return_value=(word, score, check))
        async with running(s):
            await race.keyword(ballot, b"", p.acoustic-.1)
            assert s.current is None
            await race.keyword(ballot, b"", p.acoustic)
            if expected:
                await until(lambda: keys(r) == ["left"])
                s.cancel("test_done")
            else:
                assert s.current is None and not r.events
    asyncio.run(run())


def test_cloud_negation_wins_over_a_local_guess():
    s, r, p = board()
    p.quick = True
    b = Ballot(s.voice, p, LANES)
    p.acoustic = b.quiet_at = clock()
    b.local_board = True
    b.local = (p.acoustic, ("left",))
    b.update(D, "不要向左", False, None)
    b.fast_path()
    assert not p.stream_units and not r.events
    assert signature("输入 A B") != signature("输入 A  B")


@pytest.mark.parametrize("other,allowed", [
    ("scroll", True), ("Scroll up", False), ("", False), ("do not scroll", False),
])
def test_one_english_wheel_tick_needs_another_matching_verb_and_silence(other, allowed):
    async def run():
        s, r = browser()
        p = utterance(s)
        p.quick = True
        b = Ballot(s.voice, p, LANES)
        async with running(s):
            b.update(A, other, False, None)
            b.update(B, "Scroll down.", False, None)
            assert s.current is None
            p.acoustic = b.quiet_at = clock()-.2
            b.fast_path()
            if allowed:
                await until(lambda: len(r.events) == 1)
                assert r.events[0][2]["direction"] == "down"
                s.cancel("test_done")
            else:
                assert s.current is None and not r.events
    asyncio.run(run())


def test_next_turn_uses_spares_without_waiting_for_a_hung_final(sockets, monkeypatch):
    async def run():
        monkeypatch.setattr(LocalSpeech, "warm", AsyncMock())
        s, r = make(scheduler=True, precompute=False, asr_lanes=4, transcribe_model=FAST_MODEL)
        s.voice.vad.detector = SimpleNamespace(is_speech=lambda pcm, _: pcm != SILENCE)
        r.on_board = lambda _: True
        def segment():
            now = clock()
            for i, pcm in enumerate([b"\x00\x04"*320]*10+[SILENCE]*30):
                s.feed(Chunk(pcm, now-.8+i*.02))
        def sent():
            return [w for w in sockets if "activityEnd" in repr(w.sent)]
        async with genai.Client(api_key="offline").aio as client, running(s):
            reader = asyncio.create_task(providers.transcribe(s, client))
            try:
                await until(lambda: len(sockets) == 8)
                segment()
                await until(lambda: len(sent()) == 4)
                old = set(sent())
                segment()
                await until(lambda: len(set(sent())-old) == 4)
                for wire in sent():
                    text = "向右" if wire in old else "向左"
                    wire.put({"serverContent": {"inputTranscription": {"text": text}}})
                await until(lambda: len(r.rows) == 1)
                assert keys(r) == ["left"]
                assert any(row["status"] == "superseded" for k, row in r.logs if k == "speech")
                assert not s.voice.pending
            finally:
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)
    asyncio.run(run())


def test_complete_tie_selects_a_lane_but_negation_vetoes_it():
    s, r = make(scheduler=True, asr_lanes=4)
    p = sample(s)
    p.ended.set()
    ballot = Ballot(s.voice, p, LANES)
    for lane in LANES:
        text = "创建一份研发周报" if lane in (A, B) else "创建一份研发日报"
        ballot.update(lane, text, True, clock())
        if lane is not D:
            assert not ballot.choose()
    assert ballot.choose() == D
    assert not r.events
    ballot = Ballot(s.voice, p, LANES)
    ballot.update(D, "不要点击保存", True, clock())
    for lane in (A, B, C):
        ballot.update(lane, "点击保存", True, clock())
    assert ballot.choose() is False and not r.events


def test_preview_is_text_only_validated_and_bound_to_one_turn():
    async def run():
        s, r = make(scheduler=True, asr_lanes=4, decision="auto")
        p = sample(s)
        p.sequence = 20
        s.brain = DecisionRouter(None, s.args, r, s.retry_allowed)
        both = asyncio.Event()
        async def wrong(req):
            both.set()
            return {"request_id": "wrong"}
        async def valid(req):
            assert both.is_set()
            assert req.frame is None
            return dict(request_id=str(req.serial), kind="lookup", target=req.query,
                        outcome=req.query, done_when="detail")
        s.brain.backends = dict(gemini=SimpleNamespace(plan_goal=wrong),
                                gpt=SimpleNamespace(plan_goal=valid))
        b = Ballot(s.voice, p, LANES)
        text = "搜索谷歌股票"
        b.update(A, text, False, None)
        assert p.preview is None
        b.update(C, text, False, None)
        item = p.preview
        assert item and not r.events
        assert (await item.job)["kind"] == "lookup"
        bound, reply = await s.voice_plan(item.request, p)
        assert reply["request_id"] == str(bound.serial) and p.preview is None
        assert not r.events
    asyncio.run(run())


@pytest.mark.parametrize("change", ["text", "scene", "generation", "focus", "stop"])
def test_preview_dropped_on_revision_or_interruption(change):
    async def run():
        s, r = make(scheduler=True, asr_lanes=4)
        p = sample(s)
        s.brain = SimpleNamespace(speculate=AsyncMock())
        text = "创建一份研发进度周报"
        s.preview_voice(p, text)
        item = p.preview
        assert item and item.draft
        if change == "scene":
            s.scene += 1
        elif change == "generation":
            s.generation += 1
        elif change == "focus":
            r.window += 1
        elif change == "stop":
            p.stopped = True
        else:
            text = "创建一份研发进度日报"
        s.retain_preview(p, text)
        await asyncio.sleep(0)
        assert p.preview is None and item.job.cancelled() and not r.events
    asyncio.run(run())


def test_real_sdk_fans_out_one_clock_and_reuses_one_winner(sockets, monkeypatch):
    async def run():
        monkeypatch.setattr(LocalSpeech, "warm", AsyncMock())
        s, r = make(scheduler=True, precompute=False, asr_lanes=4, transcribe_model=FAST_MODEL)
        s.voice.vad.detector = SimpleNamespace(is_speech=lambda pcm, _: pcm != SILENCE)
        r.on_board = lambda _: True
        async with genai.Client(api_key="offline").aio as client, running(s):
            job = asyncio.create_task(providers.transcribe(s, client))
            try:
                await until(lambda: len(sockets) == 8)
                assert all(len(wire.sent) == 1 for wire in sockets)
                start = clock()-1.6
                for i, pcm in enumerate([SILENCE]*26+[b"\x00\x04"*320]*10+[SILENCE]*30):
                    s.feed(Chunk(pcm, start+i*.02))
                await until(lambda: sum("activityEnd" in repr(w.sent) for w in sockets) == 4)
                active = [w for w in sockets if "activityEnd" in repr(w.sent)]
                sizes = []
                for wire in active:
                    audio = [x["realtime_input"]["audio"]["data"] for x in wire.sent
                             if "audio" in x.get("realtime_input", {})]
                    sizes.append(len(base64.b64decode(audio[0]))//640)
                assert sorted(sizes) == [5, 10, 16, 25]
                for wire in active:
                    wire.put({"serverContent": {"inputTranscription": {"text": "向左。"}}})
                await until(lambda: len(r.rows) == 1)
                assert keys(r) == ["left"]
                assert sum(k == "asr_winner" for k, _ in r.logs) == 1
                assert not s.voice.pending
            finally:
                job.cancel()
                await asyncio.gather(job, return_exceptions=True)
    asyncio.run(run())
