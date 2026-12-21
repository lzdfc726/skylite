"""Replay delayed ASR through the real arbiter and a recording browser desktop."""
import asyncio
from itertools import permutations
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from google import genai

from openskidive import providers, voice_race
from openskidive.speech import FAST_MODEL, Voice
from openskidive.audio import Chunk, InputBarrier, SILENCE
from openskidive.metrics import clock
from openskidive.voice_race import LANES, REVIEW, Race, signature
from test_browser_composition import actions, local_browser
from test_command_consensus import ballot_for
from test_live_voice import sample
from test_providers import sockets
from test_scheduler import running, until


TARGET = "打开浏览器切换到OpenReview"
SPACED = "打开浏览器切换到 Open Review。"
JOINED = "打开浏览器然后切换到OpenReview"
OTHER = "打开浏览器切换到Overview"
PREFIX = "打开浏览器切换到"


def test_action_majority_beats_one_different_title_in_every_lane_order():
    assert signature(TARGET) == signature(SPACED) == signature(JOINED)
    for texts in permutations((TARGET, SPACED, JOINED, OTHER)):
        _, _, b = ballot_for(*texts)
        b.speech.ended.set()
        result = b.policy.decide(b.snapshot())
        assert result.action == "accept"
        assert result.ranking[0].votes == 3
        assert b.finals[b.by_name[result.lane]][0] in (TARGET, SPACED, JOINED)
        assert "openreview" not in repr(result.metrics()).lower()


@pytest.mark.parametrize("a,b", [
    (TARGET, OTHER),
    (TARGET, "打开 Chrome 切换到 OpenReview"),
    (TARGET, "切换到 OpenReview 的标签页"),
    (TARGET, TARGET + "点击 CVPR"),
    (TARGET + "点击 CVPR", TARGET + "点击 AAAI"),
    (TARGET + "搜索 A B", TARGET + "搜索 AB"),
    (TARGET + "搜索 ABC", TARGET + "搜索 abc"),
    ("输入" + TARGET, "输入" + JOINED),
    ("下一页", "上一页"),
])
def test_vote_keys_keep_scope_and_arguments(a, b):
    assert signature(a) != signature(b)


@pytest.mark.parametrize("a,b", [
    (TARGET + "点击CVPR", SPACED + "点击 CVPR"),
    ("切换到 Open Review 的标签页", "切到openreview的标签页"),
    ("打开浏览器搜索AI点击CVPR", "打开浏览器搜索AI然后点击CVPR"),
])
def test_complete_plan_equivalence(a, b):
    assert signature(a) == signature(b)


@pytest.mark.parametrize("partial", [PREFIX, SPACED, JOINED, ""])
def test_full_agreement_does_not_wait_for_idle_lanes(partial):
    _, _, b = ballot_for(TARGET, SPACED)
    for lane in LANES[2:]:
        b.update(lane, partial, False, None)
    assert b.choose() is None
    b.speech.ended.set()
    assert b.policy.decide(b.snapshot()).rule == "navigation_finals"


@pytest.mark.parametrize("partial", [
    OTHER, TARGET + "点击 CVPR", "不要切换", "打开浏览器切换到OpenReview然后",
    "打开浏览器切换到OpenReview改成其他页面", "输入手机号 00123",
])
def test_late_change_disables_early_accept_and_replay(partial):
    _, _, b = ballot_for(TARGET, SPACED)
    b.update(LANES[2], partial, False, None)
    b.speech.ended.set()
    assert not b.policy.recoverable(b.snapshot())
    assert b.choose() is None and b.choose(expired=True) is False


@pytest.mark.parametrize("text", [
    "点击 File", "输入报告", "创建一份日报", "点击保存", TARGET + "点击 CVPR",
    "打开浏览器搜索AI点击CVPR", "打开 Word 文档，输入会议号 001234",
])
def test_stable_interims_cannot_commit_other_operations(text):
    _, _, b = ballot_for(text)
    for lane in LANES[1:]:
        b.update(lane, text, False, None)
        b.changed_at[lane] -= 1
    b.speech.ended.set()
    assert b.choose() is None
    assert not b.policy.recoverable(b.snapshot())


def test_one_final_needs_two_stable_interims_and_unclipped_audio():
    _, _, b = ballot_for(TARGET)
    for lane, text in zip(LANES[1:], (SPACED, JOINED)):
        b.update(lane, text, False, None)
    b.speech.ended.set()
    assert b.choose() is None
    b.changed_at[LANES[1]] -= 1
    assert b.choose() is None
    b.changed_at[LANES[2]] -= 1
    assert b.choose() == LANES[0]
    b.cutoffs[LANES[0]] = b.speech.last - .1
    assert b.choose() is None and b.choose(expired=True) is False


@pytest.mark.parametrize("case", [
    "two_finals", "one_final", "spare", "mismatch", "no_final", "late_original",
    "stop", "lost_focus", "superseded", "no_audio", "no_spare",
])
def test_stalled_streams_race_full_audio_without_duplicate_input(monkeypatch, case):
    monkeypatch.setattr(voice_race, "STABLE_INTERIM", .025)
    monkeypatch.setattr(voice_race, "RECOVERY_AFTER", .09)
    monkeypatch.setattr(voice_race, "SLOW_AFTER", .15)
    monkeypatch.setattr(voice_race, "FINAL_WAIT", .38)

    async def run():
        s, r = local_browser(["Other", "Overview", "Venues | OpenReview"])
        s.args.asr_lanes = 4
        p = sample(s)
        audio = [Chunk(SILENCE, p.last) for _ in range(12)]
        if case != "no_audio":
            p.review_audio = audio
        p.ended.set()
        race = Race(s.voice, None, None)
        if case == "no_spare":
            race.slots = race.slots[:4]
        calls = []
        sent = asyncio.Event()
        concurrent = set()

        async def exchange(channel, lane, speech, frames, results):
            if lane is REVIEW:
                assert channel.number not in concurrent
                replayed = []
                while (batch := await frames.get()) is not None:
                    replayed.extend(batch)
                assert replayed == audio and not r.events
                calls.append(lane)
                sent.set()
                if case == "stop":
                    results.put_nowait((LANES[-1], "停止", False, None))
                if case == "lost_focus":
                    r.window = 88
                if case == "superseded":
                    newer = sample(s)
                    newer.sequence = speech.sequence + 1
                    newer.queued = True
                if case in ("late_original", "no_final"):
                    await asyncio.Event().wait()
                results.put_nowait((lane, OTHER if case == "mismatch" else SPACED, True, clock()))
                return
            concurrent.add(channel.number)
            index = LANES.index(lane)
            count = {"one_final": 1, "two_finals": 2}.get(case, 0)
            final = index < count
            text = (TARGET, SPACED, JOINED, TARGET)[index]
            results.put_nowait((lane, text, final, clock() if final else None))
            if not final:
                if case == "late_original" and index == 1:
                    await sent.wait()
                    results.put_nowait((lane, text, True, clock()))
                else:
                    await asyncio.Event().wait()

        race.exchange = exchange
        async with running(s):
            p.endpoint = clock()
            await asyncio.wait_for(race.process(p), 1.2)
            assert not any(ch.job or ch.speech for ch in race.slots)
            assert p.review_audio is None
            expected_calls = 0 if case in ("two_finals", "one_final", "no_spare", "no_audio") else 1
            assert len(calls) == expected_calls
            if case in ("two_finals", "one_final", "spare", "late_original"):
                await until(lambda: s.current is not None and s.done.is_set())
                assert actions(r) == ["open_application", "switch_tab"]
                assert r.events[1][2].title == "Venues | OpenReview"
                assert s.current.status == "verified"
                rule, = [v["rule"] for k, v in r.logs if k == "asr_decision"]
                assert rule == {"two_finals": "navigation_finals", "one_final": "navigation_confirmed",
                                "late_original": "navigation_confirmed", "spare": "replay_confirmed"}[case]
            else:
                assert not r.events
            assert not r.requests and "openreview" not in repr(r.logs).lower()
            r.plan.assert_not_called()
    asyncio.run(run())


def test_four_interim_only_sockets_recover_from_buffered_audio(sockets, monkeypatch):
    """Use the SDK with in-memory WebSockets, microphone frames and a recording desktop."""
    monkeypatch.setattr(voice_race.LocalSpeech, "warm", AsyncMock())

    async def run():
        s, r = local_browser(["Other", "Overview", "Venues | OpenReview"])
        s.args.asr_lanes = 4
        s.args.transcribe_model = FAST_MODEL
        s.voice = Voice(s)
        s.ready = InputBarrier()
        s.ready.set()
        s.voice.vad.detector = SimpleNamespace(is_speech=lambda pcm, _: pcm != SILENCE)

        def ended():
            return [wire for wire in sockets if "activityEnd" in repr(wire.sent)]

        async with genai.Client(api_key="offline").aio as client, running(s):
            job = asyncio.create_task(providers.transcribe(s, client))
            try:
                await until(lambda: len(sockets) == 8)
                start = clock()-2.35
                for i, pcm in enumerate([SILENCE]*26 + [b"\x00\x04"*320]*60 + [SILENCE]*30):
                    s.feed(Chunk(pcm, start+i*.02))
                await until(lambda: len(ended()) == 4)
                live = ended()
                for wire, text in zip(live, (TARGET, SPACED, JOINED, TARGET)):
                    wire.put({"serverContent": {"interimInputTranscription": {"text": text}}})
                await until(lambda: len(ended()) == 5)
                backup, = [wire for wire in ended() if wire not in live]
                assert any("audio" in m.get("realtime_input", {}) for m in backup.sent)
                assert not r.events
                backup.put({"serverContent": {"inputTranscription": {"text": SPACED}}})
                await until(lambda: s.current is not None and s.done.is_set())
                assert actions(r) == ["open_application", "switch_tab"]
                assert r.events[1][2].title == "Venues | OpenReview"
                assert not s.voice.pending
                assert [v["lane"] for k, v in r.logs if k == "asr_winner"] == ["R"]
                assert [v["status"] for k, v in r.logs if k == "asr_recovery"] == ["started", "confirmed"]
            finally:
                job.cancel()
                await asyncio.gather(job, return_exceptions=True)
    asyncio.run(run())
