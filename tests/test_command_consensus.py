"""Full utterance contracts for the voice arbiter. No live desktop or microphone."""
import asyncio
from types import SimpleNamespace

import pytest

from openskidive.asr_decision import Policy
from openskidive.audio import Chunk, SILENCE
from openskidive.metrics import clock
from openskidive.voice_race import Ballot, LANES, REVIEW, Race, atomic_key, signature
from test_live_voice import sample
from test_scheduler import make


@pytest.mark.parametrize("a,b", [
    ("点击加入会议", "点一下加入会议，"),
    ("点击加入会议。", "点击 加入 会议 。"),
    ("请帮我点击 加入会议。", "点击加入会议"),
    ("Click on Accept Oral.", "点击 Accept (Oral)"),
    ("Click CVPR", "点击 CVPR！"),
    ("向下滚动三格", "Scroll down three steps."),
    ("按一下回车", "Press Enter"),
    ("复制", "Copy"),
    ("向左", "Left."),
])
def test_same_atomic_intent(a, b):
    assert atomic_key(a) is not None
    assert signature(a) == signature(b)


@pytest.mark.parametrize("text", [
    "点击加入会议然后输入会议号", "点击 加入 会议 然 后 输入会议号", "点击保存之前先检查文档", "点击保存，算了，别保存",
    "点击加入会议，再点击确定", "点击保存并关闭", "点一下加入会议然后", "向左向右",
    "Click save and close", "Click on Save then open Chrome", "Click Save before leaving",
    "Click Save. Actually, don't.", "Click 'Save'", "点击删除", "不要点击加入会议",
    "打开浏览器搜索 ACL 最近的进展", "输入 Click Save.", "向下滚动直到看到登录",
    "Click Accept Oral and then", "向左，不对，向右", "向下滚动三格再向上滚动",
])
def test_never_normalize_a_prefix_or_literal(text):
    assert atomic_key(text) is None


@pytest.mark.parametrize("a,b", [
    ("点击 Accept Oral", "点击 Accept All"), ("点击保存", "点击另存为"),
    ("点击 GOOG", "点击 GOOGL"), ("向左", "向右"), ("复制", "粘贴"),
    ("输入 ABC", "输入 abc"), ("输入 A B", "输入 A  B"),
    ("点击加入会议", "点击加入会议然后输入会议号"),
    ("向下滚动三格", "向下滚动两格"), ("点击会议1", "点击会议2"),
    ("点击 Save", "Click Save As"), ("Click Save", "Don't click Save"),
])
def test_different_arguments_never_share_votes(a, b):
    assert signature(a) != signature(b)


def ballot_for(*texts, select_conflicts=True):
    ctrl, rig = make(scheduler=True, asr_lanes=4, precompute=False,
                     asr_policy=Policy(select_conflicts=select_conflicts))
    speech = sample(ctrl)
    speech.review_audio = [Chunk(b"\x04\x00"*320, clock())]
    b = Ballot(ctrl.voice, speech, LANES)
    for lane, text in zip(LANES, texts):
        b.update(lane, text, True, clock())
    return ctrl, rig, b


def test_aliases_wait_for_end_then_preserve_original():
    ctrl, rig, b = ballot_for("点击加入会议", "点一下加入会议", "点击加入会议。", "点一下加入会议，")
    assert b.choose() is None
    b.speech.ended.set()
    assert b.finals[b.choose()][0] == "点一下加入会议，"
    assert not rig.events


@pytest.mark.parametrize("a,b", [
    ("点击保存", "点一下保存之前先检查文档"), ("点击保存", "点击保存然后关闭"),
    ("点击保存", "不要点击保存"), ("点击加入会议", "点一下加入会议然后输入会议号"),
    ("向左", "向右"), ("向下滚动三格", "向下滚动两格"), ("点击确认", "点击取消"),
    ("点击会议1", "点击会议2"), ("Click Save", "Click Save As"),
    ("点击 A", "点击 B 然后关闭"),
])
def test_uncertain_or_consequential_commands_have_no_replay(a, b):
    ctrl, rig, ballot = ballot_for(a, b, a, b, select_conflicts=False)
    ballot.speech.ended.set()
    assert ballot.choose() is False
    assert not ballot.review_candidates()


def test_late_continuation_blocks_short_majority():
    ctrl, rig, b = ballot_for("点击设置", "点击设置", "点一下设置", select_conflicts=False)
    b.update(LANES[-1], "点击设置然后", False, None)
    b.speech.ended.set()
    assert b.choose() is None
    b.update(LANES[-1], "点击设置然后切换账户", True, clock())
    assert b.choose() is False
    assert not b.review_candidates()


@pytest.mark.parametrize("answer,status", [
    ("点一下设置", "confirmed"), ("点击别的", "unresolved"), (None, "unavailable"),
    ("late", "cancelled"), ("never", "timeout"),
])
def test_spare_recheck_is_bounded_and_can_only_select_an_original(answer, status, monkeypatch):
    async def run():
        ctrl, rig, b = ballot_for("点击设置", "点击显示", "点击设置。", "点击显示。", select_conflicts=False)
        b.speech.ended.set()
        assert b.choose() is False
        race = Race(ctrl.voice, None, None)
        used = set(race.slots[:4])

        async def replay(ch, lane, speech, frames, results):
            assert lane is REVIEW and ch not in used
            assert await frames.get() == speech.review_audio and await frames.get() is None
            if answer == "late":
                speech.discarded = True
            if answer == "never":
                await asyncio.Event().wait()
            results.put_nowait((lane, answer, True, clock()))
        monkeypatch.setattr("openskidive.voice_race.REVIEW_TIMEOUT", .04)
        race.exchange = replay
        winner = await race.review(b, used)
        assert winner == (LANES[2] if status == "confirmed" else None)
        assert [x["status"] for k, x in rig.logs if k == "asr_review"] == [status]
        assert not rig.events and not any(ch.job for ch in race.slots)
    asyncio.run(run())


def test_review_preserves_gate_muted_onset_in_memory_only():
    ctrl, rig = make(scheduler=True, asr_lanes=4, precompute=False)
    ctrl.voice.vad.detector = SimpleNamespace(is_speech=lambda pcm, _: pcm != SILENCE)
    quiet = b"\x05\x00"*320
    for i, frame in enumerate([quiet]+[b"\x00\x04"*320]*6+[SILENCE]*30):
        ctrl.feed(Chunk(frame, clock()+i*.02))
    speech = ctrl.voice.queue.get_nowait()
    assert speech.review_audio[0].pcm == quiet
    assert speech.audio.get_nowait()[1][0].pcm == SILENCE
    ctrl.voice.complete(speech, "test_done")
    assert speech.review_audio is None


@pytest.mark.parametrize("tie", [True, False])
@pytest.mark.parametrize("select_conflicts", [True, False])
def test_four_channels_issue_one_original_final_and_only_review_mode_uses_spare(tie, select_conflicts):
    async def run():
        ctrl, rig, ballot = ballot_for(select_conflicts=select_conflicts)
        speech = ballot.speech
        speech.ended.set()
        calls, emitted = [], []
        race = Race(ctrl.voice, None, None)

        async def exchange(channel, lane, current, frames, results):
            calls.append((channel.number, lane.name))
            text = "点击显示" if tie and lane.name in ("B", "D") else "点击设置。"
            if lane is REVIEW:
                text = "点一下设置"
            results.put_nowait((lane, text, True, clock()))

        race.exchange = exchange
        ctrl.voice.final = lambda s, text: emitted.append((s, text))
        await asyncio.wait_for(race.process(speech), 1)
        assert emitted == [(speech, "点击显示" if tie and select_conflicts else "点击设置。")]
        assert len(calls) == len(set(n for n, lane in calls)) == (5 if tie and not select_conflicts else 4)
        assert sum(k == "asr_winner" for k, row in rig.logs) == 1
        assert not rig.events
    asyncio.run(run())
