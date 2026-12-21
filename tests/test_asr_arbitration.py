"""Replay support and stability patterns using synthetic words, never microphone data."""
import asyncio
from itertools import permutations, product
import json

import pytest

from openskidive.asr_decision import Policy, Snapshot
from openskidive.asr_semantics import candidate, confirmed_lane, signature
from test_command_consensus import ballot_for
from test_scheduler import running, until
from test_speech_recovery import FREE, OTHER, VARIANT, click_plan, race_with, setup


def observation(lane, text, stable):
    key = signature(text)
    history = (key,)*stable + (("raw", "partial"),)*(3-stable)
    return candidate(lane, "secondary" if lane == "D" else "primary", text, key,
                     final=True, long=lane in "CD", coverage=1, history=history, board=True, web=False)


@pytest.mark.parametrize("texts,stable,scores,action", [
    ((VARIANT, FREE, OTHER, FREE), (0, 0, 0, 2), [.5633, .3933, .3933], "review"),
    ((VARIANT, FREE, FREE, FREE), (0, 0, 2, 3), [.69, .3933], "interpret"),
    ((FREE, FREE, VARIANT, FREE), (0, 0, 0, 2), [.64, .3933], "interpret"),
])
def test_logged_patterns_are_order_invariant(texts, stable, scores, action):
    votes = tuple(map(observation, "ABCD", texts, stable))
    for order in permutations(votes):
        decision = Policy(select_conflicts=False).decide(Snapshot(order))
        assert decision.action == action and decision.requires_intent
        assert [x["score"] for x in decision.metrics()["ranks"]] == scores
        assert decision.lane == ("D" if action == "interpret" else "")
        assert not any(t in json.dumps(decision.metrics(), ensure_ascii=False) for t in texts)
        if action == "review":
            follow = Policy().unconfirmed(decision)
            assert follow.action == "clarify" and follow.alternatives == decision.alternatives
            assert follow.requires_intent


@pytest.mark.parametrize("a,b,action", [
    ("帮我，点一下 File 菜单", "帮我点一下 File 菜单", "interpret"),
    ("帮我，打开浏览器玩2048", "帮我打开浏览器玩2048", "interpret"),
    ("帮我，打开 Word 文档", "打开 Word 文档", "interpret"),
    ("打开 OpenReview，然后查看论文", "请帮我打开OpenReview然后查看论文", "interpret"),
    ("Could you click File please?", "Click File", "accept"),
    ("点击，加入会议", "点击加入会议", "accept"),
    ("打开，VS Code", "打开 VS Code", "accept"),
    ("帮我，搜索 RSS 论文", "帮我搜索 RSS 论文", "accept"),
    ("嗯", "点击 File", "accept"),
])
def test_formatting_or_fillers_cannot_discard_a_complete_request(a, b, action):
    _, _, ballot = ballot_for(a, b, b, b, select_conflicts=False)
    ballot.speech.ended.set()
    result = ballot.policy.decide(ballot.snapshot())
    assert result.action == action
    assert ballot.finals[ballot.by_name[result.lane]][0] == b
    assert result.rule in ("same_meaning", "matched_shortcut")


@pytest.mark.parametrize("a,b", [
    ("点击设置", "点击设置，然后切换账户"),
    ("帮我看第3条记录", "帮我看第4条记录"),
    ("打开浏览器玩2048", "打开浏览器玩2049"),
    ("帮我搜索论文", "请不要帮我搜索论文"),
    ("点击，保存", "点击另存为"),
    ("输入 A B", "输入 AB"),
    ("Could you click File please?", "Could you click File and close the app?"),
])
def test_sensitive_or_truncated_conflict_is_a_question_without_an_execution_lane(a, b):
    for first, last in ((a, b), (b, a)):
        _, _, ballot = ballot_for(first, first, first, last, select_conflicts=False)
        ballot.speech.ended.set()
        result = ballot.policy.decide(ballot.snapshot())
        assert result.action == "clarify" and not result.lane and not result.alternatives
        assert result.metrics()["rule"] and len(result.metrics()["evidence"]) == 4


def test_document_continuation_can_only_confirm_the_complete_original():
    short, full = "打开 Word 文档", "打开 Word 文档，输入 ABC"
    for first, last in ((short, full), (full, short)):
        _, _, ballot = ballot_for(first, first, first, last, select_conflicts=False)
        ballot.speech.ended.set()
        result = ballot.policy.decide(ballot.snapshot())
        assert result.action == "review" and not result.lane
        assert set(ballot.review_candidates(result)) == {signature(full)}
        assert ballot.policy.unconfirmed(result).action == "clarify"


def test_every_complete_disagreement_has_a_continuation():
    cases = (FREE, VARIANT, "嗯", "打开 VS Code", "点击保存", "点击 File", "不要点击", "输入 AB")
    candidates = [[observation(lane, text, 1) for text in cases] for lane in "ABCD"]
    policy = Policy(select_conflicts=False)
    for votes in product(*candidates):
        if len({v.group for v in votes}) < 2:
            continue
        result = policy.decide(Snapshot(votes))
        assert result.action in ("accept", "interpret", "review", "clarify")
        if result.action == "review":
            assert result.alternatives
            assert policy.unconfirmed(result).action == "clarify"
        if result.lane:
            assert not any(v.veto or v.sensitive for v in votes)
            assert result.lane in {v.lane for v in votes if not v.guard}


def test_replay_can_resolve_safe_pause_but_never_a_new_clause():
    options = {signature(FREE): "B", signature(VARIANT): "C"}
    assert confirmed_lane(options, "帮我，点一下 File 菜单", for_intent=True) == "B"
    assert confirmed_lane(options, "帮我点一下 File 菜单然后保存", for_intent=True) is None


@pytest.mark.parametrize("answer", ["第二个", "option two"])
def test_inconclusive_replay_can_be_resolved_without_repeating_the_request(answer):
    async def run():
        s, r, ui = setup()
        seen = []

        async def plan(req):
            seen.append(req.goal)
            return click_plan(req)

        r.plan = plan
        async with running(s):
            await race_with(s, (None, FREE, VARIANT, OTHER), "unknown")
            assert not s.ready.is_set() and s.voice.question.options[1][1] == FREE
            assert not seen and not r.events
            await race_with(s, (answer,)*4)
            await until(lambda: s.current is not None and s.done.is_set())
            assert seen == [FREE] and len(r.events) == 1 and s.current.status == "verified"
            assert s.ready.is_set() and not s.voice.question
            assert not any(k == "asr_rejected" for k, _ in r.logs)
            assert FREE not in repr(r.logs) and ("heard", FREE) in ui
    asyncio.run(run())


def test_numbered_confirmation_expires_on_focus_change():
    async def run():
        s, r, _ = setup()
        async with running(s):
            await race_with(s, (FREE, VARIANT)*2, no_audio=True)
            assert s.voice.question
            r.window += 1
            await race_with(s, ("option one",)*4)
            assert not r.events and not r.lookups and not s.voice.question
            assert any(k == "asr_choice" and v["status"] == "stale" for k, v in r.logs)
    asyncio.run(run())
