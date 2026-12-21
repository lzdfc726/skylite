"""Policy tests run without Google, audio devices, desktop adapters or an event loop."""
from dataclasses import replace
from itertools import permutations
import json
import subprocess
import sys

import pytest

from openskidive.asr_decision import Candidate, Policy, Snapshot


def click(lane, name="file", **kwargs):
    return Candidate(lane, "secondary" if lane == "D" else "primary",
                     ("click", name), "click "+name, safe=True, **kwargs)


def test_standalone_standard_library_import():
    subprocess.run([sys.executable, "-B", "-S", "-c",
                    "from openskidive.asr_decision import Policy, Snapshot\n"
                    "assert Policy().decide(Snapshot(())).action == 'reject'"], check=True)


@pytest.mark.parametrize("names", ["FFFE", "FFEE", "FFE", "FE", "FFEV"])
def test_lane_arrival_order_cannot_break_a_tie(names):
    votes = tuple(click(lane, target) for lane, target in zip("ABCD", names))
    for order in permutations(votes):
        decision = Policy(select_conflicts=False).decide(Snapshot(order))
        if names in ("FFFE", "FFE"):
            assert decision.action == "accept" and decision.reason == "weighted"
            assert decision.lane in "ABC"[:names.count("F")]
        else:
            assert decision.action == "review"


def test_same_model_votes_are_discounted_and_thresholds_are_injectable():
    votes = tuple(click(x) for x in "ABC") + (click("D", "edit"),)
    sample = Snapshot(votes)
    normal = Policy().decide(sample)
    independent = Policy(family_share=0).decide(sample)
    assert 0 < normal.margin < independent.margin
    assert Policy(margin=.9, select_conflicts=False).decide(sample).action == "review"
    assert Policy(margin=.9).decide(sample).lane in "ABC"
    assert Policy().decide(sample) == normal
    log = json.dumps(normal.metrics())
    assert "file" not in log and "edit" not in log and "click" not in log
    assert "file" not in repr(sample)


def test_two_against_two_needs_additional_evidence():
    vote = (click("A"), click("B", "edit"), click("C", "edit"), click("D"))
    assert Policy(select_conflicts=False).decide(Snapshot(vote)).action == "review"
    assert Policy().decide(Snapshot(vote)).action == "accept"
    stable = tuple(replace(c, stability=float(c.lane in "AD")) for c in vote)
    result = Policy().decide(Snapshot(stable))
    assert result.lane in ("A", "D") and result.margin >= .12
    assert Policy(tie_margin=.3, select_conflicts=False).decide(Snapshot(stable)).action == "review"
    assert Policy(lane_accuracy=(("B", 1.), ("C", 1.))).decide(Snapshot(stable)).margin < result.margin


def test_audio_coverage_and_corrections_override_any_score():
    voters = tuple(click(x) for x in "ABC")
    permissive = Policy(margin=0, minimum=0, select_conflicts=False)
    for minority in (click("D", "edit", veto=True), click("D", "files")):
        result = permissive.decide(Snapshot((*voters, minority)))
        assert result.action == "clarify" and not result.lane and not result.alternatives
    clipped = tuple(replace(c, coverage=.98) for c in voters)
    assert permissive.decide(Snapshot(clipped + (click("D", "edit"),))).lane == "D"
    assert permissive.decide(Snapshot(voters, ended=False)).action == "wait"
    pending = voters + (click("D", "edit", final=False),)
    assert permissive.decide(Snapshot(pending)).action == "wait"
    assert permissive.decide(Snapshot(pending, expired=True)).reason == "timeout"


@pytest.mark.parametrize("key,other", [
    (("window", "close", "code"), ("window", "close", "word")),
    (("number", "id", "0023"), ("number", "id", "0024")),
    (("literal", "A B"), ("literal", "AB")),
    (("search", "site", "papers"), ("search", "", "papers")),
    (("click", "save"), ("click", "saveas")),
])
def test_scores_never_bypass_scope_or_sensitive_values(key, other):
    group = tuple(Candidate(lane, "same", key if lane != "D" else other,
                            "text", safe=key[0] == "search") for lane in "ABCD")
    assert Policy(minimum=0, margin=0, select_conflicts=False).decide(Snapshot(group)).action != "accept"
    assert Policy().decide(Snapshot(group)).lane in "ABC"


def test_fragment_cannot_be_a_weighted_winner():
    noise = tuple(Candidate(lane, "same", ("raw", "noise"), "noise", fragment=True) for lane in "ABC")
    direction = Candidate("D", "other", ("key", "left"), "left", units=("left",))
    result = Policy(minimum=0, margin=0, select_conflicts=False).decide(Snapshot((*noise, direction)))
    assert result.action == "review" and not result.lane and result.alternatives == ("D",)
    majority = tuple(replace(direction, lane=lane) for lane in "BCD")
    assert Policy().decide(Snapshot((*majority, noise[0]))).action == "accept"


def test_game_choice_is_stable_across_final_arrival_orders_and_respects_scope():
    votes = tuple(Candidate(lane, "same", ("key", key), key, units=(key,))
                  for lane, key in zip("ABCD", ("down", "left", "right", "up")))
    for order in permutations(votes):
        result = Policy().decide(Snapshot(order, board=True))
        assert (result.action, result.lane, result.rule) == ("accept", "A", "board_choice")
    assert Policy().decide(Snapshot(votes)).rule == "conflict_choice"
    assert Policy().decide(Snapshot(votes, board=True, ended=False)).action == "wait"
    clipped = (replace(votes[0], coverage=.96), *votes[1:])
    assert Policy().decide(Snapshot(clipped, board=True)).lane == "B"
    pending = (replace(votes[0], final=False), *votes[1:])
    assert Policy().decide(Snapshot(pending, board=True)).action == "wait"
    assert Policy().decide(Snapshot(pending, board=True, expired=True)).lane == "B"
    stopped = (replace(votes[0], veto=True), *votes[1:])
    assert not Policy().decide(Snapshot(stopped, board=True)).lane
    scrolls = tuple(replace(v, units=("scroll " + v.normalized,)) for v in votes)
    assert Policy().decide(Snapshot(scrolls, board=True)).rule != "board_choice"


def test_game_votes_beat_score_and_only_tied_scores_prefer_fewer_steps():
    a = Candidate("A", "same", ("raw", "a"), "a", units=("left", "down"), stability=0)
    b = replace(a, lane="B", units=("right",), stability=1)
    c = replace(a, lane="C")
    d = replace(b, lane="D", family="other", units=("up",))
    result = Policy().decide(Snapshot((a, b, c, d), board=True))
    assert result.lane in ("A", "C") and result.ranking[0].votes == 2
    assert Policy().decide(Snapshot((a, replace(b, stability=0)), board=True)).lane == "B"


def test_invalid_policy_and_duplicate_lane_are_rejected():
    with pytest.raises(ValueError):
        Policy(agreement=.99)
    with pytest.raises(ValueError):
        Policy().decide(Snapshot((click("A"), click("A"))))


def test_three_to_one_logged_score_selects_text_only_in_any_order():
    votes = tuple(Candidate(lane, "secondary" if lane == "D" else "primary",
                            ("raw", text), text, long=lane in "CD", stability=stability,
                            intent_scope=(("123",), "", None))
                  for lane, text, stability in (("A", "other", 0), ("B", "original", 0),
                                                ("C", "original", 2/3), ("D", "original", 1)))
    for order in permutations(votes):
        result = Policy().decide(Snapshot(order))
        assert result.action == "accept" and result.lane == "D"
        assert Policy(select_conflicts=False).decide(Snapshot(order)).requires_intent
        assert result.metrics()["margin"] == .2967
        assert [x["score"] for x in result.metrics()["ranks"]] == [.69, .3933]
        assert "original" not in repr(result.metrics()) and "123" not in repr(order)
    review = Policy(minimum=.75, select_conflicts=False).decide(Snapshot(votes))
    assert review.action == "review" and review.requires_intent and not review.lane
    for change in (dict(intent_scope=None), dict(intent_scope=(("124",), "", None)),
                   dict(sensitive=True), dict(destination="doc"), dict(veto=True), dict(fragment=True)):
        sample = Snapshot((replace(votes[0], **change), *votes[1:]))
        result = Policy(minimum=0, margin=0, select_conflicts=False).decide(sample)
        assert result.action == "clarify" and not result.lane and not result.alternatives
    assert Policy().decide(Snapshot(votes, issued=("left",), verified=True)).action == "settle"
    assert Policy(select_conflicts=False).decide(Snapshot(votes, issued=("left",))).rule == "stream_pending"
    waiting = (*votes[:3], replace(votes[-1], final=False))
    assert Policy().decide(Snapshot(waiting)).action == "wait"
    deadline = Policy(select_conflicts=False).decide(Snapshot(waiting, expired=True))
    assert deadline.action == "clarify" and not deadline.lane and deadline.rule == "pending_finals"


def test_disputed_text_never_commits_on_a_tie_even_with_large_stability_gap():
    votes = tuple(Candidate(lane, "same", ("raw", text), text, stability=float(lane in "AB"),
                            intent_scope=()) for lane, text in zip("ABCD", ("foo", "foo", "bar", "bar")))
    result = Policy(minimum=0, margin=0, select_conflicts=False).decide(Snapshot(votes))
    assert result.action == "review" and result.requires_intent
    assert len(result.alternatives) == 2 and not result.lane
    selected = Policy().decide(Snapshot(votes))
    assert selected.action == "accept" and selected.lane in "AB"
