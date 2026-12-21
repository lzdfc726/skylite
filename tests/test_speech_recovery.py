"""Replay conflicting transcripts without accessing a microphone, network or real window."""
import asyncio
from dataclasses import replace

import pytest

from openskidive.metrics import clock
from openskidive.asr_semantics import confirmed_lane
from openskidive.asr_decision import Policy
from openskidive.voice_race import LANES, REVIEW, Race, signature
from test_command_consensus import ballot_for
from test_live_voice import sample
from test_native_desktop import BUTTON, ON_WINDOWS, rig
from test_scheduler import running, until


@pytest.mark.parametrize("a,b", [
    ("点击 Open Folder。", "点击OpenFolder"),
    ("Click Open Folder", "点击 Open Folder"),
    ("搜索 RSS 论文", "搜索 rss论文。"),
    ("帮我搜索最近关于 RSS 论文", "帮我搜索最近关于RSS论文"),
    ("打开 VS Code。", "打开VSCode"),
    ("打开 Visual Studio Code", "打开 VS Code"),
    ("关闭 VS Code", "点击关闭 Visual Studio Code"),
])
def test_formatting_does_not_change_the_winner_or_rewrite_text(a, b):
    assert signature(a) == signature(b)
    for texts in ((a, a, a, b), (a, a, b, b), (a, b, b, b)):
        _, _, ballot = ballot_for(*texts)
        ballot.speech.ended.set()
        assert ballot.finals[ballot.choose()][0] == texts[-1]
        assert not ballot.review_candidates()


@pytest.mark.parametrize("a,b", [
    ("输入 12345", "输入 12346"), ("输入 A B", "输入 AB"), ("输入 Apple", "输入 apple"),
    ("搜索 GOOG", "搜索 GOOGL"),
    ("搜索 RSS 论文", "站内搜索 RSS 论文"), ("搜索 RSS 论文", "搜索 RSS 论文然后打开第一篇"),
    ("搜索 ABC", "搜索 ABC-1"), ('搜索 "ABC"', '搜索 "abc"'),
    ("点击 Open Folder", "点击 Open Folder 然后关闭"),
    ("打开 VS Code", "打开 VS Code 然后点击 File"),
    ("打开文件", "不要打开文件"), ("点击保存", "点击另存为"),
    ("关闭 VS Code", "关闭 Word"), ("点击 File", "点击 Files"),
])
def test_critical_disagreement_is_symmetric_even_against_a_majority(a, b):
    assert signature(a) != signature(b)
    for x, y in ((a, b), (b, a)):
        _, _, ballot = ballot_for(x, x, x, y, select_conflicts=False)
        ballot.speech.ended.set()
        assert ballot.choose() is False
        assert not ballot.review_candidates() and not ballot.click_choices()


def test_english_words_are_not_joined_to_manufacture_consensus():
    a, b = "搜索 A B", "搜索 AB"
    _, _, ballot = ballot_for(a, b, a, b, select_conflicts=False)
    ballot.speech.ended.set()
    assert signature(a) != signature(b) and ballot.choose() is False
    assert set(ballot.review_candidates()) == {signature(a), signature(b)}


def test_no_early_input_or_false_consensus_on_timeout():
    _, _, ballot = ballot_for("输入 abc", "输入 abc", "输入 abc")
    ballot.speech.ended.set()
    assert ballot.choose() is None and ballot.choose(expired=True) is False
    assert ballot.conflict(expired=True) == "timeout"
    _, _, ballot = ballot_for("点击 File")
    ballot.speech.ended.set()
    assert ballot.choose(expired=True) is False
    ballot.failed.update(LANES[1:])
    assert ballot.choose() == LANES[0]


def test_review_cannot_elevate_one_wrong_digit_over_three_matching_numbers():
    a, b = "输入会议号 001234", "输入会议号 001235"
    _, _, ballot = ballot_for(a, a, a, b, select_conflicts=False)
    ballot.speech.ended.set()
    assert ballot.choose() is False and set(ballot.review_candidates()) == {signature(a)}


async def race_with(s, texts, reply=None, *, no_audio=False, on_review=None):
    """Exercise the opt-in full audio review and question path."""
    p = sample(s)
    p.sequence = next(s.session.timeline.serials)
    p.ended.set()
    p.review_audio = None if no_audio else [object()]
    race = Race(s.voice, None, None, policy=Policy(select_conflicts=False))
    calls = []

    async def exchange(ch, lane, speech, frames, results):
        if lane is REVIEW:
            assert await frames.get() == p.review_audio
            calls.append(lane)
            if on_review:
                on_review()
            text = reply
        else:
            text = texts[LANES.index(lane)]
        results.put_nowait((lane, text, True, clock()))

    race.exchange = exchange
    await asyncio.wait_for(race.process(p), 1)
    assert len(calls) <= 1
    return p, calls


@pytest.mark.parametrize("texts,reply,expected", [
    (("点击 File", "点击 Edit", "点击 View", "点击 Help"), "Click Edit.", "点击 Edit"),
    (("点击 File", "点击 Edit", "点击 View", "点击 File"), "点击 File", "点击 File"),
    (("搜索机器人论文", "搜索机器学习论文")*2, "搜索机器学习论文。", "搜索机器学习论文"),
    (("输入会议号 001234", "输入会议号 001235")*2, "输入会议号零零一二三四。", "输入会议号 001234"),
    ((None, "点击 File", None, "点击 Edit"), "点击 File", "点击 File"),
])
def test_full_audio_can_select_only_an_original_final(texts, reply, expected):
    async def run():
        s, r, _ = ballot_for()
        s.voice.pending.clear()
        emitted = []
        s.voice.final = lambda p, t: emitted.append(t)
        _, calls = await race_with(s, texts, reply)
        assert emitted == [expected] and calls == [REVIEW]
        assert [d["status"] for k, d in r.logs if k == "asr_review"] == ["confirmed"]
        assert expected not in repr(r.logs) and not r.events
    asyncio.run(run())


CLICKS = ("点击 File", "点击 Edit")*2


def setup():
    feedback = []
    s, r = rig(replace(BUTTON, label="File", role="MenuItem"), asr_lanes=4,
               speech_event=lambda *a: feedback.append(a))
    return s, r, feedback


FREE = "请帮我点一下 File 菜单。"
VARIANT = "请帮我点一下 Edit 菜单。"
OTHER = "请帮我点一下 Help 菜单。"


def click_plan(req, target="File"):
    return dict(kind="click", target=target, outcome=req.goal, request_id=str(req.serial), done_when="state")


def test_spare_case_difference_needs_one_original_and_cannot_rewrite_data():
    lower, title = "Could you click file please?", "Could you click File please?"
    options = {signature(lower): "A", signature("Could you click edit please?"): "B"}
    assert confirmed_lane(options, title) == "A"
    assert confirmed_lane(options, "Could you click files please?") is None
    options[signature(title)] = "C"
    assert confirmed_lane(options, "Could you click FILE please?") is None
    assert confirmed_lane(options, title) == "C"
    assert confirmed_lane({signature("输入 ABC"): "A"}, "输入 abc") is None


@pytest.mark.parametrize("texts,reply,expected", [
    ((VARIANT, FREE, FREE, FREE), None, FREE),
    (("Could you click File please?",)*3 + ("Could you click Edit please?",), None,
     "Could you click File please?"),
    ((None, FREE, VARIANT, OTHER), FREE.rstrip("。"), FREE),
    ((FREE, VARIANT)*2, FREE, FREE),
])
def test_disputed_phrase_needs_bound_intent_before_one_input(texts, reply, expected):
    async def run():
        s, r, ui = setup()
        release = asyncio.Event()
        seen = []

        async def plan(req):
            seen.append(req.goal)
            await release.wait()
            return click_plan(req)

        r.plan = plan
        async with running(s):
            p, calls = await race_with(s, texts, reply)
            await until(lambda: seen)
            assert calls == ([REVIEW] if reply else [])
            assert seen == [expected] and ("heard", expected) in ui
            assert not r.events and not r.lookups and not s.current
            decision, = [d for k, d in r.logs if k == "asr_decision"]
            assert decision["requires_intent"] and decision["outcome"] == ("review" if reply else "interpret")
            release.set()
            await until(lambda: s.current is not None and s.done.is_set())
            assert s.current.status == "verified" and len(r.events) == 1
            assert [i.query for i in r.lookups] == ["file"] and p.review_audio is None
            assert not any(t in repr(r.logs) for t in texts if t)
    asyncio.run(run())


@pytest.mark.parametrize("change", ["ignore", "clarify", "fabricated", "error", "window", "new", "stop"])
def test_disputed_phrase_has_no_local_fallback_when_planning_fails_or_is_interrupted(change):
    async def run():
        s, r, ui = setup()
        started = asyncio.Event()
        release = asyncio.Event()

        async def plan(req):
            started.set()
            await release.wait()
            if change == "error":
                raise RuntimeError(req.goal)
            if change in ("ignore", "clarify"):
                return dict(kind=change, target="", outcome="", done_when="none", request_id=str(req.serial))
            return click_plan(req, "View" if change == "fabricated" else "File")

        r.plan = plan
        async with running(s):
            p, calls = await race_with(s, (FREE, FREE, FREE, VARIANT))
            await until(started.is_set)
            assert not calls
            if change == "window":
                r.window += 1
            elif change == "new":
                s.generation += 1
            elif change == "stop":
                s.voice.partial(p, "stop")
            release.set()
            await until(lambda: not s.voice.pending)
            assert not r.events and not s.current and not r.lookups and FREE not in repr(r.logs)
            if change in ("ignore", "clarify"):
                assert ("issue", "asr_unclear") in ui
    asyncio.run(run())


@pytest.mark.parametrize("reply", ["请帮我点一下 View 菜单。", None])
def test_unconfirmed_free_form_phrases_never_enter_intent_planning(reply):
    async def run():
        s, r, ui = setup()
        _, calls = await race_with(s, (None, FREE, VARIANT, OTHER), reply)
        assert calls == [REVIEW] and not s.voice.pending and not r.lookups and not r.events
        assert not any(k in ("asr_winner", "fallback") for k, _ in r.logs)
        assert s.voice.question and s.voice.question.require_intent
        assert any(k == "question" and all(t in msg for t in (FREE, VARIANT, OTHER)) for k, msg in ui)
        assert not any(k == "asr_rejected" for k, _ in r.logs)
    asyncio.run(run())


@pytest.mark.parametrize("a,b", [
    ("请帮我看第3条记录", "请帮我看第4条记录"),
    ("请帮我打开浏览器玩2048", "请帮我打开浏览器玩2049"),
    ("请帮我看一下文档", "请帮我看一下文档里的摘要"),
    ("请帮我点一下 File 菜单", "请帮我点一下 File 菜单然后打开文件"),
    ("请帮我点一下菜单", "请帮我点一下菜单，不对"),
    ("请帮我看一下文件", "请帮我关掉这个文件"),
    ("请帮我看看文档", "请帮我把文档保存好"),
    ("请帮我创建研发周报", "请帮我创建研发日报"),
    ("Could you show the report", "Could you paste the report"),
    ("Could you show this", "Could you show my password"),
    ("Could you go back please", "Could you go forward please"),
])
def test_protected_free_form_differences_never_reach_planner(a, b):
    for x, y in ((a, b), (b, a)):
        _, _, ballot = ballot_for(x, x, x, y, select_conflicts=False)
        ballot.speech.ended.set()
        result = ballot.policy.decide(ballot.snapshot())
        assert result.action == "clarify" and not result.lane and not result.alternatives and not result.requires_intent


@pytest.mark.parametrize("answer", ["File", "第一个", "Option one"])
def test_clarify_once_then_lookup_again_and_dispatch_exactly_once(answer):
    async def run():
        s, r, ui = setup()
        async with running(s):
            p, calls = await race_with(s, CLICKS, "点击 View")
            assert calls == [REVIEW] and p.review_audio is None and not r.events
            assert any(k == "question" and "File" in msg and "Edit" in msg for k, msg in ui)
            await race_with(s, (answer, answer.lower(), answer, answer.lower()))
            await until(lambda: s.current is not None and s.done.is_set())
            assert s.current.status == "verified"
            assert [i.query for i in r.lookups] == ["file"] and len(r.events) == 1
            assert r.events[0][0] == "invoke_element" and not s.voice.question
            assert [v["status"] for k, v in r.logs if k == "asr_choice"] == ["asked", "resolved"]
            assert "点击 File" not in repr(r.logs) and "点击 Edit" not in repr(r.logs)
    asyncio.run(run())


@pytest.mark.parametrize("change", ["window", "scene", "revision", "generation", "stop", "new", "expired"])
def test_clarification_is_scoped_and_supersedable(change):
    async def run():
        s, r, ui = setup()
        async with running(s):
            _, calls = await race_with(s, CLICKS, no_audio=True)
            assert s.voice.question and not calls
            assert any(k == "asr_review_skipped" and v["reason"] == "no_full_audio" for k, v in r.logs)
            if change == "window":
                r.window += 1
            if change == "scene":
                s.scene += 1
            if change == "revision":
                s.session.timeline.revision += 1
            if change == "generation":
                s.generation += 1
            if change == "expired":
                s.voice.question = replace(s.voice.question, expires=clock()-1)
            if change == "new":
                await race_with(s, ("点击 View",)*4)
                await until(lambda: s.current is not None and s.done.is_set())
                assert [i.query for i in r.lookups] == ["view"]
            else:
                await race_with(s, (("停止" if change == "stop" else "File"),)*4)
                assert not r.events and not r.lookups
            assert not s.voice.question and not s.voice.question_timer
    asyncio.run(run())


@pytest.mark.parametrize("texts,kind", [
    (("输入 12345", "输入 12346")*2, "content"),
    (("点击保存", "点击另存为")*2, "protected"),
    (("点击设置", "不要点击设置")*2, "correction"),
    (("搜索 RSS 论文", "站内搜索 RSS 论文")*2, "query"),
    (("向左", "向右")*2, "action"),
])
def test_specific_feedback_without_private_values(texts, kind):
    async def run():
        s, r, ui = setup()
        _, calls = await race_with(s, texts)
        assert not calls and not s.voice.question and not r.events
        assert ("issue", "asr_"+kind) in ui
        assert [v["kind"] for k, v in r.logs if k == "asr_clarify"] == [kind]
        assert not any(k == "asr_rejected" for k, _ in r.logs)
        assert all(t not in repr(r.logs) for t in texts)
    asyncio.run(run())


def test_review_does_not_survive_loss_of_focus():
    async def run():
        s, r, _ = setup()
        await race_with(s, CLICKS, "点击 File", on_review=lambda: setattr(r, "window", 99))
        assert not r.lookups and not r.events and not s.voice.question
    asyncio.run(run())


def test_expiry_timer_clears_the_question_and_updates_the_panel(monkeypatch):
    async def run():
        s, r, ui = setup()
        monkeypatch.setattr("openskidive.speech.CHOICE_SECONDS", .02)
        await race_with(s, CLICKS, no_audio=True)
        await until(lambda: s.voice.question is None)
        assert any(k == "action" and "expired" in msg for k, msg in ui)
        assert not r.events
    asyncio.run(run())


@ON_WINDOWS
def test_panel_displays_all_choices_and_clears_them_on_expiry():
    from queue import SimpleQueue
    from types import SimpleNamespace
    from openskidive.launcher import Panel
    from openskidive.overlay import caption
    frames = []
    panel = SimpleNamespace(messages=SimpleQueue(), phase="Listening", action="", answer="",
                            caption="Click File", level=0, stopping=False, mode=0, mic_on=True, worker=True,
                            root=SimpleNamespace(after=lambda *_: None), poll=lambda: None, note=lambda _: None,
                            overlay=SimpleNamespace(excluded=False, subtitle=lambda *args: frames.append(args)))
    panel.header = lambda value: setattr(panel, "phase", value)
    prompt = "Which target?  1 File  /  2 Edit  /  3 View  /  4 Help  ·  Say a label or “option 1”."
    panel.messages.put(("phase", "Choose"))
    panel.messages.put(("question", prompt))
    Panel.poll(panel)
    assert frames[-1][-2:] == ("", prompt)
    image = caption(1, *frames[-1])
    panel.messages.put(("phase", "Listening"))
    panel.messages.put(("action", "Choice expired."))
    Panel.poll(panel)
    assert frames[-1][-2:] == ("Choice expired.", "")
    assert image.height > caption(1, *frames[-1]).height
