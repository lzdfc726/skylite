"""Default multi-lane selection with offline transcripts and recording adapters."""
import asyncio
from dataclasses import replace
from itertools import permutations

from docx import Document
import pytest

from openskidive.asr_decision import Policy
from openskidive.asr_semantics import atomic_key
from openskidive.metrics import clock
from openskidive.voice_race import LANES, REVIEW, Race
from test_command_consensus import ballot_for
from test_document_drafts import setup
from test_general_tasks import replay
from test_live_voice import sample
from test_native_desktop import BUTTON, rig
from test_phase12 import catalog, NOTEPAD
from test_scheduler import running, until
from test_web_stream import browser, utterance


async def deliver(s, r, texts, speech=None):
    p = speech or sample(s)
    p.sent = p.endpoint = clock()
    p.ended.set()
    race = Race(s.voice, None, None)
    requested = []

    async def exchange(channel, lane, speech, frames, results):
        requested.append(lane)
        if lane is not REVIEW:
            results.put_nowait((lane, texts[LANES.index(lane)], True, clock()))

    race.exchange = exchange
    await asyncio.wait_for(race.process(p), 1)
    assert REVIEW not in requested
    assert not any(k in ("asr_review", "asr_choice", "asr_clarify") for k, _ in r.logs)
    assert not s.voice.question


@pytest.mark.parametrize("a,b", [
    ("点击保存", "点击另存为"), ("按回车", "按右"), ("切换到知乎", "切换到谷歌"),
    ("关闭 VS Code", "关闭 Word"), ("打开计算器", "打开记事本"),
    ("搜索 GOOG", "搜索 GOOGL"), ("搜索 RSS 论文", "站内搜索 RSS 论文"),
    ("输入 00123", "输入 00124"), ("输入 A B", "输入 AB"), ("输入 Apple", "输入 apple"),
    ("输入会议号 001234", "输入会议号 001235"), ("前进", "后退"),
    ("向上滚动三格", "向下滚动两格"), ("我想看看知乎", "我想看看谷歌"),
    ("点击 File 菜单", "点击 File 菜单然后关闭"), ("创建一份研发周报", "创建一份研发日报"),
])
def test_complete_conflict_always_selects_one_original_independent_of_order(a, b):
    _, _, ballot = ballot_for(a, b, a, b)
    ballot.speech.ended.set()
    snap = ballot.snapshot()
    winners = set()
    for order in permutations(snap.candidates):
        d = Policy().decide(replace(snap, candidates=order))
        assert d.action == "accept" and d.lane
        assert a not in repr(d.metrics()) and b not in repr(d.metrics())
        winners.add(d.lane)
    assert len(winners) == 1
    assert ballot.finals[ballot.choose()][0] in (a, b)


@pytest.mark.parametrize("texts,expected", [
    (("点击 File", "点击 Edit", "点击 File", "点击 View"), "点击 File"),
    (("点击设置", "点击设置", "点击设置", "点击显示"), "点击设置"),
    (("点击 ", "点击 ", "点击 ", "点击 编辑"), "点击 编辑"),
    (("打开 Word 文档",)*3 + ("打开 Word 文档输入00123",), "打开 Word 文档输入00123"),
    (("输入会议号 001234",)*3 + ("输入会议号 001235",), "输入会议号 001234"),
    (("点击 File", "点击 Edit", "点击 View", "点击 Help"), "点击 Help"),
])
def test_complete_original_wins_without_combining_operands(texts, expected):
    _, _, b = ballot_for(*texts)
    b.speech.ended.set()
    assert b.finals[b.choose()][0] == expected


@pytest.mark.parametrize("a,b,action", [
    ("打开计算器", "打开记事本", "open_application"),
    ("搜索谷歌股票", "搜索港股", "web_search"),
    ("向左", "向右", "press_key"),
])
def test_default_winner_uses_one_normal_execution_path(a, b, action):
    async def run():
        s, r = replay([], asr_lanes=4)
        r.apps.catalog = catalog()
        async with running(s):
            await deliver(s, r, (a, b)*2)
            await until(lambda: s.current is not None and s.done.is_set())
            assert [e[1] for e in r.events] == [action] and not r.requests
            args = r.events[0][2]
            if action == "open_application":
                assert r.apps.catalog.resolve(args["name"]) == NOTEPAD
            elif action == "web_search":
                assert args["query"] == "港股"
            else:
                assert args["key"] == "right"
    asyncio.run(run())


def test_conflicting_native_click_still_binds_the_winning_control():
    async def run():
        s, r = rig(replace(BUTTON, label="File", role="MenuItem"), asr_lanes=4)
        async with running(s):
            await deliver(s, r, ("点击 Edit", "点击 File")*2)
            await until(lambda: s.current is not None and s.done.is_set())
            assert [item.query for item in r.lookups] == ["file"]
            assert s.current.status == "verified" and len(r.events) == 1
    asyncio.run(run())


def test_dictation_tie_preserves_the_original_digits_once(tmp_path):
    async def run():
        s, r = setup(tmp_path, asr_lanes=4)
        texts = ("打开 Word 文档输入00123", "打开 Word 文档输入00124")*2
        async with running(s):
            await deliver(s, r, texts)
            await until(lambda: s.current is not None and s.done.is_set())
            assert r.opened == [s.document]
            assert [p.text for p in Document(s.document).paragraphs] == ["00124"]
            assert not any(t in repr(r.logs) for t in texts)
    asyncio.run(run())


@pytest.mark.parametrize("texts,expected", [
    (("前进", "后退")*2, "back"), (("向上滚动", "向下滚动")*2, "down"),
])
def test_browser_direction_tie_is_sent_once(texts, expected):
    async def run():
        s, r = browser()
        s.args.asr_lanes = 4
        p = utterance(s)
        p.quick = True
        async with running(s):
            await deliver(s, r, texts, p)
            await until(lambda: s.current is not None and s.done.is_set())
            assert [e[2]["direction"] for e in r.events] == [expected]
    asyncio.run(run())


def test_web_final_cannot_replay_or_reverse_an_outstanding_scroll():
    async def run():
        s, r = browser()
        s.args.asr_lanes = 4
        p = utterance(s)
        p.quick = True
        release = asyncio.Event()

        async def verify(turn):
            await release.wait()
            return "verified"

        r.verify = verify
        async with running(s):
            s.stream_update(p, ["scroll down"], final=False)
            await until(lambda: len(r.events) == 1)
            await deliver(s, r, ("向上滚动", "向上滚动两格")*2, p)
            assert not s.done.is_set()
            release.set()
            await until(s.done.is_set)
            assert s.current.status == "verified"
            assert [e[2]["direction"] for e in r.events] == ["down"]
    asyncio.run(run())


def test_no_auto_choice_from_negation_clipped_or_partial_audio():
    assert atomic_key("点击") is None
    _, _, b = ballot_for("点击设置", "不要点击设置", "点击设置", "点击设置")
    b.speech.ended.set()
    assert not b.choose()
    _, _, b = ballot_for("点击设置", "点击显示", "点击菜单")
    b.speech.ended.set()
    b.cutoffs[LANES[0]] = b.speech.last-1
    assert b.choose() is None
    assert b.choose(expired=True) in LANES[1:3]
