"""Replay the whole spoken request, with real .docx files and no desktop injection."""
import asyncio
from unittest.mock import AsyncMock

from docx import Document
import pytest

from openskidive import notes
from openskidive.audio import Chunk, SILENCE
from openskidive.metrics import clock
from openskidive.routing import commands
from openskidive.shortcuts import document_request
from openskidive.voice_race import LANES, REVIEW, Race, signature
from test_command_consensus import ballot_for
from test_document_drafts import issue, setup
from test_live_voice import sample
from test_scheduler import running, until


ORIGINAL = "帮我打开Word文档，输入一二三四五"
SPACED = "帮我打开 Word 文档，输入 12345。"
COMPACT = "帮我打开 Word 文档输入12345"
OPEN = "帮我打开 Word 文档。"


@pytest.mark.parametrize("text", [
    ORIGINAL, SPACED, COMPACT, "帮我打开 Word 文档。然后输入 1 2 3 4 5。",
    "帮我打开 Word 文档，输入一、二、三、四、五。", "Open Word document and type 12345.",
])
def test_full_utterance_signature_and_command(text):
    assert signature(text) == ("dictate", "auto", "12345")
    assert commands(text) == [text] and document_request(text) is None


@pytest.mark.parametrize("text,expected", [
    ("帮我打开Word文档，输入零零幺二三", "00123"),
    ("打开Word文档，输入“一二三四五”。", "一二三四五"),
    ("新建空白文档，然后写入“Hello  World!”。", "Hello  World!"),
    ("打开 Word 文档，输入 AbC  dEf", "AbC  dEf"),
    ("Open a new Word document, then type 007", "007"),
])
def test_write_and_read_back_verbatim(tmp_path, text, expected):
    async def run():
        s, r = setup(tmp_path)
        async with running(s):
            await issue(s, text)
            assert s.current.status == "verified" and s.current.name == "write_document", r.logs
            assert [p.text for p in Document(s.document).paragraphs] == [expected]
            assert r.opened == [s.document] and len(list(tmp_path.iterdir())) == 1
            assert not r.draft.called and not r.requests and not r.events
            assert text not in repr(r.logs) and text not in repr(s.history)
    asyncio.run(run())


@pytest.mark.parametrize("candidates", [
    (ORIGINAL, SPACED, COMPACT, SPACED), (SPACED, SPACED, COMPACT, COMPACT),
])
def test_previous_two_one_one_and_two_two_reach_one_execution(tmp_path, candidates):
    async def run():
        s, r = setup(tmp_path, asr_lanes=4)
        race = Race(s.voice, None, None)
        speech = sample(s)
        speech.ended.set()
        async def exchange(ch, lane, speech, frames, results):
            assert lane is not REVIEW
            results.put_nowait((lane, candidates[LANES.index(lane)], True, clock()))
        race.exchange = exchange
        async with running(s):
            await race.process(speech)
            await until(lambda: s.current is not None and s.done.is_set())
            assert s.current.status == "verified"
            assert r.opened == [s.document] and len(list(tmp_path.iterdir())) == 1
            assert [p.text for p in Document(s.document).paragraphs] == ["12345"]
            assert not any(k == "asr_review" for k, _ in r.logs)
    asyncio.run(run())


def test_three_short_prefixes_cannot_open_a_file_before_long_lane_finishes():
    _, _, b = ballot_for(OPEN, OPEN, OPEN, select_conflicts=False)
    b.speech.ended.set()
    assert b.choose() is None and b.choose(expired=True) is False
    b.update(LANES[3], ORIGINAL, True, clock())
    assert b.choose() is False
    assert b.review_candidates() == {signature(ORIGINAL): LANES[3]}


def test_pause_after_a_long_clause_keeps_two_streams_for_the_body():
    async def run():
        ctrl, _, b = ballot_for()
        race = Race(ctrl.voice, None, None)
        speech = b.speech
        speech.start = clock() - 3
        speech.acoustic = speech.start + 1.5
        queues = {lane: asyncio.Queue() for lane in LANES}
        speech.audio.put_nowait(("voice", [Chunk(SILENCE, speech.acoustic + .39)]))
        job = asyncio.create_task(race.fanout(b, queues, asyncio.Queue()))
        try:
            await until(lambda: LANES[1] in b.cutoffs)
            assert set(b.cutoffs) == set(LANES[:2])
            speech.acoustic += .8
            speech.audio.put_nowait(("end", [Chunk(SILENCE, speech.acoustic + .6)]))
            await job
            assert b.eligible() == set(LANES[2:])
        finally:
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)
    asyncio.run(run())


def test_two_full_lanes_disagree_only_an_original_complete_candidate_can_win():
    _, _, b = ballot_for(OPEN, OPEN, SPACED, SPACED.replace("5", "8"), select_conflicts=False)
    b.speech.ended.set()
    b.cutoffs = {lane: b.speech.last - 1 for lane in LANES[:2]}
    assert b.choose() is False
    assert set(b.review_candidates()) == {signature(ORIGINAL), signature(SPACED.replace("5", "8"))}


@pytest.mark.parametrize("answer,accepted", [(ORIGINAL, True), (OPEN, False),
                                            (SPACED.replace("5", "8"), False), ("", False)])
def test_replay_can_only_confirm_a_whole_original_number(answer, accepted):
    async def run():
        other = SPACED.replace("5", "9")
        ctrl, rig, ballot = ballot_for(ORIGINAL, other, SPACED, other, select_conflicts=False)
        ballot.speech.ended.set()
        assert ballot.choose() is False
        race = Race(ctrl.voice, None, None)
        async def exchange(ch, lane, speech, frames, results):
            assert lane is REVIEW
            assert await frames.get() == speech.review_audio and await frames.get() is None
            results.put_nowait((lane, answer, True, clock()))
        race.exchange = exchange
        winner = await race.review(ballot, set(race.slots[:4]))
        assert winner == (LANES[2] if accepted else None)
        assert not rig.events
    asyncio.run(run())


@pytest.mark.parametrize("other", ["新建空白文档输入12345", "不要打开Word文档输入12345",
                                   ORIGINAL + "然后关闭", ORIGINAL + "不对", "点击保存", OPEN + "输入密码"])
def test_wrong_destination_or_extra_action_is_not_a_vote(other):
    _, _, b = ballot_for(ORIGINAL, SPACED, COMPACT, other, select_conflicts=False)
    b.speech.ended.set()
    assert b.choose() is False and not b.review_candidates()


def test_selected_document_keeps_original_and_appends_once(tmp_path):
    original = tmp_path / "source.docx"
    doc = Document()
    doc.add_paragraph("Old paragraph")
    doc.save(original)
    before = original.read_bytes()
    async def run():
        s, r = setup(tmp_path, document=original)
        async with running(s):
            await issue(s, ORIGINAL)
            assert s.current.status == "verified" and s.document != original
            assert r.opened == [s.document] and original.read_bytes() == before
            assert [p.text for p in Document(s.document).paragraphs] == ["Old paragraph", "12345"]
    asyncio.run(run())


@pytest.mark.parametrize("case", ["preview", "missing", "focus", "changed", "cancel", "viewer"])
def test_no_wrong_document_and_no_second_save(tmp_path, monkeypatch, case):
    async def run():
        s, r = setup(tmp_path)
        r.enabled = case != "preview"
        original = notes.append_text
        loop = asyncio.get_running_loop()
        def append(source, text):
            if case == "focus":
                r.window = 88
            elif case == "changed":
                s.document = tmp_path / "other.docx"
            elif case == "cancel":
                loop.call_soon_threadsafe(s.cancel, "stopped")
            return original(source, text)
        monkeypatch.setattr(notes, "append_text", append)
        r.open_document = AsyncMock(side_effect=OSError())
        async with running(s):
            await issue(s, "在当前文档中输入12345" if case == "missing" else ORIGINAL)
            if case == "viewer":
                assert s.current.status == "copy_saved" and r.open_document.await_count == 1
                assert len(list(tmp_path.iterdir())) == 1
            else:
                assert not list(tmp_path.iterdir()) and not r.open_document.called
    asyncio.run(run())
