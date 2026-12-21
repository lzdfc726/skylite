"""Voice shortcuts must be explicit, bounded and bound to the current executor."""
import asyncio

import pytest

from openskidive.routing import commands, route, Proposal
from openskidive.speech import classify
from openskidive.shortcuts import resolve_document, tab_index
from test_live_voice import sample
from test_scheduler import make, running, begin, until, frame


def intent(command):
    parts = commands(command)
    assert len(parts) == 1
    owner, proposal = route(parts[0], None, 1, ())
    assert classify(command) == "command"
    assert owner == "local"
    return proposal


@pytest.mark.parametrize("text,key,count", [
    ("按一下左方向键", "left", 1), ("按右键三下", "right", 3),
    ("向下两步", "down", 2), ("上箭头", "up", 1),
    ("Press the right arrow key.", "right", 1), ("Left arrow twice.", "left", 2),
    ("Press Enter", "enter", 1), ("按回车键", "enter", 1), ("Press Tab.", "tab", 1),
    ("Control C", "ctrl+c", 1), ("Ctrl+V", "ctrl+v", 1), ("全选", "ctrl+a", 1),
    ("Press Control S.", "ctrl+s", 1), ("Press Shift Tab", "shift+tab", 1),
])
def test_keys(text, key, count):
    p = intent(text)
    assert p.name == "press_key" and p.args["key"] == key and p.args.get("count", 1) == count


@pytest.mark.parametrize("text,expected", [
    ("切换到下一个标签页", "next"), ("上一个标签", "previous"),
    ("切换到第三个标签页", "3"), ("Switch to the previous tab.", "previous"),
    ("Next tab.", "next"), ("Switch to the OpenReview tab.", "title:openreview"),
    ("切换到2048的标签页", "title:2048"), ("Press Control Tab.", "next"),
    ("Ctrl+Shift+Tab", "previous"), ("Go to the last tab", "last"),
])
def test_tabs(text, expected):
    p = intent(text)
    assert p == Proposal("switch_tab", {"target": expected})


def test_tab_ambiguity_wraparound_and_missing():
    names = ["OpenReview 2025", "OpenReview 2026", "Play 2048"]
    assert tab_index(names, 2, "next") == 0
    assert tab_index(names, 0, "previous") == 2
    assert tab_index(names, 0, "title:2048") == 2
    with pytest.raises(ValueError, match="ambiguous_tab"):
        tab_index(names, 0, "title:openreview")
    with pytest.raises(ValueError, match="tab_missing"):
        tab_index(names, 0, "4")
    with pytest.raises(ValueError, match="only_tab"):
        tab_index(["one"], 0, "next")


def test_document_selection_and_paths(tmp_path):
    base = tmp_path/"notes"
    base.mkdir()
    latest = base/"Note-20261216-210000-123abc.docx"
    latest.touch()
    selected = tmp_path/"Project Plan.docx"
    selected.touch()
    assert intent("Open Word").name == "open_application"
    for text in ["打开文档", "Open the document", "打开刚才的文档", "Open the Word document"]:
        args = intent(text).args
        assert resolve_document(args, selected, base, []) == selected
        assert resolve_document(args, None, base, []) == latest
    named = intent("Open the Project Plan document").args
    assert resolve_document(named, None, base, [tmp_path]) == selected
    assert resolve_document(intent("打开文档Project Plan").args, None, base, [tmp_path]) == selected
    with pytest.raises(ValueError, match="invalid_document"):
        intent("Open document ../project")
    (tmp_path/"Project-Plan.docx").touch()
    with pytest.raises(ValueError, match="ambiguous_document"):
        resolve_document(named, None, base, [tmp_path])
    with pytest.raises(ValueError, match="document_missing"):
        resolve_document(intent("打开财报文档").args, None, base, [tmp_path])


def test_non_game_key_interruption_and_restricted_model():
    async def run():
        s, r = make(scheduler=True, precompute=False)
        async with running(s):
            s.voice.final(sample(s), "Press left arrow 10 times.")
            await until(lambda: r.events)
            s.voice.final(sample(s), "Stop")
            await asyncio.sleep(.2)
            assert len(r.events) == 1 and r.events[0][1] == "press_key"
            assert not r.requests and s.current.status == "stopped"
            assert begin(s, "按左键21下").status == "invalid_arguments"

            async def forged(req, mark):
                return Proposal("press_key", {"key": "enter"})
            r.decide = forged
            r.current = frame()
            begin(s, "Look at the photo")
            await until(s.done.is_set)
            assert s.current.status == "invalid_proposal" and len(r.events) == 1
    asyncio.run(run())


@pytest.mark.parametrize("onset,active,expected", [
    (False, False, None), (False, True, None), (True, False, None), (True, True, "right")])
def test_homophone_is_confined_to_active_board(onset, active, expected):
    async def run():
        s, r = make(scheduler=True, precompute=False)
        r.on_board = lambda _: active
        async with running(s):
            p = sample(s)
            p.on_board = onset
            s.voice.final(p, "享有。")
            if expected:
                await until(s.done.is_set)
                assert r.events[0][2]["key"] == expected
                assert s.current.board_only
            else:
                assert not s.current and not r.events
    asyncio.run(run())


def test_explicit_arrow_does_not_choose_another_direction_when_stalled():
    async def run():
        s, r = make(scheduler=True, precompute=False)
        r.result = "board_stalled"
        async with running(s):
            s.voice.final(sample(s), "向左。")
            await until(s.done.is_set)
            assert s.current.status == "direction_unchanged"
            assert len(r.events) == 1 and not r.requests
    asyncio.run(run())


def test_two_directions_in_a_single_utterance_are_kept_in_order():
    async def run():
        s, r = make(scheduler=True, precompute=False)
        r.read = lambda: frame()
        r.result = "board_stalled"
        async with running(s):
            s.voice.final(sample(s), "向左，向右。")
            await until(s.done.is_set)
            assert [v[2]["key"] for v in r.events] == ["left", "right"]
            assert not r.requests
    asyncio.run(run())


def test_document_and_tab_sequence_no_leak(tmp_path):
    async def run():
        path = tmp_path/"Demo words.docx"
        path.touch()
        s, r = make(scheduler=True, precompute=False, document=path)
        r.read = lambda: frame()
        calls = []

        async def switch(turn, target, current):
            assert current()
            calls.append(target)
            return "verified", "Page title"

        async def open_doc(turn, file, current):
            assert current()
            calls.append(file)
            return "document_ready"
        r.switch_tab, r.open_document = switch, open_doc
        async with running(s):
            s.voice.final(sample(s), "Switch to the next tab then open the document")
            await until(s.done.is_set)
            assert calls == ["next", path] and not r.requests
            assert "Demo words" not in repr(r.logs)
            assert s.current.status == "document_ready"
            r.enabled = False
            s.voice.final(sample(s), "Open the document")
            await until(s.done.is_set)
            assert s.current.status == "preview" and calls == ["next", path]
    asyncio.run(run())
