"""Reproduce the short direction stalls with recorded events and synthetic pixels."""
import asyncio
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from openskidive import board_view, voice_race
from openskidive.__main__ import Desktop
from openskidive.local_speech import BOARD_WORDS
from openskidive.metrics import clock
from openskidive.voice_race import Ballot, LANES, Race
from test_board_stream import board, finish, grid_frame, keys
from test_key_capabilities import game
from test_live_voice import sample
from test_scheduler import running, until


A, B, C, D = LANES


def setup():
    s, r, p = board()
    s.args.asr_lanes = 4
    p.quick = True
    p.acoustic = clock() - .2
    b = Ballot(s.voice, p, LANES)
    b.quiet_at = p.acoustic
    return s, r, p, b


@pytest.mark.parametrize("fragment", ["像佐", "嗯"])
def test_two_finals_dispatch_while_one_lane_is_stuck(fragment):
    # Same evidence pattern as speech 395. No original transcript is persisted.
    async def run():
        s, r, p, _ = setup()
        race = Race(s.voice, None, None)
        p.ended.set()
        p.sent = p.endpoint = clock()
        cancelled = asyncio.Event()

        async def exchange(channel, lane, speech, frames, results):
            if lane is C:
                results.put_nowait((C, "像左", False, None))
                try:
                    await asyncio.Future()
                finally:
                    cancelled.set()
            elif lane is D:
                results.put_nowait((D, fragment, True, clock()))
            else:
                await asyncio.sleep(.005)
                results.put_nowait((lane, "向左" if lane is A else "左", True, clock()))

        race.exchange = exchange
        async with running(s):
            await asyncio.wait_for(race.process(p), .8)
            await until(s.done.is_set)
            assert keys(r) == ["left"] and cancelled.is_set()
            assert r.events[0][-1] < p.endpoint + voice_race.BOARD_FINAL_WAIT
            assert not r.requests and not s.voice.pending
            assert any(k == "asr_decision" and not row["board_deadline"]
                       and row["rule"] == "board_agreement" for k, row in r.logs)
            assert any(k == "board_match" and row["matching"] == 2 for k, row in r.logs)
    asyncio.run(run())


@pytest.mark.parametrize("text", ["向右", "向左两次", "向左然后向下", "不要向左", "先别",
                                  "复制", "输入", "不", "改成", "点击", "按回车", "打开浏览器"])
def test_no_fragment_shortcut_over_an_operation_or_conflict(text):
    s, r, p, b = setup()
    p.ended.set()
    p.sent = p.endpoint = clock()
    b.update(C, "像左", False, None)
    b.update(D, text, False, None)
    b.update(A, "向左", True, clock())
    b.update(B, "左", True, clock())
    assert not p.stream_units and not r.events
    if text != "向右":
        assert not b.short_board_wait()


@pytest.mark.parametrize("scope", ["web", "editor", "long", "prefix", "clipped", "count"])
def test_short_deadline_is_scoped_to_eligible_game_directions(scope):
    s, r, p, b = setup()
    p.on_board, p.on_web = scope not in ("web", "editor"), scope == "web"
    if scope == "long":
        p.start -= 3
    if scope == "prefix":
        s.voice.prefix = ("pending",)
    if scope == "clipped":
        b.cutoffs[A] = p.acoustic - .01
    p.ended.set()
    p.sent = p.endpoint = clock()
    b.update(A, "向左两次" if scope == "count" else "向左", True, clock())
    assert not b.short_board_wait() and not p.stream_units


def test_stop_preempts_a_pair_before_injection():
    async def run():
        s, r, p, b = setup()
        async with running(s):
            b.update(C, "像左", False, None)
            b.update(A, "向左", True, clock())
            b.update(B, "左", True, clock())
            assert p.stream_units == ["left"]
            b.update(D, "停止", False, None)
            await asyncio.sleep(.01)
            assert p.stopped and not r.events
    asyncio.run(run())


def test_short_local_word_needs_a_matching_lane():
    async def run():
        s, r, p, b = setup()
        race = Race(s.voice, None, None)
        assert "左" in BOARD_WORDS and "往左" in BOARD_WORDS
        race.local.recognize = AsyncMock(return_value=("左", 999, 999))
        async with running(s):
            await race.keyword(b, b"", p.acoustic)
            assert not p.stream_units
            b.update(C, "像左", False, None)
            b.update(A, "向左", False, None)
            await until(lambda: s.phase == "board_wait")
            finish(s, p, "往左")
            await until(s.done.is_set)
            assert keys(r) == ["left"]
            assert any(k == "board_probe" and row["status"] == "matched" for k, row in r.logs)
    asyncio.run(run())


def test_narrow_dividers_survive_rescaling_but_not_occlusion():
    view = Image.new("RGB", (1320, 760), (250,)*3)
    view.paste((175,)*3, (149, 60, 530, 441))
    for i in range(16):
        x, y = 154+i%4*94, 65+i//4*94
        shade = (204, 217, 140, 230, 195, 198)[i%6]
        view.paste((shade,)*3, (x, y, x+89, y+89))
    grid = board_view.locate(view, (0, 0, *view.size))
    assert grid is not None
    original = board_view.sample(view, grid)
    assert original is not None
    view.paste("black", (20, 15, 48, 60))
    assert not board_view.changed(original, board_view.sample(view, grid))
    view.paste("black", (160, 70, 235, 146))
    assert board_view.changed(original, board_view.sample(view, grid))
    view.paste("white", grid)
    assert board_view.sample(view, grid) is None


@pytest.mark.parametrize("transpose", [True, False])
def test_margin_one_cell_wide_is_not_an_extra_row_or_column(transpose):
    image = Image.new("RGB", (840, 660), (250,)*3)
    image.paste((175,)*3, (139, 50, 642, 553))
    for i in range(16):
        x, y = 154+i%4*122, 65+i//4*122
        image.paste((210,)*3, (x, y, x+107, y+107))
    expected = (154, 65, 627, 538)
    if transpose:
        image = image.transpose(Image.Transpose.TRANSPOSE)
        expected = (65, 154, 538, 627)
    grid = board_view.locate(image, (0, 0, *image.size))
    # Portrait detection downsamples to 700px and rounds back to screen pixels.
    assert grid and max(abs(a-b) for a, b in zip(grid, expected)) <= 1
    assert board_view.sample(image, grid) is not None


@pytest.mark.parametrize("change", ["repaint", "resize", "window", "uia", "unverified"])
def test_only_verified_geometry_can_cross_turns(change):
    async def run():
        s, r, p = game()
        hints = []

        def locate(frame, viewport, cached):
            hints.append(cached)
            return Desktop.board_evidence(frame, viewport, cached)

        r.board_evidence = locate
        r.current = grid_frame()
        if change == "unverified":
            r.result = "board_unverified"
        async with running(s):
            finish(s, p, "向左")
            await until(s.done.is_set)
            assert s.key_capabilities is None and s.board_grid is not None
            previous = s.board_grid
            if change in ("window", "uia"):
                s._changed(change, clock())
            elif change == "resize":
                r.bounds = (0, 0, 188, 120)
            r.current = grid_frame(True)
            q = sample(s)
            q.on_board = True
            finish(s, q, "向上")
            await until(s.done.is_set)
            assert hints == [None, previous if change == "repaint" else None]
            assert r.checks == [("bind", 7), ("bind", 7)]
            assert keys(r) == ["left", "up"]
    asyncio.run(run())
