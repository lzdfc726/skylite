"""Replay from website navigation through UIA binding and actual visual verification.

The browser, Windows input sink and pixels are synthetic. No network or native inputs.
"""
import asyncio
from contextlib import nullcontext
import sys
from types import SimpleNamespace as NS

import pytest

from openskidive import board_view
from openskidive.__main__ import Desktop
from openskidive.metrics import clock
from openskidive.routing import Proposal
from test_board_stream import grid_frame
from test_general_tasks import replay
from test_live_voice import sample
from test_scheduler import running


@pytest.fixture
def game(monkeypatch):
    if sys.platform != "win32":
        pytest.skip("Windows browser adapter")
    from openskidive import browser, reading
    url = "https://play2048.co/"
    m = NS(UIA_DocumentControlTypeId=50030, UIA_ButtonControlTypeId=50000, UIA_EditControlTypeId=50004,
           UIA_TextControlTypeId=50020, UIA_PaneControlTypeId=50033, UIA_GroupControlTypeId=50026,
           UIA_ImageControlTypeId=50006, UIA_CustomControlTypeId=50025, UIA_TabItemControlTypeId=50019,
           UIA_AriaRolePropertyId=1, UIA_ClassNamePropertyId=2, UIA_IsOffscreenPropertyId=3,
           TreeScope_Descendants=4, UIA_IsTextEditPatternAvailablePropertyId=5,
           UIA_IsValuePatternAvailablePropertyId=6, UIA_IsInvokePatternAvailablePropertyId=7,
           UIA_IsRangeValuePatternAvailablePropertyId=8, UIA_ValueValuePropertyId=9)
    state = NS(focus_calls=0, overlay=False, switch=False, effect="tile", rechecks=0)

    def node(kind, parent, rid, role=""):
        return NS(CurrentControlType=kind, CurrentIsPassword=False, CurrentIsEnabled=True,
                  CurrentIsOffscreen=False, CurrentAriaRole=role, parent=parent, GetRuntimeId=lambda: (7, rid),
                  GetCurrentPropertyValue=lambda k: k == 7 and kind == 50000)

    doc = state.doc = node(50030, None, 1)
    doc.CurrentName = "2048"
    doc.GetCurrentPropertyValue = lambda _: url
    doc.FindFirst = lambda *_: state.overlay
    # Observed foreground hierarchy during the failing first voice command.
    group = doc
    for i in range(4):
        group = node(50026, group, i+2, "group")
    state.focus = state.button = node(50000, node(50026, group, 6, "banner"), 7, "button")
    state.input = node(50004, group, 9, "textbox")
    state.other = node(50030, None, 10)

    def restore():
        state.focus_calls += 1
        state.focus = state.other if state.switch else doc

    doc.SetFocus = restore
    ui = NS(GetFocusedElement=lambda: state.focus, CompareElements=lambda a, b: a is b,
            CreatePropertyCondition=lambda *args: args, CreateOrCondition=lambda *args: args,
            CreateAndCondition=lambda *args: args, RawViewWalker=NS(GetParentElement=lambda n: n.parent))

    def document(h, *, accepts):
        if h != 12 or not accepts(url):
            raise ValueError("unsupported_page")
        return nullcontext((m, ui, doc, url))

    s, r = replay([Proposal("arrow", {"key": "left"}), Proposal("stop", {})], asr_lanes=4)
    s.args.precompute = True
    d = Desktop(None, True)
    d.focus = r.focus
    d.on_board = r.on_board = lambda h: h == 12
    r.confirm_board, r.bind_board = d.confirm_board, d.bind_board

    def recheck(window, identity):
        state.rechecks += 1
        return d.recheck_board(window, identity)

    def frame():
        changed = (state.effect != "sidebar" and len(r.events) % 2) or (
            state.effect == "new_position" and state.focus_calls)
        f = grid_frame(bool(changed), r.window)
        if state.effect == "missing":
            f.pixels.paste("white", (0, 0, *f.pixels.size))
        if state.effect == "focus_ring" and state.focus_calls:
            f.pixels.paste("white", (0, 0, 35, 100))
        if state.effect == "sidebar" and r.events:
            f.pixels.paste("white", (20, 35, 44, 104))
        return f

    def inject(name, args, window, point):
        assert name == "arrow" and point is None and window == 12 and state.focus is doc
        r.events.append(("record", name, args, clock()))
        if state.effect == "edit":
            state.focus = state.input

    def browse(app, address):
        assert address == url
        r.window = 12

    r.win = NS(title=lambda h: "2048" if h == 12 else "", inject=inject)
    r.read, r.screen, r.region = frame, r, r.game_region
    r.board_evidence, r.board_key, r.recheck_board = d.board_evidence, d.board_key, recheck
    r.target = lambda *_: None
    r.step = lambda t, f, a: Desktop.step(r, t, f, a)
    r.verify = lambda t: Desktop.verify(r, t)
    backend = NS(ready=lambda _: True, browse=browse)
    web = NS(enabled=True, apps=NS(browser=lambda: 1, backend=backend), focus=r.focus, quit=lambda: False)
    r.web_action = lambda t, a, c: Desktop.web_action(web, t, a, c)
    monkeypatch.setattr(reading, "_document", document)
    monkeypatch.setattr(browser, "_automation", lambda: nullcontext((m, ui)))
    monkeypatch.setattr(browser.win, "foreground", r.focus)

    async def talk(text):
        p = sample(s)
        p.quick = p.on_board = r.on_board(r.window)
        s.voice.final(p, text)
        await asyncio.wait_for(s.done.wait(), 4)

    async def run(text):
        async with running(s):
            if not text.startswith("打开浏览器"):
                await talk("打开2048")
                assert s.current.status == "page_ready"
            await talk(text)
            return s.current.status
    state.run, state.events, state.log, state.desktop = run, r.events, r.logs, d
    return state


@pytest.mark.parametrize("text,count", [("向左", 1), ("左下", 2), ("向左两次", 2),
                                        ("按一下左方向键", 1), ("打开浏览器打开2048然后向左", 1),
                                        ("打开浏览器玩2048", 1)])
@pytest.mark.parametrize("editable", [False, True])
def test_keyboard_paths_share_one_gate(game, text, count, editable):
    if editable:
        game.focus = game.input
    status = asyncio.run(game.run(text))
    if editable:
        assert status == "board_input_focused" and not game.events and game.focus_calls == 0
    else:
        assert status == ("stopped" if text == "打开浏览器玩2048" else "verified")
        assert game.focus_calls == 1 and len(game.events) == count and game.rechecks == count-1
        assert [x["reason"] for k, x in game.log if k == "board_guard"] == ["focus_restored"]
        keys = [x for k, x in game.log if k == "board_key"]
        assert len(keys) == count and all(x["grid_located"] for x in keys)
        assert len({x["step"] for x in keys}) == count


@pytest.mark.parametrize("case,status", [("overlay", "board_overlay"), ("switch", "board_document_changed"),
                                         ("no_focus", "board_focus_unverified")])
def test_recovery_is_bounded_and_never_blindly_replays(game, case, status):
    if case == "no_focus":
        game.doc.SetFocus = lambda: setattr(game, "focus_calls", game.focus_calls+1)
    else:
        setattr(game, case, True)
    assert asyncio.run(game.run("左下")) == status
    assert not game.events and game.focus_calls == (0 if game.overlay else 1)


def test_sidebar_repaint_cannot_complete_or_repeat_a_move(game):
    game.effect = "sidebar"
    assert asyncio.run(game.run("向左两次")) == "direction_unchanged"
    assert len(game.events) == 1


def test_counted_keys_stop_if_an_editor_takes_focus(game):
    game.effect = "edit"
    assert asyncio.run(game.run("向左两次")) == "board_input_focused"
    assert len(game.events) == game.focus_calls == game.rechecks == 1


@pytest.mark.parametrize("enabled", [False, True])
def test_preview_or_cancel_before_recovery_cannot_move_focus(game, enabled):
    game.desktop.enabled = enabled
    with pytest.raises(ValueError, match="board_context_changed" if enabled else "board_control_focused"):
        game.desktop.bind_board(12, None, lambda: False)
    assert not game.events and game.focus_calls == 0


@pytest.mark.parametrize("effect,status,count", [("missing", "board_not_located", 0),
                                                 ("focus_ring", "stopped", 1),
                                                 ("new_position", "target_changed", 0)])
def test_automatic_moves_require_the_same_visible_tiles(game, effect, status, count):
    game.effect = effect
    assert asyncio.run(game.run("打开浏览器玩2048")) == status
    assert len(game.events) == count
    if effect == "missing":
        assert game.focus_calls == 0


def test_no_visual_receipt_stops_manual_repeats(game):
    game.effect = "missing"
    assert asyncio.run(game.run("向左两次")) == "board_unverified"
    assert len(game.events) == 1


def test_gradient_tiles_and_shadows_preserve_grid_geometry():
    from PIL import Image, ImageDraw
    view = Image.new("RGB", (1320, 760), "white")
    draw = ImageDraw.Draw(view)
    x, y = 418, 195
    draw.rectangle((x-8, y-8, x+380, y+380), fill=(142,)*3)
    for row in range(4):
        for col in range(4):
            l, t = x+95*col, y+95*row
            for i in range(87):
                shade = 182+i//2
                draw.line((l, t+i, l+86, t+i), fill=(shade,)*3)
            draw.text((l+40, t+40), "4", fill="black")
    box = board_view.locate(view, (0, 0, *view.size))
    assert box and max(abs(a-b) for a, b in zip(box, (x, y, x+372, y+372))) <= 2
    assert board_view.sample(view, box) is not None


def test_ambiguous_grid_never_uses_window_as_receipt():
    from PIL import Image
    view = Image.new("RGB", (384, 120), "white")
    assert board_view.locate(view, (0, 0, *view.size)) is None
    for x in (0, 192):
        view.paste(grid_frame().pixels, (x, 0))
    assert board_view.locate(view, (0, 0, *view.size)) is None


@pytest.mark.parametrize("app", ["VS Code", "Word", "Browser"])
def test_keyboard_focus_must_not_move_between_repeats(app):
    async def run():
        s, r = replay([])
        r.read_key_focus = lambda _: (app, 50030, (1, 21+len(r.events)), None)
        async with running(s):
            s.voice.final(sample(s), "向左两次")
            await asyncio.wait_for(s.done.wait(), 2)
            assert s.current.status == "key_focus_changed" and len(r.events) == 1
    asyncio.run(run())
