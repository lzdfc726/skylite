"""Replay speech, screen, UIA and receipt ordering. No OS input or model access."""
import asyncio
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest
from PIL import Image

from openskidive.metrics import clock
from openskidive.scheduler import Event
from openskidive.session_timeline import SessionTimeline, visual_change
from openskidive.visual import click_sample, sample, verify
from test_live_voice import utterance
from test_scheduler import begin, cache, frame, make, running, until


def menu():
    view = frame()
    view.pixels.paste("white", (32, 16, 48, 32))
    return view


def test_time_anchor_is_causal_bounded_and_window_specific():
    timeline = SessionTimeline()
    for i in range(500):
        image = frame()
        image.at = i / 30
        timeline.remember(image, 1, image.pixels)
    last = timeline.views[-1]
    assert len(timeline.views) <= 91
    assert timeline.anchor(last.at - .01, 7) is timeline.views[-2]
    assert timeline.anchor(last.at + .4, 7) is None
    assert timeline.anchor(last.at, 8) is None
    assert last.thumbnail is timeline.views[-2].thumbnail
    image = frame(window=8)
    image.at = last.at + .01
    timeline.remember(image, 2, image.pixels)
    assert timeline.anchor(image.at, 7) is None


def test_local_menu_invalidation_ignores_caret():
    s, r = make()
    cache(s, "CVPR")
    scene = s.scene
    blink = frame()
    blink.pixels.paste("white", (33, 18, 34, 31))
    s.observe(blink)
    assert s.cache and s.scene == scene
    view = menu()
    assert visual_change(r.current.pixels, view.pixels) == "local"
    s.observe(view)
    assert s.scene == scene + 1 and s.cache is None
    assert any(e.kind == "scene_changed" and e.status == "local" for e in s.session.timeline.events)


def test_delayed_asr_binds_to_original_view_and_rejects_reordered_item():
    async def run():
        s, r = make(scheduler=True, precompute=False)
        # Feed a fresh view sampled before the first two voice frames.
        r.current = frame()
        s.tick()
        await asyncio.sleep(.045)
        utterance(s, 5)
        speech = next(iter(s.voice.pending))
        assert speech.view and speech.view.at <= speech.start
        s.voice.partial(speech, "点击第")
        r.current = menu()
        s.tick()
        assert speech.view.scene != s.scene
        speech.sent = speech.final_at = clock()
        async with running(s):
            s.voice.final(speech, "点击第一项")
            await until(s.done.is_set)
            assert s.current.status == "target_changed"
            assert not r.events and not r.requests
        entries = [e for e in s.session.timeline.events if e.speech == speech.sequence]
        assert {e.kind for e in entries} >= {
            "voice_started", "voice_partial", "voice_ended", "voice_final", "speech_bound"}
        assert "点击" not in repr(entries) + repr(r.logs)
        assert next(e for e in entries if e.kind == "voice_started").occurred_at == speech.start
        row = next(data for kind, data in r.logs if kind == "speech")
        assert row["speech_id"] == speech.sequence and row["anchor_scene"] == speech.view.scene
        assert row["start_to_detection_ms"] <= row["start_to_partial_ms"]
    asyncio.run(run())


def test_prepare_during_verification_and_consume_only_after_receipt():
    async def run():
        s, r = make()
        release = asyncio.Event()

        async def hold(turn):
            await release.wait()
            return "verified"

        r.verify = hold
        r.prepared.set()
        async with running(s):
            t = begin(s, "下一页，然后点击第一项")
            await until(lambda: s.session.timeline.revision == 1)
            first = s.committed.serial
            async def first_item(req):
                r.prepares.append(req)
                return [dict(label="第一项", x=300, y=400)]
            r.prepare = first_item
            r.current = menu()
            await until(lambda: s.cache)
            assert not s.done.is_set() and len(r.events) == 1
            assert s.cache[0].revision == 1 and s.cache[0].scene == s.scene
            assert len(r.prepares) == 1
            release.set()
            await until(lambda: s.waiting_frame)
            assert len(r.events) == 1
            r.current = menu()
            await until(s.done.is_set)
            assert t.status == "verified" and s.owner == "precomputed"
            assert [x[1] for x in r.events] == ["navigate", "click"]
            commits = [e for e in s.session.timeline.events if e.kind == "action_committed"]
            assert commits[1].parent == commits[0].action == first
            assert s.session.timeline.revision == 2 and not r.requests
    asyncio.run(run())


@pytest.mark.parametrize("enabled", [False, True])
def test_speech_can_pause_execution_while_private_screen_cache_warms(enabled):
    async def run():
        s, r = make(scheduler=True, precompute=enabled)
        r.prepared.set()
        utterance(s, 5)
        assert not s.ready.is_set()
        s.changed_at = 0
        async with running(s):
            if enabled:
                await until(lambda: s.cache)
            else:
                await asyncio.sleep(.035)
            assert bool(r.prepares) == enabled and not r.events
            s.voice.partial(next(iter(s.voice.pending)), "停止")
            assert not r.events and s.commands.empty()
    asyncio.run(run())


def test_interrupted_receipt_cannot_start_second_step():
    async def run():
        s, r = make(precompute=False)
        release = asyncio.Event()

        async def hold(turn):
            await release.wait()
            return "verified"

        r.verify = hold
        async with running(s):
            t = begin(s, "下一页，然后点击第一项")
            await until(lambda: s.session.timeline.revision == 1)
            s.cancel("interrupted")
            r.current = menu()
            release.set()
            await asyncio.sleep(.05)
            assert t.status == "interrupted" and len(r.events) == 1
            assert not r.requests and s.commands.empty()
            assert any(e.kind == "interrupted" for e in s.session.timeline.events)
    asyncio.run(run())


def test_failed_predecessor_cannot_release_a_warm_candidate():
    async def run():
        s, r = make()
        release = asyncio.Event()

        async def hold(turn):
            await release.wait()
            return "unverified_step"

        r.verify = hold
        r.prepared.set()
        async with running(s):
            t = begin(s, "下一页，然后点击 CVPR")
            await until(lambda: s.session.timeline.revision == 1)
            r.current = menu()
            await until(lambda: s.cache)
            release.set()
            await until(s.done.is_set)
            assert t.status == "unverified_step" and not s.cache and len(r.events) == 1
    asyncio.run(run())


def test_late_prediction_after_input_identical_pixels_never_resurrected():
    async def run():
        s, r = make()
        s.changed_at = 0
        s.tick()
        old = s.background
        async with running(s):
            begin(s, "下一页")
            await until(s.done.is_set)
            r.current = frame()
            s.tick()
            assert old.scene == s.scene and old.revision != s.session.timeline.revision
            s.handle(Event("prepare", old, ("late",)))
            assert s.cache is None
    asyncio.run(run())


def test_uia_focus_changes_invalidate_an_identical_screen():
    async def run():
        s, r = make(precompute=False)
        focus = ("Word", 3)
        r.read_ui_state = lambda window: focus
        async with running(s):
            await until(lambda: s.ui_state == focus)
            cache(s, "Insert")
            previous = s.scene
            focus = ("Word", 4)
            s.ui_next = 0
            await until(lambda: s.scene != previous)
            assert not s.cache and not r.events
            assert any(e.status == "uia" for e in s.session.timeline.events)
    asyncio.run(run())


def test_dispatch_rechecks_uia_before_next_poll():
    async def run():
        s, r = make(precompute=False)
        s.ui_state = (1, 2)
        r.read_ui_state = lambda window: (1, 3)
        s.ui_next = clock() + 5
        cache(s, "CVPR")
        t = begin(s, "点击 CVPR")
        async with running(s):
            await until(s.done.is_set)
            assert t.status == "target_changed" and not r.events
    asyncio.run(run())


@pytest.mark.parametrize("browser_window", [True, False])
def test_focus_reader_uses_identity_and_tab_state_only(monkeypatch, browser_window):
    from openskidive import browser, word
    from openskidive.__main__ import Desktop
    tab = NS(CurrentControlType=5, GetRuntimeId=lambda: (1, 12),
             GetCurrentPropertyValue=lambda _: True)
    api = NS(GetFocusedElement=lambda: tab)
    constants = NS(UIA_TabItemControlTypeId=5, UIA_SelectionItemIsSelectedPropertyId=6)
    monkeypatch.setattr(browser, "_automation", lambda: nullcontext((constants, api)))
    monkeypatch.setattr(word, "_belongs", lambda a, e, hwnd: hwnd == 7)
    device = NS(focus=lambda: 7, win=NS(title=lambda _: "private-title"),
                is_browser=lambda _: browser_window, is_word=lambda _: not browser_window)
    state = Desktop.read_ui_state(device, 7)
    assert state[1:] == (5, (1, 12), True) and "private-title" not in repr(state)
    assert Desktop.read_ui_state(device, 8) is None


def test_toolbar_menu_is_visible_outside_main_viewport():
    async def run():
        before = Image.new("RGB", (1100, 900), "white")
        after = before.copy()
        after.paste("black", (20, 75, 135, 170))
        box = (0, 0, *before.size)
        rect = dict(left=120, top=30)
        point = (165, 55)
        assert sample(before, box).tobytes() == sample(after, box).tobytes()
        expected = box, sample(before, box), point, click_sample(before, box, rect, point)
        screen = NS(read=lambda: NS(window=7, at=clock(), pixels=after), rect=rect)
        device = NS(screen=screen, focus=lambda: 7, quit=lambda: False, region=lambda _: box)
        turn = NS(window=7, interrupted=False)
        from openskidive import browser
        from unittest.mock import patch
        with patch.object(browser, "focused_field", return_value=False):
            assert await verify(device, turn, "change", expected, clock()-.3) == "verified"
    asyncio.run(run())


@pytest.mark.parametrize("reason", ["local_repaint", "input_revision"])
def test_phase12_fallback_rechecks_the_exact_observation(reason):
    # The decision router uses this guard before sending an observation to GPT.
    s, r = make(scheduler=True, precompute=False)
    begin(s)
    req = s.pending = s._snapshot("移动到蓝色的按钮")
    assert s.retry_allowed(req)
    if reason == "local_repaint":
        r.current = menu()
    else:
        s.session.timeline.dispatched(s.scene, 123, 0, clock())
    assert not s.retry_allowed(req)
    assert s.pending is req and s.scene == req.scene and not r.events


def test_native_window_receipt_and_timeline_share_agent_session():
    from test_native_desktop import WINDOW, rig, speak

    async def run():
        s, r = rig(WINDOW)
        session = s.session
        async with running(s):
            await speak(s, "最小化记事本")
            assert s.session is session and s.history is session.history
            assert session.last_desktop["result"] == "verified"
            assert len(r.events) == 1 and not r.requests
            events = [e for e in session.timeline.events if e.kind.startswith("action_")]
            assert [e.kind for e in events] == ["action_committed", "action_dispatched", "action_result"]
            assert len({e.action for e in events}) == 1
            assert [e.revision for e in events] == [0, 1, 1]
            assert s._snapshot("还原窗口").previous_desktop == session.last_desktop
    asyncio.run(run())


def test_phase12_search_keeps_verified_domain_across_steps():
    from openskidive.session import Environment
    from test_general_tasks import replay
    from test_live_voice import sample

    async def run():
        s, r = replay([])
        r.window = 12
        r.environment = lambda window: Environment(window, browser=True)
        web = r.web_action
        plans = []

        async def record(turn, action, current):
            if action.search_plan:
                plans.append(action.search_plan)
            result = await web(turn, action, current)
            turn.steps += 1
            turn.dispatch = turn.dispatch or clock()
            return result

        r.web_action = record
        async with running(s):
            s.voice.final(sample(s), "打开谷歌，然后搜索港股")
            await until(lambda: s.current is not None and s.done.is_set())
            assert s.current.status == "page_ready"
            assert len(plans) == 1 and plans[0].engine == "google"
            assert plans[0].source == "previous_step"
            commits = [e for e in s.session.timeline.events if e.kind == "action_committed"]
            assert len(commits) == 2 and commits[1].parent == commits[0].action
            assert commits[1].revision == 1 and s.session.timeline.revision == 2
            assert "港股" not in repr(r.logs) + repr(s.session.timeline.events)
    asyncio.run(run())
