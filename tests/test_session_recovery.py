"""Replay Phase 3 against the real scheduler and a recording device. No desktop or API."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from openskidive.metrics import clock
from openskidive.objectives import Objective
from openskidive.routing import Proposal
from openskidive.scheduler import Event
from test_general_tasks import replay, sample
from test_scheduler import begin, bound, cache, frame, make, running, until


def image(changed=False):
    f = frame()
    f.pixels.paste("gray", (32, 32, 45, 46))
    if changed:
        f.pixels.paste("white", (155, 83, 186, 115))
    return f


@pytest.mark.parametrize("background", [True, False])
@pytest.mark.parametrize("mode,expected", [("active", "goal_reached"), ("shadow", "stale_scene"),
                                            ("legacy", "stale_scene")])
def test_repaint_after_click_can_only_refresh_verification(background, mode, expected):
    async def run():
        s, r = replay([], session_policy=mode, timeout=4)
        s.args.precompute = background
        changed = False
        r.read = lambda: image(changed)
        r.is_browser = lambda _: True
        r.locate_label = lambda w, label, **kw: bound(w, label, 100, 200)
        r.result = "unverified_step"
        checks = []
        gate = asyncio.Event()

        async def verify(req):
            checks.append(req)
            await gate.wait()
            return dict(request_id=str(req.serial), state="state",
                        evidence="Visible confirmation", heading="Confirmation")

        r.verify_objective = verify
        async with running(s):
            t = begin(s, "点击openreview.net")
            await until(lambda: checks)
            changed = True
            s.tick()
            gate.set()
            await until(s.done.is_set)
            assert len(r.events) == 1 and t.status == expected
            if mode == "active":
                assert len(checks) == 2 and checks[0].serial != checks[1].serial
                assert all(req.fallback == "goal_evidence" for req in checks)
                assert [e.kind for e in s.session.timeline.events].count("action_dispatched") == 1
            if mode == "shadow":
                assert any(k == "scene_policy" and v["active"] == "verify" for k, v in r.logs)
    asyncio.run(run())


def test_thirty_repaints_do_not_consume_action_steps():
    async def run():
        s, r = make(scheduler=True, precompute=False, session_policy="active", timeout=5)
        t = begin(s, "任务模式 找到第一篇论文")
        first = s.pending
        for n in range(30):
            r.current = frame(255 if n % 2 == 0 else 0)
            s.tick()
            await asyncio.sleep(.005)
        assert not s.done.is_set() and s.intent == 1 and len(s.parts) == 1
        assert t.steps == 0 and not r.events
        s.handle(Event("model", first, Proposal("scroll", {"direction": "up", "steps": 1})))
        assert not s.committed
        await asyncio.sleep(.16)
        r.current = frame()
        s.tick()
        assert s.pending and s.pending.serial != first.serial
        assert s.pending.intent == first.intent and s.pending.goal == first.goal
        assert s.pending.scene == s.scene and s.pending.frame is r.current
        s.cancel("test_done")
        await asyncio.gather(*s.jobs, return_exceptions=True)
    asyncio.run(run())


def test_text_plan_does_not_depend_on_an_unrelated_advertisement():
    async def run():
        s, r = make(scheduler=True, asr_lanes=4, precompute=False, session_policy="active")
        s.brain = SimpleNamespace(speculate=AsyncMock(return_value={"kind": "lookup"}))
        s.observe(image())
        p = sample(s)
        p.sequence = 5
        text = "搜索谷歌股票"
        s.preview_voice(p, text)
        first = p.preview
        await first.job
        s.observe(image(True))
        s.retain_preview(p, text)
        assert p.preview is first
        assert await s.consume_preview(text, speech=p) == {"kind": "lookup"}
        assert not r.events
    asyncio.run(run())


def test_unconfirmed_input_is_not_completed_in_the_actor_prompt():
    obj = Objective("7", "find paper", "find paper", "on_site", "detail")
    for status in ("unverified_step", "dispatched", "interrupted_after_dispatch", "target_changed"):
        candidate = obj.record("click", status, 1)
        assert candidate.summary()["completed"] == []
        assert not candidate.can_claim()
    assert obj.record("click", "verified", 1).summary()["completed"] == ["click"]


@pytest.mark.parametrize("case", ["unrelated", "changed", "focus", "title", "tab"])
def test_pending_pointer_still_needs_identity_and_target_pixels(case):
    async def run():
        s, r = make(scheduler=True, precompute=False)
        r.title = "Original private window"
        r.win = SimpleNamespace(title=lambda _: r.title)
        r.current = image()
        s.observe(r.current)
        s.ui_state = (1, 2, (3,), False, (9,))
        s.ui_sampled = clock()
        r.read_ui_state = lambda _: s.ui_state
        s.ui_next = clock()+5
        t = begin(s, "移动到蓝色的按钮")
        req = s.pending
        r.current = image(True)
        if case == "changed":
            r.current = image()
            r.current.pixels.paste("white", (12, 16, 29, 33))
        elif case == "focus":
            r.window = 88
        elif case == "title":
            r.title = "Different private window"
        elif case == "tab":
            s.ui_state = (1, 2, (3,), False, (10,))
        async with running(s):
            s.handle(Event("model", req, Proposal("move", {"x": 100, "y": 200})))
            await until(s.done.is_set)
            assert len(r.events) == int(case == "unrelated")
            assert (t.status == "verified") == (case == "unrelated")
            assert "private window" not in repr(r.logs)
    asyncio.run(run())


@pytest.mark.parametrize("same_control", [True, False])
def test_moved_browser_label_must_be_rebound_to_same_identity(same_control):
    from dataclasses import replace
    import threading

    async def run():
        s, r = replay([], timeout=4)
        r.is_browser = lambda _: True
        changed = False
        def read():
            view = image()
            if changed:
                view.pixels.paste("white", (12, 16, 29, 33))
            return view
        r.read = read
        started = threading.Event()
        release = threading.Event()
        calls = []
        def lookup(window, label, **kw):
            calls.append(label)
            if len(calls) == 1:
                started.set()
                release.wait(1)
                return bound(window, label, 100, 200)
            result = bound(window, label, 420, 350)
            return result if same_control else replace(result, identity=(44, 99))
        r.locate_label = lookup
        async with running(s):
            t = begin(s, "点击openreview.net")
            await until(started.is_set)
            changed = True
            s.tick()
            release.set()
            await until(s.done.is_set)
            assert len(calls) == 2 and len(r.events) == int(same_control)
            if same_control:
                assert r.events[0][2]["x"] == 420
            else:
                assert t.status == "target_changed"
    asyncio.run(run())


def test_stop_during_reobservation_and_late_result_cannot_restart_a_goal():
    async def run():
        s, r = make(scheduler=True, precompute=False)
        t = begin(s, "任务模式 找到第一篇论文")
        old = s.pending
        r.current = frame(255)
        s.tick()
        assert s.flow.refresh
        s.cancel("stopped")
        s.handle(Event("model", old, Proposal("move", {"x": 100, "y": 200})))
        r.current = frame(255)
        s.tick()
        assert t.status == "stopped" and not s.flow.refresh and not s.pending
        assert s.commands.empty() and not r.events
        await asyncio.gather(*s.jobs, return_exceptions=True)
    asyncio.run(run())


def test_duplicate_executor_entry_and_uncertain_verification_have_one_receipt():
    from openskidive.session_flow import SessionFlow

    flow = SessionFlow()
    flow.start("7")
    req = SimpleNamespace(turn="7", intent=1, serial=11)
    flow.commit(req, "click")
    assert flow.acquire(req) and not flow.acquire(req)
    flow.dispatch(req, 1)
    flow.dispatch(req, 1)
    flow.result(req, "unverified_step", 1)
    flow.verify(req)
    with pytest.raises(ValueError, match="executor_busy"):
        flow.commit(SimpleNamespace(turn="7", intent=2, serial=12), "click")
    flow.finish("interrupted")
    assert [r.state for r in flow.receipts] == [
        "committed", "executing", "dispatched", "uncertain", "verifying", "uncertain"]
    with pytest.raises(ValueError, match="stale_request"):
        flow.commit(req, "click")


def test_offline_policy_replay_and_shadow_are_read_only():
    from openskidive.session_flow import Change, SessionFlow, replay as compare
    rows = []
    logger = SimpleNamespace(write=lambda k, v: rows.append(dict(event=k, **v)))
    flow = SessionFlow("shadow", logger)
    flow.start("7")
    original = Change("local", "verification", True, True, True, False, 2, 0)
    assert flow.route(SimpleNamespace(serial=42), original) == "stop"
    assert list(compare(rows)) == [dict(turn="7", request=42, legacy="stop", active="verify", applied="stop")]
    assert not flow.receipts


def test_reobserve_limit_is_per_step_and_cannot_reissue_input():
    from openskidive.session_flow import MAX_REOBSERVATIONS, SessionFlow
    flow = SessionFlow()
    flow.start("7")
    req = SimpleNamespace(turn="7", intent=1, serial=1)
    for _ in range(MAX_REOBSERVATIONS):
        assert flow.defer(req, "observe")
        assert flow.take(clock(), clock()) is None
        assert flow.take(clock()+.5, clock()+.5).request is req
    assert not flow.defer(req, "observe")
    assert not flow.receipts
    flow.commit(req, "scroll")
    assert flow.acquire(req)
    flow.result(req, "verified", 1)
    assert flow.attempts == 0


def test_word_saved_while_viewer_is_interrupted_is_not_written_twice(tmp_path):
    from test_document_drafts import setup, WEEK

    async def run():
        s, r = setup(tmp_path)
        opened = asyncio.Event()
        async def open_doc(turn, path, current):
            opened.set()
            await asyncio.Future()
        r.open_document = open_doc
        async with running(s):
            s.voice.final(sample(s), WEEK)
            await until(opened.is_set)
            s.cancel("stopped")
            r.current = image(True)
            s.tick()
            assert len(list(tmp_path.glob("*.docx"))) == 1
            assert sum(x.state == "saved" for x in s.flow.receipts) == 1
            assert not s.flow.live and not s.flow.refresh and not s.flow.checking
            assert s.flow.receipts[-1].status == "interrupted_after_dispatch"
    asyncio.run(run())


def test_late_post_click_frame_only_authorizes_a_read_only_check():
    async def run():
        s, r = replay([Proposal("done", {})])
        r.is_browser = lambda _: True
        r.locate_label = lambda w, label, **kw: bound(w, label, 10, 20)
        r.result = "dispatched"
        r.read = lambda: r.current
        async with running(s):
            t = begin(s, "点击openreview.net")
            await until(lambda: s.flow.refresh)
            assert not r.requests and len(r.events) == 1
            r.current = image()
            r.current.started_at = r.events[0][3] - .01
            await asyncio.sleep(.11)
            assert not r.requests
            r.current = image()
            await until(s.done.is_set)
            assert t.status == "goal_reached" and len(r.events) == 1
            req, = r.requests
            assert req.fallback == "verify_only" and req.frame is r.current
            assert s.flow.receipts[-1].state == "verified"
    asyncio.run(run())


@pytest.mark.parametrize("navigate", [True, False])
def test_local_animation_during_detail_check_still_requires_same_address(navigate):
    from openskidive.session import Environment

    async def run():
        s, r = replay([], timeout=4)
        r.window = 12
        r.address = "https://example.org/article"
        r.environment = lambda window: Environment(window, True, r.address, "chrome")
        checks = []
        r.confirm_detail = lambda window, quote: not checks.append(quote)
        changed = False
        def read():
            view = image(changed)
            view.window = r.window
            return view
        r.read = read
        started = asyncio.Event()
        release = asyncio.Event()
        async def verify(req):
            started.set()
            await release.wait()
            return dict(request_id=str(req.serial), state="detail", heading="Article",
                        evidence="A paragraph on the page")
        r.verify_objective = verify
        s.observe(read())
        async with running(s):
            t = begin(s)
            s.intent, s.parts = 1, ["Find an article"]
            s.session.objective = Objective(t.token, s.parts[0], s.parts[0], "on_site", "detail",
                                             "example.org").record("click", "verified", 1)
            s._claim(s._snapshot(s.parts[0], general=True))
            await until(started.is_set)
            changed = True
            if navigate:
                r.address = "https://example.org/other"
            s.tick()
            release.set()
            await until(s.done.is_set)
            assert not r.events
            assert (t.status == "goal_reached") == (not navigate), r.logs
            assert checks == ([] if navigate else ["A paragraph on the page"])
            assert any(k == "scene_policy" and v["applied"] == "recheck" for k, v in r.logs)
    asyncio.run(run())


def test_animation_cannot_starve_successor_after_a_verified_action():
    async def run():
        s, r = replay([Proposal("stop", {})])
        t = begin(s)
        s.phase = "verifying"
        s.parent, s.intent, s.parts = 4, 1, ["Open browser", "任务模式 找到第一篇论文"]
        s.waiting_frame = clock() - .45
        s.changed_at = clock()
        s.tick()
        assert s.intent == 2 and s.pending.parent == 4 and not r.events
        s.cancel("test_done")
        await asyncio.gather(*s.jobs, return_exceptions=True)
    asyncio.run(run())


@pytest.mark.parametrize("command,shortcut", [("粘贴", "ctrl+v"), ("保存", "ctrl+s")])
def test_interrupt_after_shortcut_dispatch_never_reissues_key(command, shortcut):
    async def run():
        s, r = make(scheduler=True, precompute=False)
        verifying = asyncio.Event()
        release = asyncio.Event()
        async def verify(turn):
            verifying.set()
            await release.wait()
            return "dispatched"
        r.verify = verify
        async with running(s):
            t = begin(s, command)
            await until(verifying.is_set)
            r.current = image(True)
            s.tick()
            s.cancel("stopped")
            release.set()
            await asyncio.sleep(.035)
            assert t.status == "stopped"
            assert [e[2]["key"] for e in r.events] == [shortcut]
            assert not r.requests and not s.flow.refresh
            assert s.flow.receipts[-1].status == "interrupted_after_dispatch"
            assert s.flow.receipts[-1].inputs == 1
    asyncio.run(run())


@pytest.mark.parametrize("mode", ["active", "shadow", "legacy"])
def test_studio_keeps_four_asr_lanes_and_one_session_policy(monkeypatch, mode):
    from openskidive.launcher import flags
    monkeypatch.setenv("OPENSKIDIVE_SESSION_POLICY", mode)
    argv = flags()
    assert argv[argv.index("--session-policy")+1] == mode
    assert argv[argv.index("--asr-lanes")+1] == "4"
    assert "--execute" not in argv and "--precompute" not in argv
