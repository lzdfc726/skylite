"""Replay natural speech and lookup misses. No microphone, network or real clicks."""
import asyncio
import threading

import pytest
from google import genai

from openskidive.providers import Vision
from openskidive.routing import Proposal
from test_general_tasks import replay
from test_live_voice import sample
from test_providers import call, sockets
from test_scheduler import begin, bound, cache, frame, make, running, until


@pytest.mark.parametrize("phrase,target", [
    ("我想打开知乎", "知乎"), ("打开知乎。", "知乎"),
    ("我想看看 Example Atlas", "Example Atlas"), ("Open Example Atlas", "Example Atlas"),
])
def test_named_destination_live_contract_without_target_echo(sockets, phrase, target):
    async def run():
        s, r = replay([])
        async with genai.Client(api_key="offline").aio as client, running(s):
            s.brain = Vision(client, s.args)
            try:
                s.voice.final(sample(s), phrase)
                await until(lambda: sockets and sockets[0].observations)
                setup = sockets[0].sent[0]["setup"]
                declaration, = setup["tools"][0]["functionDeclarations"]
                assert declaration["name"] == "interpret"
                assert set(declaration["parameters"]["required"]) == {"request_id", "kind"}
                assert target in str(sockets[0].sent)
                serial = next(row["request"] for kind, row in r.logs if kind == "fallback")
                sockets[0].put(call("interpret", serial, kind="website"))
                await until(lambda: len(sockets) == 2 and sockets[1].observations)
                assert [e[1:3] for e in r.events] == [("web_search", {"query": target})]
                wire = sockets[1]
                before_click = s.pending
                wire.put(call("propose", before_click.serial, name="click", args={"x": 180, "y": 260}))
                wire.put({"serverContent": {"turnComplete": True}})
                await until(lambda: s.pending and s.pending is not before_click and len(wire.observations) == 2)
                wire.put(call("propose", s.pending.serial, name="done", args={}))
                await until(s.done.is_set)
                assert s.current.status == "goal_reached" and [e[1] for e in r.events] == ["web_search", "click"]
                assert target not in repr(r.logs)
            finally:
                await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("fields", [
    {"name": "intent", "args": {"kind": "website", "site": "untrusted.invalid"}},
    {"kind": "website", "site": "untrusted.invalid"},
    {"kind": "website", "target": "untrusted.invalid"},
])
def test_legacy_site_field_never_overrides_spoken_name(sockets, fields):
    async def run():
        s, r = replay([])
        r.enabled = False
        preview = []
        async def record(turn, action, current):
            preview.append((action.name, action.args))
            return "preview"
        r.web_action = record
        async with genai.Client(api_key="offline").aio as client, running(s):
            s.brain = Vision(client, s.args)
            try:
                s.voice.final(sample(s), "我想打开知乎")
                await until(lambda: sockets and sockets[0].observations)
                serial = next(row["request"] for kind, row in r.logs if kind == "fallback")
                sockets[0].put(call("interpret", serial, **fields))
                await until(lambda: s.current is not None and s.done.is_set())
                assert preview == [("web_search", {"query": "知乎"})]
                assert not r.events and s.current.status == "preview"
            finally:
                await s.brain.close()
    asyncio.run(run())


def test_model_cannot_replace_the_named_destination_with_an_invented_domain():
    async def run():
        s, r = replay([Proposal("intent", {"kind": "website", "target": "other.invalid"}),
                       Proposal("stop", {})])
        async with running(s):
            s.voice.final(sample(s), "我想打开知乎")
            await until(lambda: s.current is not None and s.done.is_set())
            assert [e[1:3] for e in r.events] == [("web_search", {"query": "知乎"})]
    asyncio.run(run())


@pytest.mark.parametrize("speech,action", [
    ("我想打开浏览器", "open_application"), ("我想打开 Chrome", "open_application"),
    ("我想打开 example.org", "open_site"), ("打开二零四八游戏", "open_site"),
])
def test_indirect_known_destinations_remain_local(speech, action):
    async def run():
        s, r = replay([])
        async with running(s):
            s.voice.final(sample(s), speech)
            await until(lambda: s.current is not None and s.done.is_set())
            assert not r.requests and [e[1] for e in r.events] == [action]
    asyncio.run(run())


@pytest.mark.parametrize("reason,logged", [
    ("wrong_request", "wrong_request"), ("invalid_intent", "invalid_intent"),
    ("private secret text", "provider_failure"),
])
def test_review_failure_logs_only_known_codes(reason, logged):
    async def run():
        s, r = replay([])
        async def fail(*_):
            raise ValueError(reason)
        r.decide = fail
        async with running(s):
            s.voice.final(sample(s), "我想打开知乎")
            await until(lambda: not s.voice.pending)
            error, = [d for kind, d in r.logs if kind == "provider_error"]
            assert error["reason"] == logged and not r.events
            assert "知乎" not in repr(r.logs) and "private secret" not in repr(r.logs)
    asyncio.run(run())


@pytest.mark.parametrize("target", ["知乎", "Example Atlas"])
def test_indirect_public_site_request(target):
    async def run():
        s, r = replay([Proposal("intent", {"kind": "website", "target": target}),
                       Proposal("click", {"x": 321, "y": 354}), Proposal("done", {})])
        phrase = "我想看看" + target
        async with running(s):
            s.voice.final(sample(s), phrase)
            await until(lambda: s.current is not None and s.done.is_set())
            assert s.current.status == "goal_reached", r.logs
            assert r.requests[0].fallback == "unknown" and r.requests[0].goal == phrase
            assert [e[1] for e in r.events] == ["web_search", "click"]
            assert r.events[0][2]["query"] == target
            assert r.requests[1].history[-1][-1] == "page_ready"
            row, = [d for kind, d in r.logs if kind == "speech"]
            assert row["interpret_ms"] >= 0 and row["final_ms"] >= 0
            assert target not in repr(r.logs)
    asyncio.run(run())


@pytest.mark.parametrize("bad", [
    Proposal("ignore", {}),
    Proposal("click", {"x": 3, "y": 4}),
    Proposal("intent", {"kind": "search", "target": "invented text"}),
    Proposal("intent", {"kind": "website", "target": "https://invented.example/"}),
    Proposal("intent", {"kind": "type", "target": "今天"}),
])
def test_unrecognized_speech_cannot_execute_an_action_directly(bad):
    async def run():
        s, r = replay([bad])
        async with running(s):
            s.voice.final(sample(s), "我觉得今天挺热的")
            await until(lambda: not s.voice.pending)
            assert len(r.requests) == 1 and s.current is None
            assert not r.events and s.ready.is_set()
    asyncio.run(run())


@pytest.mark.parametrize("phrase", ["停一下", "嗯", "你好", "不要点击", "我想看看密码"])
def test_hard_rejections_bypass_model(phrase):
    async def run():
        s, r = replay([])
        async with running(s):
            s.voice.final(sample(s), phrase)
            await asyncio.sleep(.01)
            assert not r.requests and not r.events and not s.voice.pending
    asyncio.run(run())


@pytest.mark.parametrize("new", ["停一下", "向上"])
def test_late_interpretation_cannot_replace_newer_speech(new):
    async def run():
        s, r = replay([])
        async def late(req, mark):
            r.requests.append(req)
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                await r.release.wait()
                return Proposal("intent", {"kind": "website", "target": "知乎"})
        r.decide = late
        async with running(s):
            s.voice.final(sample(s), "我想看看知乎")
            await until(lambda: r.requests)
            s.voice.final(sample(s), new)
            r.release.set()
            await until(lambda: not s.jobs and s.ready.is_set())
            if new == "向上":
                await until(s.done.is_set)
            assert [e[1] for e in r.events] == (["press_key"] if new == "向上" else [])
    asyncio.run(run())


@pytest.mark.parametrize("phrase", ["点击openreview.net", r"点击openreview\.net",
                                    "Click Example.org", "点击 docs.example.org"])
def test_dotted_labels_use_browser_controls_before_vision(phrase):
    async def run():
        s, r = replay([])
        r.is_browser = lambda _: True
        labels = []
        def locate(window, label, *, navigation):
            labels.append(label)
            return bound(window, label, 100, 200)
        r.locate_label = locate
        async with running(s):
            s.voice.final(sample(s), phrase)
            await until(s.done.is_set)
            assert len(labels) == 1 and "." in labels[0] and "\\" not in labels[0]
            assert not r.requests and s.current.verify_change
            assert [e[1] for e in r.events] == ["click"]
    asyncio.run(run())


def test_mishearing_cannot_trigger_a_guessed_click():
    async def run():
        s, r = replay([Proposal("click", {"x": 324, "y": 110})])
        r.is_browser = lambda _: True
        phrase = "帮我点击 Opera View Night"
        def miss(window, label, *, navigation):
            raise ValueError("label_not_found")
        r.locate_label = miss
        async with running(s):
            s.voice.final(sample(s), phrase)
            await until(s.done.is_set)
            assert s.current.status == "label_not_found" and not r.events
            assert not r.requests and s.commands.empty()
            assert "Opera" not in repr(r.logs)
    asyncio.run(run())


@pytest.mark.parametrize("change,status", [("window", "lost_focus"), ("scene", "stale_scene")])
def test_native_lookup_cannot_outlive_the_view(change, status):
    async def run():
        s, r = make(scheduler=True, precompute=False)
        r.is_browser = lambda _: True
        started, release = threading.Event(), threading.Event()
        def late(window, label, *, navigation):
            started.set()
            release.wait(1)
            return bound(window, label, 400, 250)
        r.locate_label = late
        async with running(s):
            s.voice.final(sample(s), "帮我点击 Opera View Night")
            await until(started.is_set)
            if change == "window":
                r.window = 88
            else:
                r.current = frame(255)
            release.set()
            await until(s.done.is_set)
            await until(lambda: not s.jobs)
            assert s.current.status == status and not r.events and s.commands.empty()
    asyncio.run(run())


def test_cached_candidate_change_during_disambiguation():
    from openskidive.routing import targets
    async def run():
        s, r = make(precompute=False)
        s.cache = s._snapshot(), targets([dict(label="CVPR", x=300, y=400),
                                          dict(label="CVPR", x=750, y=800)])
        async def select(req, mark):
            assert len(req.candidates) == 2
            r.current = frame()
            r.current.pixels.paste("white", (50, 45, 59, 52))
            return Proposal("select_target", {"index": 0})
        r.decide = select
        async with running(s):
            t = begin(s, "点击 CVPR")
            await until(s.done.is_set)
            assert t.status == "target_changed" and not r.events
    asyncio.run(run())


@pytest.mark.parametrize("reply,expected", [
    (Proposal("select_target", {"index": 1}), "verified"),
    (Proposal("select_target", {"index": -1}), "invalid_proposal"),
    (Proposal("click", {"x": 999, "y": 1}), "ambiguous_target"),
    (Proposal("clarify", {}), "ambiguous_target"),
])
def test_duplicate_visual_candidates_only_accept_bound_candidates(reply, expected):
    async def run():
        from openskidive.routing import targets
        s, r = replay([reply])
        s.cache = s._snapshot(), targets([dict(label="CVPR", x=130, y=300),
                                         dict(label="CVPR", x=800, y=900)])
        async with running(s):
            begin(s, "Click CVPR")
            await until(s.done.is_set)
            assert s.current.status == expected
            assert len(r.requests[0].candidates) == 2
            assert [e[2] for e in r.events] == ([{"x": 800, "y": 900}] if expected=="verified" else [])
    asyncio.run(run())


def test_browser_duplicates_cannot_fall_back_to_cached_or_model_coordinates():
    async def run():
        s, r = replay([Proposal("select_target", {"index": 0})])
        r.is_browser = lambda _: True
        cache(s, "CVPR", "CVPR")
        def duplicate(window, label, *, navigation):
            raise ValueError("ambiguous_target")
        r.locate_label = duplicate
        async with running(s):
            begin(s, "Click CVPR")
            await until(s.done.is_set)
            assert s.current.status == "ambiguous_target"
            assert not r.requests and not r.events
    asyncio.run(run())


@pytest.mark.parametrize("reply,expected", [
    (Proposal("done", {}), "goal_reached"),
    (Proposal("click", {"x": 10, "y": 20}), "unverified_step"),
    (Proposal("stop", {}), "unverified_step"),
])
def test_unconfirmed_click_has_read_only_follow_up(reply, expected):
    async def run():
        s, r = replay([reply])
        r.is_browser = lambda _: True
        r.locate_label = lambda w, label, **kw: bound(w, label, 10, 20)
        r.result = "unverified_step"
        async with running(s):
            begin(s, "点击openreview.net")
            await until(s.done.is_set)
            assert s.current.status == expected, r.logs
            req, = r.requests
            assert req.fallback == "verify_only" and req.frame.at > r.events[0][3]
            assert len(r.events) == 1 and s.commands.empty()
    asyncio.run(run())


def test_no_after_frame_means_no_model_confirmation_or_repeat():
    async def run():
        s, r = make(precompute=False)
        r.is_browser = lambda _: True
        r.locate_label = lambda w, label, **kw: bound(w, label, 10, 20)
        r.result = "dispatched"
        async with running(s):
            t = begin(s, "点击openreview.net")
            await until(s.done.is_set)
            assert t.status == "unverified_step" and len(r.events) == 1
            assert not r.requests
    asyncio.run(run())


def test_local_miss_is_replanned_once_without_retrying_input():
    async def run():
        s, r = replay([Proposal("stop", {})])
        async def unavailable(*args, **kwargs):
            raise ValueError("app_not_indexed")
        r.apps.open = unavailable
        async with running(s):
            begin(s, "Open Firefox")
            await until(s.done.is_set)
            assert s.current.status == "stopped" and not r.events
            assert [req.fallback for req in r.requests] == ["app_not_indexed"]
    asyncio.run(run())


def test_review_uses_separate_live_tool_and_no_execution_ticket(sockets):
    async def run():
        s, r = make(scheduler=True, precompute=False)
        async with genai.Client(api_key="offline").aio as client, running(s):
            s.brain = Vision(client, s.args)
            try:
                s.voice.final(sample(s), "我想看看这是什么")
                await until(lambda: sockets and sockets[0].observations)
                assert s.current is None and not s.ready.is_set()
                assert "interpret" in str(sockets[0].sent[0])
                request = next(row["request"] for kind, row in r.logs if kind == "fallback")
                sockets[0].put(call("interpret", request, kind="ignore"))
                await until(s.ready.is_set)
                assert not r.events and s.current is None
                assert ("speech" in [kind for kind, _ in r.logs]
                        and any(row.get("status") == "not_command" for _, row in r.logs))
            finally:
                await s.brain.close()
    asyncio.run(run())
