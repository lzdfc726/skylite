"""Offline SDK and scheduler checks for latency, isolation and interruption."""
import asyncio
from contextlib import asynccontextmanager
import json
from unittest.mock import AsyncMock

import pytest
from google import genai
from google.genai import live as sdk

from openskidive.routing import Proposal
from test_model_router import setup, routes, config
from test_providers import call, sockets
from test_scheduler import begin, until, running, frame

MOVE = Proposal("move", {"x": 400, "y": 550})
GOAL = "移动到蓝色的按钮"


def test_timeout_can_release_ticket_before_old_provider_closes():
    async def run():
        s, r = setup()
        router = s.brain
        router.budget = .035
        closing, release = asyncio.Event(), asyncio.Event()

        async def stuck(*_):
            try:
                await asyncio.Future()
            finally:
                closing.set()
                await release.wait()

        router.backends["gemini"].decide = stuck
        router.backends["gpt"].decide = AsyncMock(return_value=MOVE)
        try:
            async with running(s):
                begin(s, GOAL)
                await until(closing.is_set)
                await asyncio.wait_for(s.done.wait(), .4)
                assert [e[1] for e in r.events] == ["move"]
                assert routes(r)[-1] == ("gpt", "fallback_timeout")
                assert not release.is_set()
        finally:
            release.set()
            await router.close()
    asyncio.run(run())


def test_idle_without_proposal_fails_fast_even_if_socket_close_hangs(sockets, monkeypatch):
    async def run():
        old = sdk.ws_connect
        closing, release = asyncio.Event(), asyncio.Event()

        @asynccontextmanager
        async def delayed(*a, **kw):
            async with old(*a, **kw) as wire:
                try:
                    yield wire
                finally:
                    closing.set()
                    await release.wait()

        monkeypatch.setattr(sdk, "ws_connect", delayed)
        async with genai.Client(api_key="offline").aio as client:
            s, r = setup(client=client)
            s.brain.backends["gpt"].decide = AsyncMock(return_value=MOVE)
            try:
                async with running(s):
                    begin(s, GOAL)
                    await until(lambda: sockets and sockets[0].observations)
                    sockets[0].put({"serverContent": {"turnComplete": True}})
                    await asyncio.wait_for(s.done.wait(), .4)
                    assert routes(r)[-1] == ("gpt", "fallback_missing_proposal")
                    assert closing.is_set() and len(r.events) == 1
            finally:
                release.set()
                await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("winner", ["gemini", "gpt", "stop", "error", "both"])
def test_auto_hedge_preserves_one_authority(winner):
    async def run():
        s, r = setup()
        router = s.brain
        router.hedge_delay = .025
        both = asyncio.Event()
        async def primary(*_):
            await both.wait()
            if winner in ("gemini", "both", "error"):
                return MOVE
            if winner == "stop":
                return Proposal("stop", {})
            await asyncio.Future()

        async def second(*_):
            both.set()
            if winner == "error":
                raise TimeoutError
            if winner in ("gpt", "both"):
                return Proposal("move", {"x": 250, "y": 250})
            await asyncio.Future()

        router.backends["gemini"].decide = primary
        router.backends["gpt"].decide = second
        async with running(s):
            t = begin(s, GOAL)
            await until(s.done.is_set)
            assert routes(r) == [("gemini", "interactive"), ("gpt", "hedge_slow")]
            assert len(r.events) == (0 if winner == "stop" else 1)
            assert t.status == ("stopped" if winner == "stop" else "verified")
            results = [v for k, v in r.logs if k == "model_selected"]
            assert len(results) == 1
            if winner != "both":
                assert results[0]["provider"] == ("gpt" if winner == "gpt" else "gemini")
        await router.close()
    asyncio.run(run())


def test_no_hedge_when_request_was_invalidated():
    async def run():
        s, r = setup()
        s.brain.hedge_delay = .01
        s.brain.retry_allowed = lambda req: False
        async def primary(*_):
            await asyncio.sleep(.035)
            return MOVE
        s.brain.backends["gemini"].decide = primary
        s.brain.backends["gpt"].decide = AsyncMock(side_effect=AssertionError)
        assert await s.brain.decide(s._snapshot(GOAL), None) == MOVE
        assert routes(r) == [("gemini", "interactive")]
        await s.brain.close()
    asyncio.run(run())


def test_barge_in_discards_both_late_answers():
    async def run():
        s, r = setup()
        s.brain.hedge_delay = .01
        waiting = []
        async def late(req, mark):
            waiting.append(req.serial)
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                return MOVE
        for model in s.brain.backends.values():
            model.decide = late
        async with running(s):
            t = begin(s, GOAL)
            await until(lambda: len(waiting) == 2)
            s.cancel("stopped")
            await until(lambda: not s.jobs)
            assert t.status == "stopped" and not r.events and s.commands.empty()
            assert waiting[0] == waiting[1] and not any(k == "model_selected" for k,v in r.logs)
        await s.brain.close()
    asyncio.run(run())


def test_prewarm_only_exact_foreground_schemas_and_drain_old_turn(sockets):
    async def run():
        async with genai.Client(api_key="offline").aio as client:
            s, r = setup(client=client)
            router = s.brain
            pool = router.backends["gemini"].pool
            try:
                router.prewarm()
                router.prewarm()
                await until(lambda: not pool.opening)
                assert len(sockets) == 4 and len(pool.idle) == 4
                assert all(len(w.sent) == 1 and "image/jpeg" not in repr(w.sent) for w in sockets)
                move_wire, = [w for w in sockets if '"move"' in json.dumps(w.sent[0])]
                async with running(s):
                    for i in range(2):
                        mark = len(move_wire.observations)
                        r.current = frame()
                        begin(s, GOAL)
                        await until(lambda: len(move_wire.observations) == mark+1)
                        assert len(sockets) == 4
                        move_wire.put(call("propose", s.pending.serial, name=MOVE.name, args=MOVE.args))
                        await until(s.done.is_set)
                        assert s.current.status == "verified"
                        assert len(pool.idle) == 3
                        move_wire.put({"serverContent": {"turnComplete": True}})
                        await until(lambda: len(pool.idle) == 4)
                    assert len(r.events) == 2
                    assert [v["source"] for k, v in r.logs if k == "live_timing"] == ["warm", "reused"]
                    assert sum(len(w.sent) > 1 for w in sockets) == 1
                    assert GOAL not in repr(r.logs)
            finally:
                await router.close()
            assert not pool.idle and not pool.work.tasks and not pool.closing.tasks
    asyncio.run(run())


def test_no_foreground_sockets_for_manual_relay_or_unauthorized_click(sockets):
    async def run():
        async with genai.Client(api_key="offline").aio as client:
            for mode in ("qwen", "gpt", "gemini"):
                s, _ = setup(mode, client=client)
                router = s.brain
                router.backends[router.primary].args.allow_click = False
                router.prewarm()
                await asyncio.sleep(.025)
                if mode == "gemini":
                    assert len(sockets) == 1 and "click" not in json.dumps(
                        sockets[0].sent[0]["setup"]["tools"])
                else:
                    assert not sockets
                await router.close()
    asyncio.run(run())


def test_a_failed_prewarm_still_allows_direct_connect(sockets, monkeypatch):
    async def run():
        original = sdk.ws_connect
        failed = False
        @asynccontextmanager
        async def unstable(*a, **kw):
            nonlocal failed
            if not failed:
                failed = True
                raise ConnectionResetError()
            async with original(*a, **kw) as wire:
                yield wire
        monkeypatch.setattr(sdk, "ws_connect", unstable)
        async with genai.Client(api_key="offline").aio as client:
            s, r = setup(client=client)
            router = s.brain
            router.backends["gemini"].args.allow_click = False
            router.prewarm()
            try:
                await until(lambda: any(k=="live_warmup" for k,v in r.logs))
                async with running(s):
                    begin(s, GOAL)
                    await until(lambda: sockets and sockets[0].observations)
                    sockets[0].put(call("propose", s.pending.serial, name="move", args=MOVE.args))
                    await until(s.done.is_set)
                    assert len(r.events) == 1
                    assert [v["source"] for k,v in r.logs if k=="live_timing"] == ["cold"]
            finally:
                await router.close()
    asyncio.run(run())


def test_slow_gemini_delegate_joins_existing_hedge():
    async def run():
        s,r = setup()
        router = s.brain
        router.hedge_delay = .01
        start = asyncio.Event()
        async def delegate(*_):
            await start.wait()
            return Proposal("request_planning", {})
        async def hedge(*_):
            start.set()
            await asyncio.sleep(.03)
            return MOVE
        router.backends["gemini"].decide = delegate
        router.backends["gpt"].decide = hedge
        async with running(s):
            begin(s,GOAL)
            await until(s.done.is_set)
            assert routes(r) == [("gemini","interactive"), ("gpt","hedge_slow")]
            assert len(r.events) == 1
        await router.close()
    asyncio.run(run())


def test_prepare_does_not_evict_foreground_profile(sockets):
    async def run():
        async with genai.Client(api_key="offline").aio as client:
            s, r = setup(client=client)
            router = s.brain
            pool = router.backends["gemini"].pool
            try:
                router.prewarm()
                await until(lambda: len(pool.idle) == 4)
                before = dict(pool.idle)
                req = s._snapshot()
                prep = asyncio.create_task(router.prepare(req))
                await until(lambda: len(sockets) == 5 and sockets[4].observations)
                sockets[4].put(call("prepare", req.serial, targets=[]))
                sockets[4].put({"serverContent": {"turnComplete": True}})
                assert await prep == []
                await until(lambda: len(pool.idle) == 5)
                assert all(pool.idle.get(key) is lane for key, lane in before.items())
                assert not r.events
            finally:
                await router.close()
    asyncio.run(run())


def test_no_extra_gpt_call_if_hedged_gemini_times_out_first():
    async def run():
        s,r = setup()
        router = s.brain
        router.hedge_delay = .01
        router.budget = .065
        async def slower(*_):
            await asyncio.sleep(.115)
            return MOVE
        async def stuck(*_):
            await asyncio.Future()
        router.backends["gemini"].decide = stuck
        router.backends["gpt"].decide = slower
        async with running(s):
            begin(s, GOAL)
            await until(s.done.is_set)
            assert [v["status"] for k,v in r.logs if k=="model_result"] == ["timeout","returned"]
            assert routes(r) == [("gemini","interactive"), ("gpt","hedge_slow")]
            assert len(r.events) == 1
        await router.close()
    asyncio.run(run())


def test_label_lookup_and_locked_requests_do_not_speculate():
    from dataclasses import replace
    async def run():
        s, r = setup()
        s.brain.hedge_delay = .005
        async def slower(*_):
            await asyncio.sleep(.02)
            return Proposal("stop", {})
        s.brain.backends["gemini"].decide = slower
        s.brain.retry_allowed = lambda req: True
        req = s._snapshot(GOAL)
        for bound in (replace(req, fallback="verify_only"), replace(req, fallback="ambiguous_target"),
                      replace(req, choices=(object(),)), replace(req, web_goal="on_site")):
            assert await s.brain.decide(bound, None) == Proposal("stop", {})
        assert all(provider == "gemini" for provider,reason in routes(r))
        await s.brain.close()
    asyncio.run(run())
