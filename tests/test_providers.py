"""Real Google SDK conversion, offline WebSockets and synthetic HTTP replies."""
import asyncio
from contextlib import asynccontextmanager
import json
import sys
from types import SimpleNamespace

import pytest
from google import genai
from google.genai import live as sdk

from openskidive.audio import Chunk, SILENCE
from openskidive.metrics import clock
from openskidive.providers import Vision, transcribe
from openskidive.routing import Proposal
from test_scheduler import make, running, begin, until


class Wire:
    def __init__(self):
        self.sent = []
        self.incoming = asyncio.Queue()
        self.put({"setupComplete": {}})

    def put(self, msg):
        self.incoming.put_nowait(json.dumps(msg).encode())

    @property
    def observations(self):
        return [v.get("client_content", v.get("clientContent")) for v in self.sent
                if "client_content" in v or "clientContent" in v]

    async def send(self, payload):
        self.sent.append(json.loads(payload))

    async def recv(self, **kwargs):
        return await self.incoming.get()


@pytest.fixture
def sockets(monkeypatch):
    wires = []
    @asynccontextmanager
    async def fake(*args, **kwargs):
        wire = Wire()
        wires.append(wire)
        yield wire
    monkeypatch.setattr(sdk, "ws_connect", fake)
    return wires


def call(tool, key, **args):
    return {"toolCall": {"functionCalls": [
        {"id": "id", "name": tool, "args": {"request_id": str(key), **args}}]}}


@pytest.mark.parametrize("failures", [1, 2])
def test_reset_during_connect_retries_once(sockets, monkeypatch, failures):
    async def run():
        original = sdk.ws_connect
        tries = []

        @asynccontextmanager
        async def unstable(*args, **kwargs):
            tries.append(1)
            if len(tries) <= failures:
                raise ConnectionResetError()
            async with original(*args, **kwargs) as wire:
                yield wire

        monkeypatch.setattr(sdk, "ws_connect", unstable)
        s, r = make(precompute=False)
        async with genai.Client(api_key="offline").aio as client, running(s):
            job = asyncio.create_task(transcribe(s, client))
            try:
                voice = iter([True]*2 + [False]*25)
                s.vad.detector = SimpleNamespace(is_speech=lambda *_: next(voice))
                for _ in range(27):
                    s.feed(Chunk(SILENCE, clock()))
                if failures == 1:
                    await until(lambda: s.current.sent)
                    sockets[0].put({"serverContent": {"inputTranscription": {"text": "Page down."}}})
                await until(s.done.is_set)
                assert len(tries) == 2
                assert len(r.events) == (1 if failures == 1 else 0)
                assert s.current.status == ("verified" if failures == 1 else "asr_error")
            finally:
                job.cancel()
                await asyncio.gather(job, return_exceptions=True)
    asyncio.run(run())


def test_transcribe_then_vision_sdk(sockets):
    async def run():
        s, r = make(precompute=False)
        async with genai.Client(api_key="offline").aio as client:
            s.brain = Vision(client, s.args)
            job = asyncio.create_task(transcribe(s, client))
            async with running(s):
                voice = iter([True]*2 + [False]*25)
                s.vad.detector = SimpleNamespace(is_speech=lambda *_: next(voice))
                for _ in range(27):
                    s.feed(Chunk(SILENCE, clock()))
                await until(lambda: s.current.sent)
                wire = sockets[0]
                assert "gemini-3.5-transcribe-live" in str(wire.sent[0])
                assert "image/jpeg" not in repr(wire.sent)
                assert "activityEnd" in repr(wire.sent[-1])
                wire.put({"serverContent": {"interimInputTranscription": {"text": "下一页"}}})
                wire.put({"serverContent": {"inputTranscription": {"text": "移动到蓝色的按钮"}}})
                await until(lambda: len(sockets) == 2 and sockets[1].observations)
                decision = sockets[1]
                observation, = decision.observations
                assert observation.get("turn_complete", observation.get("turnComplete")) is True
                image, text = observation["turns"][0]["parts"]
                blob = image["inlineData"]
                assert blob.get("mime_type", blob.get("mimeType")) == "image/jpeg"
                assert "移动到蓝色的按钮" in text["text"] and "audio/pcm" not in repr(decision.sent)
                assert s.pending.goal == "移动到蓝色的按钮"
                decision.put(call("propose", s.pending.serial, **{
                    "args": {"x": 130, "y": 45}, "name": "move"}))
                await until(s.done.is_set)
                assert s.current.status == "verified", r.logs
                assert len(r.events) == 1 and r.events[0][1] == "move"
                assert "proposal_received" in repr(decision.sent)
                assert s.owner == "model"
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)
            await s.brain.close()
    asyncio.run(run())


def test_prepare_can_never_execute_or_relabel_an_old_reply(sockets):
    async def run():
        s, r = make()
        async with genai.Client(api_key="offline").aio as client:
            s.brain = Vision(client, s.args)
            async with running(s):
                s.changed_at = 0
                await until(lambda: sockets and sockets[0].observations)
                sockets[0].put(call("prepare", s.background.serial,
                                    targets=[{"x": 27, "y": 90, "label": "CVPR"}]))
                await until(lambda: s.cache)
                assert not r.events
                begin(s, "移动到蓝色按钮")
                await until(lambda: len(sockets) == 2 and sockets[1].observations)
                sockets[1].put(call("propose", "old-id", name="move", args=dict(x=123, y=456)))
                await until(s.done.is_set)
                assert s.current.status == "model_error" and not r.events
            await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("backend", ["qwen", "gpt"])
def test_one_relay_only(monkeypatch, backend):
    monkeypatch.setenv("RELAY_BASE_URL", "https://relay.example.invalid/v1")
    monkeypatch.setenv("RELAY_API_KEY", "fake")
    calls = []

    def post(url, json, headers, timeout, allow_redirects):
        calls.append(url)
        assert not allow_redirects
        assert headers["Authorization"] == "Bearer fake"
        if backend == "qwen":
            assert url.endswith("/chat/completions")
            assert json["model"] == "qwen3-vl-plus"
            response = {"choices": [{"finish_reason": "stop", "message": {"content": reply}}]}
        else:
            assert url.endswith("/responses")
            assert json["model"] == "gpt-6.1-terra"
            assert json["reasoning"] == {"effort": "none", "summary": None}
            assert not json["store"]
            response = {"status": "completed", "output": [
                {"type": "message", "content": [{"type": "output_text", "text": reply}]}]}
        return SimpleNamespace(status_code=200, json=lambda: response)

    s, r = make(decision=backend)
    monkeypatch.setattr("openskidive.providers.requests.post", post)
    req = s._snapshot()
    reply = json.dumps(dict(request_id=str(req.serial), name="move", args={"x": 14, "y": 9}))
    brain = Vision(None, s.args)
    assert asyncio.run(brain.decide(req, None)) == Proposal("move", {"x": 14, "y": 9})
    assert not r.events and len(calls) == 1


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop CLI")
def test_preview_cli_end_to_end(monkeypatch, sockets, tmp_path, capsys):
    from openskidive import __main__ as cli, windows, winapps
    from openskidive.control import Shutdown
    from PIL import Image

    image = windows.Frame(Image.new("RGB", (192, 120)), clock(), 7)
    class Screen:
        point = windows.Screen.point

        def __init__(self, *args, **kwargs):
            self.rect = dict(left=0, top=0, width=192, height=120)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def read(self):
            return image

    async def microphone_fixture(ctrl):
        assert not ctrl.device.enabled and not ctrl.args.allow_click
        voice = iter([True]*5 + [False]*25)
        ctrl.voice.vad.detector = SimpleNamespace(is_speech=lambda *_: next(voice))
        for _ in range(5):
            ctrl.feed(Chunk(b"\x00\x04"*320, clock()))
        for _ in range(25):
            ctrl.feed(Chunk(SILENCE, clock()))
        await until(lambda: any(w.sent and "activityEnd" in repr(w.sent[-1]) for w in sockets))
        assert ctrl.current is None
        audio, = (w for w in sockets if "activityEnd" in repr(w.sent))
        warm, = (w for w in sockets if "propose" in repr(w.sent[0]))
        assert len(warm.sent) == 1 and "image/jpeg" not in repr(warm.sent)
        audio.put({"serverContent": {"inputTranscription": {"text": "移动到紫色气球"}}})
        await until(lambda: warm.observations)
        assert len(sockets) == 2 and "image/jpeg" in repr(warm.sent)
        warm.put(call("propose", ctrl.pending.serial, name="move", args=dict(x=45, y=233)))
        await asyncio.wait_for(ctrl.done.wait(), 1)
        raise Shutdown

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["openskidive", "run", "--scheduler"])
    monkeypatch.setenv("GEMINI_API_KEY", "fake-only")
    monkeypatch.delenv("RELAY_API_KEY", raising=False)
    monkeypatch.setattr(windows, "Screen", Screen)
    monkeypatch.setattr(windows, "foreground", lambda: 7)
    monkeypatch.setattr(windows, "escape_down", lambda: False)
    monkeypatch.setattr(windows, "inject", lambda *a: pytest.fail("preview injected"))
    monkeypatch.setattr(winapps, "registry", lambda: None)
    monkeypatch.setattr(cli, "listen", microphone_fixture)
    assert cli.main() == 0
    assert "[preview] move" in capsys.readouterr().out
    path, = list((tmp_path / "runs").glob("*.jsonl"))
    data = path.read_text(encoding="utf-8")
    assert "紫色气球" not in data and "fake-only" not in data
    rows = list(map(json.loads, data.splitlines()))
    assert all(not {"x", "y", "args", "goal", "transcript"} & r.keys() for r in rows)
    assert [r["state"] for r in rows if r["event"] == "goal_state"] == ["started", "finished"]
    states = [r for r in rows if r["event"] == "action_state"]
    assert [r["state"] for r in states] == ["committed", "executing", "preview"]
    assert all(r["inputs"] == 0 for r in states)
    assert [r["status"] for r in rows if r["event"] == "live_warmup"] == ["ready"]
    timing, = (r for r in rows if r["event"] == "live_timing")
    assert timing["source"] == "warm" and timing["stage"] == "received"
    assert all(timing[key] >= 0 for key in ("encode_ms", "connect_ms", "send_ms", "tool_ms", "ack_ms"))
    rows = [r for r in rows if r["event"] not in (
        "goal_state", "action_state", "live_warmup", "live_timing", "live_cleanup")]
    assert [r["event"] for r in rows] == [
        "config", "model_unavailable", "speech", "model_route", "model_result", "decision", "turn"]
    assert rows[0]["decision"] == "auto" and rows[1]["provider"] == "gpt"
    assert rows[3]["provider"] == rows[4]["provider"] == "gemini"
    assert rows[3]["request"] == rows[4]["request"] == rows[5]["request"]
    assert rows[4]["status"] == "returned" and rows[4]["elapsed_ms"] >= 0
    assert rows[-1]["status"] == "preview" and rows[-2]["owner"] == "model"
