"""Exercise SDK converters in both directions without sending data to Google."""
import asyncio
import json
from contextlib import asynccontextmanager
from google.genai import live as sdk
from openskidive.gemini import connect
from openskidive.audio import SILENCE
from openskidive.pointing import Timeline
from test_control import system, begin


def test_sdk_roundtrip(monkeypatch):
    sent = []
    received = iter([
        {"setupComplete": {}},
        {"toolCall": {"functionCalls": [
            {"id": "call1", "name": "scroll",
             "args": {"direction": "down", "steps": 1, "turn_id": "1"}}]}},
    ])

    class Wire:
        async def send(self, payload):
            sent.append(json.loads(payload))

        async def recv(self, **kwargs):
            return json.dumps(next(received)).encode()

    @asynccontextmanager
    async def fake_socket(*args, **kwargs):
        yield Wire()

    monkeypatch.setattr(sdk, "ws_connect", fake_socket)

    async def run():
        ctrl, rig = system()
        begin(ctrl)
        async with connect(ctrl, "fake-local-only") as live:
            await live.start("1")
            await live.video(b"jpeg")
            await live.audio(SILENCE)
            await live.end("1")
            await live.handle(await anext(live.session.receive()))
            job = asyncio.create_task(ctrl.execute(live))
            await asyncio.wait_for(ctrl.done.wait(), .5)
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)
        assert rig.events == ["1"]
    asyncio.run(run())
    vad = sent[0]["setup"]["realtimeInputConfig"]
    assert vad["automatic_activity_detection"]["disabled"], vad
    assert "turn_id" in str(sent[2])
    assert "image/jpeg" in str(sent[3])
    assert "audio/pcm;rate=16000" in str(sent[4])
    assert "activityEnd" in str(sent[5])
    assert "call1" in str(sent[6]) and "dispatched" in str(sent[6])
    assert "SILENT" in str(sent[6])


def test_pointer_metadata_and_receipt(monkeypatch):
    sent = []

    class Wire:
        async def send(self, payload):
            sent.append(json.loads(payload))

        async def recv(self, **kwargs):
            return b'{"setupComplete":{}}'

    @asynccontextmanager
    async def fake_socket(*args, **kwargs):
        yield Wire()

    monkeypatch.setattr(sdk, "ws_connect", fake_socket)

    async def run():
        ctrl, _ = system()
        ctrl.timeline = Timeline()
        async with connect(ctrl, "fake-local-only") as live:
            await live.start("8")
            await live.audio(SILENCE)
            await live.pointer("[pointer turn_id=8 mark_id=8 kind=line]")
            await live.end("8")
            await live.reply("c8", "move_to_mark", "preview")
    asyncio.run(run())
    assert "move_to_mark" in str(sent[0]["setup"]["tools"])
    assert "click_mark" not in str(sent[0]["setup"]["tools"])
    assert "mark_id=8" in str(sent[-3]) and "activityEnd" in str(sent[-2])
    assert "move_to_mark" in str(sent[-1])
