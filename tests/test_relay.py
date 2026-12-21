import asyncio
from types import SimpleNamespace

import pytest
from PIL import Image

from openskidive.control import validate
from openskidive.metrics import clock
from openskidive.relay import MODEL, REASONING, Relay, computer_call, is_scroll
from test_control import system, begin


def result(action):
    return {"model": MODEL, "reasoning": REASONING, "status": "completed", "output": [
        {"type": "computer_call", "call_id": "test-call", "actions": [action]}]}


def test_safety_and_config():
    data = result({"type": "screenshot"})
    data["output"][0]["pending_safety_checks"] = [{"id": "test"}]
    with pytest.raises(ValueError, match="blocked"):
        computer_call(data)
    data = result({"type": "screenshot"})
    data["reasoning"] = {"effort": "medium", "summary": "auto"}
    with pytest.raises(ValueError, match="wrong_reasoning"):
        computer_call(data)
    data = result({"type": "scroll"})
    data["output"][0]["actions"].append({"type": "click"})
    with pytest.raises(ValueError, match="single_action"):
        computer_call(data)


@pytest.mark.parametrize("override", [
    {"type": "click"}, {"scroll_x": 1}, {"scroll_y": -120}, {"x": 250}, {"y": 85}])
def test_no_arbitrary_actions(override):
    action = dict(type="scroll", scroll_y=120, scroll_x=0, x=125, y=42)
    assert is_scroll(action)
    assert not is_scroll({**action, **override})


def test_relay_roundtrip(monkeypatch):
    monkeypatch.setenv("RELAY_BASE_URL", "https://relay.example.invalid/v1")
    monkeypatch.setenv("RELAY_API_KEY", "fixture")
    relay = Relay()
    ctrl, rig = system()
    ctrl.args.command = "bench"
    begin(ctrl)
    ctrl.current.endpoint = clock()
    frame = SimpleNamespace(pixels=Image.new("RGB", (250, 85), (18, 83, 140)), jpeg=lambda: b"test")
    rig.read = lambda: frame
    expected = iter([{"type": "screenshot"}, {"type": "scroll", "x": 125, "y": 42, "scroll_y": 120}])

    def post(url, **kw):
        assert url == "https://relay.example.invalid/v1/responses"
        assert not kw["allow_redirects"]
        body = kw["json"]
        assert not body["store"]
        assert body["model"] == "gpt-6.1-terra"
        assert body["reasoning"] == {"effort": "none", "summary": None}
        if len(body["input"]) > 1:
            assert body["input"][-1]["call_id"] == "test-call"
            assert body["input"][-1]["type"] == "computer_call_output"
        return SimpleNamespace(status_code=200, json=lambda: result(next(expected)))

    monkeypatch.setattr("openskidive.relay.requests.post", post)
    action = validate("scroll", {"direction": "down", "steps": 1})
    asyncio.run(relay.confirm(ctrl, ctrl.current, action))
    assert ctrl.current.relay_requests == 2
    frame.pixels.putpixel((0, 0), (0, 0, 0))
    with pytest.raises(ValueError, match="obscured"):
        asyncio.run(relay.confirm(ctrl, ctrl.current, action))
    assert ctrl.current.relay_requests == 2
