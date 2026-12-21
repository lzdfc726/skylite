"""Replay Desktop tool traffic against fake windows. The real OS probe is opt-in."""
import asyncio
from dataclasses import replace
import json
import sys
import threading
from types import SimpleNamespace as NS

import pytest

from openskidive import desktop_actions as da, tool_registry as registry
from openskidive.metrics import clock, Turn
from openskidive.providers import schema, Vision
from openskidive.routing import Proposal
from openskidive.session import Environment
from openskidive.switching import Window
from test_general_tasks import replay
from test_live_voice import sample
from test_providers import call, sockets
from test_scheduler import running, until

WIN = Window(91533, 18712, "PRIVATE_WINDOW_TITLE")
WINDOW = da.Target(WIN, "Notepad", registry.WINDOW_OPS, state="normal")
BUTTON = da.Target(WIN, "设置", ("invoke_element",), "Button", (3119, 382))
ON_WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop backend")


def rig(*targets, enabled=True, replies=(), **kwargs):
    s, r = replay(replies, **kwargs)
    r.window = WIN.hwnd
    r.enabled = enabled
    r.is_web_window = lambda w: False
    r.environment = lambda w: Environment(w, application="Notepad")
    r.lookups = []

    def snap(source, serial, intent):
        r.lookups.append(intent)
        return da.Snapshot(intent, source, serial, targets)

    async def perform(turn, snapshot, action, current, alive):
        assert current() and alive()
        snapshot.bind(action.name, action.args)
        if not enabled:
            return "preview"
        turn.steps += 1
        turn.dispatch = clock()
        r.events.append((action.name, action.args))
        return "verified"

    r.desktop_snapshot, r.desktop_action = snap, perform
    return s, r


async def speak(s, text):
    last = s.current
    s.voice.final(sample(s), text)
    await until(lambda: s.current is not None and s.current is not last and s.done.is_set())


@pytest.mark.parametrize("text,query,op", [
    ("点记事本右上角关闭", "记事本", "close"),
    ("计算器右上角关闭", "计算器", "close"),
    ("帮我点击记事本的右上角的关闭按钮。", "记事本", "close"),
    ("点右上角的叉", "", "close"),
    ("关闭当前窗口", "", "close"),
    ("把这个窗口关了吧", "", "close"),
    ("帮我把刚打开的记事本关一下", "记事本", "close"),
    ("最小化", "", "minimize"),
    ("把计算器关掉", "计算器", "close"),
    ("最小化记事本", "记事本", "minimize"),
    ("帮我把VS Code最大化", "vscode", "maximize"),
    ("还原微信窗口", "微信", "restore"),
    ("把浏览器移到屏幕左边", "浏览器", "left"),
    ("将编辑器放到右边", "编辑器", "right"),
    ("Click the X in the top right of Notepad", "notepad", "close"),
    ("maximize the current window", "", "maximize"),
    ("close calculator", "calculator", "close"),
])
def test_spoken_window_intent_routes_before_coordinates(text, query, op):
    async def run():
        s, r = rig(WINDOW)
        async with running(s):
            await speak(s, text)
            assert r.lookups == [da.Intent(op, query)]
            assert s.current.status == "verified"
            assert len(r.events) == 1 and not r.requests
            assert r.events[0][0] == "window_control"
            assert r.events[0][1]["operation"] == op
            assert s.session.last_desktop["operation"] == "window_control " + op
            assert WIN.title not in repr(r.logs)
    asyncio.run(run())


@pytest.mark.parametrize("text", [
    "不要关闭记事本", "我想知道怎么关闭记事本", "关闭所有窗口", "关闭标签页", "关闭对话框",
    "点击关闭", "搜索关闭记事本", "输入关闭当前窗口", "关闭计算器和记事本所有窗口",
    "how do I close Notepad?", "close all windows", "close this tab", "click delete",
])
def test_no_implicit_window_close(text):
    assert da.window_intent(text) is None


def test_separate_window_commands_preserve_both_named_targets():
    from openskidive.routing import commands
    pair = commands("点记事本右上角关闭和计算器右上角关闭")
    assert [da.window_intent(p).query for p in pair] == ["记事本", "计算器"]
    assert len(commands("关闭记事本和计算器")) == 1


@pytest.mark.parametrize("targets, expected", [
    ((), "window_missing"), ((WINDOW, WINDOW), "ambiguous_window"),
    ((replace(WINDOW, capabilities=("minimize",)),), "unsupported_control"),
])
def test_missing_or_ambiguous_never_degrades_to_pixels(targets, expected):
    async def run():
        s, r = rig(*targets)
        async with running(s):
            await speak(s, "点记事本右上角关闭")
            assert s.current.status == expected
            assert not r.events and not r.requests
    asyncio.run(run())


@pytest.mark.parametrize("text,role,operation", [
    ("点击设置", "Button", "invoke_element"), ("点击设置", "TabItem", "select_element"),
    ("选择设置", "ListItem", "select_element"), ("展开设置", "TreeItem", "expand_element"),
    ("收起设置", "TreeItem", "collapse_element"), ("切换开关设置", "CheckBox", "toggle_element"),
    ("在设置输入框里输入Hello World", "Edit", "set_value"),
])
def test_spoken_native_controls(text, role, operation):
    async def run():
        s, r = rig(replace(BUTTON, role=role, capabilities=(operation,)))
        async with running(s):
            await speak(s, text)
            assert s.current.status == "verified" and not r.requests
            assert r.events[0][0] == operation
            if operation == "set_value":
                assert r.events[0][1]["text"] == "Hello World"
                assert "Hello World" not in repr(s.history)
    asyncio.run(run())


def test_preview_click_policy_and_browser_boundary():
    async def run():
        s, r = rig(WINDOW, enabled=False)
        async with running(s):
            await speak(s, "关闭记事本")
            assert s.current.status == "preview" and not r.events
        s, r = rig(BUTTON)
        s.args.allow_click = False
        async with running(s):
            await speak(s, "点击设置")
            assert s.current.status == "click_disabled" and not r.events
        r.is_web_window = lambda w: True
        from openskidive.routing import native_request
        assert native_request("点击设置", r, r.window) is None
        assert native_request("点记事本右上角关闭", r, r.window).window
    asyncio.run(run())


def test_wrong_operation_id_and_unsolicited_actions_cannot_escape_binding():
    bound = da.Snapshot(da.Intent("close", "notepad"), 7, 9, (WINDOW,))
    for args in [dict(operation="minimize", window_id="w9_0"), dict(operation="close", window_id="w8_0"),
                 dict(operation="close", window_id="w9_0", hwnd=12)]:
        with pytest.raises(ValueError):
            bound.bind("window_control", args)
    async def run():
        s, r = rig(WINDOW, replies=[Proposal("window_control", {"window_id": "w1_0", "operation": "close"})])
        async with running(s):
            await speak(s, "任务模式 帮我查找设置")
            assert s.current.status == "invalid_proposal" and not r.events
    asyncio.run(run())


def test_interrupt_and_switch_while_resolving():
    async def run():
        for switch in (True, False):
            s, r = rig(WINDOW)
            release = threading.Event()
            entered = threading.Event()
            old = r.desktop_snapshot
            def delayed(*args):
                entered.set()
                release.wait(.45)
                return old(*args)
            r.desktop_snapshot = delayed
            async with running(s):
                s.voice.final(sample(s), "关闭记事本")
                await until(entered.is_set)
                if switch:
                    r.window += 1
                else:
                    s.voice.final(sample(s), "停一下")
                release.set()
                await until(s.done.is_set)
                await asyncio.sleep(.01)
                assert not r.events
    asyncio.run(run())


def test_live_sdk_uses_text_only_bound_window_ids(sockets):
    from google import genai
    async def run():
        s, r = rig(WINDOW, replace(WINDOW, label="Calculator", window=Window(88214, 31983, "OTHER")))
        async with genai.Client(api_key="offline").aio as client, running(s):
            s.brain = Vision(client, s.args)
            try:
                s.voice.final(sample(s), "帮我把刚才那个写东西的窗口关掉")
                await until(lambda: sockets and len(sockets[0].sent) >= 4)
                wire = sockets[0]
                payload = json.dumps(wire.sent)
                for forbidden in (WIN.title, str(WIN.hwnd), "image/jpeg", "PRIVATE_WINDOW_TITLE"):
                    assert forbidden not in payload
                assert "window_control" in payload and "available_actions" in payload
                token = s.pending.desktop.summary()[0]["id"]
                assert token in payload
                wire.put(call("propose", s.pending.serial, name="window_control",
                              args=dict(window_id=token, operation="close")))
                await until(s.done.is_set)
                assert s.current.status == "verified" and len(r.events) == 1
            finally:
                await s.brain.close()
    asyncio.run(run())


@pytest.mark.parametrize("lookup", ["find_element", "inspect_ui"])
def test_model_control_discovery_and_verified_feedback(lookup):
    async def run():
        s, r = rig(BUTTON)
        async def predict(req, mark):
            r.requests.append(req)
            if len(r.requests) == 1:
                assert req.native_available
                return Proposal(lookup, {"query": "设置"} if lookup == "find_element" else {})
            if len(r.requests) == 2:
                target, = req.desktop.summary()
                assert "identity" not in target
                return Proposal("invoke_element", dict(element_id=target["id"]))
            assert req.previous_desktop["result"] == "verified"
            assert req.history[-1][-2:] == ("invoke_element", "verified")
            return Proposal("done", {})
        r.decide = predict
        async with running(s):
            await speak(s, "任务模式 帮我找到设置里的深色模式")
            assert len(r.requests) == 3 and s.current.status == "goal_reached"
            assert len(r.events) == 1 and r.events[0][0] == "invoke_element"
    asyncio.run(run())


def test_contract_matches_registry():
    spec = schema(False)["properties"]
    assert set(spec["name"]["enum"]) == set(registry.TOOLS)
    assert set(spec["args"]["properties"]["operation"]["enum"]) == set(registry.WINDOW_OPS)
    for name in (*registry.DESKTOP_LOOKUPS, *registry.DESKTOP_TOOLS):
        assert name in registry.instructions([name])


@pytest.mark.parametrize("reply, status", [("choose", "verified"), ("clarify", "ambiguous_target"),
                                           ("invalid_id", "target_changed"), ("click", "invalid_proposal")])
def test_fuzzy_element_is_bound_to_related_labels(reply, status):
    async def run():
        s, r = rig(BUTTON)
        def partial(source, serial, intent):
            return da.Snapshot(da.Intent("match", intent.query), source, serial, (BUTTON,))
        r.desktop_snapshot = partial
        async def predict(req, mark):
            if reply == "clarify":
                return Proposal("clarify", {})
            if reply == "click":
                return Proposal("click", {"x": 17, "y": 17})
            token = "e0_0" if reply == "invalid_id" else req.desktop.summary()[0]["id"]
            return Proposal("invoke_element", {"element_id": token})
        r.decide = predict
        async with running(s):
            await speak(s, "点一下左边的设置")
            assert s.current.status == status
            assert len(r.events) == int(reply == "choose")
    asyncio.run(run())


@pytest.mark.parametrize("policy", ["legacy", "active"])
def test_same_invoke_cannot_be_repeated_after_an_unconfirmed_dispatch(policy):
    async def run():
        s, r = rig(BUTTON, session_policy=policy)
        async def predict(req, mark):
            r.requests.append(req)
            if req.desktop:
                token = req.desktop.summary()[0]["id"]
                return Proposal("invoke_element", {"element_id": token})
            return Proposal("inspect_ui", {})
        original = r.desktop_action
        async def perform(*args):
            await original(*args)
            return "dispatched"
        r.decide = predict
        r.desktop_action = perform
        async with running(s):
            await speak(s, "任务模式 帮我找到设置里的深色模式")
            assert len(r.events) == 1
            assert r.requests[2].previous_desktop["result"] == "dispatched"
            if policy == "active":
                assert len(r.requests) == 3 and r.requests[2].fallback == "verify_only"
                assert s.current.status == "unverified_step"
            else:
                assert len(r.requests) == 4 and s.current.status == "task_stalled"
    asyncio.run(run())


@pytest.mark.parametrize("label", ["关闭", "不保存", "放弃更改", "Discard", "付款", "密码", "删除", "Confirm"])
def test_sensitive_control_is_never_an_inspection_candidate(label):
    assert not da.safe_label(label)


@ON_WINDOWS
def test_window_targets_use_catalog_identity_and_not_spoofed_titles(monkeypatch):
    from openskidive import native_windows as nw
    app = NS(label="计算器")
    catalog = NS(contains=lambda name: True, resolve=lambda name: app)
    monkeypatch.setattr(nw, "_eligible", lambda w: True)
    monkeypatch.setattr(nw, "_state", lambda h: "normal")
    monkeypatch.setattr(nw, "_capabilities", lambda h: ("close",))
    monkeypatch.setattr(nw.winapps, "application_name", lambda h: "other")
    monkeypatch.setattr(nw.winapps, "_matches", lambda h, a: h == WIN.hwnd and a is app)
    spoof = Window(77891, 81110, "计算器")
    intent = da.window_intent("计算器右上角关闭")
    targets = nw.window_targets((spoof, WIN), spoof.hwnd, intent, catalog)
    assert len(targets) == 1 and targets[0].window == WIN


@ON_WINDOWS
@pytest.mark.parametrize("op", ["minimize", "maximize", "restore", "left", "right"])
def test_window_command_verifies_requested_state(monkeypatch, op):
    from openskidive import native_windows as nw
    state = ["minimized" if op == "restore" else "normal"]
    sent = []
    def send(h, name):
        assert h == WIN.hwnd
        sent.append(name)
        state[0] = {"minimize": "minimized", "maximize": "maximized", "restore": "normal"}.get(name, name)
        return True
    monkeypatch.setattr(nw, "_send", send)
    monkeypatch.setattr(nw, "_half", lambda h, op: (0, 0, 100, 100))
    monkeypatch.setattr(nw, "_rect", lambda h: (0, 0, 100, 100) if sent else (10, 0, 100, 100))
    monkeypatch.setattr(nw, "foreground", lambda: WIN.hwnd)
    monkeypatch.setattr(nw, "escape_down", lambda: False)
    monkeypatch.setattr(nw.winapps, "check_window", lambda w: None)
    monkeypatch.setattr(nw, "_eligible", lambda w: True)
    monkeypatch.setattr(nw, "_state", lambda h: state[0])
    monkeypatch.setattr(nw, "_capabilities", lambda h: registry.WINDOW_OPS)
    monkeypatch.setattr(nw.winapps, "_pid", lambda h: WIN.pid)
    monkeypatch.setattr(nw, "modal", lambda h: False)
    monkeypatch.setattr(nw, "user", NS(IsWindow=lambda h: True))
    t = Turn("x", 0, 0, WIN.hwnd, 0)
    target = replace(WINDOW, state=state[0])
    assert asyncio.run(nw.execute(t, target, op, True, lambda: True, lambda: True)) == "verified"
    assert sent == [op] and t.steps == 1 and t.window_ready >= t.dispatch


@ON_WINDOWS
def test_window_identity_guards_and_graceful_close(monkeypatch):
    from openskidive import native_windows as nw
    sent = []
    monkeypatch.setattr(nw, "foreground", lambda: WIN.hwnd)
    monkeypatch.setattr(nw, "escape_down", lambda: False)
    monkeypatch.setattr(nw.winapps, "check_window", lambda w: None)
    monkeypatch.setattr(nw, "_eligible", lambda w: True)
    monkeypatch.setattr(nw, "_state", lambda h: "normal")
    monkeypatch.setattr(nw, "_capabilities", lambda h: ("close",))
    monkeypatch.setattr(nw.winapps, "_pid", lambda h: WIN.pid)
    monkeypatch.setattr(nw, "modal", lambda h: bool(sent))
    monkeypatch.setattr(nw, "user", NS(PostMessageW=lambda *a: sent.append(a) or True, IsWindow=lambda h: True))
    t = Turn("x", 0, 0, WIN.hwnd, 0)
    async def run():
        assert await nw.execute(t, WINDOW, "close", False, lambda: True, lambda: True) == "preview"
        assert not sent
        assert await nw.execute(t, WINDOW, "close", True, lambda: True, lambda: True) == "window_dialog"
        assert sent == [(WIN.hwnd, nw.WM_CLOSE, 0, 0)]
    asyncio.run(run())
