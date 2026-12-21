"""From final transcript to a simulated calculator panel, with no keyboard or desktop input."""
import asyncio
import sys
from decimal import Decimal
from types import SimpleNamespace as NS

import pytest

from openskidive import calculation, calculator_ui, desktop_actions as da
from openskidive.metrics import Turn
from openskidive.routing import Proposal, commands
from openskidive.providers import Vision
from openskidive.speech import classify
from test_providers import call, sockets
from test_live_voice import sample
from test_native_desktop import BUTTON, rig, speak
from test_scheduler import running


@pytest.mark.parametrize("text, keys, result, explicit", [
    ("计算一加一", "1+1", "2", False),
    ("一加一等于多少？", "1+1", "2", False),
    ("1+1=?", "1+1", "2", False),
    ("帮我算一下1＋1。", "1+1", "2", False),
    ("请帮我算一下十六乘以二", "16*2", "32", False),
    ("用计算器算一加一", "1+1", "2", True),
    ("打开计算器，然后计算一加一", "1+1", "2", True),
    ("用计算器帮我算一下 1 + 1", "1+1", "2", True),
    ("在计算器里算一下12.5减去三点五", "12.5-3.5", "9", True),
    ("使用计算器计算一百零五除以五", "105/5", "21", True),
    ("calculate 12 minus 18", "12-18", "-6", False),
    ("What is 1 plus 1?", "1+1", "2", False),
    ("open calculator and compute 8 divided by 4", "8/4", "2", True),
    ("帮我算一下2乘3加4", "2*3+4", "10", False),
    ("算一下二十二加一百", "22+100", "122", False),
])
def test_arithmetic_transcription(text, keys, result, explicit):
    assert classify(text) == "command"
    goal, = commands(text)
    assert calculation.parse(goal) == calculation.Calculation(keys, explicit, Decimal(result))


@pytest.mark.parametrize("text", ["打开计算器", "一", "不要计算1+1", "搜索1+1", "输入1+1",
                                 "我昨天算一加一", "关掉计算器", "calculate 1+1;foo", "1+1=8",
                                 "1+1再删除", "2 ** 1000", "今天几号", "点一下计算器右上角关闭"])
def test_unrelated_goals_not_arithmetic(text):
    assert calculation.parse(text) is None


@pytest.mark.parametrize("text, error", [("算2除以零", "calc_divide_zero"),
                                          ("一加二乘三", "calc_unsupported"),
                                          ("一百二加三", "calc_unsupported"),
                                          ("123456789012345+1", "calc_unsupported")])
def test_invalid_calculations_never_launch(text, error):
    assert calculation.parse(text).error == error


class Panel:
    def __init__(self):
        self.keys = ""
        self.display, self.expr = Decimal(0), ""
        self.answer = Decimal(2)

    def prepare(self, keys):
        assert all(k in calculator_ui.BUTTONS for k in keys)

    def read(self):
        return self.display, self.expr

    def press(self, key, current):
        assert current()
        self.keys += key
        if key == "C":
            self.display, self.expr = Decimal(0), ""
        elif key == "+":
            self.expr = "表达式为 1 加"
        elif key == "=":
            self.expr, self.display = "表达式为 1 加 1 等于", self.answer
        else:
            self.display = Decimal(key)


def setup(monkeypatch, *, active=True, enabled=True):
    s, r = rig(enabled=enabled)
    r.front = active
    r.opens = []
    panel = Panel()
    app = NS(label="计算器", app_id=calculator_ui.APP_ID)
    r.apps.catalog = NS(resolve=lambda _: app, by_name={}, contains=lambda _: False)
    r.apps.backend = NS(ready=lambda a: a is app and r.front)

    async def open_app(name, turn, execute, alive, *, deadline):
        assert name == "计算器" and alive()
        if not execute:
            return "preview"
        r.front = True
        r.window += 1
        r.opens.append(name)
        return "app_ready"

    def run(hwnd, identity, plan, turn, alive):
        assert hwnd == r.window and r.front and identity is app
        return calculator_ui._drive(panel, plan, turn, alive, timeout=.03)

    async def calculate(*args):
        return await calculator_ui.execute(r, *args)

    r.apps.open, r.calculate = open_app, calculate
    monkeypatch.setattr(calculator_ui, "_run", run)
    return s, r, panel


@pytest.mark.parametrize("text,active,enabled,status,launch", [
    ("计算一加一", True, True, "verified", False),
    ("一加一等于多少", True, True, "verified", False),
    ("1+1", True, True, "verified", False),
    ("帮我算一下一加一", True, True, "verified", False),
    ("用计算器算一加一", True, True, "verified", False),
    ("打开计算器算一加一", False, True, "verified", True),
    ("打开计算器，然后计算一加一", False, True, "verified", True),
    ("用计算器算一下1+1", False, True, "verified", True),
    ("计算1+1", False, True, "calc_not_active", False),
    ("用计算器算1+1", False, False, "preview", False),
    ("用计算器计算一除以零", False, True, "calc_divide_zero", False),
    ("用计算器算1+2*3", False, True, "calc_unsupported", False),
])
def test_final_speech_to_actual_button_sequence(monkeypatch, text, active, enabled, status, launch):
    async def run():
        s, r, panel = setup(monkeypatch, active=active, enabled=enabled)
        async with running(s):
            await speak(s, text)
            assert s.current.status == status
            assert bool(r.opens) == launch and not r.requests
            assert panel.keys == ("1+1=" if status == "verified" else "")
            assert "1+1" not in repr(r.logs)
            assert "1+1" not in repr(s.history)
            if status == "verified":
                assert panel.display == 2 and s.current.steps == 4 and s.current.window_ready
    asyncio.run(run())


def test_calculator_must_not_erase_a_partial_expression(monkeypatch):
    async def run():
        s, r, panel = setup(monkeypatch)
        panel.display = Decimal(36)
        panel.expr = "36 +"
        async with running(s):
            await speak(s, "算一加一")
            assert s.current.status == "calc_in_progress" and not panel.keys
    asyncio.run(run())


def test_wrong_or_stale_display_never_reports_success(monkeypatch):
    async def run():
        s, r, panel = setup(monkeypatch)
        panel.answer = Decimal(999)
        async with running(s):
            await speak(s, "计算一加一")
            assert s.current.status == "calc_unverified" and panel.keys == "1+1="
    asyncio.run(run())


def test_repeated_fresh_requests_and_interruption():
    panel = Panel()
    turn = Turn("a", 0, 0, 1, 0)
    plan = calculation.parse("计算1+1")
    for _ in range(2):
        assert calculator_ui._drive(panel, plan, turn, lambda: True, .01) == "2"
    assert panel.keys == "1+1=C1+1="
    panel = Panel()
    with pytest.raises(ValueError, match="interrupted"):
        calculator_ui._drive(panel, plan, turn, lambda: panel.keys != "1+", .01)
    assert panel.keys == "1+"


@pytest.mark.parametrize("display,result", [("显示为 2", "2"), ("Display is 1,234.5", "1234.5"),
                                             ("显示为 −3", "-3"), ("2", "2")])
def test_display_value(display, result):
    assert calculator_ui.display_number(display) == Decimal(result)
    assert calculator_ui.display_number("1 + 1 = 2") is None


@pytest.mark.parametrize("text", ["我想用科学计算模式", "查看历史记录", "帮我切换到科学模式", "我想看看工具栏",
                                  "帮我把界面变成紧凑布局", "任务模式 帮我整理一下当前视图"])
def test_outcome_navigation_does_not_require_a_click_verb(text):
    async def run():
        s, r = rig(BUTTON)
        async def predict(req, mark):
            r.requests.append(req)
            if len(r.requests) == 1:
                assert req.general and req.native_available
                return Proposal("inspect_ui", {})
            if len(r.requests) == 2:
                return Proposal("invoke_element", {"element_id": req.desktop.summary()[0]["id"]})
            return Proposal("done", {})
        r.decide = predict
        async with running(s):
            await speak(s, text)
            assert s.current.status == "goal_reached" and len(r.requests) == 3
            assert len(r.events) == 1 and r.events[0][0] == "invoke_element"
    asyncio.run(run())


@pytest.mark.parametrize("text", ["请告诉我如何操作", "关闭计算器", "怎么进入科学模式", "输入账号密码"])
def test_read_only_inspection_does_not_authorize_unrelated_actions(text):
    with pytest.raises(ValueError, match="action_mismatch"):
        da.inspect_goal(text, "")


def test_same_native_button_can_be_reused_after_context_progress():
    async def run():
        s, r = rig(BUTTON)
        def snapshot(source, serial, intent):
            return da.Snapshot(intent, source, serial, (BUTTON,), (("TabItem", str(len(r.events))),))
        r.desktop_snapshot = snapshot
        async def predict(req, mark):
            if req.desktop:
                return Proposal("invoke_element", {"element_id": req.desktop.summary()[0]["id"]})
            return Proposal("inspect_ui", {}) if len(r.events) < 2 else Proposal("done", {})
        r.decide = predict
        async with running(s):
            await speak(s, "查看历史记录")
            assert s.current.status == "goal_reached" and len(r.events) == 2
    asyncio.run(run())


@pytest.mark.parametrize("text", ["输入查看历史记录", "搜索科学模式", "我喜欢这个主题", "怎么打开历史记录",
                                  "请帮我搜索专注模式", "在谷歌搜索历史记录", "假如我想打开深色模式"])
def test_unrelated_commands_do_not_get_reinterpreted_as_goals(text):
    assert not da.outcome_request(text)


def test_outcome_navigation_does_not_authorize_unbound_coordinates():
    async def run():
        s, r = rig(BUTTON, replies=[Proposal("click", {"x": 51, "y": 17})])
        async with running(s):
            await speak(s, "帮我切换到科学模式")
            assert s.current.status == "action_mismatch" and not r.events
    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop backend")
def test_large_control_list_keeps_navigation_and_discards_duplicates():
    from openskidive import uia
    items = [("Button", str(i), i) for i in range(40)]
    items.extend([("MenuItem", "面板", 81), ("MenuItem", "面板", 82), ("TabItem", "查看", 99)])
    result = uia._shortlist(items, da.Intent("inspect"))
    assert len(result) == 24 and result[0][1] == "查看"
    assert not any(name == "面板" for _, name, _ in result)


def test_no_click_permission_stops_before_launch(monkeypatch):
    async def run():
        s, r, panel = setup(monkeypatch, active=False)
        s.args.allow_click = False
        async with running(s):
            await speak(s, "用计算器计算1+1")
            assert s.current.status == "click_disabled" and not panel.keys and not r.opens
    asyncio.run(run())


def test_offline_gemini_goal_protocol_sends_the_result_before_finishing(sockets):
    from google import genai
    async def run():
        s, r = rig(BUTTON)
        async with genai.Client(api_key="offline").aio as client, running(s):
            s.brain = Vision(client, s.args)
            try:
                s.voice.final(sample(s), "我想用科学计算模式")
                async with asyncio.timeout(3):
                    while not sockets or not sockets[0].observations:
                        await asyncio.sleep(.005)
                    wire = sockets[0]
                    assert "Navigate the current app" in str(wire.sent)
                    first = s.pending
                    wire.put(call("propose", first.serial, name="inspect_ui", args={}))
                    wire.put({"serverContent": {"turnComplete": True}})
                    while (not s.pending or not s.pending.desktop or len(sockets) < 2
                           or "element_id" not in str(sockets[1].sent[-3:]) or len(sockets[1].sent) < 4):
                        await asyncio.sleep(.005)
                    selector = sockets[1]
                    declaration = selector.sent[0]["setup"]["tools"][0]["functionDeclarations"][0]
                    names = declaration["parameters"]["properties"]["name"]["enum"]
                    assert "invoke_element" in names and "web_search" not in names
                    choice = s.pending
                    token = choice.desktop.summary()[0]["id"]
                    selector.put(call("propose", choice.serial, name="invoke_element", args={"element_id": token}))
                    while not s.pending or s.pending is choice or "last_desktop_result" not in str(wire.sent):
                        await asyncio.sleep(.005)
                    assert "verified" in str(wire.sent[-3:])
                    wire.put(call("propose", s.pending.serial, name="done", args={}))
                    await s.done.wait()
                    assert len(r.events) == 1 and s.current.status == "goal_reached"
            finally:
                await s.brain.close()
    asyncio.run(run())
