import asyncio
from pathlib import Path
from unittest.mock import Mock

import pytest
from google.genai import types

from openskidive.apps import Applications, Catalog, from_command
from openskidive.control import validate
from openskidive.gemini import Live, config
from openskidive.metrics import Turn, clock
from test_control import begin, system


EXE = Path("test/Tencent/WeMeet/wemeetapp.exe")


def fixture(window=None, minimized=False):
    backend = Mock()
    backend.find.return_value = window
    backend.minimized.return_value = minimized
    backend.ready.return_value = False
    backend.escape.return_value = False
    return Applications(Catalog([EXE, EXE, Path("WeMeetUninstall.exe")]), backend, .1)


def turn():
    now = clock()
    return Turn("1", now, now, 0, now, name="open_application")


def invoke(apps, t, enabled=True, current=lambda: True, timeout=1):
    return asyncio.run(apps.open("腾讯会议", t, enabled, current, deadline=clock()+timeout))


def test_aliases_and_duplicate_shortcuts():
    apps = fixture()
    assert apps.catalog.labels == {"腾讯会议"}
    for text in ("打开腾讯会议", "请帮我启动腾讯视频会议！", "切换到 Tencent Meeting", "切回 WeMeet"):
        assert apps.catalog.resolve(from_command(text)).path == EXE
    with pytest.raises(ValueError, match="ambiguous"):
        Catalog([EXE, Path("other/wemeetapp.exe")]).resolve("腾讯会议")


@pytest.mark.parametrize("text", [
    "不要打开腾讯会议", "打开腾讯", "打开腾讯会议然后退出", "打开腾讯会议，不对",
    "打开腾讯会议.exe", "打开卸载 腾讯会议", "打开C:/Windows/cmd.exe", "打开https://example.com",
])
def test_only_complete_known_commands(text):
    with pytest.raises(ValueError):
        fixture().catalog.resolve(from_command(text))


def test_open_tool_desktop_only():
    for bench in (True, False):
        tools = config(bench=bench).tools[0].function_declarations
        apps = [tool for tool in tools if tool.name == "open_application"]
        assert bool(apps) == (not bench)
        if apps:
            assert set(apps[0].parameters.required) == {"name", "turn_id"}
    with pytest.raises(ValueError):
        validate("open_application", {"name": "腾讯会议", "args": "--flag"})
    ctrl, rig = system()
    ctrl.args.command = "bench"
    begin(ctrl)
    assert ctrl.submit("id", "open_application", {"turn_id": "1", "name": "微信"}) == "app_action_disabled"
    assert ctrl.commands.empty()


@pytest.mark.parametrize("hwnd,iconic,expected", [
    (None, False, "launch"), (7, False, "activate"), (8, True, "restore"),
])
def test_routes_and_metrics(hwnd, iconic, expected):
    apps, t = fixture(hwnd, iconic), turn()
    apps.backend.ready.side_effect = [False, True]
    assert invoke(apps, t) == "app_ready"
    assert t.app_route == expected and t.steps == 1
    assert t.window_ready >= t.dispatch
    assert t.report()["dispatch_to_window_ms"] is not None
    assert apps.backend.launch.call_count == int(hwnd is None)
    assert apps.backend.activate.call_count == int(hwnd is not None)
    assert "腾讯会议" not in str(t.report())


def test_active_preview_timeout_and_interruption():
    apps, t = fixture(4), turn()
    apps.backend.ready.return_value = True
    assert invoke(apps, t) == "app_already_active"
    assert t.dispatch is None and t.window_ready is not None
    assert invoke(apps, turn(), enabled=False) == "preview"
    assert invoke(apps, turn(), timeout=-1) == "outside_turn"
    assert invoke(apps, turn(), current=lambda: False) == "interrupted"
    apps.backend.activate.assert_not_called()
    apps.backend.launch.assert_not_called()


def test_interrupted_launch_is_not_duplicated():
    apps = fixture()
    apps.ready_timeout = 5
    assert invoke(apps, turn(), current=lambda: not apps.backend.launch.called) == "interrupted"
    apps.backend.ready.side_effect = [False, True]
    t = turn()
    assert invoke(apps, t) == "app_ready"
    assert t.app_route == "pending" and t.dispatch is None
    apps.backend.launch.assert_called_once()


def test_focus_denial_never_relaunches():
    apps = fixture(99)
    apps.ready_timeout = 0
    assert invoke(apps, turn()) == "app_focus_denied"
    apps.backend.launch.assert_not_called()


def test_gemini_to_application_without_screen():
    async def run():
        ctrl, rig = system()
        rig.apps = fixture()
        rig.apps.backend.ready.side_effect = [False, True]
        begin(ctrl)
        ctrl.screen = None
        msg = types.LiveServerMessage(tool_call={"function_calls": [
            {"id": "launch", "name": "open_application", "args": {"turn_id": "1", "name": "腾讯会议"}}
        ]})
        await Live(ctrl, None).handle(msg)
        job = asyncio.create_task(ctrl.execute(rig))
        try:
            await asyncio.wait_for(ctrl.done.wait(), 1)
            assert rig.log[-1]["status"] == "app_ready"
            assert not rig.events
            rig.apps.backend.launch.assert_called_once()
        finally:
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)
    asyncio.run(run())
