"""Replay complete utterances and UIA fixtures. Never send live desktop input."""
import asyncio
from contextlib import nullcontext
from dataclasses import replace
import sys
from types import SimpleNamespace as NS

import pytest

from openskidive import desktop_actions as da
from openskidive.voice_race import signature
from openskidive.switching import Window
from test_command_consensus import ballot_for
from test_native_desktop import BUTTON, WIN, rig, speak
from test_scheduler import running


@pytest.mark.parametrize("phrase", [
    "输入会议号 000 123 456。", "请输入会议号零零零幺二三四五六",
    "帮我输入会议号，000-123-456。", "在会议号里面输入000123456",
    "在会议号输入框里输入000123456", "输入 000123456",
    "输入订单编号000123456", "Enter meeting ID 000 123 456.",
])
def test_number_entry_has_one_native_action_and_no_submit(phrase):
    async def run():
        s, r = rig(replace(BUTTON, role="Edit", capabilities=("set_value",)))
        async with running(s):
            await speak(s, phrase)
            assert s.current.status == "verified", r.logs
            assert len(r.events) == 1 and r.events[0][0] == "set_value"
            assert r.events[0][1]["text"] == "000123456"
            assert "000123456" not in repr(s.history) and not r.requests
    asyncio.run(run())


def test_missing_number_does_not_type_the_field_name():
    async def run():
        s, r = rig()
        async with running(s):
            await speak(s, "输入会议号")
            assert s.current.status == "number_missing" and not r.events
    asyncio.run(run())


def test_numbers_must_agree_in_full_and_keep_leading_zero():
    a, b = "输入会议号 012 345 678。", "输入会议号零一二三四五六七八"
    assert signature(a) == signature(b)
    for different in ("输入会议号12345678", "输入会议号012345679", "输入会议号012345678然后加入会议",
                      "输入订单号012345678", "输入会议号012345678，不对", "不要输入会议号012345678"):
        assert signature(a) != signature(different)
        _, _, ballot = ballot_for(a, b, a, different, select_conflicts=False)
        ballot.speech.ended.set()
        assert ballot.choose() is False
    assert da.number_entry("输入验证码012345678") is None
    assert da.number_entry("输入会议号012345678然后加入会议") is None
    assert da.field_key("请输入会议号") == da.field_key("会议号")
    assert da.field_key("请输入会议号") != da.field_key("会议号备注")


@pytest.mark.parametrize("label", ["File", "Edit"])
def test_app_alias_switches_then_clicks_menu_from_one_utterance(label):
    async def run():
        s, r = rig(replace(BUTTON, label=label, role="MenuItem", capabilities=("expand_element",)))
        r.window = 88
        r.list_windows = lambda: (Window(88, 1234, "VS Code - browser", True), WIN)
        r.application_name = lambda w: "Code" if w == WIN.hwnd else "chrome"
        async def activate(turn, choice, current):
            assert choice.window == WIN and choice.tab is None and current()
            r.events.append(("switch_window", {}))
            r.window = turn.window = WIN.hwnd
            turn.steps += 1
            return "verified"
        r.switch_choice = activate
        async with running(s):
            await speak(s, "点击 VS Code，然后点击 " + label + "。")
            assert [name for name, _ in r.events] == ["switch_window", "expand_element"], r.logs
            assert r.lookups[-1].query.casefold() == label.casefold()
            assert s.current.status == "verified" and not r.requests
    asyncio.run(run())


def test_identical_running_apps_do_not_choose_a_window_by_guessing():
    async def run():
        s, r = rig()
        r.application_name = lambda w: "Code"
        r.list_windows = lambda: (WIN, replace(WIN, hwnd=100))
        async with running(s):
            await speak(s, "点击 VS Code")
            assert not r.events and s.current.status == "ambiguous_switch"
    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows UIA backend")
@pytest.mark.parametrize("case", ["formatted", "wrong_digit", "moved", "readonly", "nonempty", "password"])
def test_real_field_dispatch_contract_with_qt_style_readback(monkeypatch, case):
    from openskidive import uia
    edits = []
    field = replace(BUTTON, role="Edit", label="请输入会议号", capabilities=("set_value",))
    snap = da.Snapshot(da.number_entry("输入000123456"), WIN.hwnd, 1, (field,))
    el = NS(CurrentIsEnabled=True, CurrentIsPassword=case == "password",
            CurrentIsOffscreen=False, CurrentName=field.label)
    pattern = NS(CurrentIsReadOnly=case == "readonly", CurrentValue="old" if case == "nonempty" else "")
    def write(value):
        edits.append(value)
        pattern.CurrentValue = "000 123 457" if case == "wrong_digit" else "000 123 456"
    pattern.SetValue = write
    api = NS(CompareElements=lambda a, b: a is b, GetFocusedElement=lambda: None if case == "moved" else el)
    monkeypatch.setattr(uia.browser, "_automation", lambda: nullcontext((None, api)))
    monkeypatch.setattr(uia, "_controls", lambda *a: [(field, el)])
    monkeypatch.setattr(uia, "_pattern", lambda *a: pattern)
    monkeypatch.setattr(uia, "_native_window", lambda w: None)
    monkeypatch.setattr(uia, "escape_down", lambda: False)
    def act():
        return uia._act(NS(dispatch=0, steps=0), snap, field, "set_value", True, lambda: True)
    if case in ("formatted", "wrong_digit"):
        assert act() == ("verified" if case == "formatted" else "unverified_step")
        assert edits == ["000123456"]
    else:
        with pytest.raises(ValueError, match="unsafe_field|target_changed"):
            act()
        assert not edits


@pytest.mark.skipif(sys.platform != "win32", reason="Windows UIA backend")
def test_electron_document_exception_is_only_for_an_application_menu():
    from openskidive import uia
    m = NS(UIA_MenuBarControlTypeId=1, UIA_MenuControlTypeId=2, UIA_MenuItemControlTypeId=3,
           UIA_DocumentControlTypeId=4, UIA_TitleBarControlTypeId=5, UIA_WindowControlTypeId=6)
    api = NS(RawViewWalker=NS(GetParentElement=lambda obj: obj.parent), CompareElements=lambda a,b: a is b)
    root = object()
    def belongs(*kinds, menu=True):
        parent = root
        for kind in reversed(kinds):
            parent = NS(CurrentControlType=kind, CurrentName="More", parent=parent)
        return uia._belongs(m, api, NS(parent=parent), root, app_menu=menu)
    assert belongs(1, 7, 4)
    assert belongs(2, 3, 1, 7, 4)
    assert not belongs(1, 7, 4, menu=False)
    assert not belongs(1, 7, 4, 4)
    assert not belongs(7, 4)
    assert not belongs(1, 4, 6)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows UIA backend")
def test_browser_history_and_search_prefer_the_active_document(monkeypatch):
    from openskidive import browser
    docs = [NS(CurrentIsOffscreen=False) for _ in range(2)]
    m = NS(UIA_ControlTypePropertyId=1, UIA_DocumentControlTypeId=2, TreeScope_Descendants=3)
    api = NS(CreatePropertyCondition=lambda *a: None, CompareElements=lambda a, b: a is b)
    root = NS(FindAll=lambda *a: NS(Length=len(docs), GetElement=docs.__getitem__))
    monkeypatch.setattr(browser, "_focused_document", lambda *a: docs[1])
    assert browser._active_document(m, api, 1, root) is docs[1]
    monkeypatch.setattr(browser, "_focused_document", lambda *a: None)
    monkeypatch.setattr(browser, "_document_parent", lambda m, api, w, el: el)
    assert browser._active_document(m, api, 1, root) is None
    docs[0].CurrentIsOffscreen = True
    assert browser._active_document(m, api, 1, root) is docs[1]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows UIA backend")
@pytest.mark.parametrize("case", ["click", "hover", "open", "overlay", "interrupted"])
def test_leaf_menu_rechecks_point_and_popup(monkeypatch, case):
    from openskidive import uia, windows
    actions = []
    turn = NS(dispatch=0, steps=0)
    el = NS(CurrentBoundingRectangle=NS(left=70, right=140, top=0, bottom=70))
    api = NS(CompareElements=lambda a, b: a is b, ElementFromPoint=lambda p: None if case == "overlay" else el)
    m = NS(tagPOINT=lambda x, y: (x, y))
    monkeypatch.setattr(uia, "foreground", lambda: WIN.hwnd)
    monkeypatch.setattr(uia, "escape_down", lambda: False)
    monkeypatch.setattr(windows, "under", lambda *p: WIN.hwnd)
    monkeypatch.setattr(windows, "cursor", lambda: (105, 35))
    monkeypatch.setattr(windows, "inject", lambda name, *args: actions.append(name))
    monkeypatch.setattr(uia, "_menu_visible", lambda *a: case == "open" or "click" in actions
                        or case == "hover" and "move" in actions)
    def run():
        return uia._open_menu(m, api, el, turn, BUTTON, lambda: not (case == "interrupted" and actions))
    if case == "overlay":
        with pytest.raises(ValueError, match="target_changed"):
            run()
        assert not actions
    elif case == "interrupted":
        assert run() == "unverified_step" and actions == ["move"]
    else:
        assert run() == "verified"
        assert actions == {"click": ["move", "click"], "hover": ["move"], "open": []}[case]
