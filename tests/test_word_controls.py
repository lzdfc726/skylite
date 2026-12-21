"""Replay final transcripts through the scheduler with an isolated Word UIA provider."""
import asyncio
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import openskidive
from openskidive import word
from test_live_voice import sample
from test_scheduler import make, running


def setup_word(monkeypatch, *, enabled=True, allow=True, editor=False):
    ui = []
    s, r = make(scheduler=True, precompute=False, allow_click=allow, speech_event=lambda *a: ui.append(a))
    r.enabled, r.effects, r.editor, r.active = enabled, [], editor, "insert"
    r.is_word = lambda hwnd: hwnd in (7, 8)
    r.win = NS(title=lambda hwnd: "Word" if not r.editor else "Document - Word",
               escape_down=lambda: False, user=NS(GetAncestor=lambda hwnd, _: hwnd))
    monkeypatch.setattr(word, "editor", lambda hwnd: "Word" if r.is_word(hwnd) else None)
    monkeypatch.setattr(openskidive, "windows", r.win, raising=False)
    monkeypatch.setattr(openskidive, "winapps", NS(_pid=lambda hwnd: 123), raising=False)
    m = NS(UIA_NamePropertyId=1, TreeScope_Descendants=2, UIA_TabItemControlTypeId=50019,
           UIA_ListItemControlTypeId=50007, UIA_SelectionItemIsSelectedPropertyId=3,
           UIA_SelectionItemPatternId=4, IUIAutomationSelectionItemPattern=5,
           UIA_InvokePatternId=6, IUIAutomationInvokePattern=7)

    def new():
        r.effects.append("blank")
        r.editor = True

    def element(kind, cls, name, hwnd):
        def select():
            r.effects.append(name)
            r.active = name
        pat = NS(QueryInterface=lambda _: NS(Invoke=new, Select=select))
        return NS(CurrentControlType=kind, CurrentClassName=cls, CurrentIsOffscreen=False,
                  CurrentIsEnabled=True, CurrentNativeWindowHandle=hwnd,
                  GetCurrentPattern=lambda _: pat, GetCurrentPropertyValue=lambda _: name in ("blank", r.active))

    def find(_, labels):
        name = next(k for k, v in word.LABELS.items() if v[0] in labels)
        kind, cls = (50019 if r.editor else 50007), "NetUIRibbonTab"
        if name == "blank":
            kind, cls = 50007, "NetUIListViewItem"
        items = [element(50026, "NetUIGroup", name, r.window), element(kind, cls, "other", 99)]
        if not getattr(r, "missing", False):
            items.append(element(kind, cls, name, r.window))
        if getattr(r, "duplicate", False):
            items.append(element(kind, cls, name, r.window))
        return NS(Length=len(items), GetElement=items.__getitem__)

    def ctrl_n(hwnd):
        assert hwnd == r.window and r.editor
        r.effects.append("Ctrl+N")
        r.window = 8

    r.win.word_new = ctrl_n
    api = NS(ElementFromHandle=lambda h: NS(CurrentNativeWindowHandle=h, FindAll=find),
             CreatePropertyCondition=lambda _, name: (name,), CreateOrCondition=lambda a, b: a+b)
    monkeypatch.setattr(openskidive, "browser", NS(_automation=lambda: nullcontext((m, api))), raising=False)
    monkeypatch.setattr(word, "_ribbon", lambda m, api, root: root if r.editor else None)
    return s, r, ui


async def speak(s, text):
    async with running(s):
        s.voice.final(sample(s), text)
        await asyncio.wait_for(s.done.wait(), 1)
    return s.current.status


@pytest.mark.parametrize("text,editor,expected", [
    ("点击空白文档", False, "blank"), ("打开空白文档", False, "blank"),
    ("新建空白文档", True, "Ctrl+N"), ("Click blank document.", True, "Ctrl+N"),
    ("点击开始", True, "home"), ("点击开始", False, "home"),
    ("在 Word 里面点击开始", True, "home"), ("点击 Word 的开始", True, "home"),
    ("Click on the Home tab", True, "home"), ("切换到审阅选项卡", True, "review"),
])
def test_word_speech(monkeypatch, text, editor, expected):
    s, r, ui = setup_word(monkeypatch, editor=editor)
    assert asyncio.run(speak(s, text)) == "verified", (r.logs, ui)
    assert r.effects == [expected] and s.current.window == r.window
    assert s.current.steps == 1 and not r.events and not r.requests
    assert any(k == "action" and "Verified" in v for k, v in ui)


@pytest.mark.parametrize("mode,status", [
    ("preview", "preview"), ("disabled", "click_disabled"), ("selected", "verified"),
    ("missing", "word_control_missing"), ("duplicate", "ambiguous_target"),
    ("interrupt", "interrupted"),
])
def test_word_no_input(monkeypatch, mode, status):
    s, r, _ = setup_word(monkeypatch, enabled=mode != "preview", allow=mode != "disabled")
    r.missing, r.duplicate = mode == "missing", mode == "duplicate"
    if mode == "selected":
        r.active = "home"
    if mode == "interrupt":
        r.win.escape_down = lambda: True
    assert asyncio.run(speak(s, "点击开始")) == status
    assert not r.effects and not r.events and not r.requests and not s.current.steps


def test_focus_lost_during_lookup(monkeypatch):
    s, r, _ = setup_word(monkeypatch)
    def switch(*args):
        r.window = 99
        return None
    monkeypatch.setattr(word, "_ribbon", switch)
    assert asyncio.run(speak(s, "点击开始")) == "interrupted"
    assert not r.effects


def test_word_intent_scope():
    for text in ("不要点击开始", "点击开始并输入文字", "点击开始菜单", "点击开始播放", "点击删除",
                 "不要点击保存", "点击保存并关闭", "点击另存为", "点击保存到云端"):
        assert not word.command(text)


@pytest.mark.parametrize("image,cls,title,app", [
    ("wps.exe", "OpusApp", "QA.docx - WPS Office", "WPS"),
    ("wps.exe", "KWordMainWindow", "文字文档1 - WPS 文字", "WPS"),
    ("WINWORD.EXE", "OpusApp", "Document1 - Word", "Word"),
    ("wps.exe", "OpusApp", "QA.xlsx - WPS Office", None),
    ("wps.exe", "OpusApp", "QA.pdf - WPS Office", None),
    ("wps.exe", "OpusApp", "WPS Office", None),
    ("wps.exe", "Dialog", "QA.docx - WPS Office", None),
    ("notepad.exe", "OpusApp", "QA.docx - WPS Office", None),
])
def test_office_identity(monkeypatch, image, cls, title, app):
    def get_class(h, buf, size):
        buf.value = cls
        return len(cls)
    win = NS(user=NS(GetClassNameW=get_class), title=lambda _: title)
    monkeypatch.setattr(openskidive, "windows", win, raising=False)
    monkeypatch.setattr(openskidive, "winapps", NS(_pid=lambda _: 5, _image=lambda _: Path(image)), raising=False)
    assert word.editor(7) == app


def setup_writer(monkeypatch, *, app="WPS", **kw):
    s, r, ui = setup_word(monkeypatch, **kw)
    r.heading = "QA.docx - WPS Office"
    r.win.title = lambda hwnd: r.heading
    r.win.office_key = lambda hwnd, target: r.effects.append(target)
    r.win.owned_dialog = lambda hwnd, active: active == 66
    r.win.document_active = lambda hwnd, doc: doc.name == "QA.docx"
    monkeypatch.setattr(word, "editor", lambda hwnd: app if hwnd == 7 else None)
    return s, r, ui


@pytest.mark.parametrize("text,control", [("点击插入。", "insert"), ("点击，插入", "insert"),
                                           ("点击开始", "home"), ("Click the Insert tab", "insert")])
def test_wps_tabs(monkeypatch, text, control):
    s, r, ui = setup_writer(monkeypatch)
    assert asyncio.run(speak(s, text)) == "dispatched"
    assert r.effects == [control, "dismiss_tips"]
    assert not r.requests and not r.events and s.current.steps == 1
    assert ("office", dict(turn="1", editor="WPS", control=control)) in r.logs
    assert any("Shortcut sent" in v for k, v in ui if k == "action")


@pytest.mark.parametrize("app,text", [("Word", "点击保存"), ("WPS", "点击保存按钮"),
                                      ("Word", "Click Save"), ("WPS", "在 WPS 里面点击保存。")])
def test_office_save_checks_disk(monkeypatch, tmp_path, app, text):
    s, r, _ = setup_writer(monkeypatch, app=app)
    s.document = tmp_path / "QA.docx"
    s.document.write_bytes(b"before")
    def press(hwnd, key):
        assert key == "save"
        s.document.write_bytes(b"saved")
    r.win.office_key = press
    assert asyncio.run(speak(s, text)) == "verified"
    assert not r.requests and not r.events and s.current.steps == 1
    assert s.document.read_bytes() == b"saved"


def test_wps_modal_never_accepted(monkeypatch):
    s, r, ui = setup_writer(monkeypatch)
    def save(hwnd, key):
        r.effects.append(key)
        r.window = 66
    r.win.office_key = save
    assert asyncio.run(speak(s, "点击保存")) == "save_prompt"
    assert r.effects == ["save"] and not r.events
    assert any("save dialog" in v for k, v in ui if k == "action")


@pytest.mark.parametrize("text", ["点击插入", "点击保存"])
def test_wps_guarded(monkeypatch, text):
    async def switched():
        s, r, _ = setup_writer(monkeypatch)
        async with running(s):
            segment = sample(s)
            segment.window_title = "Other.docx - WPS Office"
            s.voice.final(segment, text)
            await asyncio.wait_for(s.done.wait(), 1)
            assert s.current.status == "target_changed"
            assert not r.effects
    asyncio.run(switched())
    for enabled, allow, status in [(True, False, "click_disabled"), (False, True, "preview")]:
        s, r, _ = setup_writer(monkeypatch, enabled=enabled, allow=allow)
        assert asyncio.run(speak(s, text)) == status
        assert not r.effects and not r.requests and not r.events


def test_interrupt_after_ribbon_key(monkeypatch):
    s, r, _ = setup_writer(monkeypatch)
    def interrupt(hwnd, key):
        r.effects.append(key)
        r.window = 99
    r.win.office_key = interrupt
    assert asyncio.run(speak(s, "点击插入")) == "interrupted"
    assert r.effects == ["insert"]
