"""Replay the menu, window identity and browser context boundaries without OS input."""
import asyncio
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest

from openskidive import desktop_actions as da, search
from openskidive.session import AgentSession, Environment
from openskidive.voice_race import signature
from test_command_consensus import ballot_for
from test_native_desktop import WIN, WINDOW, ON_WINDOWS, rig, speak
from test_live_voice import sample
from test_objectives import recorded, actions
from test_scheduler import running, until


@pytest.mark.parametrize("text,app,op", [
    ("点击关闭 VS Code。", "vscode", "close"),
    ("请帮我点击 VS Code 的关闭按钮", "vscode", "close"),
    ("点一下最小化 Excel", "excel", "minimize"),
    ("点击 Word 的最大化按钮", "word", "maximize"),
])
def test_named_window_dispatch(text, app, op):
    async def run():
        s, r = rig(WINDOW)
        async with running(s):
            await speak(s, text)
            assert s.current.status == "verified" and r.lookups == [da.Intent(op, app)]
            assert [(name, args["operation"]) for name, args in r.events] == [("window_control", op)]
    asyncio.run(run())


def test_no_implicit_or_disputed_close():
    a, b = "点击关闭 VS Code。", "点击关闭VS CODE"
    assert signature(a) == signature(b) == signature("关闭VSCode")
    for text in ("点击关闭", "点击关闭文件", "点击关闭所有窗口", "点击关闭标签页", "不要点击关闭VS Code",
                 "点击关闭按钮", "点击关闭VS Code然后不保存", "点击关闭VS Code和Word"):
        assert not da.window_intent(text)
    for text in ("关闭 Word", "不要关闭 VS Code", "最小化VS Code", "关闭VS Code然后不保存"):
        _, _, ballot = ballot_for(a, b, a, text, select_conflicts=False)
        ballot.speech.ended.set()
        assert ballot.choose() is False


@ON_WINDOWS
def test_custom_caption_requires_window_pattern_and_process_identity(monkeypatch):
    from openskidive import native_windows as nw, browser
    pattern = NS(CurrentIsModal=False, CurrentWindowInteractionState=2)
    root = NS(CurrentNativeWindowHandle=WIN.hwnd, CurrentIsEnabled=True, CurrentControlType=1,
              GetCurrentPattern=lambda _: NS(QueryInterface=lambda _: pattern))
    m = NS(UIA_WindowControlTypeId=1, UIA_WindowPatternId=2, IUIAutomationWindowPattern=3)
    monkeypatch.setattr(browser, "_automation", lambda: nullcontext((m, NS(ElementFromHandle=lambda _: root))))
    monkeypatch.setattr(nw, "user", NS(GetWindowLongW=lambda *_: 0x15c70000,
                                      IsIconic=lambda _: False, IsZoomed=lambda _: True))
    monkeypatch.setattr(nw, "_eligible", lambda _: True)
    monkeypatch.setattr(nw.winapps, "application_name", lambda h: "Code" if h == WIN.hwnd else "chrome")
    spoof = type(WIN)(77, 78, "Visual Studio Code", True)
    intent = da.window_intent("点击关闭 VS Code")
    target, = nw.window_targets((spoof, WIN), 77, intent, None)
    assert target.window == WIN and "close" in target.capabilities
    pattern.CurrentIsModal = True
    assert "close" not in nw._capabilities(WIN.hwnd)
    pattern.CurrentIsModal = False
    root.CurrentNativeWindowHandle = 77
    assert "close" not in nw._capabilities(WIN.hwnd)


@pytest.fixture
def menu(monkeypatch):
    from openskidive import uia, windows
    m = NS(UIA_MenuItemControlTypeId=1, UIA_MenuControlTypeId=2, UIA_MenuBarControlTypeId=3,
           UIA_DocumentControlTypeId=4, UIA_TitleBarControlTypeId=5, UIA_WindowControlTypeId=6,
           UIA_ControlTypePropertyId=7, TreeScope_Children=8)
    def node(kind, parent, rid, name="File", rect=(10, 10, 210, 220)):
        return NS(CurrentControlType=kind, parent=parent, GetRuntimeId=lambda: (rid,),
                  CurrentName=name, CurrentIsOffscreen=True, CurrentIsEnabled=True,
                  CurrentIsPassword=False, CurrentBoundingRectangle=rect)
    root = node(6, None, 1)
    doc = node(4, root, 2)
    bar = node(3, doc, 3)
    top = node(1, bar, 4)
    outer = node(2, top, 5)
    popup = node(2, outer, 6)
    item = node(1, popup, 7, "Open Folder... Ctrl+K Ctrl+O", (12, 12, 206, 50))
    state = NS(focus=item, item=item, popup=popup, outer=outer, doc=doc, hit=WIN.hwnd,
               children=[item], calls=[], op="invoke_element")
    popup.FindAll = lambda *_: NS(Length=len(state.children), GetElement=state.children.__getitem__)
    api = NS(RawViewWalker=NS(GetParentElement=lambda el: el.parent), GetFocusedElement=lambda: state.focus,
             CompareElements=lambda a, b: a is b, ElementFromHandle=lambda _: root,
             CreatePropertyCondition=lambda *_: 1)
    def activate():
        state.calls.append(state.op)
        state.focus = doc if state.op == "invoke_element" else node(2, popup, 11)
    pattern = NS(Invoke=activate, Expand=activate, CurrentExpandCollapseState=0)
    monkeypatch.setattr(uia, "_pattern", lambda m, el, op: pattern if op == state.op else None)
    monkeypatch.setattr(uia, "foreground", lambda: WIN.hwnd)
    monkeypatch.setattr(uia, "escape_down", lambda: False)
    monkeypatch.setattr(uia, "_native_window", lambda _: None)
    monkeypatch.setattr(uia.winapps, "list_windows", lambda: (WIN,))
    monkeypatch.setattr(windows, "under", lambda *_: state.hit)
    monkeypatch.setattr(uia.browser, "_automation", lambda: nullcontext((m, api)))
    monkeypatch.setattr(uia.browser, "_bounds", lambda r: r)
    state.lookup = lambda text: uia.snapshot(WIN.hwnd, 1, da.element_intent(text), None)
    state.turn = NS(steps=0, dispatch=0)
    state.act = lambda snap: uia._act(state.turn, snap, snap.targets[0], snap.local()[0], True, lambda: True)
    return state


@ON_WINDOWS
@pytest.mark.parametrize("spoken,shown,operation", [
    ("点击 File 菜单里的 Open Folder", "Open Folder... Ctrl+K Ctrl+O", "invoke_element"),
    ("点击 New File。", "New File... Ctrl+Alt+Windows+N", "invoke_element"),
    ("选择 Settings", "Settings Ctrl+,", "invoke_element"),
    ("click preferences", "Preferences", "expand_element"),
    ("点击打开", "打开(&O)…\tCtrl+O", "invoke_element"),
])
def test_focused_menu_invokes_once(menu, spoken, shown, operation):
    menu.item.CurrentName, menu.op = shown, operation
    snap = menu.lookup(spoken)
    assert snap.local()[0] == operation and "Ctrl" not in repr(snap.summary())
    assert menu.act(snap) == "verified" and menu.turn.steps == 1 and menu.calls == [operation]


@ON_WINDOWS
@pytest.mark.parametrize("change", ["moved", "overlay", "disabled", "popup", "editor", "duplicate"])
def test_revalidate_before_menu_dispatch(menu, change):
    snap = menu.lookup("点击 Open Folder")
    if change == "moved":
        menu.item.CurrentBoundingRectangle = (13, 12, 206, 50)
    elif change == "overlay":
        menu.hit = 99
    elif change == "disabled":
        menu.item.CurrentIsEnabled = False
    elif change == "popup":
        menu.popup.GetRuntimeId = lambda: (44,)
    elif change == "editor":
        menu.popup.parent = menu.doc
    else:
        menu.children.append(menu.item)
    with pytest.raises(ValueError, match="target_changed|unsafe_target"):
        menu.act(snap)
    assert not menu.calls


@ON_WINDOWS
def test_risky_menu_items_are_unavailable(menu):
    for command in ("Revert File", "Share", "Save As", "Close Window"):
        menu.item.CurrentName = command + "... Ctrl+Shift+S"
        with pytest.raises(ValueError, match="unsafe_target"):
            menu.lookup("点击" + command.replace(" ", ""))


@pytest.mark.parametrize("page", ["https://play2048.co/", "https://example.org/article"])
def test_unrelated_task_search_uses_default_engine(monkeypatch, page):
    monkeypatch.setenv("OPENSKIDIVE_SEARCH_ENGINE", "bing")
    async def run():
        s, r = recorded()
        r.window = 12
        r.on_board = lambda _: "2048" in page and not r.events
        r.environment = lambda w: Environment(w, True, page if not r.events else "https://example.org/view")
        s.session.verified_page("27", 12, page)
        async with running(s):
            utterance = sample(s)
            utterance.on_board = r.on_board(12)
            utterance.on_web = not utterance.on_board
            utterance.quick = True
            s.voice.final(utterance, "帮我搜索最近关于 RSS 的论文。")
            await until(lambda: s.current is not None and s.done.is_set())
            assert s.current.status == "goal_reached" and actions(r) == ["web_search", "click"]
            assert r.events[0][2]["query"] == "最近关于 RSS 的论文"
            routes = [(d["engine"], d["source"]) for k, d in r.logs if k == "search_route"]
            assert routes == [("bing", "default")]
    asyncio.run(run())


def test_search_context_is_only_inherited_in_the_same_task():
    s = AgentSession()
    state = Environment(12, True, "https://example.org/")
    req = NS(goal="搜索论文", frame=NS(window=12), turn="A")
    s.verified_page("A", 12, state.address)
    assert s.search_plan(req, "论文", state) == search.Plan("site", "previous_step", state.address)
    req.turn = "B"
    assert s.search_plan(req, "论文", state).source == "default"
    assert s.search_plan(req, "论文", Environment(12, True)).source == "default"
    req.goal = "在本站搜索论文"
    assert s.search_plan(req, "论文", state) == search.Plan("site", "explicit", state.address)
