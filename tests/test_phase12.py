"""Replays only. No desktop input, network, microphone or app activation."""
import asyncio
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from urllib.parse import parse_qs, urlsplit

import pytest

from openskidive import search, tasks, tool_registry
from openskidive.apps import App, Catalog
from openskidive.routing import Proposal, commands, route
from openskidive.session import Environment
from test_general_tasks import replay
from test_live_voice import sample
from test_providers import call, sockets
from test_scheduler import begin, running, until


NOTEPAD = App("记事本", app_id="Microsoft.WindowsNotepad_8wekyb3d8bbwe!App")
CALC = App("计算器", app_id="Microsoft.WindowsCalculator_8wekyb3d8bbwe!App")
EDITOR = App("Blue Studio", Path("test/Blue.exe"))


def catalog():
    return Catalog([], [NOTEPAD, CALC, EDITOR])


@pytest.mark.parametrize("speech, expected", [
    ("打开记事本", NOTEPAD), ("Open Notepad", NOTEPAD), ("打开计算器", CALC),
    ("帮我打开 Calculator", CALC), ("启动 Blue Studio", EDITOR), ("我想打开记事本", NOTEPAD),
])
def test_real_speech_router_uses_dynamic_index_without_model(speech, expected):
    async def run():
        s, r = replay([])
        r.apps.catalog = catalog()
        async with running(s):
            s.voice.final(sample(s), speech)
            await until(lambda: s.current is not None and s.done.is_set())
            assert s.current.status == "app_ready" and not r.requests
            assert r.events[0][1] == "open_application"
            assert r.apps.catalog.resolve(r.events[0][2]["name"]) == expected
    asyncio.run(run())


def test_catalog_rejects_untrusted_entries_and_duplicate_names():
    names = Catalog([], [App("Broken", app_id="shell:anything"), App("Installer", Path("setup.exe")),
                         App("卸载工具", Path("unins001.exe")), App("Bad", Path("tools.cmd")),
                         EDITOR, App(EDITOR.label, Path("other/Blue.exe"))])
    assert names.labels == {EDITOR.label}
    for fn in (names.resolve, names.find):
        with pytest.raises(ValueError, match="app_ambiguous"):
            fn(EDITOR.label)
        with pytest.raises(ValueError):
            fn("C:/Windows/calc.exe")


@pytest.mark.parametrize("choice,status,launched", [
    (Proposal("launch_app", {"index": 0}), "goal_reached", True),
    (Proposal("launch_app", {"index": -1}), "invalid_proposal", False),
    (Proposal("launch_app", {"index": True}), "invalid_proposal", False),
    (Proposal("open_application", {"name": "记事本"}), "invalid_proposal", False),
    (Proposal("launch_app", {"index": 0, "path": "other"}), "invalid_proposal", False),
    (Proposal("clarify", {}), "app_ambiguous", False),
])
def test_semantic_application_selection_is_bound_to_the_lookup(choice, status, launched):
    async def run():
        s, r = replay([Proposal("find_app", {"query": "Calculator"}), choice, Proposal("done", {})])
        r.apps.catalog = catalog()
        async with running(s):
            s.voice.final(sample(s), "帮我打开一个能算数的工具")
            await until(lambda: s.current is not None and s.done.is_set())
            assert r.requests[1].app_choices == ("计算器",)
            assert r.requests[1].serial != r.requests[0].serial
            assert s.current.status == status
            assert [e[2] for e in r.events] == ([{"name": "计算器"}] if launched else [])
            assert "Calculator" not in repr(r.logs)
    asyncio.run(run())


def test_no_blind_app_launch_from_an_unrelated_goal():
    async def run():
        for reply in (Proposal("find_app", {"query": "Calculator"}), Proposal("launch_app", {"index": 0})):
            s, r = replay([reply])
            r.apps.catalog = catalog()
            async with running(s):
                begin(s, "帮我看看股票走势")
                await until(s.done.is_set)
                assert not r.events
    asyncio.run(run())


@pytest.mark.parametrize("text, engine, query", [
    ("打开谷歌，搜索港股", "google", "港股"),
    ("打开浏览器，用谷歌搜索港股", "google", "港股"),
    ("打开谷歌搜索引擎，搜索港股", "google", "港股"),
    ("请帮我在百度搜索香港科技股", "baidu", "香港科技股"),
    ("在知乎上搜索人工智能", "zhihu", "人工智能"),
    ("打开B站搜索 Cat Videos", "bilibili", "Cat Videos"),
    ("Open Google and search for Hong Kong stocks", "google", "Hong Kong stocks"),
    ("Search for A+B with DuckDuckGo", "duckduckgo", "A+B"),
    ("在当前页面搜索 Transformer", "page", "Transformer"),
    ("在当前网站搜索 Qwen", "site", "Qwen"),
])
def test_explicit_search_scope_and_verbatim_query(text, engine, query):
    goal, = commands(text)
    assert route(goal, None, "t", ()) == ("local", Proposal("web_search", {"query": query}))
    plan = search.plan(goal, query, "https://example.org/a")
    assert plan.engine == engine and plan.source == "explicit"
    if engine in search.PROVIDERS:
        url = tasks.search_url(query, engine)
        assert search.validated_url(url)
        assert parse_qs(urlsplit(url).query)[search.PROVIDERS[engine].parameter] == [query]
        assert not search.validated_url(url + "&redirect=https://example.com")


@pytest.mark.parametrize("phrases, address, engine, source", [
    (["打开谷歌，然后搜索港股"], "", "google", "previous_step"),
    (["打开谷歌", "搜索港股"], "https://www.google.com/", "google", "foreground"),
    (["打开谷歌", "搜索港股"], "https://www.baidu.com/", "baidu", "foreground"),
    (["搜索港股"], "https://www.zhihu.com/question/42", "zhihu", "foreground"),
    (["搜索港股"], "https://www.bilibili.com/", "bilibili", "foreground"),
    (["在谷歌搜索港股"], "https://www.baidu.com/", "google", "explicit"),
    (["搜索港股"], "https://www.google.com.example.net/", "bing", "default"),
])
def test_contextual_search_across_commands_and_tabs(monkeypatch, phrases, address, engine, source):
    monkeypatch.setenv("OPENSKIDIVE_SEARCH_ENGINE", "bing")
    async def run():
        s, r = replay([])
        r.window = 12
        r.environment = lambda w: Environment(w, True, address)
        plans = []
        web = r.web_action
        async def record(turn, action, current):
            if action.search_plan:
                plans.append(action.search_plan)
            return await web(turn, action, current)
        r.web_action = record
        async with running(s):
            for text in phrases:
                last = s.current
                s.voice.final(sample(s), text)
                await until(lambda: s.current is not last and s.done.is_set())
                assert s.current.status == "page_ready"
            assert not r.requests and len(plans) == 1
            assert (plans[0].engine, plans[0].source) == (engine, source)
            assert r.events[-1][2] == {"query": "港股"}
            assert "港股" not in repr(r.logs)
    asyncio.run(run())


def test_default_config_and_no_silent_retarget(monkeypatch):
    monkeypatch.setenv("OPENSKIDIVE_SEARCH_ENGINE", "google")
    assert tasks.search_url("港股").startswith("https://www.google.com/search?q=")
    with pytest.raises(ValueError, match="target_changed"):
        search.plan("搜索港股", "港股", "https://www.baidu.com", "google.com", same_task=True)
    with pytest.raises(ValueError, match="search_context_lost"):
        search.plan("搜索港股", "港股", "", "google.com")
    with pytest.raises(ValueError, match="browser_required"):
        search.plan("在本站搜索港股", "港股")
    with pytest.raises(ValueError, match="action_mismatch"):
        search.plan("在谷歌搜索港股", "other")
    assert not search.validated_url("https://example.com/search?q=hello")
    assert not search.validated_url("https://www.google.com/search?q=a&q=b")


@pytest.mark.parametrize("text", ["打开浏览器搜索谷歌的股票", "打开浏览器并搜索谷歌的股票", "搜索谷歌的股票"])
def test_search_topic_is_distinct_from_engine(text, monkeypatch):
    monkeypatch.setenv("OPENSKIDIVE_SEARCH_ENGINE", "duckduckgo")
    goal, = commands(text)
    assert route(goal, None, "t", ()) == ("local", Proposal("web_search", {"query": "谷歌的股票"}))
    assert search.plan(goal, "谷歌的股票").engine == "duckduckgo"


def test_environment_summary_omits_private_address_data():
    context = Environment(7, True, "https://www.google.com/path?token=hidden", "chrome").summary()
    assert context["domain"] == "google.com" and context["search_provider"] == "google"
    assert "hidden" not in repr(context) and "path" not in repr(context)
    assert set(tool_registry.WEB) == {"open_site", "web_search", "type_text", "browser_history"}
    assert "find_app" in tool_registry.instructions()


native = pytest.mark.skipif(sys.platform != "win32", reason="Windows only")


@native
def test_real_dispatch_revalidates_current_url_and_checks_provider_specific_query(monkeypatch):
    from openskidive import browser
    from openskidive.control import Action
    from openskidive.__main__ import Desktop
    from openskidive.metrics import Turn
    desktop = Desktop(None, True)
    desktop.focus, desktop.quit = lambda: 7, lambda: False
    opened = []
    desktop.apps = NS(browser=lambda: "browser", backend=NS(
        ready=lambda _: True, browse=lambda app, url: opened.append(url)))
    action = Action("web_search", {"query": "港股"},
                    search_plan=search.plan("搜索港股", "港股", "https://www.google.com/"))
    turn = Turn("t", 0, 0, 7, 0)
    monkeypatch.setattr(browser, "document_address", lambda _: "https://www.baidu.com/")
    with pytest.raises(ValueError, match="target_changed"):
        asyncio.run(desktop.web_action(turn, action, lambda: True))
    assert not opened
    monkeypatch.setattr(browser, "document_address", lambda _: "https://www.google.com/")
    monkeypatch.setattr(browser, "page_ready", lambda w, url: browser.same_page(url, opened[-1]))
    assert asyncio.run(desktop.web_action(turn, action, lambda: True)) == "page_ready"
    assert opened == [search.url_for("港股", "google")]
    for engine in ("baidu", "bilibili", "zhihu"):
        assert not browser.same_page(search.url_for("港股", engine), search.url_for("美股", engine))


@native
@pytest.mark.parametrize("problem", ["ok", "duplicate", "changed", "focus", "filled", "password", "ordinary"])
def test_generic_website_only_submits_to_a_unique_search_field(monkeypatch, problem):
    from openskidive import browser, reading
    m = NS(UIA_ControlTypePropertyId=1, UIA_EditControlTypeId=2, TreeScope_Descendants=3,
           UIA_DocumentControlTypeId=4, UIA_ValuePatternId=5, IUIAutomationValuePattern=6,
           UIA_ValueValuePropertyId=7)
    events = []
    url = "https://example.org/article"
    value = NS(CurrentIsReadOnly=False, CurrentValue="old" if problem == "filled" else "")
    def set_value(text):
        events.append("type")
        value.CurrentValue = text
    value.SetValue = set_value
    edit = NS(CurrentControlType=2, CurrentIsEnabled=True, CurrentIsOffscreen=False,
              CurrentIsPassword=problem == "password", CurrentName="Search",
              CurrentHasKeyboardFocus=problem != "focus", SetFocus=lambda: events.append("focus"),
              CurrentAriaRole="textbox" if problem == "ordinary" else "searchbox",
              GetCurrentPattern=lambda _: NS(QueryInterface=lambda _: value))
    doc = NS(FindAll=lambda *_: NS(Length=2 if problem == "duplicate" else 1, GetElement=lambda _: edit),
             GetCurrentPropertyValue=lambda _: "https://new.test/" if problem == "changed" and events else url)
    api = NS(CreatePropertyCondition=lambda *_: None, RawViewWalker=NS(GetParentElement=lambda _: doc),
             CompareElements=lambda a, b: a is b)
    monkeypatch.setattr(reading, "_document", lambda *a, **k: nullcontext((m, api, doc, url)))
    monkeypatch.setattr(browser.win, "foreground", lambda: 7)
    monkeypatch.setattr(browser.win, "escape_down", lambda: False)
    monkeypatch.setattr(browser.win, "inject", lambda kind, args, *_: events.append(args["key"]))
    if problem in ("ordinary", "duplicate", "password", "filled"):
        with pytest.raises(ValueError):
            browser.search_site(7, url, "港股", lambda: True)
        assert not events
    else:
        _, sent = browser.search_site(7, url, "港股", lambda: True)
        assert sent == (problem == "ok")
        assert events == (["focus", "type", "enter"] if sent else ["focus"])


@native
def test_app_activation_uses_only_bound_package_identity(monkeypatch):
    from openskidive import winapps
    calls = []
    monkeypatch.setattr(winapps, "_activation_manager",
                        lambda: NS(ActivateApplication=lambda *args: calls.append(args)))
    winapps.WindowsApps.launch(CALC)
    assert calls == [(CALC.app_id, None, 0)]
    with pytest.raises(ValueError, match="app_not_indexed"):
        winapps.WindowsApps.launch(App("Other", app_id="bad --arguments"))
    assert len(calls) == 1


def test_general_task_receives_environment_without_query_string():
    async def run():
        s, r = replay([Proposal("stop", {})])
        r.environment = lambda w: Environment(w, True, "https://www.google.com/?q=hidden", "chrome", "searchbox")
        async with running(s):
            begin(s, "帮我找到今天的财经新闻")
            await until(s.done.is_set)
            assert r.requests[0].environment == dict(browser=True, domain="google.com", application="chrome",
                                                     focused_role="searchbox", search_provider="google")
            assert "hidden" not in repr(r.logs)
    asyncio.run(run())


def test_focused_searchbox_overrides_default_only():
    from openskidive.session import AgentSession
    session = AgentSession()
    req = NS(goal="搜索港股", frame=NS(window=7))
    state = Environment(7, True, "https://example.org/article", "chrome", "searchbox")
    assert session.search_plan(req, "港股", state) == search.Plan("site", "focused_searchbox", state.address)
    req.goal = "用谷歌搜索港股"
    assert session.search_plan(req, "港股", state) == search.Plan("google", "explicit")


@native
@pytest.mark.parametrize("role, name, accepted", [
    ("browser", "查找", True), ("browser", "Find in page", True),
    ("browser", "Address and search bar", False), ("page", "查找", False),
])
def test_find_in_page_rejects_web_fields_and_address_bar(monkeypatch, role, name, accepted):
    from openskidive import browser
    root = NS(CurrentControlType=1)
    doc = NS(CurrentControlType=2)
    value = NS(CurrentValue="")
    value.SetValue = lambda text: setattr(value, "CurrentValue", text)
    edit = NS(CurrentName=name, CurrentHasKeyboardFocus=True)
    api = NS(GetFocusedElement=lambda: edit, ElementFromHandle=lambda _: root,
             RawViewWalker=NS(GetParentElement=lambda _: doc if role == "page" else root),
             CompareElements=lambda a, b: a is b)
    monkeypatch.setattr(browser, "_automation", lambda: nullcontext((NS(UIA_DocumentControlTypeId=2), api)))
    monkeypatch.setattr(browser, "_writable", lambda *_: value)
    monkeypatch.setattr(browser.win, "foreground", lambda: 7)
    assert bool(browser.fill_find_bar(7, "港股", lambda: True)) is accepted
    assert value.CurrentValue == ("港股" if accepted else "")


@native
def test_launcher_prefers_local_configuration_and_limits_imports(tmp_path, monkeypatch):
    from openskidive import launcher
    sibling = tmp_path / "sibling.env"
    sibling.write_text("OPENSKIDIVE_SEARCH_ENGINE=google\nUNRELATED_SETTING=bad\n", encoding="utf8")
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setenv("OPENSKIDIVE_ENV_FILE", str(sibling))
    monkeypatch.setenv("OPENSKIDIVE_SEARCH_ENGINE", "bing")
    monkeypatch.delenv("OPENSKIDIVE_SEARCH_ENGINE")
    monkeypatch.delenv("UNRELATED_SETTING", raising=False)
    launcher.load_config()
    assert launcher.os.getenv("OPENSKIDIVE_SEARCH_ENGINE") == "google"
    assert launcher.os.getenv("UNRELATED_SETTING") is None
    launcher.os.environ.pop("OPENSKIDIVE_SEARCH_ENGINE")
    (tmp_path / ".env").write_text("OPENSKIDIVE_SEARCH_ENGINE=baidu\n", encoding="utf8")
    launcher.load_config()
    assert launcher.os.getenv("OPENSKIDIVE_SEARCH_ENGINE") == "baidu"
    launcher.os.environ.pop("OPENSKIDIVE_SEARCH_ENGINE")


def test_gemini_sdk_app_choice_roundtrip_offline(sockets):
    from google import genai
    from openskidive.providers import Vision
    async def run():
        s, r = replay([])
        r.apps.catalog = catalog()
        async with genai.Client(api_key="offline").aio as client, running(s):
            s.brain = Vision(client, s.args)
            try:
                s.voice.final(sample(s), "帮我打开一个能算数的工具")
                await until(lambda: sockets and sockets[0].observations)
                wire = sockets[0]
                first = s.pending
                assert "find_app" in str(wire.sent)
                wire.put(call("propose", first.serial, name="find_app", args={"query": "Calculator"}))
                wire.put({"serverContent": {"turnComplete": True}})
                await until(lambda: s.pending and s.pending.app_choices and len(sockets) > 1
                            and "applications" in str(sockets[1].sent[-3:]))
                selector = sockets[1]
                declaration = selector.sent[0]["setup"]["tools"][0]["functionDeclarations"][0]
                assert set(declaration["parameters"]["properties"]["name"]["enum"]) == {
                    "launch_app", "clarify", "stop"}
                choice = s.pending
                assert choice.serial != first.serial
                assert "Microsoft.WindowsCalculator" not in str(selector.sent) + str(wire.sent)
                selector.put(call("propose", choice.serial, name="launch_app", args={"index": 0}))
                await until(lambda: s.pending and s.pending is not choice and "app_ready" in str(wire.sent))
                wire.put(call("propose", s.pending.serial, name="done", args={}))
                await until(s.done.is_set)
                assert s.current.status == "goal_reached"
                assert [e[2] for e in r.events] == [{"name": "计算器"}]
            finally:
                await s.brain.close()
    asyncio.run(run())
