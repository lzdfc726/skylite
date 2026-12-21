"""First-run vocabulary replays. Use recording devices, no OS input or network."""
import asyncio

import pytest

from openskidive import command_library as library, desktop_actions, papers, word
from openskidive.asr_semantics import units_for
from openskidive.routing import PLAY, browser_label, commands, route
from openskidive.speech import board_directions, classify
from test_board_stream import board, finish, keys
from test_general_tasks import replay
from test_live_voice import sample
from test_phase12 import catalog
from test_scheduler import bound, running, until
from test_switching import desktop, speak
from test_web_stream import browser, finish as web_finish, utterance
from test_word_controls import setup_writer


def test_entire_vocabulary_reaches_existing_parsers():
    apps = catalog()
    local = dict(direction={"press_key"}, repeat={"press_key"}, keyboard={"press_key"},
                 navigation={"navigate", "scroll", "press_key", "browser_history"},
                 tab={"switch_tab"}, site={"open_site"}, switch={"switch_target"},
                 application={"open_application"}, document={"open_document"})
    other = dict(play=PLAY.fullmatch, control=browser_label, window=desktop_actions.window_intent,
                 menu=desktop_actions.element_intent, ribbon=word.command, paper=papers.parse)
    for entry in library.ENTRIES:
        for phrase in (entry.command, *entry.aliases):
            assert classify(phrase) in ("command", "unknown"), phrase
            assert library.lookup(phrase, board=entry.scope == "board", word=entry.scope == "word",
                                  web=entry.scope in ("web", "browser"),
                                  desktop=entry.scope == "desktop") == entry, phrase
        assert classify(entry.command) == "command"
        goal, = commands(entry.command)
        if entry.kind in local:
            owner, action = route(goal, None, "", (), catalog=apps)
            assert owner == "local" and action.name in local[entry.kind], entry
            if entry.kind == "repeat":
                assert action.args["count"] == 2
                for phrase in (entry.command, *entry.aliases):
                    assert not units_for(phrase, board=True, web=False)
                    assert units_for(phrase, board=True, web=False, final=True) == (action.args["key"],) * 2
            if entry.kind == "direction":
                for phrase in (entry.command, *entry.aliases):
                    assert board_directions(phrase) == [action.args["key"]]
        else:
            assert other[entry.kind](goal), entry
    for examples in library.EXAMPLES.values():
        for phrase in examples:
            assert classify(phrase) == "command" and library.lookup(phrase, web=True) is None


@pytest.mark.parametrize("text", [
    "不要打开记事本", "停止", "输入把计算器打开", "搜索向左", "打开 Word？",
    "打开浏览器然后打开2048", "回到上一页再点击 Notifications", "往左走一步，不对",
    "把记事本窗口关闭吗", "点击 OpenReview.net 旁边的链接",
])
def test_do_not_expand_parts_or_questions(text):
    assert library.lookup(text, web=True) is None
    assert library.lookup(text, board=True) is None
    assert library.lookup(text, desktop=True, word=True) is None


def test_scope_and_case():
    assert not library.lookup("往左走一步", web=True)
    assert not library.lookup("点开 PDF 链接", desktop=True)
    assert not library.lookup("打开插入功能区", web=True)
    assert not library.lookup("点开 File 菜单", web=True)
    assert library.lookup("打开插入功能区", word=True).command == "点击插入"
    assert library.lookup("帮我 切到  OPEN REVIEW。").command == "切到 OpenReview"
    assert library.lookup("切到 Word").kind == "switch"
    assert library.lookup("打开 Word").kind == "application"


@pytest.mark.parametrize("text,action", [
    ("把计算器打开", "open_application"), ("调出记事本", "open_application"),
    ("带我去知乎", "open_site"), ("打开二零四八网站", "open_site"),
])
def test_first_run_on_desktop(text, action):
    async def run():
        s, r = replay([], asr_lanes=4)
        r.apps.catalog = catalog()
        async with running(s):
            s.voice.final(sample(s), text)
            await until(lambda: s.current is not None and s.done.is_set())
            assert [e[1] for e in r.events] == [action] and not r.requests
            assert any(k == "command_library" for k, _ in r.logs)
            assert text not in repr(r.logs)
    asyncio.run(run())


def test_switch_existing_tab_without_launching():
    async def run():
        s, r = desktop(["Other", "Venues | OpenReview"])
        assert await speak(s, "回到已经打开的OpenReview") == "verified"
        assert [e[1] for e in r.events] == ["switch_tab"] and not r.requests
    asyncio.run(run())


@pytest.mark.parametrize("early", [False, True])
def test_game_alias_only_sends_one_key(early):
    async def run():
        s, r, p = board()
        async with running(s):
            if early:
                s.voice.partial(p, "往左")
                await until(lambda: s.phase == "board_wait")
            finish(s, p, "往左走一步")
            await until(s.done.is_set)
            assert keys(r) == ["left"] and not r.requests
    asyncio.run(run())


@pytest.mark.parametrize("final,expected", [
    ("往左走两步", ["left", "left"]), ("move left twice", ["left", "left"]),
    ("往左走一步", ["left"]), ("停一下", ["left"]), ("往右走两步", ["left"]),
])
def test_counted_phrase_only_appends_confirmed_suffix(final, expected):
    async def run():
        s, r, p = board()
        async with running(s):
            s.voice.partial(p, "往左")
            await until(lambda: s.phase == "board_wait")
            s.voice.partial(p, "往左走两步")
            assert keys(r) == ["left"] and s.phase == "board_wait"
            finish(s, p, final)
            await until(s.done.is_set)
            assert keys(r) == expected
    asyncio.run(run())


@pytest.mark.parametrize("changed", [False, True])
def test_word_alias_keeps_document_guard(monkeypatch, changed):
    async def run():
        s, r, _ = setup_writer(monkeypatch)
        async with running(s):
            p = sample(s)
            p.window_title = r.heading
            if changed:
                r.heading = "Other.docx - WPS Office"
            s.voice.final(p, "打开插入功能区")
            await until(s.done.is_set)
            assert s.current.status == ("target_changed" if changed else "dispatched")
            assert r.effects == ([] if changed else ["insert", "dismiss_tips"])
    asyncio.run(run())


@pytest.mark.parametrize("text,action", [
    ("我想看看知乎", "open_site"), ("网页往回退", "browser_history"),
    ("点一下通知铃铛", "click"), ("点一下 OpenReview.net 链接", "click"),
])
def test_browser_alias_uses_current_page(text, action):
    async def run():
        s, r = browser()
        labels = []

        def locate(window, label, *, navigation):
            labels.append(label)
            return bound(window, label, 100, 200)

        r.locate_label = locate
        async with running(s):
            p = utterance(s)
            p.quick = True
            web_finish(s, p, text)
            await until(lambda: s.current is not None and s.done.is_set())
            assert [e[1] for e in r.events] == [action] and not r.requests
            if action == "click":
                assert labels == ["notifications" if "铃铛" in text else "openreview.net"]
            if action == "open_site":
                assert r.events[0][2]["site"] == "https://www.zhihu.com/"
    asyncio.run(run())


@pytest.mark.parametrize("text", ["点一下通知铃铛", "网页往回退", "我想看看知乎"])
def test_changed_page_does_not_inherit_alias(text):
    async def run():
        s, r = browser()
        async with running(s):
            p = utterance(s)
            r.title = "Another page"
            web_finish(s, p, text)
            assert not r.events and not r.requests and not s.voice.pending
            assert any(k == "speech" and d["status"] == "target_changed" for k, d in r.logs)
    asyncio.run(run())
