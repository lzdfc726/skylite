"""English and Chinese commands, browser labels and safe fallback behavior."""
import asyncio
from pathlib import Path
import sys

import pytest

from openskidive.apps import Catalog
from openskidive.routing import Proposal, browser_label, commands, route
from test_scheduler import begin, bound, make, running, until


@pytest.mark.parametrize("speech", [
    "Open Chrome.", "Please launch Google Chrome!", "Open the Chrome browser.",
    "Switch to Google Chrome.", "打开 Chrome 浏览器。", "启动谷歌浏览器",
])
def test_browser_alias(speech):
    path = Path("Google/Chrome/Application/chrome.exe")
    owner, proposal = route(commands(speech)[0], None, 1, ())
    assert owner == "local" and proposal.name == "open_application"
    assert Catalog([path]).resolve(proposal.args["name"]).path == path


@pytest.mark.parametrize("text,action,args", [
    ("Scroll down one step.", "scroll", dict(direction="down", steps=1)),
    ("Can you scroll up three times?", "scroll", dict(direction="up", steps=3)),
    ("Page down.", "navigate", dict(key="page_down")),
    ("Go to the top!", "navigate", dict(key="home")),
    ("Cancel.", "stop", {}),
])
def test_local_english(text, action, args):
    owner, tool = route(commands(text)[0], None, "1", ())
    assert owner == "local" and tool.name == action and tool.args == args


@pytest.mark.parametrize("text", ["Don't click CVPR", "Click on CVPR, no, stop",
                                  "Do not open Chrome", "Click Delete", "Never click CVPR",
                                  "Please click CVPR or ECCV", "Click submit", "Click on Pay"])
def test_negative_command(text):
    with pytest.raises(ValueError, match="ambiguous_or_blocked"):
        commands(text)


@pytest.mark.parametrize("speech", [
    "Click CVPR.", "Click on C V P R!", "Could you click the CVPR link?",
    "点击 CVPR", "点开 CVPR 链接", "Please click on CVPR.",
])
def test_label_has_single_owner(speech):
    async def run():
        s, r = make(precompute=False)
        r.is_browser = lambda window: window == r.window
        def locate(window, label, *, navigation):
            assert window == r.window and label == "cvpr" and not navigation
            return bound(window, label, 255, 293)
        r.locate_label = locate
        async with running(s):
            begin(s, speech)
            await until(s.done.is_set)
            assert s.owner == "browser" and not r.requests
            assert len(r.events) == 1 and r.events[0][1:3] == ("click", dict(x=255, y=293))
    asyncio.run(run())


@pytest.mark.parametrize("failure", ["click_disabled", "label_not_found", "label_unavailable",
                                     "ambiguous_target", "lost_focus", "target_changed"])
def test_browser_does_not_guess(failure):
    async def run():
        s, r = make(allow_click=failure != "click_disabled")
        r.is_browser = lambda _: True
        def locate(*_, **kwargs):
            assert failure != "click_disabled"
            raise ValueError(failure)
        r.locate_label = locate
        async def decline(req, mark):
            r.requests.append(req)
            return Proposal("stop", {})
        r.decide = decline
        async with running(s):
            t = begin(s, "Click CVPR")
            await until(s.done.is_set)
            assert t.status == failure and not r.events
            assert not r.requests
    asyncio.run(run())


def test_english_intent_keeps_word_boundaries():
    assert commands("Move the mouse to the blue button.") == ["move the mouse to the blue button"]
    assert commands("Open Chrome, then click CVPR.") == ["open chrome", "click cvpr"]
    assert browser_label("click the blue button") is None
    assert browser_label("move to cvpr") is None
    with pytest.raises(ValueError, match="unknown_mark"):
        route("click here", None, 1, ())


@pytest.mark.skipif(sys.platform != "win32", reason="Native Windows desktop")
def test_only_unique_visible_centers(monkeypatch):
    from contextlib import nullcontext
    from openskidive import browser
    points = [bound(7, "cvpr", 255, 293)]
    checked = []
    monkeypatch.setattr(browser, "_automation", lambda: nullcontext((None, None)))
    monkeypatch.setattr(browser, "_controls", lambda *_: points)
    monkeypatch.setattr(browser, "_check_hit", lambda *args: checked.append(args[-1]))
    monkeypatch.setattr(browser.win, "foreground", lambda: 7)
    rect = dict(left=0, top=0, width=2880, height=1800)
    assert browser.locate(7, "cvpr", rect) == points[0]
    points.append(bound(7, "cvpr", 300, 555))
    with pytest.raises(ValueError, match="ambiguous_target"):
        browser.locate(7, "cvpr", rect)
    points.clear()
    with pytest.raises(ValueError, match="label_not_found"):
        browser.locate(7, "cvpr", rect)
    assert checked == [bound(7, "cvpr", 255, 293), bound(7, "cvpr", 255, 293),
                       bound(7, "cvpr", 300, 555)]
