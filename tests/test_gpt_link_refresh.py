"""Exercise GPT link clicks through the Windows pixel guard and UIA hit test.
All images, model replies, UIA objects and input sinks are synthetic.
"""
import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from openskidive import browser, scheduler, windows
from openskidive.__main__ import Desktop
from openskidive.metrics import clock
from openskidive.model_router import DecisionRouter
from openskidive.routing import Proposal
from openskidive.session import Environment
from test_browser_navigation import page
from test_model_router import config, routes
from test_objectives import plan
from test_scheduler import running
from test_tiered_workflow import GOAL
from test_workflow import actions, reply, rig, say


async def replay(monkeypatch, page, *, mode="auto", managed=True, change="", delay=8.153, complete=False):
    s, r = rig(decision=mode, session_policy="active", timeout=10)
    router = s.brain = DecisionRouter(None, s.args, r, s.retry_allowed)
    # Advance only the synthetic capture/decision clocks. Never backdate a new frame.
    elapsed = 0.
    def now():
        return clock() + elapsed
    monkeypatch.setattr(windows, "clock", now)
    monkeypatch.setattr(scheduler, "clock", now)
    rect = page.rect
    rect.update(width=1000, height=600)
    r.rect = rect
    page.box.left, page.box.right, page.box.top, page.box.bottom = 200, 600, 150, 210
    page.link.CachedName = page.link.CurrentName = "Test article 1"
    monkeypatch.setattr(browser.win, "under", lambda x, y: 12 if (x, y) == ((page.box.left+page.box.right)//2, 180) else 0)
    screen = windows.Screen(15, rect)
    sent, captures = [], []
    desktop = Desktop(screen, True, feedback=lambda _: None, animate=False)
    desktop.win = SimpleNamespace(foreground=r.focus, cursor=lambda: (2, 2),
                                  inject=lambda *args: sent.append(args))
    image = Image.new("RGB", (1000, 600), "white")
    # Show distinct article and results pages, even if the next result
    # occupies the same physical rectangle as the previous selection.
    article = Image.new("RGB", image.size, "#444444")
    def read():
        detail = complete and r.events and r.events[-1][1] == "click"
        screen.latest = windows.Frame(article if detail else image, now(), r.window)
        return screen.latest
    def capture():
        nonlocal image
        captures.append(now())
        if change == "bounds":
            page.box.left += 1
        if change in ("translate", "translated_replacement") and len(captures) == 1:
            page.box.left += 5
            page.box.right += 5
            if change == "translated_replacement":
                page.link.href = "https://site.test/replaced"
        if change == "identity":
            page.link.GetRuntimeId = lambda: (4, 99)
        if change == "href":
            page.link.href = "https://site.test/replaced"
        if change == "hover" and len(captures) == 2:
            page.link.CurrentName = "Replaced while hovering"
        if change in ("other", "label", "center"):
            image = image.copy()
            x = {"other": 810, "label": 230, "center": 395}[change]
            image.paste("black", (x, 170, x+120 if change == "other" else x+12, 190))
        if change == "capture_failed":
            raise ValueError("stale_screen")
        read()
    screen.request_frame = capture
    r.read = read
    def visible_links(window, **kwargs):
        if complete:
            index = actions(r).count("web_search")
            page.link.CachedName = page.link.CurrentName = f"Test article {index}"
            page.link.href = f"https://site.test/article/{index}"
            page.link.GetRuntimeId = lambda: (4, index)
        return desktop.visible_links(window, **kwargs)
    r.visible_links = visible_links
    r.feedback, r.guide = desktop.feedback, desktop.guide
    record = r.step
    def step(turn, frame, action):
        if action.name == "click":
            desktop.step(turn, frame, action)
        record(turn, frame, action)
    r.step = step
    r.check_control = desktop.check_control
    if change == "cancel":
        loop = asyncio.get_running_loop()
        cancelled = threading.Event()
        def stop():
            s.cancel("stopped")
            cancelled.set()
        def cancel(window, target):
            desktop.check_control(window, target)
            loop.call_soon_threadsafe(stop)
            assert cancelled.wait(2)
        r.check_control = cancel
    original = r.environment
    def environment(window):
        if change == "page" and s.committed and s.last_action == "click":
            return Environment(window, True, "https://site.test/unrelated")
        return original(window)
    r.environment = environment
    async def intake(q):
        if not managed:
            return plan(q)
        return dict(request_id=str(q.serial), kind="search", target=q.query,
                    outcome=q.query, done_when="results")
    async def decide(q, mark):
        nonlocal elapsed
        if managed and not q.work.done:
            return reply(q, "web_search", {"query": q.work.query})
        if managed and len(r.events) == 1:
            return reply(q, "scroll", {"direction": "down", "steps": 2})
        if complete:
            if q.work.synthesizing:
                return reply(q, "report", {"text": "Test results [1] [2] [3]"})
            if q.work.opened:
                return reply(q, "record_source", {"text": "Test method from " + q.work.opened})
            if "web_search" in q.work.actions(q, True):
                return reply(q, "web_search", {"query": q.work.query})
        if actions(r)[-1] == "click":
            return reply(q, "stop") if managed else Proposal("stop", {})
        elapsed += delay
        if change in ("translate", "translated_replacement"):
            return reply(q, "click_target", {"index": 0})
        args = {"text": page.link.CurrentName}
        return reply(q, "follow_link", args) if managed else Proposal("follow_link", args)
    for backend in router.backends.values():
        backend.plan_goal = intake
        backend.decide = decide
        backend.verify_goal = AsyncMock(return_value={})
    try:
        async with running(s):
            status = await say(s, GOAL if managed else "搜索上海的天气")
            assert "https://" not in repr(r.logs)
            return status, r, captures, sent
    finally:
        await router.close()


@pytest.mark.parametrize("change", ["translate", "translated_replacement"])
def test_numbered_result_translation_requires_the_same_link(monkeypatch, page, change):
    status, r, captures, sent = asyncio.run(replay(monkeypatch, page, change=change))
    clicks = [a[3] for a in sent if a[0] == "click"]
    assert clicks == ([(405, 180)] if change == "translate" else []), (status, r.logs[-5:])


def test_three_slow_gpt_selections_finish_without_replaying_a_click(monkeypatch, page):
    status, r, captures, sent = asyncio.run(replay(monkeypatch, page, complete=True))
    assert status == "goal_reached", r.logs[-8:]
    assert actions(r) == ["web_search", "scroll", "scroll", "click"] + ["web_search", "click"] * 2
    assert len(captures) == 6 and len(sent) == 3
    assert r.progress()[-1]["completed"] == 5 and len(r.answers()) == 1
    assert all(f"[{i}] Test article {i}" in r.answers()[0] for i in range(1, 4))


@pytest.mark.parametrize("mode,managed,change", [
    ("auto", True, ""), ("gpt", True, "other"), ("gpt", False, ""),
])
def test_slow_gpt_bound_link_renews_only_execution_frame(monkeypatch, page, mode, managed, change):
    status, r, captures, sent = asyncio.run(replay(monkeypatch, page, mode=mode, managed=managed, change=change))
    assert actions(r) == ["web_search"] + (["scroll"] * 2 if managed else []) + ["click"], (status, r.logs[-8:])
    assert len(captures) == 2  # one before guiding, one after hovering
    assert [(a[0], a[3]) for a in sent if a[0] == "click"] == [("click", (400, 180))]
    row, = [v for k, v in r.logs if k == "decision" and v["action"] == "click"]
    assert row["gpt_reference_age_ms"] >= 8153 and row["check_frame_age_ms"] < 500
    assert row["status"] == "verified" and row["result_revision"] == row["input_revision"] + 1
    assert any(provider == "gpt" for provider, _ in routes(r))


@pytest.mark.parametrize("change", ["page", "bounds", "identity", "href", "center", "label",
                                    "hover", "capture_failed", "cancel"])
def test_changed_gpt_link_never_dispatches(monkeypatch, page, change):
    status, r, captures, sent = asyncio.run(replay(monkeypatch, page, change=change))
    assert actions(r) == ["web_search", "scroll", "scroll"], (status, r.logs[-8:])
    assert not any(a[0] == "click" for a in sent)
    assert status == {"cancel": "stopped", "capture_failed": "stale_screen"}.get(change, "target_changed")
    assert len(captures) == (0 if change == "page" else 2 if change == "hover" else 1)


@pytest.mark.parametrize("mode", ["auto", "gemini", "qwen"])
def test_non_gpt_scoped_link_keeps_original_age_limit(monkeypatch, page, mode):
    status, r, captures, sent = asyncio.run(replay(monkeypatch, page, mode=mode, managed=False))
    assert status == "stale_screen", r.logs[-6:]
    assert not captures and not sent and actions(r) == ["web_search"]
    assert all(provider != "gpt" for provider, _ in routes(r))
