"""Recording executor and synthetic images only, even when testing live-mode admission."""
import asyncio
import sys
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest
from PIL import Image

from openskidive import grounding as g
from openskidive.desktop_actions import Snapshot
from openskidive.metrics import clock
from openskidive.routing import browser_label, commands, targets
from openskidive.voice_race import signature
from test_scheduler import begin, make, running, until

JOIN = g.Line("加入会议", (45, 70, 115, 92), .995)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows foreground verification")
@pytest.mark.parametrize("case", ["new", "old", "different_pid", "wrong_title", "hidden", "stale", "interrupted"])
def test_native_dialog_needs_fresh_foreground_and_matching_title_and_process(monkeypatch, case):
    from openskidive import visual, winapps
    expected = winapps.DialogExpectation(101, "加入会议", frozenset({1, 2} if case == "old" else {1}))
    monkeypatch.setattr(winapps, "_pid", lambda hwnd: 102 if case == "different_pid" and hwnd == 2 else 101)
    monkeypatch.setattr(winapps, "title", lambda hwnd: "其他窗口" if case == "wrong_title" else "加入会议")
    monkeypatch.setattr(winapps.user, "IsWindowVisible", lambda hwnd: case != "hidden")
    monkeypatch.setattr(winapps.user, "IsIconic", lambda hwnd: False)
    turn = SimpleNamespace(window=1, interrupted=case == "interrupted")
    screen = SimpleNamespace(read=lambda: SimpleNamespace(window=2, at=clock() - (1 if case == "stale" else 0)))
    device = SimpleNamespace(focus=lambda: 2, quit=lambda: False, screen=screen)
    sent = clock() - (1.02 if case == "stale" else 0)
    result = asyncio.run(visual.verify(device, turn, "change", (None, None, None, None, expected), sent))
    assert result == {"new": "verified", "stale": "unverified_step",
                      "interrupted": "interrupted"}.get(case, "lost_focus")
    assert turn.window == (2 if case == "new" else 1)


def setup(*, lines=(JOIN,), cloud=False, enabled=True):
    ctrl, rig = make(local_ocr=True, precompute=cloud)
    rig.enabled = enabled
    rig.is_web_window = lambda w: False
    rig.region = lambda w: (0, 0, *rig.current.pixels.size)
    rig.win = SimpleNamespace(title=lambda w: "腾讯会议")
    rig.desktop_snapshot = lambda w, s, intent: Snapshot(intent, w, s, ())
    rig.checks = []
    rig.check_visual = lambda w, ev: rig.checks.append(ev)
    rig.bind_click = lambda *a, **k: pytest.fail("unverified coordinate path")
    ctrl.ocr.reader = lambda img, box: lines
    return ctrl, rig


@pytest.mark.parametrize("text,label", [
    ("点击加入会议", "加入会议"), ("点击加入腾讯会议", "加入会议"),
    ("点击快速会议。", "快速会议"), ("点击工具栏", "工具栏"),
    ("Click Preferences", "Preferences")])
def test_drawn_click_once(text, label):
    async def run():
        s, r = setup(lines=(replace(JOIN, text=label),))
        async with running(s):
            t = begin(s, text)
            await until(s.done.is_set)
            assert t.status == "verified"
            assert len(r.events) == 1 and len(r.checks) == 2
            assert r.checks[-1].point == (80, 81)
            assert not r.requests
            assert any(k == "decision" and row["click_source"] == "ocr" for k, row in r.logs)
    asyncio.run(run())


def test_vl_requires_text_anchor_and_verified_frame():
    async def run():
        s, r = setup(cloud=True)
        s.cache = s._snapshot(), targets([dict(label=JOIN.text, x=420, y=370, anchor=(420, 670))])
        async with running(s):
            t = begin(s, "点击加入会议")
            await until(s.done.is_set)
            assert t.status == "verified" and len(r.events) == 1
            assert r.checks[-1].point == (80, 44) and r.checks[-1].source == "ocr_vl"
    asyncio.run(run())


@pytest.mark.parametrize("lines,status", [
    ((JOIN, JOIN), "ambiguous_target"), ((replace(JOIN, score=.7),), "uncertain_target"),
    ((), "label_not_found"), ((replace(JOIN, text="快速会议"),), "label_not_found")])
def test_refuse_uncertain_evidence(lines, status):
    async def run():
        s, r = setup(lines=lines)
        async with running(s):
            t = begin(s, "点击加入会议")
            await until(s.done.is_set)
            assert t.status == status and not r.events
    asyncio.run(run())


@pytest.mark.parametrize("query", ["发送", "拒绝", "确认", "Accept", "保存", "删除", "共享屏幕", "密码"])
def test_visual_never_bypasses_protected_labels(query):
    assert not g.allowed("点击"+query, query)


def test_native_error_does_not_authorize_visual():
    async def run():
        s, r = setup()
        def fail(*args):
            raise ValueError("unsupported_control")
        r.desktop_snapshot = fail
        async with running(s):
            t = begin(s, "点击加入会议")
            await until(s.done.is_set)
            assert t.status == "unsupported_control" and not r.events and not r.checks
    asyncio.run(run())


def test_focus_and_interrupt_during_ocr():
    async def run(lost):
        s, r = setup()
        started, gate = threading.Event(), threading.Event()
        def delayed(*args):
            started.set()
            gate.wait(2)
            return (JOIN,)
        s.ocr.reader = delayed
        async with running(s):
            t = begin(s, "点击加入会议")
            await until(started.is_set)
            if lost:
                r.window = 2
            else:
                s.cancel("interrupted")
            gate.set()
            await until(s.done.is_set)
            assert not r.events and t.status in ("lost_focus", "interrupted")
    for lost in (True, False):
        asyncio.run(run(lost))


def test_changed_target_during_guide_and_preview():
    async def run(preview):
        s, r = setup(enabled=not preview)
        r.feedback = lambda *_: None
        async def guide(*args):
            if not preview:
                r.current = SimpleNamespace(window=7, pixels=Image.new("RGB", (192, 120), "white"), at=clock())
        r.guide = guide
        if preview:
            r.step = lambda t, f, a: None
        async with running(s):
            t = begin(s, "点击加入会议")
            await until(s.done.is_set)
            assert t.status in (("preview",) if preview else ("target_changed","stale_scene"))
            assert not r.events
    for preview in (True, False):
        asyncio.run(run(preview))


def test_local_incremental_reuse_and_invalidation():
    boxes = []
    def read(img, box):
        boxes.append(box)
        return ()
    cache = g.Index(read)
    try:
        pixels = Image.new("RGB", (800, 360))
        f = SimpleNamespace(pixels=pixels, window=4)
        area = (0, 0, 800, 360)
        assert cache.scan(f, area, 1)[1] == "full"
        assert cache.scan(f, area, 1)[1] == "cached"
        f.pixels = pixels.copy()
        f.pixels.putpixel((300, 180), (255, 255, 255))
        assert cache.scan(f, area, 1)[1] == "partial"
        assert boxes[-1] != area and g.contains(boxes[-1], (300, 180))
        assert cache.scan(f, area, 2)[1] == "full"
        f.window = 8
        assert cache.scan(f, area, 2)[1] == "full"
    finally:
        cache.close()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows UIA")
@pytest.mark.parametrize("kind", ["passive", "covered", "password", "editable", "disabled", "name_changed"])
def test_real_windows_guard_with_stubbed_com(monkeypatch, kind):
    from contextlib import nullcontext
    from openskidive import uia, windows
    types = SimpleNamespace(UIA_GroupControlTypeId=1, UIA_TextControlTypeId=2,
                            UIA_PaneControlTypeId=3, UIA_CustomControlTypeId=4,
                            UIA_ImageControlTypeId=5, tagPOINT=lambda *xy: xy)
    root = SimpleNamespace(CurrentIsPassword=False, CurrentIsEnabled=True, CurrentIsOffscreen=False)
    item = SimpleNamespace(CurrentIsPassword=kind == "password", CurrentIsEnabled=kind != "disabled",
                           CurrentIsOffscreen=False, CurrentName="其他" if kind == "name_changed" else "",
                           CurrentControlType={"editable": 88, "name_changed": 2}.get(kind, 1))
    api = SimpleNamespace(ElementFromHandle=lambda w: root, ElementFromPoint=lambda xy: item,
                          CompareElements=lambda a, b: a is b,
                          RawViewWalker=SimpleNamespace(GetParentElement=lambda x: root))
    monkeypatch.setattr(uia.winapps, "list_windows", lambda: [SimpleNamespace(hwnd=7)])
    monkeypatch.setattr(uia, "_native_window", lambda w: None)
    monkeypatch.setattr(uia, "foreground", lambda: 7)
    monkeypatch.setattr(uia.browser, "_automation", lambda: nullcontext((types, api)))
    monkeypatch.setattr(windows, "under", lambda *xy: 8 if kind == "covered" else 7)
    if kind == "passive":
        uia.check_visual(7, (144, 99), JOIN.text)
    else:
        with pytest.raises(ValueError):
            uia.check_visual(7, (144, 99), JOIN.text)


def test_literal_tabs_and_asr_consensus():
    from openskidive.browser import _name_matches
    assert signature("点击 Accept (Oral)。") == signature("点击accept oral")
    assert signature("点击 Reject。") == signature("点击reject")
    assert signature("点击 Accept (Poster)") != signature("点击 Accept Oral")
    assert signature("输入 ABC") != signature("输入 abc")
    for text in ("点击 Accept (Oral)。", "Click Accept Oral", "点击 accept oral"):
        assert browser_label(commands(text)[0]) == "acceptoral"
    assert _name_matches("acceptoral", "Accept (Oral)", "", tab=True)
    assert not _name_matches("acceptoral", "Accept (Poster)", "", tab=True)
    assert _name_matches("reject", "Reject (582)", "https://example.org/group#tab-reject")
    assert not _name_matches("reject", "Reject (582)", "https://example.org/group")


def test_cloud_request_is_read_only_and_crop_relative():
    from openskidive.providers import Vision

    async def run():
        s, r = setup(cloud=True)
        async def generate_content(**kw):
            assert kw["model"] == "gemini-3.1-flash-lite"
            assert not kw["config"].tools
            return SimpleNamespace(text='[["按钮", 500, 300, 500, 500]]')
        vision = Vision(SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)), s.args)
        req = replace(s._snapshot(), viewport=(48, 30, 144, 90))
        try:
            hint, = targets(await vision.prepare(req))
            assert (hint.x, hint.y, hint.anchor) == (500, 400, (500, 500))
            assert not r.events
        finally:
            s.ocr.close()
            await vision.close()
    asyncio.run(run())


def test_slow_vl_does_not_block_local_or_repeat():
    async def run():
        s, r = setup(cloud=True)
        s.changed_at = 0
        async with running(s):
            await until(lambda: r.prepares)
            t = begin(s, "点击加入会议")
            await until(s.done.is_set)
            assert t.status == "verified" and len(r.events) == 1
            r.prepared.set()
            await asyncio.sleep(.03)
            assert len(r.events) == 1 and not s.cache
    asyncio.run(run())


@pytest.mark.parametrize("reason", ["overlay", "stale", "conflict", "disappeared", "overlap"])
def test_stale_icon_does_not_veto_independent_text_but_overlay_still_does(reason):
    async def run():
        s, r = setup(cloud=True)
        if reason == "overlay":
            def check(w, ev):
                r.checks.append(ev)
                if len(r.checks) == 2:
                    raise ValueError("target_changed")
            r.check_visual = check
        elif reason == "disappeared":
            seq = iter([(JOIN,), ()])
            s.ocr.reader = lambda img, box: next(seq)
        elif reason == "overlap":
            s.ocr.reader = lambda img, box: (JOIN, replace(JOIN, text="快速会议"))
        else:
            old = replace(s._snapshot(), frame=SimpleNamespace(window=7, pixels=r.current.pixels.copy()))
            if reason == "stale":
                old.frame.at = clock()
                old.frame.pixels.putpixel((80, 46), (200, 200, 200))
            else:
                old.frame.at = clock()
            anchor = (420, 670) if reason == "stale" else (930, 30)
            s.cache = old, targets([dict(label=JOIN.text, x=420, y=370, anchor=anchor)])
        async with running(s):
            t = begin(s, "点击加入会议")
            await until(s.done.is_set)
            if reason in ("stale", "conflict"):
                assert t.status == "verified" and len(r.events) == 1
                assert [(ev.point, ev.source) for ev in r.checks] == [((80, 81), "ocr")] * 2
            else:
                assert not r.events and t.status in ("target_changed", "uncertain_target", "ambiguous_target")
    asyncio.run(run())


def test_asr_final_reaches_desktop_fallback():
    from test_native_desktop import rig, speak

    async def run():
        s, r = rig(local_ocr=True)
        r.region = lambda w: (0, 0, 192, 120)
        r.win = SimpleNamespace(title=lambda w: "腾讯会议")
        r.check_visual = lambda w, ev: None
        s.ocr.reader = lambda img, box: (JOIN,)
        async with running(s):
            await speak(s, "点击加入腾讯会议。")
            assert s.current.status == "verified" and len(r.events) == 1
            assert not r.requests
    asyncio.run(run())


def test_studio_flags_are_independent(monkeypatch):
    from openskidive.launcher import flags
    monkeypatch.delenv("OPENSKIDIVE_LOCAL_OCR", raising=False)
    assert "--local-ocr" in flags(mode=2) and "--precompute" not in flags(mode=2)
    assert "--local-ocr" not in flags(mode=1)
    assert "--precompute" in flags(prepare=True)
    monkeypatch.setenv("OPENSKIDIVE_LOCAL_OCR", "0")
    assert "--local-ocr" not in flags(mode=2)


def test_real_ocr_with_synthetic_buttons():
    """Needs the optional vision dependencies. No windows, network or OS input."""
    from pathlib import Path
    from PIL import ImageDraw, ImageFont
    pytest.importorskip("rapidocr")
    pytest.importorskip("onnxruntime")
    font_file = Path("C:/Windows/Fonts/msyh.ttc")
    if not font_file.exists():
        pytest.skip("Synthetic Chinese fixture needs Microsoft YaHei.")
    img = Image.new("RGB", (440, 190), "white")
    pen = ImageDraw.Draw(img)
    font = ImageFont.truetype(str(font_file), 16)
    for x, label in ((100, "加入会议"), (320, "快速会议")):
        pen.rounded_rectangle((x-20, 45, x+20, 85), 8, fill="#1964D9")
        pen.text((x, 108), label, font=font, anchor="mm", fill="#202432")
    f = SimpleNamespace(window=1, pixels=img)
    cache = g.Index()
    try:
        for i, (query, expected) in enumerate([("加入会议", 100), ("快速会议", 320)]):
            proof, mode = cache.resolve(f, (0, 0, 440, 190), 1, query, "腾讯会议", None)
            assert abs(proof.point[0]-expected) <= 6 and abs(proof.point[1]-108) <= 5
            assert mode == ("full" if not i else "cached")
    finally:
        cache.close()
