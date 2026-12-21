"""Cumulative browser commands with a recording adapter, no native input."""
import asyncio
from types import SimpleNamespace

import pytest
from google import genai

from openskidive.audio import Chunk, SILENCE
from openskidive.metrics import clock
from openskidive.providers import transcribe
from openskidive.speech import web_units
from test_general_tasks import replay
from test_live_voice import sample
from test_providers import sockets
from test_scheduler import running, until


def browser():
    s, r = replay([])
    r.window, r.title = 12, "Home"
    r.win = SimpleNamespace(title=lambda _: r.title)
    r.on_web = lambda w: w == 12 and "2048" not in r.title
    return s, r


def utterance(s):
    p = sample(s)
    p.on_web = True
    p.window_title = s.device.title
    p.endpoint = p.sent = None
    return p


def finish(s, p, text):
    p.endpoint = p.sent = clock()
    s.voice.final(p, text)


def actions(r):
    return [e[2]["direction"] for e in r.events]


@pytest.mark.parametrize("text,expected", [
    ("后退，后退，然后前进", ["back", "forward"]),
    ("后退，然后再后退", ["back", "back"]),
    ("前进后退向上滚动向下滚动", ["forward", "back", "scroll up", "scroll down"]),
    ("请帮我返回上一页", ["back"]),
    ("Go back then go forward.", ["back", "forward"]),
    ("scroll down three steps, then scroll up", ["scroll down"]*3 + ["scroll up"]),
    ("向下滚动两格，再往上滑一点", ["scroll down"]*2 + ["scroll up"]),
])
def test_units(text, expected):
    assert web_units(text, partial=True) == web_units(text) == expected


@pytest.mark.parametrize("text", [
    "向上", "上下滚动", "滚动", "下一页", "不要前进", "后退，不对", "后退然后点击CVPR",
    "点击前进", "打开浏览器", "后退键在哪", "往下滚动21格", "向上滚动直到找到搜索框",
    "scroll down until you see it", "scroll down 0 steps", "go back and click", "stop scrolling",
])
def test_no_early_ambiguous_or_mixed_actions(text):
    assert not web_units(text, partial=True)


def test_web_interim_cumulative_count_revision_and_final_only_suffix():
    async def run():
        s, r = browser()
        p = utterance(s)
        async with running(s):
            s.voice.partial(p, "向下")
            assert s.current is None
            for text in ["向下滚动", "向下滚动", "向下滚动三", "向下滚动三格", "向下滚动3格，然后向"]:
                s.voice.partial(p, text)
            await until(lambda: s.phase == "web_wait")
            assert actions(r) == ["down"]*3 and p.endpoint is None
            s.voice.partial(p, "向下滚动三格，然后向上滚动")
            await until(lambda: s.phase == "web_wait")
            assert actions(r) == ["down"]*3 + ["up"]
            finish(s, p, "向下滚动三格，然后向上滚动，后退。")
            await until(s.done.is_set)
            assert actions(r) == ["down"]*3 + ["up", "back"]
            assert not r.requests and not any(k == "board_key" for k, _ in r.logs)
            matches = [v for k, v in r.logs if k == "stream_match"]
            assert len(matches) == 1 and matches[0]["before_endpoint"] and not matches[0]["final"]
            assert [v["index"] for k, v in r.logs if k == "web_step"] == [1, 2, 3]
    asyncio.run(run())


@pytest.mark.parametrize("outcome", ["verified", "history_unverified", "history_unchanged"])
def test_history_receipt_gates_next_step_and_updates_title(outcome):
    async def run():
        s, r = browser()
        p = utterance(s)
        release = asyncio.Event()
        async def change(t, action, current):
            r.step(t, None, action)
            r.title = "Article"
            await release.wait()
            return outcome
        r.web_action = change
        async with running(s):
            s.voice.partial(p, "后退")
            await until(lambda: r.events)
            s.voice.partial(p, "后退，然后向下滚动")
            finish(s, p, "后退，然后向下滚动")
            assert actions(r) == ["back"]
            release.set()
            await until(s.done.is_set)
            assert actions(r) == (["back", "down"] if outcome == "verified" else ["back"])
    asyncio.run(run())


@pytest.mark.parametrize("change", ["stop", "revision", "window", "tab", "game"])
def test_interrupt_scroll_and_no_final_replay(change):
    async def run():
        s, r = browser()
        p = utterance(s)
        async with running(s):
            s.voice.partial(p, "向下滚动三格")
            await until(lambda: r.events)
            if change == "stop":
                s.voice.partial(p, "停止")
            elif change == "revision":
                s.voice.partial(p, "向上滚动")
            elif change == "window":
                r.window = 7
            else:
                r.title = "2048" if change == "game" else "Other"
            await until(s.done.is_set)
            finish(s, p, "向下滚动三格")
            assert actions(r) == ["down"] and not r.requests
    asyncio.run(run())


@pytest.mark.parametrize("text,key", [("后退", "back"), ("前进", "forward"),
                                     ("向上滚动", "up"), ("向下滚动", "down")])
def test_gemini_interim_before_audio_end_on_browser(sockets, text, key):
    async def run():
        s, r = browser()
        async with genai.Client(api_key="offline").aio as client, running(s):
            job = asyncio.create_task(transcribe(s, client))
            try:
                await until(lambda: sockets and sockets[0].sent)
                assert len(sockets[0].sent) == 1 and "setup" in sockets[0].sent[0]
                s.voice.vad.detector = SimpleNamespace(is_speech=lambda pcm, *_: pcm != SILENCE)
                for _ in range(8):
                    s.feed(Chunk(b"\x00\x04"*320, clock()))
                await until(lambda: sockets and len(sockets[0].sent) >= 4)
                wire = sockets[0]
                wire.put({"serverContent": {"interimInputTranscription": {"text": text}}})
                await until(lambda: r.events)
                assert s.voice.active is not None and "activityEnd" not in repr(wire.sent)
                for _ in range(25):
                    s.feed(Chunk(SILENCE, clock()))
                await until(lambda: "activityEnd" in repr(wire.sent))
                wire.put({"serverContent": {"inputTranscription": {"text": text + "。"}}})
                await until(lambda: not s.voice.pending and s.done.is_set())
                assert actions(r) == [key] and not r.requests
            finally:
                job.cancel()
                await asyncio.gather(job, return_exceptions=True)
    asyncio.run(run())
