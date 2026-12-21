"""Run from the Phase 1+2 root. No microphone, Windows input or screen capture.
The default run is offline. --live uses paid APIs with synthetic observations.
"""
import argparse
import asyncio
from dataclasses import replace
from io import BytesIO
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from google import genai
from PIL import Image, ImageDraw, ImageFont
import requests

sys.path.insert(0, str(Path(__file__).absolute().parents[1]))
from openskidive import launcher
from openskidive.metrics import clock
from openskidive.model_router import DecisionRouter
from openskidive.session import Environment
from test_scheduler import bound, running
from test_tiered_workflow import GOAL, vote
from test_workflow import actions, rig, reply


# All titles and passages are invented. The test only checks whether the actor
# selected distinct visible links, quoted visible text and cited all three.
ARTICLES = (
    ("Contextual Embeddings for Syntactic Parsing",
     "We investigate contextual embeddings for accurate syntactic parsing.",
     "We evaluate parsing on two held-out treebanks."),
    ("Text Representations for Document Classification",
     "We compare text representations for the classification of news articles.",
     "We train a document classifier on a labeled collection of news articles."),
    ("Evaluating Multilingual Named Entity Recognition",
     "We evaluate multilingual named entity recognition across four languages.",
     "We analyze entity boundaries and cross-language transfer."),
    ("Neural Machine Translation with Syntax Graphs",
     "Our machine translation system encodes syntax graphs for word alignment.",
     "Graph features are added to the encoder of a translation system."),
    ("Robust Text Summarization with Sentence Ranking",
     "We rank sentences by relevance to improve automatic text summarization.",
     "We compare the selected sentences with expert summaries."),
    ("Dialogue Understanding in Low Resource Languages",
     "We study intent detection in low resource dialogue systems.",
     "We compare models for multilingual intent classification."),
)
POINTS = ((350, 256), (380, 459), (410, 663))
RESULTS = len(ARTICLES)


def render(articles, page, badge):
    image = Image.new("RGB", (960, 540), "white")
    pen = ImageDraw.Draw(image)

    def line(x, y, text, size=21, color="black"):
        pen.text((x, y), text, font=ImageFont.load_default(size=size), fill=color, anchor="lm")

    line(40, 38, "Synthetic NLP Papers | Test material")
    if page >= RESULTS:
        start = (page - RESULTS) * 3
        for n, (title, _, _) in enumerate(articles[start:start+3]):
            line(94, 138+n*110, title, 24, "#0831c2")
            line(94, 170+n*110, "Research article  |  Computational Linguistics", 17)
        if page == RESULTS and badge:
            image.paste("navy", (813, 12, 931, 50))
    else:
        title, first, second = articles[page]
        line(55, 128, title, 24)
        line(55, 210, "Abstract")
        line(55, 258, first, 20)
        line(55, 306, second, 20)
    output = BytesIO()
    image.save(output, "JPEG", quality=95)
    return image, output.getvalue()


async def replay(client, dynamic, budget):
    articles = ARTICLES[:3][::-1] + ARTICLES[3:] if dynamic else ARTICLES
    images = {(p, False): render(articles, p, False) for p in range(RESULTS + 2)}
    images[RESULTS, True] = render(articles, RESULTS, True)
    s, r = rig(decision="auto", session_policy="active", timeout=10,
               model=os.getenv("GEMINI_MODEL") or "gemini-4-live")
    router = s.brain = DecisionRouter(client, s.args, r, s.retry_allowed)
    if not router.hybrid:
        raise RuntimeError("GPT configuration missing")
    badge = False
    checked = set()
    calls = 0

    def page():
        current = RESULTS
        for _, name, arg, _ in r.events:
            if name == "web_search":
                current = RESULTS
            elif name == "click" and current >= RESULTS:
                current = POINTS.index((arg["x"], arg["y"])) + (current-RESULTS)*3
            elif name in ("scroll", "navigate"):
                if current >= RESULTS:
                    up = arg.get("direction") == "up" or arg.get("key") in ("page_up", "home")
                    current = RESULTS if up else RESULTS+1
            else:
                raise AssertionError("Unexpected device operation")
        return current

    def read():
        p = page()
        im, jpeg = images[p, badge and p == RESULTS]
        return SimpleNamespace(window=r.window, at=clock(), pixels=im, jpeg=lambda: jpeg)

    def links(window, **kwargs):
        if page() < RESULTS:
            return ()
        base = (page()-RESULTS)*3
        return tuple(replace(bound(window, articles[base+i][0], x, y), identity=(base+i+5, 1),
                             bounds=(88, 10, 88+width, 40), href=f"https://synthetic.invalid/page/{base+i}")
                     for i, ((x, y), width) in enumerate(zip(POINTS, (480, 530, 600))))

    def confirm(window, quote):
        p = page()
        valid = window == 12 and p < RESULTS and len(quote) >= 12 and any(
            quote in line for line in articles[p][1:])
        if valid:
            checked.add(p)
        return valid

    r.read, r.visible_links, r.confirm_detail = read, links, confirm
    r.environment = lambda w: Environment(w, w == 12, f"https://synthetic.invalid/page/{page()}" if w == 12 else "")
    if client is None:
        async def intake(q):
            return dict(request_id=str(q.serial), kind="search", target=q.query,
                        outcome=q.query, done_when="results")

        async def actor(q, mark):
            w = q.work
            if w.synthesizing:
                return reply(q, "report", {"text": "Methods indexed [1] [2] [3]"})
            if w.opened:
                return reply(q, "record_source", {"text": articles[page()][1]})
            if "web_search" in w.actions(q, True):
                return reply(q, "web_search", {"query": w.query})
            return reply(q, "follow_link", {"text": articles[len(w.notes)][0]})

        router.backends["gemini"].plan_goal = intake
        router.backends["gpt"].decide = actor

    decide = router.decide

    async def watch(q, mark):
        nonlocal calls, badge
        if calls >= budget:
            raise RuntimeError("Call budget reached")
        calls += 1
        start = clock()
        if dynamic and not badge and q.work.done == 1 and not q.work.opened:
            task = asyncio.create_task(decide(q, mark))
            try:
                await asyncio.sleep(.38 if client else .01)
                badge = True
                s.tick()
                result = await task
            finally:
                if not task.done():
                    task.cancel()
        else:
            result = await decide(q, mark)
        print(calls, getattr(result, "name", "handoff"), round((clock()-start)*1000), "ms", flush=True)
        return result

    router.decide = watch
    start = clock()
    try:
        async with running(s):
            vote(s, GOAL)
            async with asyncio.timeout(365):
                while s.voice.pending or (s.current and not s.done.is_set()):
                    await asyncio.sleep(.035)
            status = s.current.status if s.current else "no_turn"
            citations = len(r.answers()) == 1 and all(f"[{n}]" in r.answers()[0] for n in (1, 2, 3))
            changes = [v["applied"] for k, v in r.logs if k == "scene_policy"]
            print("Status", status, "calls", calls, "seconds", round(clock()-start, 2))
            print("First input ms", round((r.events[0][3]-start)*1000) if r.events else None)
            print("Actions", actions(r), "verified pages", sorted(checked), "cited", citations, "changes", changes)
            return (status == "goal_reached" and citations and len(checked) == 3
                    and r.progress()[-1]["completed"] == 5 and (not dynamic or "recheck" in changes))
    finally:
        await router.close()


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use configured services and consume quota")
    parser.add_argument("--dynamic", action="store_true", help="Reverse results and repaint a local badge")
    parser.add_argument("--limit", type=int, default=12, choices=range(1, 25))
    options = parser.parse_args()
    if options.live:
        sibling = launcher.ROOT.parent / "openskidive" / ".env"
        os.environ.setdefault("OPENSKIDIVE_ENV_FILE", str(sibling))
        launcher.load_config()
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not (key and os.getenv("MY_OWN_API_KEY") and os.getenv("MY_OWN_BASE_URL")):
            parser.error("Configure Gemini and the MY_OWN pair before using --live")
        async with genai.Client(api_key=key, http_options={"api_version": "v1beta"}).aio as client:
            return await replay(client, options.dynamic, options.limit)
    env = {"MY_OWN_API_KEY": "offline", "MY_OWN_BASE_URL": "https://offline.invalid"}
    with patch.dict(os.environ, env), patch.object(requests, "post", side_effect=AssertionError("offline")):
        return await replay(None, options.dynamic, options.limit)


if __name__ == "__main__":
    raise SystemExit(0 if asyncio.run(main()) else 1)
