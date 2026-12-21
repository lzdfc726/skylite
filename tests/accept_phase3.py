"""Opt-in paid Windows check. No mic, real screen, input backend or personal browser."""
import argparse
import asyncio
import base64
from contextlib import ExitStack, asynccontextmanager, nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from google.genai import live
import requests

from openskidive import __main__ as cli, launcher, windows, winapps
from openskidive.agent_browser import canonical, Library
from openskidive.agent_jobs import END
from openskidive.audio import Chunk, SILENCE, load_wav, replay
from openskidive.metrics import clock, Log
from openskidive.phase3 import Phase3Router
from openskidive.providers import Vision
from openskidive.voice_race import Race
from test_scheduler import Rig, frame

GOAL = "帮我找三篇自然语言处理相关的论文"
INDIRECT = "我想查找自然语言处理的论文"


def audio_fixture(work, utterance):
    script = """
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$tts = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $speaker = $tts.GetInstalledVoices() | Where-Object {
        $_.Enabled -and $_.VoiceInfo.Culture.Name -eq 'zh-CN'
    } | Select-Object -First 1
    if (-not $speaker) { throw 'No zh-CN desktop voice' }
    $tts.SelectVoice($speaker.VoiceInfo.Name)
    $format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,'Sixteen','Mono')
    $tts.SetOutputToWaveFile((Join-Path (Get-Location) 'voice.wav'),$format)
    $tts.Speak('""" + utterance + """。')
} finally { $tts.Dispose() }
"""
    subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand",
                    base64.b64encode(script.encode("utf-16le")).decode("ascii")],
                   cwd=work, creationflags=subprocess.CREATE_NO_WINDOW, check=True, timeout=20)
    return load_wav(work / "voice.wav")


class Budget:
    def __init__(self, maximum):
        self.maximum, self.lock, self.calls = maximum, threading.Lock(), []

    def spend(self, role):
        with self.lock:
            if len(self.calls) >= self.maximum:
                raise RuntimeError("model budget exhausted")
            self.calls.append(role)
            print("model", len(self.calls), role, flush=True)

    def install(self, stack):
        connect, post = live.AsyncLive.connect, requests.post
        def socket(client, *args, **kw):
            self.spend(kw.get("model", "live"))
            return connect(client, *args, **kw)
        def model(url, **kw):
            body = kw["json"]
            assert url.endswith("/responses") and body["model"] == "gpt-6.1-terra"
            assert all(p["type"]=="input_text" for row in body["input"] for p in row["content"])
            self.spend(body["model"])
            return post(url, **kw)
        stack.enter_context(patch.object(live.AsyncLive, "connect", socket))
        stack.enter_context(patch.object(requests, "post", model))


def run(work, maximum, report, recovery=False):
    chunks = audio_fixture(work, INDIRECT if recovery else GOAL)
    if not maximum:
        print("fixture duration", len(chunks)/50)
        return
    os.chdir(ROOT)
    os.environ["OPENSKIDIVE_ENV_FILE"] = str(ROOT.parent/"openskidive"/".env")
    budget = Budget(maximum)
    start = clock()
    history, times, pages, logs = [], {}, {}, []
    finished = threading.Event()
    fake = Rig()
    fake.enabled = False
    fake.read = lambda: frame()
    fake.region = lambda window: (0,0,0,0)
    fake.is_web_window = lambda window: False
    def device(screen, enabled, **kw):
        assert screen is fake and not enabled
        return fake

    def write(self, event, data):
        if event == "config":
            assert data["phase3"] and data["background_tasks"] and not data["execute"]
            assert data["asr_lanes"]==4 and data["decision"]=="auto"
            print("boot", "Auto, desktop off, background on, ASR x4", flush=True)
        if event in ("asr_lane", "asr_decision", "agent_tool", "agent_model", "agent_response",
                     "provider_error", "agent_state", "speech", "asr_rejected", "model_result"):
            fields = {k:v for k,v in data.items() if k in ("check","provider","lane","status","outcome","stage","tool",
                "completed","reason","elapsed_ms","request","voice_ms","end_to_final_ms","final_ms")}
            logs.append(dict(event=event, at_ms=round((clock()-start)*1000), **fields))
            if event!="agent_state" or not history or fields["stage"] != history[-1]:
                print(event,fields,flush=True)
            if event == "agent_state":
                history.append(fields["stage"])
                if history[-1] in END:
                    times["result"] = clock()
                    finished.set()
            if event=="speech" and data.get("status") not in ("accepted","noise"):
                finished.set()

    @asynccontextmanager
    async def microphone(*args, **kw):
        async def feed():
            # Allow connections to warm before the synthetic utterance.
            for _ in range(140):
                await asyncio.sleep(.02)
                yield Chunk(SILENCE,clock())
            async for c in replay(chunks, 600, lambda now: times.update(end=now)):
                yield c
            while not finished.is_set() and clock()-start<103:
                await asyncio.sleep(.02)
                yield Chunk(SILENCE,clock())
            await asyncio.sleep(.35)
        yield feed()

    read = Library.read
    async def capture(self, url):
        doc = await read(self, url)
        pages[doc.url] = doc
        return doc

    # Charge all four real transcription connections. Skip only unused warm
    # spares and preconnects for desktop vision that is never exercised here.
    race_init = Race.__init__
    def four(self, *args, **kwargs):
        race_init(self,*args,**kwargs)
        self.slots = self.slots[:len(self.lanes)]

    with ExitStack() as stack:
        budget.install(stack)
        if recovery:
            # Only corrupt the first semantic reply. Use the actual fallback
            # model, function call, browser and synthesis after this boundary.
            original = Vision.plan_goal
            async def fail_once(self, req):
                if self.args.decision == "gemini" and req.fallback == "unknown":
                    print("injected invalid semantic target", flush=True)
                    return dict(request_id=str(req.serial), kind="search", target="unspoken phrase",
                                outcome=req.goal, done_when="results")
                return await original(self, req)
            stack.enter_context(patch.object(Vision, "plan_goal", fail_once))
        for obj, attr, replacement in [
            (launcher,"MODE_FILE",work/"desktop.txt"), (launcher,"Overlay",lambda root: None),
            (windows,"Screen",lambda *a,**kw:nullcontext(fake)), (cli,"Desktop",device),
            (winapps,"registry",lambda:None), (cli,"microphone",microphone), (Log,"write",write),
            (Phase3Router,"prewarm",lambda self:None), (Race,"__init__",four), (Library,"read",capture)]:
            stack.enter_context(patch.object(obj,attr,replacement))
        root = tk.Tk()
        root.withdraw()
        panel = launcher.Panel(root)
        try:
            assert panel.mode==panel.model==0 and panel.agent_panel.background.get()
            panel.start_button.invoke()
            assert panel.worker
            while panel.worker and clock()-start < 118:
                root.update()
                time.sleep(.015)
            if panel.worker:
                panel.stop()
                raise TimeoutError("session")
            assert not fake.events
            print("studio",panel.lines.get("1.0","end")[-520:],flush=True)
            pane = panel.agent_panel
            assert len(pane.jobs)==1
            j = next(iter(pane.jobs.values()))
            print("goal", j["goal"], "tool", j["tool"], "status", j["stage"], j["error"], flush=True)
            assert j["stage"]=="complete" and "自然语言处理" in j["goal"]
            if recovery:
                decisions=[(row.get("provider"), row.get("status")) for row in logs
                           if row["event"] == "model_result" and row.get("stage") == "plan_goal"]
                assert ("gemini", "invalid_contract") in decisions and ("gpt", "returned") in decisions
            assert j["completed"]==j["total"]==len(j["sources"])==3
            body = pane.body.get("1.0","end")
            assert "3/3" in pane.status["text"] and j["answer"] in body and j["answer"]
            assert len({canonical(u) for _,u,_ in j["sources"]})==3
            assert len({t.casefold() for t,_,_ in j["sources"]})==3
            for i,(title,url,quote) in enumerate(j["sources"],1):
                assert title==pages[url].title and quote in pages[url].abstract
                assert all(x in body for x in (title,url,quote,f"[{i}]"))
                print("source",i,title,url,flush=True)
            assert root.state()=="withdrawn"
            duration=round(times["result"]-times["end"],2)
            result=dict(goal=j["goal"], injected_bad_plan=recovery, tool=j["tool"], seconds_after_speech=duration, answer=j["answer"],
                        sources=j["sources"], calls=budget.calls, input_count=len(fake.events), logs=logs)
            if report:
                with Path(report).open("x", encoding="utf-8") as f:
                    json.dump(result,f,ensure_ascii=False,indent=2)
            print("PASS",duration,"seconds from speech end to result, zero desktop events",flush=True)
        finally:
            print("model_count",len(budget.calls),flush=True)
            root.destroy()


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--online-limit", type=int, default=0)
    p.add_argument("--report")
    p.add_argument("--recover", action="store_true", help="inject an invalid Gemini plan for an indirect request")
    args=p.parse_args()
    if not 0<=args.online_limit<=24:
        p.error("choose a limit from 0 to 24")
    with tempfile.TemporaryDirectory(prefix="voice-check-") as directory:
        run(Path(directory),args.online_limit,args.report,args.recover)
