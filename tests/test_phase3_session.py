"""Exercise the actual Studio entry point with offline input, providers and desktop."""
import asyncio
from contextlib import contextmanager
from types import SimpleNamespace
from dataclasses import replace

import pytest

from openskidive import __main__ as cli
from openskidive import launcher, phase3_session, providers, winapps, windows
from openskidive.agent_jobs import END
from openskidive.phase3 import Phase3Router
from test_live_voice import sample
from test_phase3 import GOAL, Library, config, replace_services, studio_root
from test_scheduler import make, until


class System:
    def __init__(self, monkeypatch, tmp_path):
        self.args = cli.options(launcher.flags())
        self.args.local_ocr = False
        self.args.paper_exports = tmp_path
        self.args.session_ready = lambda owner: setattr(self, "owner", owner)
        self.args.agent_ready = self.attach
        self.messages, self.controllers, self.devices = [], [], []
        self.args.speech_event = lambda name, value: self.messages.append((name,value))
        self.searching, self.release = asyncio.Event(), asyncio.Event()
        self.closed = self.searches = 0
        self.owner = self.agents = None
        _, self.log = make()
        self.fault = "none"

        @contextmanager
        def screen(*args, **kwargs):
            _, device = make()
            device.enabled = False
            self.devices.append(device)
            try:
                yield device
            finally:
                self.closed += 1

        async def transcribe(ctrl, client):
            if self.fault in ("transcription", "group", "lost_lane") and len(self.devices) == 1:
                await self.searching.wait()
                if self.fault == "lost_lane":
                    raise asyncio.CancelledError
                if self.fault == "group":
                    raise ExceptionGroup("ASR", [ConnectionError("private message")])
                raise ConnectionError("private message")
            await asyncio.Future()

        async def listen(ctrl):
            self.controllers.append(ctrl)
            ctrl.log.write("listening", {})
            if len(self.controllers) == 1:
                ctrl.voice.final(sample(ctrl), GOAL)
                await self.searching.wait()
                if self.fault == "overrun":
                    return await cli_listen(ctrl)
                if self.fault == "fatal":
                    raise RuntimeError("private message")
            if self.fault == "timeout":
                raise TimeoutError("private message")
            await asyncio.Future()

        cli_listen = cli.listen
        monkeypatch.setattr(cli,"listen",listen)
        monkeypatch.setattr(providers,"transcribe",transcribe)
        monkeypatch.setattr(Phase3Router,"prewarm",lambda self: None)
        monkeypatch.setattr(winapps,"registry",lambda: None)
        monkeypatch.setattr(windows,"Screen",screen)
        monkeypatch.setattr(cli,"Desktop",lambda capture,*a,**kw: capture)
        monkeypatch.setattr(phase3_session,"BACKOFF",(.01,.01,.01))
        # Trigger the real audio.py callback failure, without opening any hardware.
        import sounddevice
        @contextmanager
        def overrun(**kw):
            stamp = SimpleNamespace(currentTime=0.,inputBufferAdcTime=0.)
            kw["callback"](bytes(kw["blocksize"]*2),kw["blocksize"],stamp,True)
            yield
        monkeypatch.setattr(sounddevice,"RawInputStream",overrun)

    def attach(self, manager):
        assert self.agents is None, "A reconnect must not create another background manager"
        self.agents = manager
        self.readers = replace_services(manager)
        self.readers.gate.set()
        system = self

        class SlowLibrary(Library):
            async def search(self, subject, minimum):
                system.searches += 1
                system.searching.set()
                await system.release.wait()
                return await super().search(subject,minimum)

            async def read(self, url):
                article = await super().read(url)
                return replace(article, url=f"https://arxiv.org/abs/2612.{10000+int(url[-1])}")

        manager.library = SlowLibrary

    def start(self):
        return asyncio.create_task(cli.run(self.args,"offline",log_factory=lambda *a: self.log))

    def records(self, name):
        return [v for k,v in self.log.logs if k==name]

    def assert_clean(self):
        assert self.closed == len(self.devices)
        assert not any(d.events for d in self.devices)
        assert all(not c.accepting and not c.jobs for c in self.controllers)
        assert self.searches == 1 and not self.agents.pending and self.readers.closed
        assert GOAL not in repr(self.log.logs) and "private message" not in repr(self.log.logs)


@pytest.mark.parametrize("fault,reason", [("overrun","audio_overrun"), ("transcription","connection"),
                                          ("lost_lane","connection"), ("group","connection")])
def test_failure_during_search_recovers_and_exports_once(monkeypatch,tmp_path,fault,reason):
    async def run():
        system = System(monkeypatch,tmp_path)
        system.fault = fault
        job = system.start()
        try:
            await until(lambda: len(system.controllers) == 2 or job.done())
            if job.done():
                await job
            first, second = system.controllers
            assert not first.accepting and not first.jobs and first is not second
            assert first.brain.agents is second.brain.agents is system.agents
            assert system.closed == 1
            assert second.voice is not first.voice and not second.voice.pending and not second.current
            late = sample(first)
            first.voice.partial(late,"停止")
            first.voice.final(late,"取消全部任务")
            first.voice.accept(late,GOAL,original=GOAL)
            assert list(system.agents.jobs)==[1] and not first.current
            assert system.agents.jobs[1].stage == "searching"
            system.release.set()
            await until(lambda: system.agents.jobs[1].stage in END)
            second.voice.final(sample(second),"帮我把这三篇文章的摘要写成一个文档吧。")
            await until(lambda: 2 in system.agents.jobs and system.agents.jobs[2].stage in END)
            assert all(j.stage=="complete" and j.rev==1 for j in system.agents.jobs.values()),system.records("agent_state")
            assert len(list(tmp_path.glob("*.docx")))==1
            assert len(system.readers.reads)==3
            system.owner.stop()
            await job
            retries = [x for x in system.records("voice_session") if x["state"]=="retry"]
            assert len(retries)==1 and retries[0]["reason"]==reason and retries[0]["pending"]==1
            system.assert_clean()
        finally:
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)
    asyncio.run(run())


@pytest.mark.parametrize("reason",["panel_stop","escape","fatal","timeout"])
def test_mic_can_go_away_while_jobs_finish(monkeypatch,tmp_path,reason):
    async def run():
        system = System(monkeypatch,tmp_path)
        system.fault = reason
        job = system.start()
        try:
            await until(system.searching.is_set)
            if reason=="panel_stop":
                system.owner.stop()
            elif reason=="escape":
                system.devices[0].quit=lambda: True
            await until(lambda: system.owner.draining)
            assert len(system.controllers)==system.closed==(4 if reason=="timeout" else 1)
            assert system.agents.jobs[1].stage=="searching" and not job.done()
            system.release.set()
            await asyncio.wait_for(job,2)
            assert system.agents.jobs[1].stage=="complete" and len(system.readers.reads)==3
            statuses=system.records("voice_session")
            assert statuses[-1]["state"]=="background"
            assert statuses[-1]["reason"]==("unexpected" if reason=="fatal" else reason)
            system.assert_clean()
        finally:
            job.cancel()
            await asyncio.gather(job,return_exceptions=True)
    asyncio.run(run())


@pytest.mark.parametrize("choice",["resume","panel_cancel","app_closed","voice_stop"])
def test_background_only_controls_and_explicit_reasons(monkeypatch,tmp_path,choice):
    async def run():
        system = System(monkeypatch,tmp_path)
        job = system.start()
        try:
            await until(system.searching.is_set)
            owner=system.owner
            manager=owner.agents
            system.controllers[0].cancel("stopped")  # correction, not an explicit global voice stop
            assert manager.jobs[1].stage=="searching"
            owner.stop()
            await until(lambda: owner.draining)
            if choice in ("resume","voice_stop"):
                owner.resume()
                await until(lambda: len(system.controllers)==2)
                ctrl=system.controllers[-1]
                assert ctrl.brain.agents is manager and not ctrl.voice.pending
                if choice=="resume":
                    system.release.set()
                    await until(lambda: manager.jobs[1].stage=="complete")
                else:
                    ctrl.voice.final(sample(ctrl),"取消全部任务")
                    assert manager.jobs[1].stage=="cancelled"
                owner.stop()
            elif choice=="panel_cancel":
                manager.cancel(1,"panel_cancel")
            else:
                owner.stop("app_closed")
            await asyncio.wait_for(job,2)
            record=system.records("agent_state")[-1]
            if choice=="resume":
                assert record["stage"]=="complete"
            else:
                assert record["stage"]=="cancelled" and record["reason"]==choice
                assert not manager.jobs[1].answer
            system.assert_clean()
        finally:
            job.cancel()
            await asyncio.gather(job,return_exceptions=True)
    asyncio.run(run())


def test_stop_during_backoff_prevents_reopening_mic(monkeypatch,tmp_path):
    async def run():
        system=System(monkeypatch,tmp_path)
        system.fault="overrun"
        monkeypatch.setattr(phase3_session,"BACKOFF",(30.,))
        job=system.start()
        try:
            await until(lambda: any(v["state"]=="retry" for v in system.records("voice_session")))
            system.owner.stop()
            await until(lambda: system.owner.draining)
            system.release.set()
            await asyncio.wait_for(job,2)
            assert len(system.devices)==1 and system.agents.jobs[1].stage=="complete"
            system.assert_clean()
        finally:
            job.cancel()
            await asyncio.gather(job,return_exceptions=True)
    asyncio.run(run())


@pytest.mark.parametrize("action",["resume","cancel","close"])
def test_studio_pause_and_background_controls(monkeypatch,tmp_path,studio_root,action):
    import time
    import tkinter as tk

    system=System(monkeypatch,tmp_path)
    monkeypatch.setattr(launcher,"MODE_FILE",tmp_path/"mode.txt")
    monkeypatch.setattr(launcher,"Overlay",lambda root: None)
    monkeypatch.setattr(launcher,"load_config",lambda: None)
    monkeypatch.setenv("GEMINI_API_KEY","offline")
    monkeypatch.setenv("OPENSKIDIVE_LOCAL_OCR","0")
    monkeypatch.setattr(launcher.Log,"__init__",lambda log,*a: setattr(log,"rows",[]))
    monkeypatch.setattr(launcher.Log,"write",lambda log,k,v: system.log.write(k,v))
    run=cli.run
    async def attach(args, *a, **kw):
        on_ready=args.agent_ready
        def bind(manager):
            system.attach(manager)
            on_ready(manager)
        args.agent_ready=bind
        return await run(args,*a,**kw)
    monkeypatch.setattr(cli,"run",attach)
    root=tk.Toplevel(studio_root)
    root.withdraw()
    panel=launcher.Panel(root)
    def wait_for(condition):
        limit=time.monotonic()+7
        while not condition():
            assert time.monotonic()<limit, system.log.logs[-5:]
            studio_root.update()
            time.sleep(.01)
    try:
        panel.start_button.invoke()
        wait_for(lambda: system.searching.is_set() and panel.mic_on and panel.agents)
        panel.start_button.invoke()
        wait_for(lambda: panel.background_only)
        assert not panel.mic_on and system.closed==1
        assert panel.agent_panel.jobs[1]["stage"]=="searching"
        assert panel.agent_panel.stop["state"]=="normal"
        if action=="resume":
            panel.start_button.invoke()
            wait_for(lambda: len(system.controllers)==2 and panel.mic_on)
            panel.loop.call_soon_threadsafe(system.release.set)
            wait_for(lambda: panel.agent_panel.jobs[1]["stage"]=="complete")
            assert panel.agent_panel.jobs[1]["completed"]==3
            panel.start_button.invoke()
        elif action=="cancel":
            panel.agent_panel.stop.invoke()
        else:
            panel.close()
        wait_for(lambda: not panel.worker)
        system.assert_clean()
        assert system.records("agent_state")[-1]["reason"]=={
            "resume":"", "cancel":"panel_cancel", "close":"app_closed"}[action]
    finally:
        if panel.worker:
            panel.close()
            wait_for(lambda: not panel.worker)
        if root.winfo_exists():
            root.destroy()
