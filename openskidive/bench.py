"""Isolated scroll target, speech fixture and deterministic local transport."""
import asyncio
import base64
import subprocess
from pathlib import Path

from .audio import load_wav, replay, PERIOD
from .metrics import clock, Log, summary
from .windows import user, escape_down


def fixture(path=None, interrupt=False):
    if path:
        return load_wav(path)
    target = Path("runs/stop.wav" if interrupt else "runs/scroll-down.wav")
    if not target.exists():
        script = """
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
  $voice = $s.GetInstalledVoices() | Where-Object {
    $_.Enabled -and $_.VoiceInfo.Culture.Name -eq 'zh-CN'
  } | Select-Object -First 1
  if (-not $voice) { throw 'Install a zh-CN desktop voice or supply --wav' }
  $s.SelectVoice($voice.VoiceInfo.Name)
  $fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, 'Sixteen', 'Mono')
  $s.SetOutputToWaveFile((Join-Path (Get-Location) 'runs/scroll-down.wav'), $fmt)
  $s.Speak('向下滚动一格。')
} finally { $s.Dispose() }
"""
        if interrupt:
            script = script.replace("scroll-down.wav", "stop.wav").replace("向下滚动一格。", "停一下。")
        subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand",
                        base64.b64encode(script.encode("utf-16le")).decode("ascii")],
                       check=True, creationflags=subprocess.CREATE_NO_WINDOW)
    return load_wav(target)


COLORS = ((18, 83, 140), (18, 139, 86))


class Board:
    """Address only our own HWND. Never move the global mouse or scroll another app."""
    enabled = True

    def __init__(self):
        import tkinter as tk
        self.root = tk.Tk()
        self.root.title("OpenSkiDive | scroll test")
        self.root.attributes("-topmost", True)
        self.root.resizable(False, False)
        self.root.geometry("280x115+30+65")
        self.color = 0
        self.turn = None
        self.closed = False
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.paint()
        self.root.bind("<MouseWheel>", self.receive)
        self.root.update()
        self.hwnd = self.root.winfo_id()
        self.rect = dict(left=self.root.winfo_rootx()+10, top=self.root.winfo_rooty()+10,
                         width=250, height=85)
        self.screen = None

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.root.destroy()

    def paint(self):
        self.root.configure(background="#%02x%02x%02x" % COLORS[self.color])

    def receive(self, event):
        if self.turn is not None and self.turn.handled is None and event.delta == -120:
            self.turn.handled = clock()
            self.color ^= 1
            self.paint()

    def focus(self):
        return self.hwnd

    def safe_video(self, frame):
        # An occluding window, tooltip or notification cannot be uploaded.
        return solid(frame.pixels) is not None

    def quit(self):
        return self.closed or escape_down()

    async def pump(self):
        while True:
            self.root.update()
            await asyncio.sleep(.002)

    def check(self, action):
        if action.name != "scroll" or action.args["direction"] != "down" or action.count != 1:
            raise ValueError("wrong_benchmark_action")

    def step(self, turn, frame, action):
        self.turn = turn
        point = (self.rect["top"] << 16) | self.rect["left"]
        if not user.PostMessageW(self.hwnd, 0x020A, (-120 << 16) & 0xffffffff, point):
            raise OSError("benchmark window unavailable")

    async def verify(self, turn):
        deadline = clock()+1.5
        while clock() < deadline:
            frame = self.screen.read()
            if turn.handled and frame.at >= turn.handled and solid(frame.pixels) == COLORS[self.color]:
                turn.visible = clock()
                self.turn = None
                return "verified"
            await asyncio.sleep(.002)
        self.turn = None
        return "no_visible_change"


def solid(pixels):
    colors = pixels.getcolors(maxcolors=1)
    if colors and colors[0][1] in COLORS:
        return colors[0][1]
    return None


class Offline:
    """No ASR, no network, no simulated model delay. Only a known tool result."""
    def __init__(self, ctrl):
        self.ctrl = ctrl

    async def start(self, token):
        pass

    async def audio(self, pcm):
        pass

    async def video(self, jpeg):
        pass

    async def end(self, token):
        self.ctrl.submit(f"offline-{token}", "scroll",
                         {"turn_id": token, "direction": "down", "steps": 1})

    async def reply(self, call_id, name, status):
        pass

    async def receive(self):
        await asyncio.Future()


async def benchmark(ctrl, chunks):
    for _ in range(ctrl.args.count):
        previous = ctrl.counter
        ctrl.reference_end = None
        async for frame in replay(chunks, ctrl.args.silence_ms,
                                  lambda ts: setattr(ctrl, "reference_end", ts)):
            ctrl.feed(frame)
        if ctrl.counter != previous+1 or not ctrl.current.endpoint or not ctrl.current.reference_end:
            raise RuntimeError("Expected one voiced command. Check WAV, VAD mode and silence duration.")
        await asyncio.wait_for(ctrl.done.wait(), ctrl.args.timeout+3)
        await asyncio.sleep(.2)


class Probe:
    """Count calls at the device boundary. Never inject desktop events."""
    enabled = True
    sent = None

    def __init__(self):
        from PIL import Image
        from .windows import Frame
        self.image = Frame(Image.new("RGB", (192, 120)), clock(), 1)
        self.steps = []

    def read(self):
        return self.image

    def quit(self):
        return False

    def safe_video(self, frame):
        return frame is self.image

    def write(self, event, data):
        pass

    def focus(self):
        return 1

    def check(self, action):
        pass

    def finish(self, turn):
        pass

    def step(self, turn, frame, action):
        self.steps.append(clock())

    async def verify(self, turn):
        return "probe_complete"


async def interruption_trials(args):
    from .control import Controller
    from array import array
    scheduled = getattr(args, "scheduler", False)
    log = Log("scheduler-interrupt" if scheduled else "barge-in-probe",
              dict(vad=args.vad, count=args.count))
    chunks = fixture(args.wav, interrupt=True)
    peaks = [max(map(abs, array("h", data))) for data in chunks]
    first = next(i for i, p in enumerate(peaks) if p > max(100, max(peaks)*.01))
    for i in range(args.count):
        probe = Probe()
        if scheduled:
            from .scheduler import Scheduler
            from types import SimpleNamespace
            config = SimpleNamespace(**vars(args), early_move=False, precompute=False)
            ctrl = Scheduler(config, probe, probe, probe, brain=None)
        else:
            ctrl = Controller(args, probe, probe, probe)
        old = ctrl.start(clock(), clock())
        old.sent = old.endpoint = clock()
        if scheduled:
            ctrl.transcript(old.token, "向下滚动二十格", final=True)
            jobs = [asyncio.create_task(ctrl.dispatch()), asyncio.create_task(ctrl.execute())]
        else:
            ctrl.submit("probe", "scroll", dict(turn_id=old.token, direction="down", steps=20))
            jobs = [asyncio.create_task(ctrl.execute(Offline(ctrl)))]
        start = None
        try:
            index = 0
            async for frame in replay(chunks, 500, lambda _: None):
                if index == first:
                    start = frame.end - PERIOD
                ctrl.feed(frame)
                index += 1
                if old.interrupted:
                    break
            await asyncio.sleep(.250)
        finally:
            for job in jobs:
                job.cancel()
            for result in await asyncio.gather(*jobs, return_exceptions=True):
                if not isinstance(result, asyncio.CancelledError):
                    raise RuntimeError(f"Unexpected executor exit: {result}")
        stop = old.interrupted
        extra = sum(t >= stop for t in probe.steps) if stop else None
        success = bool(start and stop and 0 < len(probe.steps) < 20 and extra == 0)
        row = dict(turn=str(i+1), status="verified" if success else "missed",
                   speech_to_cancel_ms=round((stop-start)*1000, 2) if start and stop else None,
                   steps=len(probe.steps), after_cancel=extra,
                   speech_start_s=start, cancelled_s=stop)
        log.write("turn", row)
        log.rows.append(row)
    summary(log.rows)
    return int(any(r["status"] != "verified" for r in log.rows))
