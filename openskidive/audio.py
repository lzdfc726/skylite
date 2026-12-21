"""20 ms mono PCM frames from PortAudio or a real-time paced WAV source."""
import asyncio
import collections
import contextlib
from array import array
from dataclasses import dataclass
import wave

import webrtcvad

from .metrics import clock

RATE = 16000
MS = 20
SIZE = RATE * MS // 1000
PERIOD = MS / 1000
SILENCE = bytes(SIZE * 2)


@dataclass(frozen=True)
class Chunk:
    pcm: bytes
    end: float


class Vad:
    def __init__(self, silence_ms=500, mode=2, *, history_ms=200):
        self.detector = webrtcvad.Vad(mode)
        self.history = collections.deque(maxlen=history_ms // MS)
        self.active = False
        self.count = 0
        self.silence = silence_ms // MS

    def push(self, frame, *, gated_silence=False):
        # Hysteresis avoids treating a single plosive or click as a command.
        # Always advance WebRTC's internal state, even on forced zero frames.
        voice = self.detector.is_speech(frame.pcm, RATE) and not gated_silence
        if not self.active:
            self.history.append(frame)
            self.count = self.count + 1 if voice else 0
            if self.count < 2:
                return None
            self.active, self.count = True, 0
            audio = list(self.history)
            self.history.clear()
            return "start", audio
        self.count = 0 if voice else self.count + 1
        if self.count >= self.silence:
            self.active, self.count = False, 0
            return "end", [frame]
        return ("voice" if voice else "silence"), [frame]


class InputBarrier(asyncio.Event):
    """The PortAudio thread can veto dispatch even while the event loop is busy.

    Only the audio thread publishes a newer onset. Only the loop acknowledges
    samples it has actually consumed. A noise timeout cannot release a newer veto.
    """
    def __init__(self):
        super().__init__()
        self.detector = webrtcvad.Vad(2)
        self.voiced = self.quiet = 0
        self.latched = False
        self.onset = self.ack = self.frozen_at = 0.

    def inspect(self, pcm, end):
        # 10 ms, no awaits, logging, model inference or desktop calls.
        active = self.detector.is_speech(pcm, RATE) and sum(
            x*x for x in array("h", pcm)) > 95*95*(SIZE//2)
        if active:
            self.quiet = 0
            self.voiced += 1
            if self.voiced >= 2 and not self.latched:
                self.latched = True
                self.frozen_at = clock()
                self.onset = end
        else:
            self.voiced = 0
            self.quiet += 1
            if self.quiet >= 8:
                self.latched = False

    def consumed(self, end, held):
        onset = self.onset
        if onset > self.ack and end >= onset and (held or end-onset >= .12):
            self.ack = onset
            return (self.frozen_at-onset+.02)*1000

    def is_set(self):
        return super().is_set() and self.ack >= self.onset

    async def wait(self):
        while not self.is_set():
            await super().wait()
            if self.ack < self.onset:
                await asyncio.sleep(.002)
        return True


@contextlib.asynccontextmanager
async def microphone(device, *, barrier=None):
    import sounddevice as sd

    loop = asyncio.get_running_loop()
    frames = asyncio.Queue(maxsize=32)
    error = None

    def put(frame, fault):
        nonlocal error
        if fault or frames.full():
            error = RuntimeError("Audio overrun, stopped to avoid executing stale commands.")
        if not frames.full():
            frames.put_nowait(frame)

    block = SIZE // 2 if barrier is not None else SIZE
    half = None

    def callback(data, n, stamp, status):
        nonlocal half
        delay = stamp.currentTime - stamp.inputBufferAdcTime - block / RATE
        end = clock() - max(0, delay) if 0 <= delay <= 1 else clock()
        pcm = bytes(data)
        fault = bool(status) or n != block
        if barrier is not None and not fault:
            barrier.inspect(pcm, end)
            if half is None:
                half = pcm
                return
            pcm, half = half + pcm, None
        loop.call_soon_threadsafe(put, Chunk(pcm, end), fault)

    async def stream():
        while True:
            frame = await asyncio.wait_for(frames.get(), 2)
            if error:
                raise error
            yield frame

    with sd.RawInputStream(device=device, samplerate=RATE, channels=1,
                           blocksize=block, dtype="int16", callback=callback):
        yield stream()


def load_wav(path):
    with wave.open(str(path), "rb") as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("WAV must be 16 kHz, mono, signed 16-bit PCM")
        pcm = f.readframes(f.getnframes())
    chunks = [pcm[i:i + SIZE*2].ljust(SIZE*2, b"\0") for i in range(0, len(pcm), SIZE*2)]
    # Independent end reference. Do not use the end of the trailing WAV silence.
    peaks = [max(map(abs, array("h", p))) for p in chunks]
    threshold = max(100, max(peaks, default=0) * .01)
    voiced = [i for i, peak in enumerate(peaks) if peak > threshold]
    if not voiced:
        raise ValueError("Silent WAV")
    return [SILENCE]*10 + chunks[:voiced[-1]+1]


async def replay(chunks, silence_ms, reference):
    target = clock()
    for index, pcm in enumerate(chunks + [SILENCE]*(silence_ms//MS + 25)):
        target += PERIOD
        await asyncio.sleep(max(0, target - clock()))
        now = clock()
        if index == len(chunks)-1:
            reference(now)
        yield Chunk(pcm, now)
