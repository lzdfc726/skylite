"""Bounded streaming transcription. Each socket carries one untagged utterance at a time."""
import asyncio
from contextlib import AsyncExitStack

from .metrics import clock
from .qwen_asr import OMNI_MODEL
from .speech import MAX_UTTERANCE_SECONDS, board_directions, classify


FINAL_WAIT = 8.0
IDLE_LIMIT = 45.0
JOIN_GRACE = .18
SPARE_DELAY = .20


class Channel:
    def __init__(self, number, connect, timeout):
        self.number = number
        self.connect = connect
        self.timeout = timeout
        self.stack = AsyncExitStack()
        self.session = self.warming = None
        self.speech = self.job = None
        self.last_use = 0.
        self.last_final = 0.
        self.requested = asyncio.Event()

    async def close(self):
        stack, self.stack = self.stack, AsyncExitStack()
        self.session = None
        self.last_final = 0.
        try:
            async with asyncio.timeout(.4):
                await stack.aclose()
        except Exception:
            pass

    async def open(self):
        async with asyncio.timeout(min(self.timeout, 5)):
            self.session = await self.stack.enter_async_context(self.connect())
            self.last_use = clock()

    async def prewarm(self, delay):
        # Coalesce a session start with immediate speech. No activity marker or audio.
        try:
            async with asyncio.timeout(delay):
                await self.requested.wait()
        except TimeoutError:
            pass
        if self.job:
            return
        try:
            if self.session and clock() - self.last_use > IDLE_LIMIT:
                await self.close()
            if self.session:
                return
            await self.open()
        except Exception:
            await self.close()  # A real utterance still gets its own connect attempt.

    async def ready(self):
        if self.warming is not None:
            self.requested.set()
            try:
                await self.warming
            finally:
                self.warming = None
        if self.session and clock() - self.last_use > IDLE_LIMIT:
            await self.close()
        if self.session is None:
            await self.open()
        return self.session


class Transcriber:
    def __init__(self, voice, connect, exchange, *, parallel):
        self.voice, self.ctrl = voice, voice.ctrl
        self.exchange = exchange
        self.parallel = parallel
        self.channels = [Channel(i, connect, self.ctrl.args.timeout)
                         for i in range(2 if parallel else 1)]

    def older(self, speech):
        return [ch for ch in self.channels if ch.speech and not ch.speech.discarded
                and ch.speech.sequence < speech.sequence]

    def retire(self, channel, *, continuation=False):
        old = channel.speech
        if old is not None and not old.discarded:
            # Remove admission rights synchronously, before cancelling transport.
            if self.ctrl.stream_speech is old and not continuation:
                self.ctrl.cancel("superseded")
            self.voice.complete(old, "superseded")
        if channel.job and channel.job is not asyncio.current_task():
            channel.job.cancel()

    def supersede(self, speech, text=""):
        for channel in self.older(speech):
            continuation = speech.follows_board(channel.speech) and bool(board_directions(text))
            self.retire(channel, continuation=continuation)

    async def limit_after_end(self, speech, timeout):
        # Include a stuck handshake or send in the deadline, but never clip dictation.
        await speech.ended.wait()
        remaining = speech.endpoint + min(FINAL_WAIT, self.ctrl.args.timeout) - clock()
        if not timeout.expired():
            timeout.reschedule(asyncio.get_running_loop().time() + max(0, remaining))

    async def recognize(self, channel, speech):
        cached = []
        async with asyncio.timeout(MAX_UTTERANCE_SECONDS + 9) as deadline:
            watcher = (asyncio.create_task(self.limit_after_end(speech, deadline))
                       if self.parallel else None)
            try:
                for attempt in range(2):
                    speech.sent = None
                    try:
                        speech.asr_stage = "connect"
                        session = await channel.ready()
                        speech.asr_stage = "stream"
                        return await self.exchange(session, speech, cached, self.supersede)
                    except Exception as exc:
                        while isinstance(exc, ExceptionGroup):
                            exc = exc.exceptions[0]
                        retry = (self.ctrl.args.transcribe_model != OMNI_MODEL
                                 and not attempt and not speech.stopped and not speech.discarded
                                 and not speech.stream_units and self.voice.queue.empty()
                                 and not self.voice.newer(speech) and clock() - speech.start < 6
                                 and not isinstance(exc, TimeoutError)
                                 and (isinstance(exc, (ConnectionError, OSError))
                                      or type(exc).__name__.startswith("ConnectionClosed")))
                        if not retry:
                            raise exc
                        self.log_error("asr_retry", speech, exc)
                        await channel.close()
            finally:
                if watcher:
                    watcher.cancel()
                    await asyncio.gather(watcher, return_exceptions=True)
                cached.clear()

    def log_error(self, kind, speech, exc):
        self.ctrl.log.write(kind, dict(error=type(exc).__name__, speech_id=speech.sequence,
                                        stage=speech.asr_stage, channel=speech.channel))

    async def process(self, channel, speech):
        reusable = False
        try:
            try:
                text = await self.recognize(channel, speech)
            except Exception as exc:
                if speech.discarded:
                    return
                if self.voice.newer(speech):
                    self.log_error("asr_superseded", speech, exc)
                    self.retire(channel)
                elif speech.stopped:
                    self.voice.complete(speech, "stopped")
                else:
                    self.log_error("asr_error", speech, exc)
                    self.supersede(speech)
                    self.voice.reject(speech, "asr_timeout" if isinstance(exc, TimeoutError) else "asr_error")
                return

            channel.last_final = channel.last_use = speech.final_at = clock()
            if speech.discarded or not self.ctrl.accepting:
                return
            reusable = True
            if self.parallel and not speech.transient and self.older(speech):
                status = classify(text)
                if status == "unknown" and not speech.stopped:
                    # An earlier "click on" can still join a fast "CVPR".
                    preceding = [ch.job for ch in self.older(speech)]
                    if preceding:
                        await asyncio.wait(preceding, timeout=JOIN_GRACE)
                if speech.discarded or not self.ctrl.accepting:
                    return
                if status not in ("noise", "check") or speech.stopped:
                    self.supersede(speech, text)
            self.voice.final(speech, text)
        finally:
            try:
                if not reusable:
                    await channel.close()
            finally:
                channel.speech = channel.job = None

    def warm(self, group, channel, delay):
        if channel.job or (channel.warming and not channel.warming.done()):
            return
        if channel.session and clock() - channel.last_use <= IDLE_LIMIT:
            return
        channel.requested.clear()
        channel.warming = group.create_task(channel.prewarm(delay))

    async def run(self):
        try:
            async with asyncio.TaskGroup() as group:
                if self.parallel:
                    self.warm(group, self.channels[0], .10)
                while True:
                    speech = await self.voice.queue.get()
                    if speech.discarded:
                        continue
                    free = [ch for ch in self.channels if not ch.job]
                    if free:
                        # Prefer the last working connection over a newly warmed spare.
                        channel = max(free, key=lambda ch: (
                            ch.session is not None and clock() - ch.last_use <= IDLE_LIMIT,
                            ch.last_final, ch.last_use))
                    else:
                        channel = min(self.channels, key=lambda ch: ch.speech.sequence)
                        job = channel.job
                        self.retire(channel)
                        await asyncio.gather(job, return_exceptions=True)
                    speech.dequeued_at = clock()
                    speech.channel = channel.number
                    channel.speech = speech
                    channel.job = group.create_task(self.process(channel, speech))
                    if not self.parallel:
                        await channel.job
                    else:
                        # Start the spare on actual speech, never mirror the audio.
                        self.warm(group, self.channels[1 - channel.number], SPARE_DELAY)
        finally:
            await asyncio.gather(*(ch.close() for ch in self.channels))
