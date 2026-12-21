"""Own background jobs across short-lived voice and desktop connections."""
import asyncio
from time import monotonic

from .control import Shutdown


# Only transient input/transport faults can restart listening automatically.
# Never replay queued audio, open desktop actions or an old screen snapshot.
BACKOFF = (.25, 1., 2.)


def fault(exc):
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, RuntimeError) and str(exc).startswith("Audio overrun"):
        return "audio_overrun"
    if type(exc).__name__ == "PortAudioError":
        return "audio_device"
    if isinstance(exc, (ConnectionError, OSError)) or type(exc).__name__.startswith("ConnectionClosed"):
        return "connection"
    return "unexpected"


def describe_failure(source, exc):
    # A TaskGroup may wrap a failed ASR socket. Never treat a mixed group
    # containing a programming error as a recoverable connection outage.
    if isinstance(exc, ExceptionGroup):
        causes = [describe_failure(source, error) for error in exc.exceptions]
        return next((cause for cause in causes if cause[1] == "unexpected"), causes[0])
    return source, fault(exc), type(exc).__name__


class Phase3Session:
    """All control methods run on the worker loop, including Studio callbacks."""

    def __init__(self, args, log):
        self.log = log
        self.emit = getattr(args, "speech_event", lambda *a: None)
        self.agents = self.active = self.ctrl = None
        self.wakeup = asyncio.Event()
        self.stop_reason = ""
        self.failure = None
        self.draining = False
        self.round = 0

    def stop(self, reason="panel_stop"):
        if self.stop_reason == "app_closed" or (self.stop_reason and reason != "app_closed"):
            return
        self.stop_reason = reason
        self.wakeup.set()
        if self.ctrl:
            self.ctrl.accepting = False
        if self.active and not self.active.cancelling():
            self.active.cancel()
        if reason == "app_closed" and self.agents:
            self.agents.cancel("all", "app_closed")

    def resume(self):
        if self.draining and self.stop_reason != "app_closed":
            self.stop_reason = ""
            self.wakeup.set()

    def report(self, state, reason, **info):
        row = dict(state=state, reason=reason, generation=self.round,
                   pending=sum(not j.finished.is_set() for j in self.agents.jobs.values())
                           if self.agents else 0, **info)
        self.log.write("voice_session", row)
        self.emit("voice_session", row)

    async def guard(self, source, run):
        """Record the first failing component before sibling cancellation."""
        try:
            await run()
            if source != "microphone":
                raise EOFError()
        except Shutdown:
            if not self.stop_reason:
                self.stop_reason = "escape"
            raise
        except asyncio.CancelledError:
            if (self.stop_reason or self.failure or self.active.cancelling()
                    or not self.ctrl.accepting):
                raise
            # TaskGroup otherwise treats a lost worker as a normal return and
            # leaves the other components running without a listener.
            self.failure = (source, "connection", "CancelledError")
            raise ConnectionError("foreground component exited") from None
        except Exception as exc:
            if self.failure is None:
                self.failure = describe_failure(source, exc)
            raise
        finally:
            if self.ctrl:
                self.ctrl.accepting = False

    async def _drain(self, reason):
        """A paused Studio can resume listening or cancel a running job."""
        if not self.agents or not self.agents.pending or self.stop_reason == "app_closed":
            return False
        self.wakeup.clear()
        self.draining = True
        self.report("background", reason)
        signal = asyncio.create_task(self.wakeup.wait())
        try:
            # Search can hand off to readers or an export while we wait.
            while self.agents.pending and not self.wakeup.is_set():
                await asyncio.wait((*self.agents.pending, signal), return_when=asyncio.FIRST_COMPLETED)
            return self.wakeup.is_set() and not self.stop_reason
        finally:
            self.draining = False
            signal.cancel()
            await asyncio.gather(signal, return_exceptions=True)

    async def run(self, foreground):
        retries = 0
        try:
            while not self.stop_reason:
                self.wakeup.clear()
                self.round += 1
                self.failure = None
                started = monotonic()
                self.report("starting", "initial" if self.round == 1 else "restart")
                self.active = asyncio.create_task(foreground(self))
                try:
                    await self.active
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling():
                        raise
                    if not self.stop_reason and self.failure is None:
                        self.failure = ("foreground", "unexpected", "CancelledError")
                except Exception as exc:
                    if self.failure is None:
                        self.failure = describe_failure("startup", exc)
                finally:
                    self.ctrl = self.active = None

                source, code, error = self.failure or ("microphone", "stream_ended", "")
                if monotonic()-started >= 30:
                    retries = 0
                transient = (source in ("microphone", "transcription")
                             and code in ("audio_overrun", "audio_device", "timeout", "connection"))
                if not self.stop_reason and transient and retries < len(BACKOFF):
                    delay = BACKOFF[retries]
                    retries += 1
                    self.report("retry", code, source=source, error=error, attempt=retries,
                                delay_ms=round(delay*1000))
                    try:
                        await asyncio.wait_for(self.wakeup.wait(), delay)
                    except TimeoutError:
                        pass
                    if not self.stop_reason:
                        continue
                reason = self.stop_reason or code
                self.report("stopped", reason, source=source, error=error, attempts=retries)
                if not await self._drain(reason):
                    break
                retries = 0
        finally:
            if self.agents:
                await self.agents.close()
        return 0
