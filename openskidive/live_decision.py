"""Gemini decision sockets. No access to microphone, desktop or executor."""
import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass

from .metrics import clock


class Jobs:
    """Hold references to detached work, and consume late errors without using late results."""
    def __init__(self):
        self.tasks = set()

    def start(self, coro):
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self._finished)
        return task

    def _finished(self, task):
        self.tasks.discard(task)
        if not task.cancelled():
            task.exception()

    async def stop(self):
        for task in tuple(self.tasks):
            task.cancel()
        if self.tasks:
            await asyncio.wait(tuple(self.tasks), timeout=.35)


@dataclass
class Lane:
    stack: AsyncExitStack
    session: object
    last_used: float
    source: str


class LivePool:
    """Each idle socket has one exact (function, allowed tools, delegation) contract."""
    def __init__(self, connect):
        self.connect = connect
        self.idle = {}
        self.opening = {}
        self.work = Jobs()
        self.closing = Jobs()
        self.closed = False
        self.profiles = {}
        self.maintenance = None
        self.refreshing = set()
        self.log = None

    def emit(self, event, **fields):
        if self.log:
            self.log.write(event, fields)

    async def _open(self, key, source):
        stack = AsyncExitStack()
        session = await stack.enter_async_context(self.connect(key))
        return Lane(stack, session, clock(), source)

    def maintain(self, keys):
        """At most four hot foreground profiles. Reload in the background only."""
        for key in keys:
            self._remember(key)
            self.prewarm(key)
        if not self.closed and self.maintenance is None:
            async def monitor():
                while not self.closed:
                    await asyncio.sleep(10)
                    self.refresh()
            self.maintenance = self.work.start(monitor())

    def _remember(self, key):
        self.profiles.pop(key, None)
        self.profiles[key] = None
        if len(self.profiles) > 4:
            self.profiles.pop(next(iter(self.profiles)))

    def refresh(self):
        for key in tuple(self.profiles):
            old = self.idle.get(key)
            if old is None:
                self.prewarm(key)
            elif clock()-old.last_used >= 75 and key not in self.refreshing:
                # The foreground can still take the old valid lane during refresh.
                self.refreshing.add(key)
                self.work.start(self._renew(key, old))

    async def _renew(self, key, old):
        try:
            async with asyncio.timeout(3.5):
                new = await self._open(key, "warm")
            if self.idle.get(key) is old and not self.closed:
                self.idle[key] = new
                self.retire(old)
                self.emit("live_refresh", tools=key[1], status="ready")
            else:
                self.retire(new)
        except Exception:
            self.emit("live_refresh", tools=key[1], status="failed")
        finally:
            self.refreshing.discard(key)

    def prewarm(self, key):
        if self.closed or key in self.idle or key in self.opening:
            return

        async def warm():
            start = clock()
            status = "cancelled"
            try:
                async with asyncio.timeout(3.5):
                    lane = await self._open(key, "warm")
                self._put(key, lane)
                status = "ready"
            except Exception:
                # A warm-up failure must never disable on-demand connection.
                status = "failed"
            finally:
                self.opening.pop(key, None)
                self.emit("live_warmup", tools=key[1], status=status,
                          elapsed_ms=round((clock()-start)*1000))

        self.opening[key] = self.work.start(warm())

    async def take(self, key):
        if self.closed:
            raise ValueError("session_expired")
        miss = "empty" if key in self.profiles else "new_profile"
        if self.maintenance and key[0] == "propose":
            self._remember(key)
        if job := self.opening.get(key):
            # A request cancelled during startup does not own the prewarm.
            await asyncio.shield(job)
        lane = self.idle.pop(key, None)
        if lane:
            if clock()-lane.last_used < 90:
                return lane
            miss = "expired"
            self.retire(lane)
        self.emit("live_pool_miss", tools=key[1], reason=miss)
        return await self._open(key, "cold")

    def _put(self, key, lane):
        if self.closed or key in self.idle:
            self.retire(lane)
            return
        # A background prepare or intent probe cannot evict a ready
        # foreground profile. Cache at most four actor lanes and one of each other kind.
        peers = [k for k in self.idle if k[0] == key[0]]
        if len(peers) >= (4 if key[0] == "propose" else 1):
            self.retire(self.idle.pop(peers[0]))
        self.idle[key] = lane

    def recycle(self, key, lane, messages, request):
        # The tool can arrive before turnComplete. Do not let a trailing
        # completion from this turn masquerade as an empty reply to the next.
        async def drain():
            async with asyncio.timeout(1.5):
                async for msg in messages:
                    if msg.go_away or msg.tool_call or msg.tool_call_cancellation:
                        return False
            lane.last_used = clock()
            lane.source = "reused"
            self._put(key, lane)
            return True

        def done(task):
            if task.cancelled() or task.exception() or not task.result():
                self.retire(lane, request)

        self.work.start(drain()).add_done_callback(done)

    def retire(self, lane, request=None):
        async def close():
            start = clock()
            status = "cancelled"
            try:
                async with asyncio.timeout(2.):
                    await lane.stack.aclose()
                status = "closed"
            except Exception:
                status = "close_failed"
            finally:
                self.emit("live_cleanup", request=request, status=status,
                          elapsed_ms=round((clock()-start)*1000))
        self.closing.start(close())

    async def close(self):
        self.closed = True
        await self.work.stop()
        self.opening.clear()
        self.profiles.clear()
        self.refreshing.clear()
        for lane in self.idle.values():
            self.retire(lane)
        self.idle.clear()
        if self.closing.tasks:
            await asyncio.wait(tuple(self.closing.tasks), timeout=.4)
        await self.closing.stop()
