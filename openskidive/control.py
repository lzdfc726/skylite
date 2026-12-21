"""Single-writer controller. All state transitions run on the asyncio thread."""
import asyncio
from dataclasses import dataclass

from .audio import Vad, PERIOD
from .apps import check_name
from .metrics import Turn, clock
from .pointing import Mark
from .search import Plan


@dataclass(frozen=True)
class NamedControl:
    """Local only. Never serialize the browser's control identity, name or address."""
    window: int
    identity: tuple
    kind: int
    name: str
    href: str
    point: tuple[int, int]
    x: int
    y: int
    bounds: tuple[int, int, int, int]


@dataclass(frozen=True)
class Action:
    name: str
    args: dict
    count: int = 1
    mark: Mark | None = None
    control: NamedControl | None = None
    # A cached suggestion must agree with the live control and its original image.
    candidate: tuple[str, object] | None = None
    search_plan: Plan | None = None
    # Local-only proof from the active desktop lookup. Never a model tool argument.
    visual: object | None = None
    # Set only by the local executor, after resolving the live keyboard target.
    input_scope: str = ""
    evidence_box: tuple | None = None


def validate(name, args, allow_click=False):
    def integer(key):
        n = args.get(key)
        return type(n) is int or (type(n) is float and n.is_integer())

    if name == "scroll" and set(args) == {"direction", "steps"}:
        if args["direction"] in ("up", "down") and integer("steps") and 1 <= args["steps"] <= 20:
            return Action(name, args, int(args["steps"]))
    if name == "navigate" and set(args) == {"key"}:
        if args["key"] in ("page_up", "page_down", "home", "end"):
            return Action(name, args)
    if name in ("move", "click") and set(args) == {"x", "y"}:
        if name == "click" and not allow_click:
            raise ValueError("click_disabled")
        if all(integer(k) and 0 <= args[k] <= 999 for k in ("x", "y")):
            return Action(name, {k: int(v) for k, v in args.items()})
    if name == "stop" and not args:
        return Action(name, args, 0)
    if name == "open_application" and set(args) == {"name"}:
        return Action(name, {"name": check_name(args["name"])})
    raise ValueError("invalid_arguments")


class Controller:
    def __init__(self, args, screen, device, log, relay=None):
        self.args = args
        self.relay = relay
        self.screen = screen
        self.device = device
        self.log = log
        self.vad = Vad(args.silence_ms, args.vad)
        self.current = None
        self.frame = None
        self.counter = 0
        self.call_id = None
        self.commands = asyncio.Queue(maxsize=1)
        self.media = asyncio.Queue(maxsize=64)
        self.done = asyncio.Event()
        self.accepting = True
        self.ready = asyncio.Event()
        self.ready.set()
        self.reference_end = None
        self.timeline = getattr(screen, "timeline", None)
        self.video_lock = asyncio.Lock()
        self.video_at = float("-inf")
        self.candidate = self.mark = None
        self.mark_error = None
        self.since = float("-inf")
        self.prepared = None

    def _discard_prepared(self):
        if self.prepared:
            _, future = self.prepared
            self.prepared = None
            if future.done():
                future.result()
            else:
                future.cancel()

    def finish(self, turn, status):
        if turn is self.current and not self.done.is_set():
            turn.status = status
            turn.finished = clock()
            self.done.set()
            self.candidate = self.mark = None
            self._discard_prepared()
            self.log.finish(turn)

    def cancel(self, reason):
        if self.current and not self.done.is_set():
            self.current.interrupted = clock()
            self.finish(self.current, reason)

    def start(self, start_at, last):
        if self.current:
            self.since = self.current.endpoint or self.current.last_voice
        self.cancel("interrupted")
        self.counter += 1
        self.call_id = None
        self.frame = None
        self.done.clear()
        t = Turn(str(self.counter), start_at, clock(), self.device.focus(), last)
        self.current = t
        self.candidate = self.mark = self.mark_error = None
        self._observe(t)
        print(f"[{t.token}] speech / previous actions stopped", flush=True)
        return t

    def _observe(self, turn):
        if not self.timeline:
            return
        self.observed_at = turn.last_voice
        found = self.timeline.resolve(turn.window, turn.start, turn.last_voice, self.since)
        # Pin the onset dwell across the VAD tail. A later stroke can supersede it.
        if found and (not self.candidate or
                      (found.kind != "point" and found.at > self.candidate.at)):
            self.candidate = found

    def _prepare(self, turn, stamp):
        # Spend the last ~120 ms of trailing silence encoding, without sending
        # anything early. Speech resuming within this utterance discards the work.
        remaining = self.args.silence_ms/1000 - (stamp-turn.last_voice)
        if (self.prepared or remaining > .12 or clock()-self.video_at+remaining < 1):
            return
        self._observe(turn)
        frame = self.screen.read()
        mark = self.candidate
        if (not mark or self.timeline.epoch != mark.epoch or frame.window != turn.window
                or not self.device.safe_video(frame)):
            return
        future = asyncio.get_running_loop().run_in_executor(None, frame.marked_jpeg, mark)
        self.prepared = mark, future

    def feed(self, frame):
        event = self.vad.push(frame)
        if not event:
            return
        kind, frames = event
        if kind == "start":
            self.start(frames[-2].end - PERIOD, frame.end)
        t = self.current
        if kind == "voice":
            self._discard_prepared()
            t.last_voice = frame.end
            if self.timeline and frame.end-self.observed_at >= .2:
                self._observe(t)
        if kind == "silence" and self.timeline and not self.done.is_set():
            self._prepare(t, frame.end)
        if kind == "end" and not self.done.is_set():
            self._observe(t)
            t.reference_end = self.reference_end
            t.endpoint = clock()
            t.status = "pending"
        if self.media.full():
            self.cancel("audio_backlog")
            raise RuntimeError("Network too slow for speech. Stopped.")
        self.media.put_nowait((t, kind, frames))

    async def send_audio(self, transport):
        while True:
            turn, kind, frames = await self.media.get()
            if kind == "start":
                await transport.start(turn.token)
            for f in frames:
                await transport.audio(f.pcm)
            if kind == "end":
                if self.timeline and turn is self.current and not self.done.is_set():
                    await self._end_scene(transport, turn)
                if turn is self.current:
                    self.frame = self.screen.sent
                turn.sent = clock()
                await transport.end(turn.token)

    async def _publish(self, transport, frame, turn=None, mark=None):
        if not self.device.safe_video(frame):
            return
        jpeg = None
        if mark and self.prepared and self.prepared[0] is mark:
            _, future = self.prepared
            self.prepared = None
            cached, reference = await future
            if clock()-reference.at <= .35 and reference.pixels.size == frame.pixels.size:
                jpeg, frame = cached, reference
        if jpeg is None and mark:
            jpeg, frame = await asyncio.to_thread(frame.marked_jpeg, mark)
        elif jpeg is None:
            jpeg = await asyncio.to_thread(frame.jpeg)
        if turn and (turn is not self.current or self.done.is_set() or
                     self.device.focus() != turn.window or frame.window != turn.window or
                     (mark and self.timeline.epoch != mark.epoch)):
            return
        await transport.video(jpeg)
        self.video_at = clock()
        self.screen.sent = frame

    async def _end_scene(self, transport, turn):
        async with self.video_lock:
            if turn is not self.current or self.done.is_set():
                return
            frame = self.screen.read()
            if not self.device.safe_video(frame):
                return
            mark = self.candidate
            if mark:
                try:
                    mark.validate(frame, self.timeline.epoch, clock())
                except ValueError as exc:
                    self.mark_error = str(exc)
                    turn.mark_kind = "expired"
                    mark = None
            # Never wait for the next video slot on the speech path.
            if clock()-self.video_at >= 1:
                await self._publish(transport, frame, turn, mark)
            if (not mark or turn is not self.current or self.done.is_set() or
                    self.device.focus() != turn.window or self.timeline.epoch != mark.epoch):
                return
            sent = self.screen.sent
            if not sent or sent.window != turn.window:
                return
            zoom = sent.inset is not None and sent.at >= turn.start
            await transport.pointer(mark.describe(turn, zoom))
            if turn is self.current and not self.done.is_set():
                self.mark = mark
                turn.mark_kind = mark.kind
                turn.mark_zoom = zoom
                turn.mark_at = mark.at
                turn.mark_frame_at = mark.shot.at

    async def video(self, transport):
        while True:
            async with self.video_lock:
                t = self.current
                # Reserve the next slot for a short utterance or its VAD tail.
                reserved = (self.timeline and t and not self.done.is_set() and
                            (t.endpoint or clock()-t.start < 2 or clock()-t.last_voice > .08))
                if not reserved and clock()-self.video_at >= 1:
                    await self._publish(transport, self.screen.read())
            await asyncio.sleep(.05 if self.timeline else 1)

    def _action(self, turn, name, args):
        if name in ("move_to_mark", "click_mark"):
            if name == "click_mark" and not self.args.allow_click:
                raise ValueError("click_disabled")
            if (not self.timeline or not self.mark or args != {"mark_id": turn.token}
                    or self.args.command != "run"):
                raise ValueError(self.mark_error or "unknown_mark")
            return Action("move" if name == "move_to_mark" else "click", {}, mark=self.mark)
        if (name in ("move", "click") and self.mark_error and
                self.candidate and self.candidate.kind != "point"):
            raise ValueError(self.mark_error)
        return validate(name, args, self.args.allow_click)

    def submit(self, call_id, name, raw):
        # Never re-label a delayed call with the most recent turn number.
        turn = self.current
        if not self.accepting or not turn or not call_id or not isinstance(raw, dict):
            return "no_active_turn"
        args = raw.copy()
        if args.pop("turn_id", None) != turn.token:
            return "stale_turn"
        if self.done.is_set() or self.call_id is not None:
            return "already_handled"
        if not turn.sent or not turn.endpoint or clock() - turn.endpoint > self.args.timeout:
            return "outside_turn"
        self.call_id = call_id
        turn.tool = clock()
        if name in ("scroll", "move", "click", "navigate", "stop", "open_application",
                    "move_to_mark", "click_mark"):
            turn.name = name
        try:
            action = self._action(turn, name, args)
            if name == "open_application" and self.args.command != "run":
                raise ValueError("app_action_disabled")
            self.device.check(action)
        except ValueError as e:
            self.finish(turn, str(e))
            return turn.status
        if self.commands.full():
            self.finish(turn, "executor_busy")
            return turn.status
        self.commands.put_nowait((turn, self.frame, action, call_id))
        return None

    async def execute(self, transport):
        while True:
            turn, frame, action, call_id = await self.commands.get()
            try:
                status = await self._perform(turn, frame, action)
            except (ValueError, OSError) as exc:
                status = str(exc) if isinstance(exc, ValueError) else "os_error"
            if turn is self.current and not self.done.is_set():
                self.finish(turn, status)
            await transport.reply(call_id, turn.name, status)

    def deadline(self, turn):
        return (turn.endpoint or turn.tool) + self.args.timeout

    async def _perform(self, turn, frame, action):
        def current():
            return self.accepting and turn is self.current and not self.done.is_set() and self.ready.is_set()

        await self.ready.wait()
        if not current():
            return "interrupted"
        # A scheduler may admit a reversible action before the VAD endpoint.
        deadline = self.deadline(turn)
        if action.name == "open_application":
            self.before_step(turn, frame, action, 0)
            return await self.device.apps.open(action.args["name"], turn, self.device.enabled,
                                               current, deadline=deadline)
        if self.relay is not None:
            await self.relay.confirm(self, turn, action)
        for index in range(action.count):
            if index:
                await asyncio.sleep(.080)
            await self.ready.wait()
            if not current():
                return "interrupted"
            if (index == 0 or action.name in ("press_key", "arrow", "navigate")) and clock() > deadline:
                raise ValueError("outside_turn")
            if action.name in ("press_key", "arrow", "navigate"):
                action = await self.prepare_key(turn, action, index)
                if not current() or clock() > deadline:
                    return "interrupted" if not current() else "outside_turn"
            self.before_step(turn, frame, action, index)
            if index == 0 and getattr(self.device, "feedback", None):
                await self.device.guide(turn, frame, action, current, deadline)
                await self.ready.wait()
                if not current():
                    return "interrupted"
                if clock() > deadline:
                    raise ValueError("outside_turn")
                self.before_step(turn, frame, action, index)
            if action.control or action.visual:
                # Hovering or a page update can replace a link after the first lookup.
                try:
                    async with asyncio.timeout(min(self.args.timeout, deadline - clock())):
                        if action.visual:
                            await asyncio.to_thread(self.device.check_visual, turn.window, action.visual)
                        else:
                            await asyncio.to_thread(self.device.check_control, turn.window, action.control)
                except TimeoutError as exc:
                    raise ValueError("label_unavailable") from exc
                await self.ready.wait()
                if not current():
                    return "interrupted"
                if clock() > deadline:
                    raise ValueError("outside_turn")
                self.before_step(turn, frame, action, index)
            if frame and index == 0:
                turn.frame_age = clock() - frame.at
            if not current():
                return "interrupted"
            self.device.step(turn, frame, action)
            if self.device.enabled and (index == 0 or action.input_scope == "board"):
                turn.step_dispatch = clock()
                turn.dispatch = turn.dispatch or turn.step_dispatch
            turn.steps += 1
            if action.input_scope == "board" and self.device.enabled and index + 1 < action.count:
                # Counted gestures also have one outstanding input and receipt at a time.
                self.before_verify(turn)
                result = await self.device.verify(turn)
                if result != "verified":
                    return result
        if action.count == 0:
            return "stopped"
        self.before_verify(turn)
        if self.device.enabled:
            return await self.device.verify(turn)
        return "preview"

    async def prepare_key(self, turn, action, index):
        return action

    def before_step(self, turn, frame, action, index):
        """Last synchronous admission check before a native event."""

    def before_verify(self, turn):
        """Notify the scheduler that the input batch has finished."""

    async def monitor(self):
        while True:
            t = self.current
            if t and not self.done.is_set() and t.endpoint and not t.tool:
                if clock() - t.endpoint > self.args.timeout:
                    self.finish(t, "no_tool_timeout")
            self.screen.read()
            if self.device.quit():
                self.accepting = False
                self.cancel("escape")
                raise Shutdown()
            await asyncio.sleep(.015)


class Shutdown(Exception):
    pass
