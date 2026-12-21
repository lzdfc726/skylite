"""Single writer for the opt-in desktop scheduler. Ingress and state transitions
run on the audio event loop. Workers only return proposals tagged at creation.
"""
import asyncio
import re
from dataclasses import dataclass, field, replace
from itertools import count, groupby

from . import switching, tasks, word, desktop_actions, calculation, drafts, dictation
from .control import Action, Controller, NamedControl, Shutdown
from .metrics import clock, turn_job
from .intent import Intent, resolve
from .speech import Voice
from .audio import InputBarrier
from .intent_plan import Plan, Step
from . import intake
from . import objectives, grounding, relay, workflow, recovery, conversation
from .tool_registry import WEB, DESKTOP_LOOKUPS, DESKTOP_TOOLS, check_proposal
from .session import AgentSession, Environment
from .session_flow import Change, CHECKS, READY, KeyCapabilities
from .shortcuts import KEY_NAMES, direct, resolve_document
from .pointing import overview
from .session_timeline import visual_change
from .routing import (PLAY, SEARCH, AmbiguousTarget, Proposal, browser_label, commands,
                      personal_label, pointer_intent, references_pointer, native_request, route, same_patch, targets)


BOARD_KEYS = frozenset(("left", "right", "up", "down"))


RELATIVE_TARGET = re.compile(
    r"^(?:这里|这儿|这个|那个|刚才|第[一二三四五六七八九十\d]|最[上下左右]|上面|下面|"
    r"here$|there$|this|that|(?:the)?(?:first|second|third|last)(?:one|item|link|paper|button|$))")


def captured_after(frame, stamp):
    # A grab straddling a click may still contain the old page.
    return (getattr(frame, "started_at", None) or frame.at) > stamp


def unchanged_control(before, after, original, current, rect):
    """Only allow full-resolution, fully visible, pixel-identical translated controls."""
    if (before.window != after.window or before.pixels.size != after.pixels.size
            or before.pixels.size != (rect["width"], rect["height"])):
        return False
    def crop(image, bounds):
        x, y = rect["left"], rect["top"]
        l, t, r, b = bounds
        if x <= l < r <= x+image.width and y <= t < b <= y+image.height:
            return image.crop((l-x, t-y, r-x, b-y))
    left = crop(before.pixels, original)
    right = crop(after.pixels, current)
    return left is not None and right is not None and left == right


@dataclass(frozen=True)
class Request:
    serial: int
    generation: int
    scene: int
    turn: str
    intent: int
    frame: object
    goal: str = ""
    history: tuple = ()
    pointer: str = ""
    viewport: tuple | None = None
    avoid: tuple = ()
    general: bool = False
    apps: tuple = ()
    sites: tuple = ()
    candidates: tuple = ()
    fallback: str = ""
    utterance: str = ""
    choices: tuple[switching.Choice, ...] = ()
    app_choices: tuple[str, ...] = ()
    environment: dict | None = None
    desktop: desktop_actions.Snapshot | None = None
    native_available: bool = False
    previous_desktop: dict | None = None
    revision: int = 0
    parent: int = 0
    ui_state: tuple | None = None
    web_goal: str = ""
    link_points: tuple = ()
    link_widths: tuple = ()
    previous_issue: str = ""
    query: str = ""
    prefix: tuple = ()
    objective: objectives.Objective | None = None
    context: tuple = ()
    key_scope: str = ""
    direction: str = ""
    work: workflow.Run | None = None
    failure: recovery.ExecutionResult | None = None
    outputs: tuple = ()
    output: recovery.Output | None = None
    result_context: dict | None = None
    research_enabled: bool = False
    previous_papers: dict | None = None
    read_only_review: bool = False
    public_query: bool = False
    conversation: bool = False
    catalog: tuple = ()
    answer_only: bool = False
    resolved: Intent | None = field(default=None, repr=False, compare=False)

    def fixed_search(self, proposal):
        """Only the exact turn-bound query can be checked without pixel coordinates."""
        return bool(self.work and self.work.count and not self.pointer and not self.fallback
                    and proposal.name == "web_search" and proposal.args == {"query": self.work.query})


@dataclass(frozen=True)
class _GPTLink(NamedControl):
    """Local identity from the numbered observation. Never a model argument."""
    page: str = field(repr=False)
    indexed: bool = False


@dataclass(frozen=True)
class Event:
    kind: str
    ticket: Request | str
    value: object


@dataclass(frozen=True)
class VoicePreview:
    request: Request
    speech_id: int
    window: int
    draft: bool
    job: asyncio.Task
    scope: tuple


class Scheduler(Controller):
    """Only synchronous methods on this object may change ownership and scene."""

    def __init__(self, args, screen, device, log, brain):
        super().__init__(args, screen, device, log)
        self.brain = brain
        self.document = getattr(args, "document", None)
        self.active_task = None
        self.emit = getattr(args, "speech_event", lambda *args: None)
        self.work = None
        self.workflow_title = ""
        self.workflow_engine = ""
        self.phase = "idle"
        self.generation = self.scene = 0
        self.serials = count(1)
        self.events = asyncio.PriorityQueue(maxsize=128)
        self.latest = self.baseline = None
        self.changed_at = self.next_prepare = 0
        self.prepare_cancellations = 0
        self.cache = self.background = self.pending = self.committed = None
        # Independent of the one-scene visual hints in self.cache.
        self.key_capabilities = None
        self.key_focus = None
        self.board_grid = None
        self.board_hint = None
        self.grid_check_ms = 0.
        self.grid_hint_hit = False
        self.key_check_ms = 0.
        self.key_reused = False
        self.board_quiet_until = 0.
        self.ocr = (grounding.Index() if getattr(args, "local_ocr", False)
                    and args.allow_click and args.command == "run" else None)
        self.workers = {}
        self.jobs = set()
        self.session = AgentSession(getattr(args, "session_policy", "active"), log)
        self.flow = self.session.flow
        self.history = self.session.history
        self.intent = 0
        self.owner = None
        self.parts = []
        self.plan = None
        self.planned = self.resolved = None
        self.planning = None
        self.final = None
        self.last_action = None
        self.waiting_frame = None
        self.task_until = None
        self.more = False
        self.action_label = ""
        self.avoid = set()
        self.repeated = 0
        self.refreshes = 0
        self.tried = set()
        self.active_goal = None
        self.spoken = ""
        self.intent_reviewed = False
        self.input_at = 0
        self.speech_id = self.parent = 0
        self.speech_view = None
        self.ui_state = self.ui_probe = None
        self.ui_next = self.ui_changed = self.ui_sampled = 0
        self.stream_speech = None
        self.stream_times = []
        self.voice_preview = None
        self.voice = Voice(self) if (args.command == "run" and getattr(args, "scheduler", False)
                                     and not args.early_move) else None

        if self.voice and self.voice.racing:
            self.ready = InputBarrier()
            self.ready.set()

    def feed(self, frame):
        if self.voice is not None:
            self.voice.feed(frame)
            if self.voice.racing:
                active = self.voice.active
                delay = self.ready.consumed(frame.end, active is not None and not active.discarded
                                            and self.stream_speech is not active)
                if delay is not None:
                    self.log.write("audio_veto", dict(first_voiced_frame_to_freeze_ms=round(delay, 1)))
            return
        super().feed(frame)

    def bind_speech(self, speech):
        self.speech_id = speech.sequence
        if self.current and self.current.feedback is None:
            self.current.feedback = speech.first_partial or clock()
        if self.current and getattr(self.args, "phase3", False):
            self.current.speech_id = speech.sequence
            speech.trace["turn"] = self.current.token
        if self.voice and self.voice.racing and speech.acoustic and self.current and not self.current.reference_end:
            self.current.reference_end = speech.acoustic
        self.speech_view = speech.view
        self.session.timeline.add("speech_bound", self.scene, speech=self.speech_id,
                                  at=speech.start, parent=self.session.timeline.last_input)

    def deadline(self, turn):
        if self.stream_speech is not None and self.stream_times and turn is self.current:
            return self.stream_times[self.intent-1] + self.args.timeout
        return self.task_until or super().deadline(turn)

    def post(self, event):
        # VAD and Esc bypass the queue entirely. Foreground results outrank prepares.
        if not self.accepting:
            return
        if self.events.full():
            self.cancel("scheduler_backlog")
            raise RuntimeError("Scheduler backlog. Stopped.")
        priority = {"executed": 0, "final": 1, "interim": 2, "model": 3, "prepare": 4}
        self.events.put_nowait((priority[event.kind], next(self.serials), event))

    def transcript(self, token, text, *, final=False):
        self.post(Event("final" if final else "interim", token, text))

    def _web_target(self, speech):
        return (speech.on_web and self.device.on_web(speech.window)
                and self.device.win.title(speech.window) == speech.window_title)

    def stream_receipt(self, speech):
        """A queued input is not a receipt. Only the executor can prove completion."""
        turn = self.current
        if (self.stream_speech is speech and turn and not self.done.is_set() and turn.steps
                and self.phase in ("board_wait", "web_wait")
                and turn.status in ("verified", "direction_unchanged")):
            return turn.status

    def settle_stream(self, speech):
        if receipt := self.stream_receipt(speech):
            self.finish(self.current, receipt)
            return True
        return False

    def stream_update(self, speech, units, *, final):
        """Append only the new suffix. Keep one serial turn across ASR revisions."""
        if not self.accepting or (speech.stream_units and self.stream_speech is not speech):
            return
        if (not speech.window or self.device.quit() or self.device.focus() != speech.window
                or (speech.on_board and not self.device.on_board(speech.window))
                or (not speech.on_board and not speech.stream_units and not self._web_target(speech))):
            self.cancel("board_context_changed" if speech.on_board else "target_changed")
            speech.stopped = True
            return
        now = clock()
        if not speech.stream_units:
            if speech.follows_board(self.stream_speech):
                # Keep the existing serial writer and outstanding key receipt.
                # Only the newest utterance may append to the direction queue.
                t = self.current
                self.final = None
            else:
                t = self.start(speech.start, speech.last)
                t.board_only = t.streaming_board = speech.on_board
            self.stream_speech = speech
            self.bind_speech(speech)
            self.voice.update_hold()
            # The last VAD frame is a snapshot, not an acoustic word boundary.
            self.log.write("stream_match", dict(turn=t.token, scope="board" if speech.on_board else "web",
                           final=final, before_endpoint=speech.endpoint is None,
                           onset_to_match_ms=round((now-speech.start)*1000, 2),
                           last_voice_to_match_ms=round((now-speech.last)*1000, 2)))
        else:
            t = self.current
        n = len(speech.stream_units)
        if units[:n] != speech.stream_units:
            self.cancel("board_revision" if speech.on_board else "web_revision")
            return
        if speech.on_board and len(self.parts)-self.intent + len(units)-n > 32:
            speech.stopped = True
            self.cancel("scheduler_backlog")
            return
        speech.stream_units = units
        for unit, run in groupby(units[n:]):
            size = len(list(run))
            if unit.startswith("scroll "):
                # Keep the executor's limit and normal pacing for counted scrolls.
                for start in range(0, size, 20):
                    self.parts.append(f"{unit} {min(20, size-start)} steps")
            else:
                self.parts.extend([unit] * size)
        self.stream_times.extend([now] * (len(self.parts) - len(self.stream_times)))
        if final:
            self.final = " ".join(self.parts)
        if self.phase not in ("listening", "board_wait", "web_wait"):
            return  # The execution receipt will advance to the next step.
        if self.intent < len(self.parts):
            self._next()
        elif final:
            self.finish(t, t.status)

    def repeats_history(self, speech, text):
        """A rephrasing of a paused, unsent step can release its existing ticket."""
        req, turn = self.committed, self.current
        if (not req or not turn or self.done.is_set() or self.owner != "local"
                or self.last_action != "browser_history" or len(self.parts) != 1
                or turn.steps or turn.dispatch is not None or turn.window != speech.window
                or req.scene != self.scene or req.generation != self.generation):
            return False
        try:
            parts = commands(text)
            return len(parts) == 1 and direct(parts[0]) == direct(req.goal)
        except ValueError:
            return False

    def _preview_scope(self):
        agents = getattr(self.brain, "agents", None)
        jobs = getattr(agents, "jobs", {})
        return (self.device.enabled, self.args.allow_click, self.document,
                getattr(self.brain, "explicit_delegation", False),
                getattr(agents, "enabled", False),
                tuple((key, j.rev, j.stage) for key, j in jobs.items()))

    def preview_voice(self, speech, text):
        from .asr_semantics import veto
        if (not hasattr(self.brain, "speculate") or speech.stream_units or speech.stopped
                or self.voice.prefix or self.voice.newer(speech) or not self.accepting):
            return
        text = text.strip(" 。！？!?")
        if speech.preview and speech.preview.request.goal != text:
            self.voice.cancel_preview(speech)
        if (speech.preview or speech.preview_count >= 3 or not 5 <= len(text) <= 400
                or tasks.SENSITIVE.search(text) or veto(text) or not text.isprintable()):
            return
        intent = speech.resolve(text)
        if getattr(self.brain, "explicit_delegation", False):
            from . import academic
            if (academic.indices(text) or academic.plan_candidate(text) or academic.amounts(text)
                    or intent.research):
                return
        draft = intent.draft
        query, prefix = intent.inquiry
        if query and getattr(self.brain, "can_manage", False):
            brief = intent.research
            if brief and brief.count:
                # The final count and any following analysis belong to one
                # intake. Do not spend a preview on a list/detail decision.
                return
        if draft:
            if draft.weekly or not self.device.enabled:
                return
            text = draft.instruction
        elif not query:
            return
        req = Request(next(self.serials), self.generation, self.scene, f"preview-{speech.sequence}",
                      0, None, goal=text, query=query, prefix=prefix, revision=self.session.timeline.revision,
                      context=self._context(speech.window))
        job = asyncio.create_task(self.brain.speculate(req, draft=bool(draft)))
        self.jobs.add(job)
        job.add_done_callback(self.jobs.discard)
        speech.preview = VoicePreview(req, speech.sequence, speech.window, bool(draft), job,
                                     self._preview_scope())
        speech.preview_count += 1
        self.log.write("voice_preview", dict(speech_id=speech.sequence, request=req.serial,
                                             stage="draft" if draft else "plan"))

    def retain_preview(self, speech, text):
        item = speech.preview
        if not item:
            return
        req = item.request
        if (item.scope != self._preview_scope() or item.speech_id != speech.sequence
                or item.window != self.device.focus()
                or text.strip(" 。！？!?") != req.goal or req.generation != self.generation
                or not self._text_current(req, item.window)
                or speech.stopped or self.voice.newer(speech)):
            self.voice.cancel_preview(speech)

    async def consume_preview(self, text, *, speech=None, draft=False, plan=None):
        item = speech.preview if speech else self.voice_preview
        if not item:
            return None
        if speech:
            speech.preview = None
        else:
            self.voice_preview = None
        req = item.request
        def current():
            return (self.accepting and item.scope == self._preview_scope()
                    and item.speech_id == (speech.sequence if speech else self.speech_id)
                    and (not speech or not (speech.stopped or self.voice.newer(speech)))
                    and item.window == self.device.focus() and item.draft == draft
                    and req.goal == text.strip(" 。！？!?") and self._text_current(req, item.window)
                    and self.generation == req.generation + (0 if speech else 1)
                    and (not plan or (not plan.research_enabled and not plan.catalog
                                      and (plan.query, plan.prefix) == (req.query, req.prefix))))

        def discard(reason):
            item.job.cancel()
            self.log.write("voice_preview_discard", dict(request=req.serial,
                                                         speech_id=item.speech_id, reason=reason))

        if not current():
            discard("scope_changed")
            return None
        # A pending speculative call may only consume a small part of this turn.
        try:
            if not item.job.done():
                await asyncio.wait((item.job,), timeout=min(.12, self.args.timeout / 10))
            if not item.job.done():
                discard("timeout")
                return None
            if item.job.cancelled():
                return None
            result = item.job.result()
        except asyncio.CancelledError:
            item.job.cancel()
            raise
        except Exception:
            discard("unavailable")
            return None
        if not current():
            discard("stale")
            return None
        if result is not None:
            self.log.write("voice_preview_used", dict(request=req.serial, speech_id=item.speech_id))
            return result
        return None

    async def voice_draft(self, instruction):
        preview = await self.consume_preview(instruction, draft=True)
        return preview if preview is not None else await self.brain.draft(instruction)

    async def voice_plan(self, req, speech=None):
        item = speech.preview if speech else self.voice_preview
        reply = await self.consume_preview(req.goal, speech=speech, plan=req)
        if reply is not None:
            # Preserve the ID originally sent to the planner. Bind the checked
            # result to the newly acquired frame, never to a speculative view.
            return replace(req, serial=item.request.serial), reply
        return req, await self.brain.plan(req)

    async def interpret(self, speech, text):
        """A speech review has no execution ticket and cannot submit a desktop action."""
        dialogue = getattr(self.brain, "explicit_delegation", False)
        if not dialogue:
            self.observe(self.screen.read())
        frame = self.latest
        if not dialogue and (not captured_after(frame, max(self.input_at, self.ui_changed)) or frame.window != speech.window
                or self.device.focus() != speech.window
                or not self.device.safe_video(frame)):
            speech.trace["review_skipped"] = "invalid_observation"
            return None
        serial = next(self.serials)
        req = Request(serial, self.generation, self.scene, f"speech-{serial}", 0, frame,
                      goal=text, fallback="unknown", revision=self.session.timeline.revision,
                      context=self._context(speech.window))
        speech.trace["review_request"] = serial
        self.log.write("fallback", dict(request=serial, reason="unknown", speech_id=speech.sequence))
        if hasattr(self.brain, "plan"):
            req = intake.scope(req, speech, self.brain, selected=bool(self.document), document=self.document)
            if req.research_enabled:
                reply = await self.brain.plan(req)
            else:
                req, reply = await self.voice_plan(req, speech)
            # A reused prefetch carries the original planner request ID.
            speech.trace["review_request"] = req.serial
            value = objectives.bind_plan(req, reply)
            if isinstance(value, (conversation.Answer, conversation.Read)):
                # This lane never creates a foreground turn or acquires a
                # desktop capability, even if a result becomes unavailable.
                if not self._dialogue_current(req, speech):
                    raise ValueError("stale_request")
                if isinstance(value, conversation.Read):
                    value = await conversation.consult(self.brain.agents, value, text, serial=req.serial)
                if not self._dialogue_current(req, speech):
                    raise ValueError("stale_request")
            elif self._retry_view(req) is None:
                raise ValueError("stale_request")
            self.log.write("goal_plan", dict(request=req.serial, kind=reply["kind"],
                           done_when=reply["done_when"], speech_id=speech.sequence))
            return value
        result = await self.brain.decide(req, None)
        if not isinstance(result, Proposal):
            raise ValueError("invalid_proposal")
        return tasks.interpreted(text, result)

    def _dialogue_current(self, req, speech):
        return (self.accepting and not self.device.quit() and self.generation == req.generation
                and self.voice.reviewing and self.voice.reviewing[0] is speech
                and speech in self.voice.pending and not speech.stopped
                and not self.voice.newer(speech))

    def retry_allowed(self, req):
        """Check the original observation again before sharing it with another provider."""
        if req.conversation and req.fallback == "unknown":
            # Only a text plan may be retried here. Any action that comes
            # back must still pass _retry_view before getting an input ticket.
            if not self.voice or not self.voice.reviewing:
                return False
            speech = self.voice.reviewing[0]
            return bool(self._dialogue_current(req, speech) and speech.window == self.device.focus()
                        and self.session.timeline.revision == req.revision
                        and not any(s.start > speech.start and not s.transient for s in self.voice.pending))
        return self._retry_view(req) is not None

    def delegation_view(self, req):
        """Only Phase 3 may refresh an unmarked pointer request for GPT.

        Keep the pending request and its original frame for the final hit test.
        The provider cannot advance the scheduler's scene or own a new input.
        """
        view = self._retry_view(req, delegate=True)
        if view is None:
            raise ValueError("stale_request")
        return view

    def _retry_view(self, req, *, delegate=False):
        if (not self.accepting or self.device.quit() or self.generation != req.generation
                or self.session.timeline.revision != req.revision):
            return None
        if req.fallback == "unknown":
            if not self.voice or not self.voice.reviewing:
                return None
            speech = self.voice.reviewing[0]
            if speech.stopped or any(s.start > speech.start and not (req.research_enabled and s.transient)
                                     for s in self.voice.pending):
                return None
        elif (self.done.is_set() or not self.pending or self.pending.serial != req.serial
              or self.current.token != req.turn or self.intent != req.intent
              or (self.voice and self.voice.pending)):
            return None
        # Do not let the provider worker advance the scene or reschedule the step.
        frame = self.screen.read()
        change = self._scene_changed(frame, overview(frame.pixels))
        if req.outputs:
            current = (self._text_current(req, frame.window)
                       and self._outputs(req.failure.arguments.get("query", "")) == req.outputs)
        elif self.flow.active and req.fallback == "unknown":
            # Only text is sent for intent review. A local repaint cannot
            # retarget it. Preserve focus, tab, input and hard scene checks.
            current = self._text_current(req, frame.window) and (
                bool(req.query) or self.flow.compatible(req, self.scene) and change in ("", "local"))
        elif delegate and self.flow.active and self._dependency(req) == "point":
            current = (self._owned(req) and self.ready.is_set()
                       and self._same_context(req, frame.window) and self.flow.compatible(req, self.scene)
                       and change in ("", "local") and frame.at >= req.frame.at)
            if current and (self.scene != req.scene or change):
                if RELATIVE_TARGET.match(pointer_intent(req.goal)[1]):
                    return None
                req = replace(req, frame=frame, scene=self.scene)
        else:
            current = self.scene == req.scene and not change
        if (self.device.focus() == frame.window == req.frame.window
                and captured_after(frame, max(self.input_at, self.ui_changed))
                and self.device.safe_video(frame) and current):
            return req
        return None

    def submit(self, call_id, name, raw):
        # A legacy tool callback has no request/scene binding.
        return "missing_scheduler_ticket"

    def _abort(self, kind):
        if job := self.workers.get(kind):
            job.cancel()
        if kind == "prepare":
            if self.background:
                self.prepare_cancellations = min(4, self.prepare_cancellations + 1)
                if self.prepare_cancellations >= 2:
                    self.next_prepare = max(self.next_prepare, clock()+.5*2**(self.prepare_cancellations-1))
                self.session.timeline.add("prediction_invalidated", self.scene, action=self.background.serial)
            self.background = None
        else:
            self.pending = None

    def _prepare(self, turn, stamp):
        # No continuous Gemini video stream in this mode. Encode a snapshot on demand.
        pass

    def start(self, start_at, last):
        turn = super().start(start_at, last)
        if getattr(self.device, "feedback", None):
            self.device.feedback(None)
        self.generation += 1
        self.flow.start(turn.token)
        self.recovery = recovery.Recovery()
        self.key_capabilities = None
        self.board_grid = None
        self.parent = self.speech_id = 0
        self.speech_view = self.session.timeline.anchor(start_at, turn.window)
        self.phase = "listening"
        self.intent = 0
        self.parts = []
        self.plan = None
        self.resolved = self.planned = self.session.objective = None
        self.final = self.owner = self.committed = self.waiting_frame = None
        self.task_until = None
        self.last_action = None
        self.more = False
        self.action_label = ""
        self.avoid.clear()
        self.repeated = 0
        self.refreshes = 0
        self.tried.clear()
        self.active_goal = None
        self.spoken = ""
        self.intent_reviewed = False
        return turn

    def _progress(self, stage, reason=""):
        update = self.work.progress(stage, reason)
        intake = getattr(self.brain, "needs_intake", None)
        update["provider"] = "gemini" if intake and intake(self.work) else "gpt"
        self.emit("task_progress", update)
        self.log.write("task_progress", dict(turn=self.current.token, stage=stage, reason=reason,
                       completed=update["completed"], total=update["total"], revisions=self.work.retries))

    def finish(self, turn, status):
        if turn is not self.current or self.done.is_set():
            return
        # Early validation/cancellation can finish a turn without an executor
        # receipt. Record that failure once, without resubmitting a terminal turn.
        if (getattr(self.args, "phase3", False) and status != self.recovery.reported
                and status not in (*READY, "goal_reached", "context_submitted", "preview",
                                   "copy_saved", "direction_unchanged")):
            result = recovery.ExecutionResult(self.last_action or "resolve_intent", status, turn.window,
                                              inputs=turn.steps, dispatched=bool(turn.dispatch))
            recovery.report(self.log, result, stage="termination", turn=turn.token,
                            speech_id=self.speech_id, reason="turn_ended",
                            route="verify" if result.kind == "uncertain" else "stop")
        if self.voice_preview:
            self.voice_preview.job.cancel()
            self.voice_preview = None
        if self.planning is not None:
            self.planning.cancel()
            self.planning = None
        self._abort("model")
        if self.active_task:
            self.active_task.cancel()
        self.phase = "interrupted" if turn.interrupted else "idle"
        if turn.interrupted:
            self.generation += 1
            self.session.timeline.add("interrupted", self.scene, speech=self.speech_id)
        if self.committed:
            # An interrupted OS call may have reached the device. Never retry it blindly.
            result = status
            if turn.steps > self.steps_before:
                result = "interrupted_after_dispatch"
            elif self.active_task and self.device.enabled:
                # A cancelled native worker can still return after the turn closes.
                result = "dispatch_uncertain"
            self._record(result)
        self.committed = None
        if self.work:
            stage = ("interrupted" if turn.interrupted else
                     "complete" if status == "goal_reached" else "blocked")
            if stage == "blocked" and self.work.notes:
                self.emit("answer", "未完成任务，已核实的摘录\n" + "\n".join(
                    f"[{i}] {title} — {quote}" for i, (title, quote) in enumerate(self.work.notes, 1)))
            self._progress(stage, "" if stage == "complete" else status)
            self.work = None
            self.workflow_title = self.workflow_engine = ""
        self.key_capabilities = None
        self.speech_view = None
        if not self.commands.empty():
            self.commands.get_nowait()
        self.resolved = None
        self.parts.clear()
        self.final = None
        if self.stream_speech is not None:
            self.stream_speech = None
            self.stream_times.clear()
            self.voice.update_hold()
        self.flow.finish(status)
        super().finish(turn, status)

    def _record(self, status):
        req = self.committed
        if req.key_scope == "board":
            # Reuse a rectangle only. Neither a sample, a focus binding nor
            # permission to send another key can survive the current turn.
            self.board_hint = None
            if (self.last_action == "press_key" and status == "verified" and self.board_grid
                    and req.context and req.viewport and self.flow.context_scene <= req.scene):
                self.board_hint = (req.context, req.viewport, self.board_grid)
        self.flow.result(req, status, max(0, self.current.steps - self.steps_before) if self.device.enabled else 0)
        if req.desktop:
            self.session.record_desktop(req.turn, self.action_label, status)
        if self.last_action in ("switch_window", "switch_tab", "browser_history", "click", "open_application", "calculate"):
            self.session.page = None
        if (self.stream_speech is not None and self.stream_speech.on_web
                and self.current.step_dispatch and self.current.step_dispatch >= self.decision_at):
            received = self.stream_times[req.intent-1]
            self.log.write("web_step", dict(turn=req.turn, index=req.intent, action=self.last_action,
                           transcript_to_dispatch_ms=round((self.current.step_dispatch-received)*1000, 2)))
        # Desktop tasks (tabs, history, applications) bypass before_verify.
        if (self.device.enabled and self.current.steps > self.steps_before
                and self.input_at <= self.decision_at):
            self._after_input()
        self.session.timeline.add("action_result", self.scene, action=req.serial, parent=req.parent,
                                  speech=self.speech_id, status=status)
        # Only in memory. Give the next decision the real outcome, including
        # actions fulfilled locally that the model never proposed.
        goal = "[text input]" if self.last_action in ("type_text", "set_value", "calculate") else req.goal
        self.history.append((req.turn, req.intent, req.scene, goal, self.action_label, status))
        if self.work:
            self.work = self.work.receipt(self.last_action, status, self.workflow_title)
            self._progress("running")
        objective = self.session.objective
        if objective and objective.turn == req.turn:
            self.session.objective = objective.record(self.last_action, status, req.serial)
        self.log.write("decision", dict(turn=req.turn, intent=req.intent, scene=req.scene,
                                        speech_id=self.speech_id, parent_request=req.parent,
                                        input_revision=req.revision, result_revision=self.session.timeline.revision,
                                        generation=req.generation, owner=self.owner,
                                        request=req.serial, action=self.last_action, status=status,
                                        execute=bool(self.device.enabled),
                                        input_count=max(0, self.current.steps-self.steps_before) if self.device.enabled else 0,
                                        **(dict(app_route=self.current.app_route, **self.current.app_info)
                                           if self.last_action == "open_application" and getattr(self.args, "phase3", False)
                                           else {}),
                                        decision_ms=self.decision_ms,
                                        **({"operation": self.action_label.split()[-1],
                                            "backend": "win32" if req.desktop.intent.window else "uia"}
                                           if req.desktop else {}),
                                        **(self.click_info if self.last_action == "click" else {}),
                                        decision_to_result_ms=round((clock()-self.decision_at)*1000, 3)))

    def _scene_changed(self, frame, thumb):
        """Return the change reason without mutating state during a model retry."""
        if (self.latest is None or self.latest.window != frame.window
                or self.latest.pixels.size != frame.pixels.size):
            return "window"
        # Feed both policies the same observation. Legacy treats local and
        # global changes identically, including those above the old 3% limit.
        return visual_change(self.baseline, thumb, localized=True)

    def _context(self, window):
        # Local identity only. Never log window titles, URLs or document paths.
        title = getattr(getattr(self.device, "win", None), "title", None)
        try:
            tab = self.ui_state[4] if self.ui_state and len(self.ui_state) > 4 else None
            return window, hash(title(window)) if title and window else None, hash(str(self.document)), tab
        except (ValueError, OSError):
            return ()

    def _same_context(self, req, window):
        old, new = req.context, self._context(window)
        if not old or not new or old[0] != new[0] or old[2] != new[2]:
            return False
        if old[3] and old[3] != new[3]:
            return False
        # A same-tab navigation may update its title. Only a read-only
        # verification can follow that transition without a new action.
        return old[1] == new[1] or bool(old[3] and req.fallback in CHECKS)

    def _text_current(self, req, window):
        return (req.revision == self.session.timeline.revision
                and self.flow.compatible(req, self.scene, text=True)
                and (not self.flow.active or self._same_context(req, window)))

    def _owned(self, req):
        return (self.accepting and not self.done.is_set() and self.current is not None
                and self.current.token == req.turn and self.generation == req.generation
                and self.intent == req.intent and req.revision == self.session.timeline.revision
                and req.parent == self.parent)

    def _dependency(self, req):
        if req.outputs:
            return "session_output"
        if req.fallback in CHECKS:
            if (req.fallback == "goal_evidence" and req.objective
                    and req.objective.done_when == "detail" and callable(getattr(self.device, "confirm_detail", None))):
                return "live_evidence"
            return "verification"
        if req.fallback or req.choices or req.app_choices or req.desktop or req.pointer:
            return "bound"
        if req.general:
            return "goal"
        if PLAY.fullmatch(req.goal):
            return "board"
        if SEARCH.fullmatch(req.goal):
            return "search"
        if self.owner == "browser":
            return "named"
        if pointer_intent(req.goal)[0] in ("move", "click"):
            return "point"
        return "bound"

    def _defer(self, req, kind, control=None):
        # Re-observation owns the original step, never a new command. A prior
        # input can only lead to a verifier, not a second actor request.
        if (not self._owned(req) or self.committed or self.flow.checking and kind != "verify"
                or not self.flow.defer(req, kind, control)):
            self.finish(self.current, "unverified_step" if kind == "verify" else "scene_unstable")
            return
        self._abort("model")
        self.phase = "verifying"
        self.waiting_frame = None
        self.emit("action", "Rechecking result" if kind == "verify" else "Refreshing the view")
        if refresh := getattr(self.screen, "request_frame", None):
            refresh()

    def _resume_observation(self, frame, now):
        item = self.flow.refresh
        req = item.request
        t = self.current
        if not self._owned(req) or self.device.focus() != t.window or frame.window != t.window:
            self.finish(t, "lost_focus")
            return
        if not self._same_context(req, t.window):
            self.finish(t, "target_changed")
            return
        if not self.ready.is_set():
            return
        if not captured_after(frame, max(item.since, self.input_at, self.ui_changed)):
            if item.kind == "verify" and now - item.since >= .55:
                self.finish(t, "unverified_step")
            return
        if not self.flow.take(now, self.changed_at):
            return
        if not self.device.safe_video(frame):
            self.finish(t, "unsafe_frame")
            return
        try:
            fresh = self._snapshot(req.goal, general=req.general)
            if item.kind == "verify":
                if req.fallback not in CHECKS:
                    raise ValueError("unverified_step")
                fresh = replace(fresh, fallback=req.fallback, objective=req.objective, candidates=())
                self.phase = "verifying"
            else:
                self._check_reference(req.goal)
                if req.viewport and fresh.viewport != req.viewport:
                    raise ValueError("target_changed")
                self.phase = "deciding"
            self.pending = fresh
            self.session.timeline.add("observation_rebound", self.scene, speech=self.speech_id,
                                      action=fresh.serial, parent=req.serial, status=item.kind)
            if item.kind == "locate":
                self._launch("model", fresh, item.control.name, expected=item.control)
            else:
                self._launch("model", fresh)
        except ValueError as exc:
            self.finish(t, str(exc))

    def _changed(self, reason, at):
        self.scene += 1
        if reason in ("window", "uia"):
            self.board_quiet_until = 0.
            self.board_hint = None
        self.changed_at = clock()
        self.flow.observed(self.scene, reason)
        self.session.timeline.add("scene_changed", self.scene, at=at, status=reason,
                                  parent=self.session.timeline.last_input)
        # Background predictions never authorize a foreground operation. A
        # newly opened menu may introduce a second matching control.
        prediction = self.background or (self.cache[0] if self.cache else None)
        self.cache = None
        self._abort("prepare")
        req = self.pending
        if not req:
            if prediction:
                self.flow.route(prediction, Change(reason, "background", reason != "window",
                                reason not in ("window", "uia"), True, False, self.intent, 0))
            if self.flow.refresh and reason in ("window", "uia"):
                item = self.flow.refresh
                if reason == "window" or item.kind != "verify" or not self._same_context(item.request, self.latest.window):
                    self.finish(self.current, "target_changed")
            return
        dependency = self._dependency(req)
        # A text-only selection is bound to the task revision, not a pixel.
        if (dependency == "session_output" and reason not in ("window", "uia")
                and self._owned(req) and self._text_current(req, self.latest.window)):
            return
        retryable = (not req.fallback and not req.choices and not req.app_choices and not req.desktop
                     and bool(req.general or PLAY.fullmatch(req.goal) or SEARCH.fullmatch(req.goal)))
        same_window = self.latest.window == req.frame.window
        same_context = (self._same_context(req, self.latest.window) and reason != "window"
                        and (reason != "uia" or dependency in ("verification", "live_evidence")))
        change = Change(reason, dependency, same_window, same_context, self._owned(req),
                        retryable, self.intent, self.flow.attempts if self.flow.active else self.refreshes)
        decision = self.flow.route(req, change)
        if decision == "insert":
            # Compatibility path for comparison and rollback.
            self._abort("model")
            self.refreshes += 1
            self.phase = "verifying"
            self.waiting_frame = clock() + .2
            self.parts.insert(self.intent, req.goal)
        elif decision in ("observe", "verify"):
            self._defer(req, decision)
        elif decision != "recheck":
            self.finish(self.current, "stale_scene")

    def observe(self, frame):
        if self.latest is not None and frame.at <= self.latest.at:
            return
        thumb = overview(frame.pixels)
        reason = self._scene_changed(frame, thumb)
        if reason == "window":
            self.ui_state = None
            self.ui_next = self.ui_changed = self.ui_sampled = 0
        self.latest = frame
        if reason:
            self.baseline = thumb
            self._changed(reason, frame.at)
        if captured_after(frame, max(self.input_at, self.ui_changed)):
            self.session.timeline.remember(frame, self.scene, thumb)

    def _poll_ui(self, frame, now):
        """One off-loop UIA read at a time. Discard samples crossing an input or repaint."""
        read = getattr(self.device, "read_ui_state", None)
        if not read or self.ui_probe or now < self.ui_next or not frame.window:
            return
        window, scene, revision = frame.window, self.scene, self.session.timeline.revision

        async def sample():
            try:
                state = await asyncio.to_thread(read, window)
            except Exception:
                # UIA may disappear when a tab closes. No new evidence of success.
                return
            finally:
                self.ui_probe = None
            if (state is None or scene != self.scene or revision != self.session.timeline.revision
                    or self.device.focus() != window):
                return
            previous, self.ui_state = self.ui_state, state
            self.ui_sampled = now
            if previous is not None and state != previous:
                self.ui_changed = clock()
                # Both samples must independently attest to the same game
                # document. Other actions still see a hard UIA boundary.
                inside_board = (self.flow.active and (self.key_capabilities is not None or
                                (self.committed is not None and self.committed.key_scope == "board"))
                                and len(previous) == len(state) == 6 and state[5]
                                and previous[0] == state[0] and previous[5] == state[5]
                                and (previous[4] is None or previous[4] == state[4])
                                and (not self.key_capabilities or self.key_capabilities.identity == state[5]))
                self._changed("board_focus" if inside_board else "uia", self.ui_changed)
                if refresh := getattr(self.screen, "request_frame", None):
                    refresh()

        self.ui_next = now + .25
        self.ui_probe = asyncio.create_task(sample())
        self.jobs.add(self.ui_probe)
        self.ui_probe.add_done_callback(self.jobs.discard)

    def _snapshot(self, goal="", *, general=False):
        t = self.current if goal else None
        pointer = ""
        if t and self.mark:
            pointer = self.mark.describe(t, False)
        viewport = None
        if t and not general and PLAY.fullmatch(goal):
            viewport = self.device.game_region(t.window)
        apps = sites = candidates = ()
        if general:
            catalog = getattr(getattr(self.device, "apps", None), "catalog", None)
            apps, sites = tasks.options(goal, catalog)
            if self.args.allow_click and self.cache and self.cache[0].scene == self.scene:
                # The model selects a stable candidate by index, never by a fuzzy match.
                base, points = self.cache
                candidates = tuple(p for p in points if same_patch(base.frame, self.latest, vars(p)))
        objective = self.session.objective if general and t else None
        history = tuple(row for row in self.history if not objective or row[0] == t.token)
        return Request(next(self.serials), self.generation, self.scene, t.token if t else "",
                       self.intent if t else 0, self.latest, goal,
                       history if t else (), pointer, viewport, tuple(sorted(self.avoid)),
                       general, apps, sites, candidates, utterance=(self.spoken or self.final or goal) if t else "",
                       web_goal=self.plan.web_goal if general and self.plan else "",
                       objective=objective,
                       previous_desktop=self.session.last_desktop if t else None,
                       revision=self.session.timeline.revision, parent=self.parent if t else 0,
                       ui_state=self.ui_state if self.ui_sampled >= self.input_at else None,
                       context=self._context(self.latest.window) if self.latest else (),
                       work=self.work if general else None,
                       resolved=self.resolved if t and self.resolved and goal == self.resolved.text else None)

    def _outputs(self, query):
        agents = getattr(self.brain, "agents", None)
        return recovery.requested_outputs(query, agents.documents() if agents else ())

    def follow_export(self, agents, task, window, speech_id):
        """Only the foreground scheduler may consume the exact future document."""
        job = agents.jobs[task]
        rev, finished = job.rev, job.finished
        generation, epoch = self.generation, self.voice.command_epoch
        revision = self.session.timeline.revision

        def report(status):
            self.log.write("document_continuation", dict(task=task, revision=rev,
                           speech_id=speech_id, status=status))
            if agents.jobs.get(task) is job and job.rev == rev and job.stage == "complete":
                job.opening = status
                self.emit("agent_task", job.snapshot())
            if status == "opening":
                self.emit("agent_notice", f"任务 #{task} 已保存，正在打开新文档")
            elif status == "deferred":
                self.emit("agent_notice", f"任务 #{task} 已保存。前台已改变，可在右栏打开 Word。")
            elif status == "failed":
                self.emit("agent_notice", f"任务 #{task} 已保存，但未确认打开。可在右栏查看 Word。")
            elif status == "opened":
                self.emit("agent_notice", f"任务 #{task} 的新文档已打开")

        async def resume():
            await finished.wait()
            if job.rev != rev or job.stage != "complete" or not job.output:
                report("source_unavailable")
                return
            output = job.output
            if (not self.accepting or self.device.quit() or self.generation != generation
                    or epoch != self.voice.command_epoch or self.voice.pending or not self.ready.is_set()
                    or self.session.timeline.revision != revision or self.device.focus() != window
                    or self.current and not self.done.is_set() or self.committed
                    or not any(o is output for o in self._outputs(""))):
                report("deferred")
                return
            self.observe(self.screen.read())
            if self.latest.window != window or not self.device.safe_video(self.latest):
                report("deferred")
                return
            # This local shortcut supplies only the operation. The ID is
            # already pinned, and checked again at the actual dispatch.
            goal = "打开最新文档"
            now = clock()
            turn = self.start(now, now)
            turn.endpoint = turn.sent = now
            turn.speech_id = speech_id
            self.parts, self.decision_at = [goal], now
            self.speech_id, self.owner, self.intent = speech_id, "local", 1
            self.final = self.spoken = goal
            report("opening" if self.device.enabled else "preview")
            bound = replace(self._snapshot(goal), output=output)
            self._admit(bound, Proposal(*direct(goal)))
            if self.device.enabled:
                await self.done.wait()
                report("opened" if turn.status == "document_ready" else "failed")

        watcher = asyncio.create_task(resume())
        self.jobs.add(watcher)
        def ended(done):
            self.jobs.discard(done)
            if not done.cancelled() and (exc := done.exception()):
                self.log.write("document_continuation", dict(task=task, revision=rev,
                               speech_id=speech_id, status="failed", error=type(exc).__name__))
                self.emit("agent_notice", f"任务 #{task} 已保存，打开失败，可从右栏打开 Word。")
        watcher.add_done_callback(ended)

    def _document_binding(self, req, args):
        """Bind an open command without changing the selected editing target."""
        scope = args.get("reference") or ("named" if args["query"] else
                                          "latest" if args["prefer_latest"] else "plain")
        outputs = self._outputs(args["query"])
        ref = req.output
        source = "review" if ref else "local"
        if not ref and not req.failure and not args["query"]:
            # A selected file wins for 'current' and unqualified open. 'This'
            # can refer to an export even if the picker still holds an older file.
            selected = self.document and (scope in ("plain", "current", "selected")
                                          or scope == "this" and not outputs)
            if selected:
                source = "selected"
                ref = next((o for o in outputs if o.path == self.document), None)
            elif scope == "selected":
                source = "selection_required"
            elif outputs:
                if scope != "latest" and len(outputs) > 1:
                    source = "needs_review"
                else:
                    ref, source = outputs[0], "session"
        self.log.write("document_binding", dict(turn=req.turn, request=req.serial, reference=scope,
                       selected=bool(self.document), candidates=len(outputs) if scope != "selected" else 0,
                       source=source, output_id=ref.key if ref else None))
        if source == "needs_review":
            raise ValueError("choose_document")
        return ref

    def _recover(self, key, result, *, stage="execution"):
        """One policy boundary for every failed foreground receipt."""
        t = self.current
        result = replace(result, stage=stage)
        self.recovery.reported = result.error
        route = self.recovery.route(
            result, key, local=self.owner == "local",
            guarded=bool(self.plan or self.stream_speech or self.last_action == "calculate"
                         or tasks.SENSITIVE.search(key.utterance or key.goal)),
            current=(self._owned(key) and self.device.focus() == t.window and self.ready.is_set()
                     and (not key.context or self._same_context(key, t.window))
                     and not self.device.quit() and not (self.voice and self.voice.pending)
                     and clock() < self.deadline(t)),
            enabled=getattr(self.args, "phase3", False))
        outputs = ()
        if route == "select":
            outputs = self._outputs(result.arguments.get("query", ""))
            if not outputs or not callable(getattr(self.brain, "recover", None)):
                route = "no_candidate"
        source = ()
        bound_count = 0
        job_id = None
        if route == "context":
            # A rejected page is not permission to browse elsewhere. Preserve
            # the original utterance and rebind only an eligible session result.
            from .agent_jobs import session_command
            agents = getattr(self.brain, "agents", None)
            text = key.utterance or key.goal
            cmd = None
            if agents and agents.jobs and not t.steps and not t.dispatch and not self.committed:
                cmd = session_command(text, local_document=bool(getattr(self, "document", None))
                                      or getattr(self.device, "is_word", lambda _: False)(t.window),
                                      research_page=getattr(self.device, "research_page", lambda _: False)(t.window))
            if cmd and cmd[0] in ("refine_result", "export_summary", "resolve_result", "paper_collection"):
                job_id = agents.command(cmd, text, failure=result)
                if job_id:
                    source = agents.jobs[job_id].source
                    bound_count = len(agents.jobs[job_id].parents) or int(bool(source))
            if not bound_count:
                route = "no_candidate"
        recovery.report(self.log, result, stage=stage, turn=key.turn, request=key.serial,
                        speech_id=self.speech_id, task=job_id,
                        reason=self.recovery.reason if route != "no_candidate" else "no_eligible_target",
                        route=route, candidates=len(outputs) or bound_count, source=source)
        if route == "context":
            self.finish(t, "context_submitted")
            return True
        if route == "refresh":
            if not self._same_context(key, t.window) or key.pointer or not self.parts:
                return False
            self.phase = "verifying"
            self.waiting_frame = clock()
            self.parts.insert(self.intent, key.goal)
            self.mark = self.candidate = None
            return True
        if route not in ("select", "replan"):
            # Uncertain inputs continue to the existing read-only verifiers
            # below. No retry or model actor owns those actions.
            return False
        self._fallback(key, result.error, failure=result, outputs=outputs)
        return True

    def _fallback(self, previous, reason, candidates=(), *, failure=None, outputs=()):
        """Only for failures before input, or a read-only check after an input."""
        t = self.current
        self.observe(self.screen.read())
        if self.device.focus() != t.window or self.latest.window != t.window:
            self.finish(t, "lost_focus")
            return
        if not self.device.safe_video(self.latest):
            self.finish(t, "unsafe_frame")
            return
        checking = reason == "verify_only"
        if checking:
            self.flow.verify(previous)
        needs_frame = checking and not captured_after(self.latest, max(previous.frame.at, self.input_at))
        if needs_frame and not self.flow.active:
            self.finish(t, "unverified_step")
            return
        general = failure is not None and not outputs
        if general and not getattr(self.args, "phase3", False):
            self.active_goal = previous.goal
        self.owner = "model"
        self.phase = "verifying" if checking else "deciding"
        if failure is None or not getattr(self.args, "phase3", False):
            self.task_until = self.task_until or (t.endpoint or clock()) + 90
        self.pending = replace(self._snapshot(previous.goal, general=general), fallback=reason,
                               failure=failure, outputs=outputs)
        if checking and hasattr(self.brain, "verify_objective"):
            target = previous.objective or objectives.Objective.begin(
                t.token, self.spoken or previous.goal, previous.goal, None)
            self.pending = replace(self.pending, fallback="goal_evidence", objective=target)
        if candidates:
            if any(not same_patch(previous.frame, self.latest, vars(p)) for p in candidates):
                self.finish(t, "target_changed")
                return
            self.pending = replace(self.pending, candidates=candidates)
        self.log.write("fallback", dict(turn=t.token, request=self.pending.serial, reason=reason,
                                        speech_id=self.speech_id, previous_request=previous.serial))
        if needs_frame:
            self._defer(self.pending, "verify")
            return
        if failure is not None:
            self.emit("action", "正在核对本轮生成的文档" if outputs else "正在重新判断操作目标")
        else:
            self.emit("action", "Checking the result" if checking else "Checking the screen")
        self._launch("model", self.pending)

    def _lookup(self, req, spec):
        self.phase = "deciding"
        self.emit("action", "Finding open tabs and windows")
        self.pending = replace(req, serial=next(self.serials), fallback="switch_lookup", candidates=())
        self._launch("model", self.pending, lookup=spec)

    def _complete_goal(self, req, confirmed, reason):
        self.log.write("goal_verification", dict(
            turn=req.turn, request=req.serial, scene=req.scene, revision=req.revision,
            confirmed=confirmed, reason=reason))
        if not confirmed:
            self.finish(self.current, "unverified_step")
            return
        self.active_goal = self.session.objective = None
        if self.intent < len(self.parts):
            self.phase = "verifying"
            self.waiting_frame = clock()
        else:
            self.finish(self.current, "goal_reached")

    def _claim(self, req):
        # A model's "done" is a request to check, never an execution receipt.
        objective = req.objective
        if not objective or objective != self.session.objective or objective.turn != req.turn:
            raise ValueError("stale_request")
        verifier = hasattr(self.brain, "verify_objective")
        if not objective.can_claim() and (objective.receipts or not verifier):
            self._complete_goal(req, False, "no_matching_receipt")
            return
        if not verifier:
            self._complete_goal(req, True, "local_receipt")
            return
        self.phase = "verifying"
        self.emit("action", "Verifying the requested outcome")
        self.pending = replace(self._snapshot(req.goal, general=req.general),
                               fallback="goal_evidence", objective=objective, candidates=(), link_points=())
        self._launch("model", self.pending)

    def _found(self, req, choices):
        if isinstance(choices, str):
            if (getattr(self.args, "phase3", False) and req.failure is None
                    and self._recover(replace(req, fallback=""),
                                      recovery.ExecutionResult("switch_target", choices, req.frame.window))):
                return
            self.finish(self.current, choices)
            return
        try:
            self._check(req)
        except ValueError as exc:
            self.finish(self.current, str(exc))
            return
        bound = replace(req, serial=next(self.serials), fallback="", choices=choices)
        if len(choices) == 1 and self.owner == "local":
            self._admit(bound, Proposal(choices[0].action, {"index": 0}))
        elif len(choices) > 1 and len({(c.action, c.label) for c in choices}) == 1:
            self.finish(self.current, "ambiguous_switch")
        else:
            self.owner = "model"
            self.pending = bound
            self.emit("action", "Checking matching titles")
            self._launch("model", bound)

    async def _environment(self, window):
        observe = getattr(self.device, "environment", None)
        if observe:
            try:
                async with asyncio.timeout(.7):
                    return await asyncio.to_thread(observe, window)
            except TimeoutError:
                raise ValueError("search_context_lost") from None
        return Environment(window)

    def _native_lookup(self, req, intent):
        if not intent.window and not self.args.allow_click and intent.operation != "set_value":
            raise ValueError("click_disabled")
        self.phase = "deciding"
        self.emit("action", "Checking open windows" if intent.window else "Checking native controls")
        self.pending = replace(req, serial=next(self.serials), fallback="desktop_lookup", candidates=())
        self._launch("model", self.pending, native=intent)

    def _native_found(self, req, result):
        try:
            self._check(req)
            if not isinstance(result, desktop_actions.Snapshot):
                raise ValueError(result if isinstance(result, str) else "desktop_unavailable")
            if result.source != req.frame.window or result.serial != req.serial:
                raise ValueError("target_changed")
            bound = replace(req, desktop=result, fallback="", serial=next(self.serials))
            choice = result.local()
            if choice:
                self.owner = "local"
                self._admit(bound, Proposal(*choice))
                return
            self.owner = "model"
            self.pending = bound
            self.emit("action", "Choosing a verified desktop target")
            self._launch("model", bound)
        except ValueError as exc:
            self.finish(self.current, str(exc))

    async def _locate_native(self, req, native):
        snapshot = await asyncio.to_thread(self.device.desktop_snapshot,
                                           req.frame.window, req.serial, native)
        if (not self.ocr or not isinstance(snapshot, desktop_actions.Snapshot)
                or snapshot.targets or native.operation != "invoke_element" or req.general
                or not captured_after(req.frame, max(self.input_at, self.ui_changed))
                or snapshot.source != req.frame.window or snapshot.serial != req.serial
                or not grounding.allowed(req.goal, native.query)):
            return snapshot
        self._check(req)
        window = req.frame.window
        if self.device.is_web_window(window):
            return snapshot
        hints = None
        if self.cache:
            base, points = self.cache
            if (base.scene == req.scene and base.revision == req.revision
                    and base.frame.window == window and captured_after(base.frame, self.input_at)):
                hints = base.frame, points
        self.emit("action", "Locating visible text  ·  Local OCR")
        start = clock()
        try:
            result, mode = await self.ocr.lookup(
                req.frame, self.device.region(window), req.revision, native.query,
                self.device.win.title(window), hints)
        except ValueError as exc:
            self.log.write("visual_lookup", dict(request=req.serial, status=str(exc),
                           elapsed_ms=round((clock()-start)*1000)))
            raise
        self.log.write("visual_lookup", dict(request=req.serial, status="matched", scan_mode=mode,
                       source=result.source, confidence=round(result.score, 3),
                       elapsed_ms=round((clock()-start)*1000)))
        return result

    def _launch(self, kind, req, label=None, *, lookup=None, native=None, expected=None):
        if self.flow.active and kind == "model" and self.background and not (self.ocr and native):
            self._abort("prepare")

        async def predict():
            try:
                async with asyncio.timeout(max(self.args.timeout, 22) if req.work else self.args.timeout):
                    if kind == "prepare":
                        value = targets(await self.brain.prepare(req))
                    elif (req.failure is not None and not (lookup or native or req.choices or req.app_choices)
                          and callable(getattr(self.brain, "recover", None))):
                        async with asyncio.timeout(max(0., self.deadline(self.current)-clock())):
                            value = await self.brain.recover(req, mark)
                    elif req.fallback == "goal_evidence":
                        value = False
                        # Do not pay for a semantic verdict on a blank or stale frame.
                        extrema = req.frame.pixels.convert("L").getextrema()
                        if extrema[1] > extrema[0] and captured_after(req.frame, self.input_at):
                            objective = req.objective
                            if objective.scope != "desktop":
                                state = await self._environment(req.frame.window)
                                if (not state.browser or not state.summary()["domain"] or
                                        objective.host and state.summary()["domain"] != objective.host):
                                    raise ValueError("target_changed")
                            reply = await self.brain.verify_objective(req)
                            value = objectives.verdict(req, reply)
                            confirm = getattr(self.device, "confirm_detail", None)
                            if value and objective.done_when == "detail" and confirm:
                                # Re-read native evidence after the model returns. A
                                # small animated region need not cancel this read.
                                if self.flow.active and objective.scope != "desktop":
                                    current_state = await self._environment(req.frame.window)
                                    if (not current_state.browser or not current_state.address
                                            or current_state.address != state.address):
                                        raise ValueError("target_changed")
                                async with asyncio.timeout(1.3):
                                    value = await asyncio.to_thread(confirm, req.frame.window, reply["evidence"])
                    elif native:
                        try:
                            value = await self._locate_native(req, native)
                        except ValueError as exc:
                            value = str(exc) if str(exc).isidentifier() else "desktop_unavailable"
                    elif lookup:
                        try:
                            value = await asyncio.to_thread(switching.find, self.device, req.frame.window, **lookup)
                        except ValueError as exc:
                            value = str(exc) if str(exc) in (
                                "switch_missing", "tab_unavailable", "lost_focus", "ambiguous_switch",
                                "invalid_arguments") else "window_unavailable"
                    elif label:
                        try:
                            value = await asyncio.to_thread(
                                self.device.locate_label, req.frame.window, label,
                                navigation=bool(personal_label(req.goal)))
                            if expected is not None and (not isinstance(value, NamedControl) or not expected.identity
                                    or (value.window, value.identity, value.kind, value.name, value.href)
                                    != (expected.window, expected.identity, expected.kind, expected.name, expected.href)):
                                value = "target_changed"
                        except ValueError as exc:
                            value = str(exc) if str(exc) in (
                                "ambiguous_target", "label_not_found", "lost_focus",
                                "target_changed") else "label_unavailable"
                    else:
                        observation = req
                        links = ()
                        research = req.work and req.work.reading and not (
                            req.fallback or req.desktop or req.app_choices or req.choices)
                        state = None
                        if req.general and not req.choices and not req.app_choices and not req.desktop:
                            try:
                                state = await self._environment(req.frame.window)
                            except ValueError:
                                state = None
                            if state and getattr(self.device, "environment", None):
                                observation = replace(req, environment=state.summary(),
                                      native_available=bool(not state.browser and self.args.allow_click
                                                            and hasattr(self.device, "desktop_snapshot")))
                        if research and req.work.count and req.work.done and (not state or not state.browser or not state.address):
                            raise ValueError("target_changed")
                        if (req.web_goal and not req.fallback) or (research and state and state.browser and
                                (not req.work.count or req.work.done and len(req.work.notes) < req.work.count)):
                            if (req.objective and req.objective.host and getattr(self.device, "environment", None)
                                    and (not state or state.summary()["domain"] != req.objective.host)):
                                raise ValueError("target_changed")
                            if (self.args.allow_click and hasattr(self.device, "visible_links")
                                    and self.device.is_browser(req.frame.window)):
                                try:
                                    async with asyncio.timeout(1.3):
                                        links = await asyncio.to_thread(
                                            self.device.visible_links, req.frame.window,
                                            same_site=req.web_goal == "on_site")
                                except TimeoutError:
                                    links = ()
                            # The model sees only the index and normalized point on the
                            # supplied screenshot. Runtime IDs and hrefs stay local.
                            observation = replace(observation, native_available=False, candidates=(),
                                                  link_widths=tuple(c.bounds[2]-c.bounds[0] for c in links),
                                                  link_points=tuple((c.x, c.y) for c in links))
                        if (req.web_goal and not req.fallback and not links
                                and req.objective and req.objective.can_claim()
                                and hasattr(self.brain, "verify_objective")):
                            # No new actionable link. Ask for evidence rather
                            # than another actor round trip to report "done".
                            value = Proposal("done", {})
                        else:
                            value = await self.brain.decide(observation, mark)
                        if isinstance(value, workflow.Reply) and research:
                            if value.name == "follow_link":
                                if set(value.args) == {"index"}:
                                    index = value.args["index"]
                                    if type(index) is not int or not 0 <= index < len(links):
                                        raise ValueError("label_not_found")
                                    link = links[index]
                                else:
                                    link = objectives.select_link(links, value.args["text"])
                                if (link.name in req.work.avoided or link.name == req.work.opened
                                        or any(title == link.name for title, _ in req.work.notes)):
                                    raise ValueError("duplicate_source")
                                # A same-title tab can navigate while the actor is reading.
                                # Keep the originating document local, outside the prompt.
                                current = await self._environment(req.frame.window)
                                if (not state or not state.address or not current.browser
                                        or current.window != req.frame.window or current.address != state.address):
                                    raise ValueError("target_changed")
                                # Both actors use the same local identity and fresh-hit checks.
                                if self.args.decision in ("auto", "gpt"):
                                    link = _GPTLink(**vars(link), page=state.address, indexed="index" in value.args)
                                value = replace(value, control=link)
                            elif req.fixed_search(value) and state and state.browser:
                                current = await self._environment(req.frame.window)
                                if current != state:
                                    raise ValueError("target_changed")
                            elif value.name == "record_source":
                                if not state or not state.browser or not state.address or state.window != req.frame.window:
                                    raise ValueError("target_changed")
                                confirm = getattr(self.device, "confirm_detail", None)
                                quote = value.args["text"]
                                async with asyncio.timeout(1.3):
                                    filters = req.work.constraints
                                    options = {"constraints": filters} if filters else {}
                                    if not confirm or not await asyncio.to_thread(confirm, state.window, quote, **options):
                                        raise ValueError("missing_evidence")
                                current = await self._environment(req.frame.window)
                                if not current.browser or state.address != current.address:
                                    raise ValueError("target_changed")
                                value = replace(value, work=value.work.record(quote, state.address))
                        if req.web_goal and not isinstance(value, Proposal):
                            raise ValueError("invalid_proposal")
                        if (req.web_goal and not req.fallback and not req.previous_issue and links
                                and value == Proposal("done", {}) and req.objective
                                and req.objective.done_when == "detail" and not req.objective.can_claim()
                                and any(op in ("open_site", "web_search") and status == "page_ready"
                                        for op, status, _ in req.objective.receipts)):
                            value = "missing_detail"
                        elif req.web_goal and not req.fallback and value.name == "follow_link":
                            check_proposal(value.name, value.args)
                            try:
                                value = objectives.select_link(links, value.args["text"])
                                # Auto uses Gemini for ordinary scoped lookups.
                                if (self.args.decision == "gpt" and state and state.browser
                                        and state.window == req.frame.window and state.address):
                                    value = _GPTLink(**vars(value), page=state.address)
                            except ValueError as exc:
                                if str(exc) != "label_not_found" or req.previous_issue:
                                    raise
                                value = "label_not_found"
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Exceptions from providers can contain prompts or endpoint credentials.
                reason = str(exc) if isinstance(exc, ValueError) and str(exc) in (
                    "invalid_contract", "wrong_request", "stale_request", "target_changed",
                    "action_mismatch", "invalid_proposal", "partial_response", *relay.ERRORS,
                    "ambiguous_target", "label_not_found", "missing_proposal", "session_expired",
                    "cancelled_proposal", "unexpected_proposal", "duplicate_source",
                    "unverified_milestone", "missing_evidence", "ungrounded_candidate") else "provider_failure"
                self.log.write("provider_error", dict(stage=kind, request=req.serial,
                               error=type(exc).__name__, reason=reason))
                value = "window_unavailable" if lookup else "label_unavailable" if label else None
                if reason in ("target_changed", "ungrounded_candidate") or reason in relay.ERRORS or (req.work and not req.fallback
                                              and not (req.desktop or req.choices or req.app_choices)):
                    value = reason
            self.post(Event(kind, req, value))

        mark = self.mark if kind == "model" and req.pointer else None
        job = turn_job(self.current if kind == "model" else None, predict())
        self.jobs.add(job)
        self.workers[kind] = job

        def cleanup(task):
            self.jobs.discard(task)
            if self.workers.get(kind) is task:
                self.workers.pop(kind)
            if not task.cancelled() and task.exception() is not None:
                self.cancel("worker_failed")
        job.add_done_callback(cleanup)

    def _maybe_prepare(self, frame, now):
        # Keep observing and validating the screen. A visual label prediction
        # is useless during a voice-directed key sequence and its animations.
        if (self.flow.active and (self.key_capabilities is not None
                                  or (self.stream_speech is not None and self.stream_speech.on_board)
                                  or (self.committed and self.committed.key_scope == "board")
                                  or (now < self.board_quiet_until and self.phase == "idle"))):
            return
        # A local read never waits for cloud prefetch or owns an utterance.
        if (self.ocr and not self.ocr.disabled and frame.window and not self.committed
                and not self.pending and not self.active_task
                and (not self.ocr.prefetch or self.ocr.prefetch.done())
                and now >= max(self.changed_at + .14, self.ocr.after)
                and captured_after(frame, max(self.input_at, self.ui_changed))
                and frame.window == self.device.focus()):
            try:
                region = self.device.region(frame.window)
                if (region[2]-region[0] >= 60 and region[3]-region[1] >= 32
                        and not self.device.is_web_window(frame.window)):
                    self.ocr.schedule(frame, region, self.session.timeline.revision, now, self.log)
                else:
                    self.ocr.after = now + .5
            except (OSError, ValueError):
                self.ocr.after = now + .5
        if self.flow.active and (self.pending or self.flow.refresh or self.planning):
            return
        if (not self.args.precompute or self.cache or self.background or "prepare" in self.workers
                or not frame.window or self.active_task):
            return
        # A committed action can still be waiting for the OS. Until a new view
        # has been observed, the pixels describe the action's source state.
        req = self.committed
        if req and (req.serial != self.session.timeline.last_input or req.scene == self.scene):
            return
        settle = .12 if now - self.input_at < 2 else .30
        if (now < max(self.changed_at + settle, self.next_prepare)
                or not captured_after(frame, max(self.input_at, self.ui_changed))
                or frame.window != self.device.focus() or not self.device.safe_video(frame)):
            return
        self.next_prepare = now + 1
        self.background = self._snapshot()
        if self.ocr and self.args.decision in ("auto", "gemini"):
            try:
                viewport = self.device.region(frame.window)
                if viewport[2] <= viewport[0] or viewport[3] <= viewport[1]:
                    self.background = None
                    return
                self.background = replace(self.background, viewport=viewport)
            except (OSError, ValueError):
                self.background = None
                return
        self.session.timeline.add("prediction_started", self.scene, action=self.background.serial,
                                  parent=self.session.timeline.last_input)
        self._launch("prepare", self.background)

    def tick(self):
        frame = self.screen.read()
        self.observe(frame)
        t = self.current
        now = clock()
        if not self.accepting:
            return
        self._poll_ui(frame, now)
        self._maybe_prepare(frame, now)
        if not t or self.done.is_set():
            return
        if self.phase not in ("executing", "verifying") and self.device.focus() != t.window:
            self.cancel("lost_focus")
        elif t.endpoint and now > self.deadline(t):
            self.cancel("task_limit" if self.task_until else "scheduler_timeout")
        elif self.flow.refresh:
            self._resume_observation(frame, now)
        elif self.phase == "planning" and self.planning.done():
            self._apply_criteria(t)
        elif self.phase == "listening" and t.sent and self.final is not None:
            self._resolve(self.final)
        elif (self.ready.is_set() and self.waiting_frame is not None
              and captured_after(frame, max(self.waiting_frame, self.input_at, self.ui_changed))
              and (not self.parent or now - self.changed_at >= .10
                   or self.flow.active and now - self.waiting_frame >= .40)):
            self.waiting_frame = None
            self._next()

    def handle(self, event):
        if not self.accepting:
            return
        key, value = event.ticket, event.value
        if event.kind == "prepare":
            if key is self.background:
                self.background = None
                # This lane sees the screen only. It never owns a speech turn.
                self.observe(self.screen.read())
                if (key.scene == self.scene and key.revision == self.session.timeline.revision
                        and captured_after(key.frame, max(self.input_at, self.ui_changed))
                        and key.frame.window == self.device.focus() and self.device.safe_video(self.latest)
                        and value is not None):
                    self.prepare_cancellations = 0
                    self.cache = key, value
                    self.session.timeline.add("prediction_ready", self.scene, action=key.serial,
                                              parent=self.session.timeline.last_input)
                elif value is None:
                    self.next_prepare = clock() + 10
            return
        t = self.current
        if not t or self.done.is_set():
            return
        if event.kind in ("final", "interim"):
            if key != t.token or self.phase != "listening" or self.final is not None:
                return
            if event.kind == "final":
                self.final = value
                if t.sent:
                    self._resolve(value)
            elif self.args.early_move:
                self._resolve(value, partial=True)
            return
        if event.kind == "model" and key is not None and self.pending is key:
            # Keep ownership visible while observing so a changed screen can
            # reschedule a general goal, even if the reply beat the next tick.
            self.observe(self.screen.read())
            if self.pending is not key:
                return
            if key.outputs:
                # The model can select an existing local output only. Rebuild
                # the original shortcut, never accept model-supplied arguments.
                valid = self.retry_allowed(key)
                self.pending = None
                if not valid:
                    self.finish(t, "stale_request")
                elif not isinstance(value, recovery.Output) or not any(value is o for o in key.outputs):
                    if value == "stop":
                        self.finish(t, "stopped")
                    elif value is None or isinstance(value, str) and value in relay.ERRORS:
                        self.finish(t, value or "model_error")
                    else:
                        self.finish(t, key.failure.error)
                else:
                    self.owner = "local"
                    bound = replace(self._snapshot(key.goal), output=value, failure=key.failure)
                    self._admit(bound, Proposal("open_document", key.failure.arguments.copy()))
                return
            self.pending = None
            if key.scene != self.scene and self.flow.active:
                if not self._owned(key) or not self.flow.compatible(key, self.scene):
                    self.finish(t, "stale_scene")
                    return
                control = value.control if isinstance(value, workflow.Reply) else value
                if isinstance(control, NamedControl):
                    if not same_patch(key.frame, self.latest, {"x": control.x, "y": control.y}):
                        if self.owner == "browser" and self._dependency(key) == "named":
                            self._defer(key, "locate", control)
                        elif key.general:
                            self._defer(key, "observe")
                        else:
                            self.finish(t, "target_changed")
                        return
                elif key.general and isinstance(value, Proposal) and value.name not in (
                        "move", "click", "scroll", "done", "stop", "clarify"):
                    self._defer(key, "observe")
                    return
            if isinstance(value, str) and (value in ("target_changed", "ungrounded_candidate") or value in relay.ERRORS):
                self.finish(t, value)
            elif value is workflow.HANDOFF:
                self._handoff(key)
            elif key.work and not (key.fallback or key.choices or key.app_choices or key.desktop):
                self._managed_reply(key, value)
            elif key.fallback == "desktop_lookup":
                if isinstance(value, grounding.Evidence):
                    self.owner = "visual"
                    w, h = key.frame.pixels.size
                    x, y = value.point
                    proposal = Proposal("click", {"x": x*1000//w, "y": y*1000//h})
                    self._admit(key, proposal, visual=value)
                else:
                    self._native_found(key, value)
            elif key.fallback == "switch_lookup":
                self._found(key, value)
            elif key.fallback == "goal_evidence":
                try:
                    self._check(key, local=self._dependency(key) == "live_evidence")
                except ValueError as exc:
                    self.finish(t, str(exc))
                else:
                    self._complete_goal(key, value is True, "visual_evidence" if value is True else "unconfirmed")
            elif key.fallback == "verify_only":
                # This lane can report the outcome only, even if a model proposes a retry.
                try:
                    self._check(key)
                except ValueError as exc:
                    self.finish(t, str(exc))
                else:
                    self.finish(t, "goal_reached" if value == Proposal("done", {}) else "unverified_step")
            elif value is None:
                self.finish(t, "model_error")
            elif key.web_goal and value in ("label_not_found", "missing_detail"):
                # Retry the observation once. No input was sent for this proposal.
                try:
                    self._check(key)
                except ValueError as exc:
                    self.finish(t, str(exc))
                else:
                    self.log.write("proposal_rejected", dict(turn=key.turn, request=key.serial,
                                   action="done" if value == "missing_detail" else "follow_link", reason=value))
                    self.pending = replace(key, serial=next(self.serials), frame=self.latest,
                                           previous_issue=value)
                    self._launch("model", self.pending)
            elif key.web_goal and isinstance(value, NamedControl):
                self._admit(key, Proposal("click", {"x": value.x, "y": value.y}), control=value)
            elif self.owner == "browser":
                # Never replace a failed native lookup with a guessed screen coordinate.
                if isinstance(value, NamedControl):
                    self._admit(key, Proposal("click", {"x": value.x, "y": value.y}), control=value)
                else:
                    self.finish(t, value if isinstance(value, str) else "label_unavailable")
            else:
                self._admit(key, value)
        elif event.kind == "executed" and self.committed is key:
            result = value if isinstance(value, recovery.ExecutionResult) else recovery.ExecutionResult(
                self.last_action, *value, inputs=max(0, t.steps-self.steps_before))
            status, verified_window = result.status, result.window
            self._record(status)
            self.committed = None
            if self.work and self.work.delivery == "docx" and self.last_action == "create_document":
                # A saved copy is useful but does not prove the viewer opened it.
                self.finish(t, "goal_reached" if status == "verified" else status)
                return
            if status in READY:
                self.parent = key.serial
            elif status != "preview":
                self.cache = None
                self._abort("prepare")
            if not result.success and self._recover(key, result):
                return
            if self.work and status in ("dispatched", "unverified_step"):
                # This also covers legacy UIA invokes. A receipt for an uncertain
                # input cannot authorize a second actor or complete a larger task.
                self.finish(t, "unverified_step")
                return
            if (not self.flow.active and self.last_action == "invoke_element" and key.general and status == "dispatched"
                    and t.steps > self.steps_before and self.device.enabled):
                # An Invoke has no completion receipt. Re-observe before any further choice.
                if t.window != verified_window or self.intent >= 15:
                    self.finish(t, "unverified_step")
                    return
                self.phase = "verifying"
                self.waiting_frame = clock() + .10
                self.parts.insert(self.intent, key.goal)
                return
            if ((self.last_action == "click" or self.flow.active and self.last_action == "invoke_element"
                 and key.general) and status in ("dispatched", "unverified_step")
                    and self.device.enabled and t.steps > self.steps_before):
                if self.intent == len(self.parts):
                    self._fallback(key, "verify_only")
                else:
                    self.finish(t, "unverified_step")
                return
            if status == "board_stalled" and self.last_action == "arrow":
                self.avoid.add(self.action_label.split()[-1])
                if len(self.avoid) < 4 and self.intent < 15:
                    self.phase = "verifying"
                    self.waiting_frame = clock()
                    self.parts.insert(self.intent, key.goal)
                    return
            elif status == "board_stalled" and self.last_action == "press_key":
                status = "direction_unchanged"
                if self.stream_speech is None and self.intent < len(self.parts):
                    next_key = direct(self.parts[self.intent])
                    if (next_key and next_key[0] == "press_key" and
                            next_key[1]["key"] in ("left", "right", "up", "down")):
                        self.phase = "verifying"
                        self.waiting_frame = clock()
                        return
            elif status in READY:
                if key.choices or key.desktop or self.last_action in ("calculate", "open_application"):
                    t.window = verified_window
                self.avoid.clear()
                self.repeated = 0
                self.refreshes = 0
            if self.stream_speech is not None and status in ("verified", "page_ready", "direction_unchanged", "preview"):
                speech = self.stream_speech
                if (self.last_action == "browser_history" and status in READY
                        and speech.window_title is not None):
                    speech.window_title = self.device.win.title(speech.window)
                if self.intent < len(self.parts):
                    self._next()
                elif self.final is None:
                    self.phase = "board_wait" if speech.on_board else "web_wait"
                    t.status = status
                else:
                    self.finish(t, status)
                return
            if status == "page_ready" and self.last_action == "web_search" and self.planning is not None:
                t.window = verified_window
                self.mark = self.candidate = None
                self.phase = "planning"
                self.emit("action", "Checking whether you requested a detail page")
                return
            if status in READY and self.more:
                if self.intent >= (self.work.limit if self.work else 15):
                    self.finish(t, "task_limit")
                    return
                self.parts.insert(self.intent, key.goal)
            if status in READY and self.intent < len(self.parts):
                self.phase = "verifying"
                self.waiting_frame = clock()
                if status != "verified":
                    t.window = verified_window
                self.mark = self.candidate = None
            elif self.intent < len(self.parts):
                self.finish(t, "unverified_step" if status == "dispatched" else status)
            else:
                self.finish(t, status)

    def _handoff(self, req):
        """Only the scheduler may promote a current, unrestricted goal to a workflow."""
        try:
            self._check(req, local=True)
            if (not req.general or self.work != req.work or self.owner != "model"
                    or req.fallback or req.web_goal or req.desktop or req.choices or req.app_choices
                    or tasks.SENSITIVE.search(req.goal) or not getattr(self.brain, "can_manage", False)):
                raise ValueError("invalid_contract")
            if not self.work:
                self._begin_work(req.goal, reviewed=True)
            else:
                self.work = replace(self.work, reviewed=True)
                self._progress("planning")
            self.log.write("task_handoff", dict(turn=req.turn, request=req.serial, provider="gpt"))
            # Another observation creates no receipt and spends no recovery attempt.
            self._continue_work(req)
        except ValueError as exc:
            self.finish(self.current, str(exc))

    def _managed_reply(self, req, reply):
        try:
            # Validate turn, input revision, window, tab and all hard scene boundaries.
            # A local repaint still needs action-specific evidence before admission.
            self._check(req, local=True)
            if self.work != req.work:
                raise ValueError("stale_request")
            if not isinstance(reply, workflow.Reply):
                if isinstance(reply, str) and reply in (
                        "invalid_contract", "invalid_proposal", "missing_evidence", "duplicate_source",
                        "unverified_milestone", "action_mismatch", "label_not_found"):
                    self._continue_work(req, reply)
                else:
                    self.finish(self.current, "target_changed" if reply == "target_changed" else "model_error")
                return
            if req.scene != self.scene:
                # Bound links passed the same patch check as single-step links and
                # receive a native hit test before dispatch. Quotes were checked
                # against the live document. Other visual choices need a fresh view.
                if (reply.name not in ("follow_link", "record_source", "report", "scroll",
                                       "stop", "done", "clarify") and not req.fixed_search(reply)):
                    self._defer(req, "observe")
                    return
                self._check_reference(req.goal)
            self.work = reply.work
            if reply.skipped:
                self.log.write("source_skip_requested", dict(turn=req.turn, request=req.serial,
                               reason=reply.skipped, verified=len(self.work.notes)))
            self._progress("running")
            if reply.name == "record_source":
                self._continue_work(req)
            elif reply.name == "report":
                sources = "\n".join(f"[{i}] {title}" for i, (title, _) in enumerate(self.work.notes, 1))
                workflow.verify_report(self.work, reply.args["text"])
                self.emit("answer", reply.args["text"] + "\n" + sources)
                if self.work.delivery == "docx":
                    self.work = replace(self.work, done=self.work.done+1)
                    self._progress("running")
                    self._research(workflow.Report(self.work, reply.args["text"]))
                else:
                    self.finish(self.current, "goal_reached")
            elif reply.name == "follow_link":
                link = reply.control
                if not isinstance(link, NamedControl):
                    raise ValueError("label_not_found")
                self._admit(req, Proposal("click", dict(x=link.x, y=link.y)), control=link)
            else:
                self._admit(req, Proposal(reply.name, reply.args))
        except ValueError as exc:
            self.finish(self.current, str(exc))

    def _continue_work(self, req, issue=""):
        # A read-only observation or rejected proposal consumed no physical input.
        if self.intent >= self.work.limit or issue and self.work.retries >= 2:
            self.finish(self.current, issue or "task_limit")
            return
        if issue:
            self.work = replace(self.work, issue=issue, retries=self.work.retries+1)
            self._progress("replanning", issue)
        self.parts.insert(self.intent, req.goal)
        self.phase = "verifying"
        self.waiting_frame = clock()
        self.mark = self.candidate = None
        if refresh := getattr(self.screen, "request_frame", None):
            refresh()

    def _begin_work(self, goal, brief=None, *, reviewed=False):
        intake = self.intent_reviewed and not getattr(self.brain, "explicit_delegation", False)
        self.work = replace(workflow.Run.start(goal, brief), reviewed=reviewed or intake)
        self.task_until = (self.current.endpoint or clock()) + 360
        self.active_goal = goal
        self._progress("planning")

    def _search_and_plan(self, text, query, prefix):
        req = replace(self._snapshot(text), query=query, prefix=prefix)
        async def criteria():
            try:
                async with asyncio.timeout(self.args.timeout):
                    bound, reply = await self.voice_plan(req)
                    plan = objectives.bind_plan(bound, reply)
                    return bound, plan, reply["kind"], reply["done_when"]
            except ValueError as exc:
                return req, None, "failed", str(exc) if str(exc) in relay.ERRORS else "none"
            except Exception:
                return req, None, "failed", "none"

        self.planning = turn_job(self.current, criteria())
        self.jobs.add(self.planning)
        self.planning.add_done_callback(self.jobs.discard)
        return Plan((*prefix, Step("web_search", "搜索" + query),
                     Step("execute_goal", text)), "lookup")

    def _apply_criteria(self, t):
        # Planning was text-only and can span the initial page transition.
        # Bind the result to this turn, then acquire a new observation.
        job, self.planning = self.planning, None
        if job.cancelled():
            self.finish(t, "unverified_step")
            return
        req, plan, kind, end = job.result()
        if req.turn != t.token or req.generation != self.generation:
            self.finish(t, "stale_request")
            return
        self.log.write("goal_plan", dict(request=req.serial, kind=kind, done_when=end,
                       speech_id=self.speech_id, turn=t.token))
        if end in relay.ERRORS:
            self.finish(t, end)
        elif not plan:
            self.finish(t, "model_error" if kind == "failed" else "unverified_step")
        elif end == "results":
            self.finish(t, "page_ready")
        elif plan == self.plan and end == "detail":
            self.phase = "verifying"
            self.waiting_frame = clock()
        else:
            self.finish(t, "action_mismatch")

    def _resolve(self, text, partial=False):
        try:
            intent = resolve(text, self.resolved)
            capable = getattr(self.brain, "can_manage", False)
            if partial:
                parsed = intent.parsed
            else:
                self.resolved = intent
                scope = intake.foreground(intent, self.planned, managed=capable,
                                          can_plan=hasattr(self.brain, "plan"),
                                          unified=getattr(self.brain, "explicit_delegation", False))
                parsed = scope.commands
                if scope.research:
                    if not self.args.allow_click:
                        raise ValueError("click_disabled")
                    self._begin_work(text, scope.research)
                elif scope.search:
                    parsed = self._search_and_plan(text, *scope.search)
            plan = parsed if isinstance(parsed, Plan) else None
            if plan and partial:
                return
            parts = plan.goals if plan else list(parsed)
            if self.speech_id:
                self.observe(self.screen.read())
                self._check_reference(parts[0])
            if not partial:
                from . import notes, papers
                # Bind the whole request before treating "then save" as a separate Ctrl+S.
                task = None if self.planned else intent.document
                if plan and not task:
                    if not self.args.allow_click and any(step.action == "click" for step in plan.steps):
                        raise ValueError("click_disabled")
                    self.plan = plan
                    if plan.web_goal:
                        self.session.objective = objectives.Objective.begin(
                            self.current.token, self.spoken or text, plan.steps[-1].goal, plan)
                    self.log.write("intent_plan", dict(turn=self.current.token, plan_mode=plan.web_goal or "local",
                                   actions=[step.action for step in plan.steps]))
                elif not task and not tasks.EXPLICIT.match(parts[0]) and not direct(parts[0]):
                    task = notes.edit_request(text)
                    if not task and not tasks.TYPE.fullmatch(parts[0]) and not tasks.SEARCH_WEB.fullmatch(parts[0]):
                        copy = papers.copies_abstract(text)
                        if getattr(self.device, "is_browser", lambda _: False)(self.current.window):
                            if copy or getattr(self.device, "research_page", lambda _: False)(self.current.window):
                                # The document reader still verifies the actual URL and paper ID.
                                task = papers.parse(text)
                        elif copy:
                            raise ValueError("unsupported_page")
                if task:
                    self._research(task)
                    return
                if (capable and not self.work and not self.planned and not plan
                        and workflow.keep_together(text, parsed, getattr(getattr(self.device, "apps", None), "catalog", None))):
                    parts = [text]
                    self._begin_work(text)
            if partial and (len(parts) != 1 or pointer_intent(parts[0])[0] != "move"):
                return
            if any(PLAY.fullmatch(p) for p in parts[:-1]):
                raise ValueError("ambiguous_or_blocked")
            if len(parts) > 1 or PLAY.fullmatch(parts[-1]) or SEARCH.fullmatch(parts[0]):
                self.task_until = (self.current.endpoint or clock()) + 90
            if (plan and len(parts) > 1 and PLAY.fullmatch(parts[-1]) and self.device.enabled
                    and hasattr(self.brain, "prewarm_game")):
                self.brain.prewarm_game()
            self.parts = parts
            self._next(partial)
        except ValueError as exc:
            if not partial:
                if getattr(self.args, "phase3", False):
                    reason = str(exc)
                    operation = "read_paper" if reason == "unsupported_page" else "resolve_intent"
                    # Parsing failed before any action could be authorized. Only
                    # a typed context miss may enter the result resolver.
                    result = recovery.ExecutionResult(operation, reason, self.current.window)
                    if operation == "read_paper":
                        if self._recover(self._snapshot(text), result, stage="resolution"):
                            return
                    else:
                        self.recovery.reported = reason
                        recovery.report(self.log, result, stage="resolution", turn=self.current.token, route="stop")
                self.finish(self.current, str(exc))

    def _research(self, task):
        from .notes import Edit
        from .drafts import Draft
        if self.committed or self.commands.full():
            raise ValueError("executor_busy")
        t = self.current
        self.task_until = t.endpoint + 90
        self.owner = "local" if isinstance(task, (Edit, Draft, dictation.Write)) else "browser"
        self.phase, self.intent = "executing", 1
        self.decision_at = t.tool = clock()
        self.decision_ms = round(1000*(t.tool - t.onset), 3)
        self.last_action = self.action_label = t.name = ("write_document" if isinstance(task, dictation.Write) else
                                                        "create_document" if isinstance(task, (Draft, workflow.Report)) else
                                                        "edit_document" if isinstance(task, Edit)
                                                        else "read_paper" if task.paper else "select_venue")
        self.steps_before = t.steps
        self._commit(self._snapshot(self.action_label))
        self.commands.put_nowait((self.committed, t, task))

    def _commit(self, req):
        self.flow.commit(req, self.last_action)
        self.key_focus = None
        if not req.key_scope:
            self.key_capabilities = None
            self.board_grid = None
            self.board_hint = None
        self._abort("prepare")
        self.cache = None
        self.committed = req
        self.session.timeline.add("action_committed", self.scene, speech=self.speech_id,
                                  action=req.serial, parent=req.parent)

    def _check_reference(self, goal):
        # "This" describes what the user saw. "Then click the first item"
        # describes the result of a verified predecessor instead.
        view = self.speech_view
        if (not self.parent and view and RELATIVE_TARGET.match(pointer_intent(goal)[1])
                and (view.scene != self.scene or view.revision != self.session.timeline.revision
                     or view.window != self.current.window)):
            raise ValueError("target_changed")

    def _bind_pointer(self, goal):
        """A sampled pointer is a candidate. Only bind it to a relevant step."""
        self.mark = self.mark_error = None
        candidate = self.candidate
        if not candidate:
            return
        turn = self.current
        if (getattr(self.args, "phase3", False) and candidate.kind == "point"
                and not references_pointer(goal)):
            self.log.write("pointer_binding", dict(turn=turn.token, step=self.intent+1,
                           kind=candidate.kind, status="incidental"))
            return
        try:
            candidate.validate(self.latest, self.timeline.epoch, clock())
        except ValueError as exc:
            self.mark_error = str(exc)
        else:
            self.mark = candidate
            turn.mark_kind, turn.mark_at = candidate.kind, candidate.at
            turn.mark_frame_at = candidate.shot.at
        if getattr(self.args, "phase3", False):
            self.log.write("pointer_binding", dict(turn=turn.token, step=self.intent+1,
                           kind=candidate.kind, status=self.mark_error or "bound"))

    def _next(self, partial=False):
        t = self.current
        try:
            self.decision_at = clock()
            self.observe(self.screen.read())
            if not t.window or self.device.focus() != t.window or self.latest.window != t.window:
                raise ValueError("lost_focus")
            if not self.device.safe_video(self.latest):
                raise ValueError("unsafe_frame")
            goal = self.parts[self.intent]
            self._bind_pointer(goal)
            if (self.flow.active and t.streaming_board and self.stream_speech is not None
                    and self.stream_speech.on_board and hasattr(self.device, "confirm_board")):
                # Only the direction grammar may produce this request. A model
                # arrow, ordinary shortcut, click or an autonomous turn never can.
                if goal not in BOARD_KEYS:
                    raise ValueError("action_mismatch")
                if not self.device.on_board(t.window):
                    raise ValueError("board_missing")
                self.intent += 1
                self.owner = "local"
                region = getattr(self.device, "game_region", None)
                req = replace(self._snapshot(goal), key_scope="board",
                              viewport=region(t.window) if region else None)
                self._admit(req, Proposal("press_key", {"key": goal, "count": 1}))
                return
            if self.plan and self.plan.web_goal and self.plan.expected(self.intent) == "execute_goal":
                # The destination has its own receipt. Keep the remaining
                # objective intact through every observation and model step.
                self.active_goal = goal
            if (not partial and not self.active_goal and self.stream_speech is None
                    and calculation.parse(tasks.EXPLICIT.sub("", goal))):
                self.intent += 1
                self.owner = "local"
                self._admit(self._snapshot(goal), Proposal("calculate", {}))
                return
            word_target = word.command(goal)
            if (not partial and word_target and not self.active_goal
                    and getattr(self.device, "is_word", lambda _: False)(t.window)):
                self.intent += 1
                self.owner = "local"
                self._admit(self._snapshot(goal), Proposal("word_control", {"target": word_target}))
                return
            if not partial and not self.active_goal and self.stream_speech is None:
                pointer, label = pointer_intent(goal)
                if (pointer == "click" and not self.plan and hasattr(self.device, "application_name")
                        and (spec := switching.app_click(label))):
                    if not self.args.allow_click:
                        raise ValueError("click_disabled")
                    self.intent += 1
                    self.owner = "local"
                    self._lookup(self._snapshot(goal), spec)
                    return
                native = native_request(goal, self.device, t.window)
                if native:
                    self.intent += 1
                    self.owner = "local"
                    self._native_lookup(self._snapshot(goal), native)
                    return
            label = browser_label(goal, scoped=bool(self.plan and self.plan.expected(self.intent) == "click"))
            in_browser = label and getattr(self.device, "is_browser", lambda _: False)(t.window)
            if (desktop_actions.outcome_request(goal) and hasattr(self.device, "is_web_window")
                    and not self.device.is_web_window(t.window)):
                self.active_goal = goal
                in_browser = False
            if self.active_goal == goal:
                owner, proposal = "model", None
            else:
                try:
                    candidates = self.cache[1] if self.cache and not in_browser else ()
                    catalog = getattr(getattr(self.device, "apps", None), "catalog", None)
                    owner, proposal = route(goal, self.mark, t.token, candidates, catalog=catalog)
                except AmbiguousTarget as exc:
                    if partial:
                        return
                    if pointer_intent(goal)[0] == "click" and not self.args.allow_click:
                        raise ValueError("click_disabled")
                    distinct = len({(p.x, p.y) for p in exc.candidates}) >= 2
                    self.intent += 1
                    self._fallback(replace(self._snapshot(goal), frame=self.cache[0].frame),
                                   "ambiguous_target", exc.candidates if distinct else ())
                    return
            self._check_reference(goal)
            if self.plan:
                expected = self.plan.expected(self.intent)
                if expected == "click":
                    if not in_browser or not self.args.allow_click:
                        raise ValueError("click_disabled" if not self.args.allow_click else "browser_required")
                elif expected != "execute_goal" and (owner != "local" or not proposal or proposal.name != expected):
                    raise ValueError("action_mismatch")
            if self.stream_speech is not None:
                allowed = ("press_key",) if self.stream_speech.on_board else ("browser_history", "scroll")
                if owner != "local" or not proposal or proposal.name not in allowed:
                    raise ValueError("action_mismatch")
            if partial and (not proposal or proposal.name not in ("move", "move_to_mark")):
                return
            visual = owner != "local" or proposal.name in ("click_mark", "move_to_mark")
            if visual and not captured_after(self.latest, max(self.input_at, self.ui_changed)):
                if not partial:
                    self.phase = "verifying"
                    self.waiting_frame = max(self.input_at, self.ui_changed)
                return
            if owner != "local" and label and personal_label(goal) and not in_browser:
                raise ValueError("browser_required")
            if owner != "local" and in_browser:
                if not self.args.allow_click:
                    raise ValueError("click_disabled")
                owner = "browser"
            self.intent += 1
            self.owner = owner
            general = self.active_goal == goal or (
                owner == "model" and not PLAY.fullmatch(goal) and not SEARCH.fullmatch(goal)
                and not pointer_intent(goal)[0] and not tasks.PASSIVE.match(goal))
            if PLAY.fullmatch(goal):
                # Only use the board crop once the board is actually in front.
                general = not getattr(self.device, "on_board", lambda _: True)(t.window)
                if self.plan and general:
                    # The site has already been opened. Do not send a second
                    # navigation proposal if the expected view failed to load.
                    raise ValueError("board_missing")
            elif general and len(self.parts) == 1 and self.final and not self.plan:
                # Speech normalization only serves the fast matcher. Restore the original
                # words, spacing and case for grounding a free-form goal.
                goal = self.final.strip(" 。.!！?？")
                self.parts[self.intent-1] = goal
            if general and tasks.SENSITIVE.search(goal):
                raise ValueError("ambiguous_or_blocked")
            self.active_goal = goal if general else None
            if general and self.session.objective is None:
                self.session.objective = objectives.Objective.begin(t.token, self.spoken or goal, goal, self.plan)
            req = self._snapshot(goal, general=general)
            if (general and owner == "model" and not self.work and len(self.parts) == 1 and not self.plan
                    and getattr(self.brain, "can_manage", False)
                    and (workflow.needs_manager(goal) or getattr(self.brain, "wants_manager", lambda _: False)(req))):
                self._begin_work(goal)
                req = replace(req, work=self.work)
            if owner == "local" and proposal.name == "switch_target":
                self._lookup(req, proposal.args)
            elif (owner == "local" and proposal.name == "switch_tab"
                  and proposal.args["target"].startswith("title:")):
                spec = {"query": proposal.args["target"][6:], "scope": "tabs"}
                if self.plan and self.intent <= len(self.plan.steps) and self.plan.steps[self.intent-1].current_only:
                    # An explicitly launched browser must not switch into a different one.
                    spec["current_only"] = True
                self._lookup(req, spec)
            elif owner in ("model", "browser"):
                self.phase = "deciding"
                self.emit("action", "Locating  ·  "+label.upper() if owner == "browser" else "Inspecting the screen")
                self.pending = req
                self._launch("model", req, label if owner == "browser" else None)
            else:
                if owner == "precomputed" and not same_patch(self.cache[0].frame, req.frame, proposal.args):
                    self.cache = None
                    raise ValueError("target_changed")
                self._admit(req, proposal)
        except ValueError as exc:
            if not partial or self.intent:
                self.finish(t, str(exc))

    def _check(self, req, *, local=False):
        self.observe(self.screen.read())
        t = self.current
        if (not self.accepting or self.done.is_set() or req.generation != self.generation or
                req.turn != t.token or req.intent != self.intent):
            raise ValueError("stale_request")
        same_view = self.flow.compatible(req, self.scene) if local else req.scene == self.scene
        if req.key_scope == "board":
            # Only pixel changes may be ignored. A context change also breaks
            # a queued sequence, even if the next request has a fresh frame.
            binding = self.key_capabilities
            if not req.context or not self.device.safe_video(self.latest):
                raise ValueError("board_unavailable")
            if self.flow.context_scene > req.scene or (binding and not binding.allows(req, self.flow.context_scene)):
                raise ValueError("board_context_changed")
            # Admission can precede the first native binding. Dispatch never can.
            if self.committed is req and binding is None:
                raise ValueError("board_unavailable")
            # A planned move may survive focus-ring or sidebar paint only
            # when Desktop.step will compare all cells to its planning frame.
            planned = (self.committed is req and self.last_action == "arrow"
                       and self.board_grid is not None)
            if self.flow.active and (planned or (not req.general and not PLAY.fullmatch(req.goal))):
                same_view = True
        # A counted gesture advances its own revision after each verified key.
        own = (self.current.steps - self.steps_before if req.key_scope == "board"
               and self.committed is req and self.session.timeline.last_input == req.serial else 0)
        if (not same_view or req.revision + own != self.session.timeline.revision
                or req.parent != self.parent):
            raise ValueError("stale_scene")
        if self.flow.active and req.context and not self._same_context(req, t.window):
            raise ValueError("board_context_changed" if req.key_scope else "target_changed")
        if req.viewport and self.device.game_region(t.window) != req.viewport:
            raise ValueError("stale_scene")
        if self.device.focus() != t.window or self.latest.window != t.window:
            raise ValueError("lost_focus")

    def _admit(self, req, proposal, *, control=None, visual=None):
        t = self.current
        try:
            local = (isinstance(proposal, Proposal) and not req.pointer and not req.desktop
                     and (proposal.name in ("click", "move", "scroll", "done", "stop", "clarify")
                          or req.fixed_search(proposal)))
            self._check(req, local=local and visual is None)
            if local and req.scene != self.scene:
                self._check_reference(req.goal)
            if (not isinstance(proposal, Proposal) or not isinstance(proposal.name, str)
                    or not isinstance(proposal.args, dict)):
                raise ValueError("invalid_proposal")
            name = proposal.name
            if req.key_scope and (self.owner != "local" or name != "press_key" or req.general
                                  or req.goal not in BOARD_KEYS or req.key_scope != "board"
                                  or proposal.args != {"key": req.goal, "count": 1}):
                raise ValueError("action_mismatch")
            if req.web_goal and not req.fallback:
                allowed = {"scroll", "navigate", "done", "stop"}
                if control is not None:
                    allowed.add("click")
                if req.web_goal == "lookup" and not (
                        req.objective and any(r[0] == "web_search" for r in req.objective.receipts)):
                    allowed.add("web_search")
                if name not in allowed:
                    raise ValueError("action_mismatch")
            if self.owner == "model":
                check_proposal(name, proposal.args)
            if (self.owner == "model" and req.general and not req.desktop and not req.choices
                    and not req.app_choices and desktop_actions.outcome_request(req.goal)
                    and hasattr(self.device, "is_web_window") and not self.device.is_web_window(t.window)
                    and name not in (*DESKTOP_LOOKUPS, "stop", "done", "clarify")):
                raise ValueError("action_mismatch")
            if req.desktop:
                if name in ("stop", "clarify"):
                    self.finish(t, "ambiguous_window" if req.desktop.intent.window else "ambiguous_target")
                    return
                if name not in DESKTOP_TOOLS:
                    raise ValueError("invalid_proposal")
                req.desktop.bind(name, proposal.args)
            elif name in DESKTOP_TOOLS:
                raise ValueError("invalid_proposal")
            elif name in DESKTOP_LOOKUPS:
                if (not req.general or self.owner != "model" or req.choices or req.app_choices or
                        not hasattr(self.device, "desktop_snapshot") or self.device.is_web_window(t.window)):
                    raise ValueError("action_mismatch")
                intent = desktop_actions.inspect_goal(req.goal, proposal.args.get("query", ""))
                self._native_lookup(req, intent)
                return
            if req.app_choices:
                if name in ("stop", "clarify"):
                    self.finish(t, "app_ambiguous")
                    return
                if name != "launch_app" or not 0 <= proposal.args["index"] < len(req.app_choices):
                    raise ValueError("invalid_proposal")
                label = req.app_choices[proposal.args["index"]]
                self.device.apps.catalog.resolve(label)
                proposal = Proposal("open_application", {"name": label})
                name = proposal.name
            elif name == "find_app" and req.general and self.owner == "model" and not req.choices:
                if not tasks.application_request(req.goal):
                    raise ValueError("action_mismatch")
                catalog = getattr(getattr(self.device, "apps", None), "catalog", None)
                if not catalog:
                    raise ValueError("app_not_indexed")
                matches = catalog.find(proposal.args["query"])
                self.pending = replace(req, serial=next(self.serials), app_choices=matches,
                                       apps=matches, candidates=(), fallback="")
                self.emit("action", "Choosing an installed application")
                self._launch("model", self.pending)
                return
            candidate_label = pointer_intent(req.goal)[1] if self.owner == "precomputed" else ""
            if req.choices:
                if name in ("stop", "clarify") and not proposal.args:
                    self.finish(t, "ambiguous_switch" if name == "clarify" else "switch_missing")
                    return
                index = proposal.args.get("index")
                if (set(proposal.args) != {"index"} or type(index) is not int
                        or not 0 <= index < len(req.choices) or name != req.choices[index].action):
                    raise ValueError("invalid_proposal")
                choice = req.choices[index]
                if sum((c.label, c.action) == (choice.label, name) for c in req.choices) > 1:
                    raise ValueError("ambiguous_switch")
            elif req.general and self.owner == "model" and name in ("list_windows", "list_tabs"):
                self._lookup(req, switching.model_query(req.goal, name, proposal.args))
                return
            if req.fallback == "ambiguous_target":
                if name in ("stop", "clarify") and not proposal.args:
                    self.finish(t, "ambiguous_target")
                    return
                if name != "select_target" or not req.candidates:
                    raise ValueError("ambiguous_target")
            if ((req.general and name == "click_target") or
                    (req.fallback == "ambiguous_target" and name == "select_target")):
                index = proposal.args.get("index")
                if (set(proposal.args) != {"index"} or type(index) is not int
                        or not 0 <= index < len(req.candidates)):
                    raise ValueError("invalid_proposal")
                target = req.candidates[index]
                candidate_label = target.label
                verb = "click" if req.general else pointer_intent(req.goal)[0]
                proposal = Proposal(verb, {"x": target.x, "y": target.y})
                if not same_patch(req.frame, self.latest, proposal.args):
                    raise ValueError("target_changed")
                name = proposal.name
            if req.general and name == "done" and not proposal.args:
                self._claim(req)
                return
            game = not req.general and bool(PLAY.fullmatch(req.goal))
            if game and name not in ("arrow", "stop"):
                raise ValueError("action_mismatch")
            if name == "arrow" and (not (game or req.general and tasks.GAME_INPUT.search(req.goal))
                                    or self.owner != "model" or
                                    set(proposal.args) != {"key"} or
                                    proposal.args["key"] not in ("up", "down", "left", "right")):
                raise ValueError("invalid_proposal")
            if name == "arrow" and proposal.args["key"] in self.avoid:
                if self.intent >= 15 or self.repeated:
                    raise ValueError("board_stalled")
                self.repeated += 1
                self.parts.insert(self.intent, req.goal)
                self.phase = "verifying"
                self.waiting_frame = clock()
                return
            if SEARCH.fullmatch(req.goal) and name not in ("scroll", "stop", "navigate"):
                raise ValueError("action_mismatch")
            if self.owner == "model" and not req.choices and not req.desktop:
                if req.general and name == "browser_history":
                    # A paraphrase can have a clear direction without being a local shortcut.
                    parts = commands(tasks.EXPLICIT.sub("", req.goal))
                    if not any(direction and proposal.args == {"direction": direction}
                               for direction in map(tasks.history_cue, parts)):
                        raise ValueError("action_mismatch")
                elif req.general and name in (*WEB, "open_application"):
                    tasks.grounded(req, name, proposal.args)
                elif name not in ("stop", "move", "scroll", "click", "navigate", "arrow"):
                    raise ValueError("invalid_proposal")
            intent, _ = pointer_intent(req.goal)
            indexed = (self.owner == "model" and (req.web_goal or req.work and req.work.reading)
                       and req.general and not req.fallback)
            if control is not None and ((self.owner != "browser" and not indexed)
                                        or name != "click" or control.window != t.window):
                raise ValueError("target_changed")
            if (name in ("click", "click_mark") and intent != "click" and not req.general
                    and not (control is not None and personal_label(req.goal))):
                raise ValueError("click_not_requested")
            if self.owner == "model" and intent == "move" and name not in (
                    "move", "move_to_mark", "stop"):
                raise ValueError("action_mismatch")
            if self.owner == "model" and not req.desktop and intent == "click" and name not in ("click", "stop"):
                raise ValueError("action_mismatch")
            if req.choices or req.desktop:
                action = Action(name, proposal.args.copy())
            elif name in WEB:
                resolver = direct if name == "browser_history" else tasks.shortcut
                if self.owner == "local" and resolver(req.goal) != (name, proposal.args):
                    raise ValueError("action_mismatch")
                action = Action(name, proposal.args.copy())
            elif name == "calculate":
                if (self.owner != "local" or proposal.args or
                        not calculation.parse(tasks.EXPLICIT.sub("", req.goal))):
                    raise ValueError("action_mismatch")
                if self.device.enabled and not self.args.allow_click:
                    raise ValueError("click_disabled")
                self.task_until = self.task_until or (t.endpoint or clock()) + 20
                action = Action(name, {})
            elif name == "word_control":
                if (self.owner != "local" or not word.command(req.goal)
                        or proposal.args != {"target": word.command(req.goal)} or not self.device.is_word(t.window)):
                    raise ValueError("action_mismatch")
                if self.device.enabled and not self.args.allow_click:
                    raise ValueError("click_disabled")
                action = Action(name, proposal.args.copy())
            elif name in ("press_key", "switch_tab", "open_document"):
                if self.owner != "local" or direct(req.goal) != (name, proposal.args):
                    raise ValueError("action_mismatch")
                count = proposal.args.get("count", 1)
                if name == "press_key" and (proposal.args["key"] not in KEY_NAMES or not 1 <= count <= 20):
                    raise ValueError("invalid_arguments")
                action = Action(name, proposal.args.copy(), count)
            elif name == "arrow":
                if req.general and not self.device.is_browser(t.window):
                    raise ValueError("browser_required")
                action = Action("press_key" if req.general else "arrow", proposal.args.copy())
            else:
                action = self._action(t, name, proposal.args.copy())
            if visual is not None:
                if (not self.ocr or self.owner != "visual" or req.fallback != "desktop_lookup"
                        or req.general or not self.args.allow_click or visual.window != t.window
                        or name != "click" or not grounding.contains(visual.bounds, visual.point)
                        or self.device.is_web_window(t.window)):
                    raise ValueError("unsafe_target")
                action = replace(action, visual=visual)
            elif control is not None:
                action = replace(action, control=control)
            elif name == "click" and candidate_label:
                if not self.cache or not captured_after(self.cache[0].frame, self.input_at):
                    raise ValueError("target_changed")
                action = replace(action, candidate=(candidate_label, self.cache[0].frame))
            self.more = (req.general and name != "stop") or (
                self.owner == "model" and name in ("arrow", "move", "scroll", "navigate")
                and (game or bool(SEARCH.fullmatch(req.goal)) or proposal.more is True))
            if req.failure and getattr(self.args, "phase3", False):
                # The failed local command authorized a single operation. Its
                # replacement receipt completes it without creating a new goal.
                self.more = False
            if (self.more or name in WEB) and self.task_until is None:
                self.task_until = (t.endpoint or clock()) + 90
            if req.general and self.intent >= (self.work.limit if self.work else 15) and name != "stop":
                raise ValueError("task_limit")
            if req.desktop:
                target = req.desktop.bind(name, action.args)
                # Only observable semantic progress permits a return to a previous control.
                signature = (req.goal, name, target.window.hwnd, target.identity,
                             action.args.get("operation"), target.state, req.desktop.context)
                if signature in self.tried:
                    raise ValueError("task_stalled")
                self.tried.add(signature)
            if req.general and name in (*WEB, "open_application", "click", "move", "switch_tab", "switch_window"):
                # Repeated scrolling and game moves have their own visual checks.
                scope = None if name in (*WEB, "open_application") else req.scene
                if name == "web_search" and self.work and self.work.count:
                    scope = self.work.attempts
                if req.choices:
                    signature = (req.goal, name, choice.window.hwnd, choice.tab.identity if choice.tab else ())
                else:
                    signature = (req.goal, scope, name, tuple(sorted(action.args.items())))
                if signature in self.tried:
                    raise ValueError("task_stalled")
                self.tried.add(signature)
            t.verify_change = action.name == "click" or req.general and name == "arrow"
            if ((SEARCH.fullmatch(req.goal) and name == "navigate") or
                    ((req.general or SEARCH.fullmatch(req.goal)) and action.count > 4)):
                raise ValueError("action_mismatch")
            self.device.check(action)
            # Classify the validated action here, independently of the parser or
            # model that produced it. Never demote an already bound game key.
            if action.name in ("press_key", "arrow", "navigate"):
                key = action.args["key"]
                direction = key in BOARD_KEYS
                board = direction and (action.name == "arrow" or t.board_only or req.key_scope == "board"
                                       or bool(self.key_capabilities)
                                       or getattr(self.device, "on_board", lambda _: False)(t.window))
                if board and callable(getattr(self.device, "confirm_board", None)):
                    if not self.device.on_board(t.window):
                        raise ValueError("board_missing")
                    if name == "arrow":
                        # A model move depends on the planned board, including
                        # when it is a subtask of a general browser goal.
                        action = replace(action, name="arrow")
                    region = getattr(self.device, "game_region", None)
                    req = replace(req, key_scope="board", direction=key,
                                  viewport=req.viewport or (region(t.window) if region else None))
                elif not board and req.key_scope:
                    raise ValueError("action_mismatch")
            if self.committed or self.commands.full():
                raise ValueError("executor_busy")
            self.phase = "executing"
            self.decision_ms = round((clock()-self.decision_at)*1000, 3)
            self.last_action = name
            if name == "open_application":
                t.app_info = {}
                t.app_route = None
            self.workflow_title = control.name if self.work and control else ""
            if name == "click":
                source = "named" if control else "candidate" if action.candidate else "coordinate"
                self.click_info = {"click_source": visual.source if visual else source}
            self.action_label = name + " " + action.args["key"] if name in ("arrow", "press_key") else name
            if name == "window_control":
                self.action_label += " " + action.args["operation"]
            if name == "word_control":
                self.action_label += " " + action.args["target"]
            if name == "browser_history" or req.general and name in (
                    "click", "move", "navigate", "scroll", "open_site", "open_application"):
                self.action_label += " " + " ".join(str(v) for v in action.args.values())
            self.steps_before = t.steps
            self._commit(req)
            if not t.tool:
                t.tool, t.name = clock(), name
            self.commands.put_nowait((req, t, action))
        except ValueError as exc:
            if str(exc) == "action_mismatch" and isinstance(proposal, Proposal):
                safe_name = proposal.name if proposal.name in (*WEB, "open_application", "navigate",
                    "press_key", "click", "move", "scroll", "list_windows", "list_tabs") else "other"
                self.log.write("proposal_rejected", dict(turn=t.token, request=req.serial,
                               action=safe_name, reason="action_mismatch"))
                if req.work and not (req.fallback or req.desktop or req.app_choices or req.choices or self.committed):
                    self._continue_work(req, "action_mismatch")
                    return
            if (getattr(self.args, "phase3", False) and not self.committed
                    and isinstance(proposal, Proposal) and isinstance(proposal.args, dict)
                    and proposal.name in (*WEB, "open_application", "navigate", "switch_target",
                                          "switch_window", "switch_tab", "click", "move", "scroll")):
                result = recovery.ExecutionResult(proposal.name, str(exc), t.window,
                                                  arguments=proposal.args.copy())
                if self._recover(req, result, stage="admission"):
                    return
            self.finish(t, str(exc))

    def before_step(self, turn, frame, action, index):
        if index == 0 or action.input_scope == "board":
            self._check(self.committed, local=not action.mark and action.name in ("click", "move", "scroll"))
            if self.committed.scene != self.scene:
                self._check_reference(self.committed.goal)
            if action.name in ("click", "move") and not action.mark and not same_patch(
                    frame, self.latest, action.args):
                raise ValueError("target_changed")
            if action.input_scope == "board":
                if action.args["key"] != self.committed.direction or not self.device.on_board(turn.window):
                    raise ValueError("board_context_changed")
            if self.stream_speech is not None and self.stream_speech.on_board:
                if (action.name != "press_key" or action.count != 1
                        or action.args["key"] not in BOARD_KEYS
                        or (self.committed.key_scope and action.args["key"] != self.committed.direction)):
                    raise ValueError("action_mismatch")
                if not self.device.on_board(turn.window):
                    raise ValueError("board_missing")
            if self.last_action == "click":
                self.click_info["check_frame_age_ms"] = round((clock() - self.latest.at)*1000, 3)
        elif self.device.focus() != turn.window:
            raise ValueError("lost_focus")
        if self.stream_speech is not None and not self.stream_speech.on_board:
            if action.name != "scroll" or not self._web_target(self.stream_speech):
                raise ValueError("target_changed")

    def _after_input(self):
        self.input_at = clock()
        self.board_quiet_until = (self.input_at + 1.5 if self.committed and self.committed.key_scope else 0.)
        if self.last_action in ("open_site", "web_search", "browser_history", "switch_window",
                                "switch_tab", "open_application"):
            # The next UIA sample describes the destination, not a user focus
            # change relative to the source view from before this navigation.
            self.ui_state, self.ui_sampled = None, 0.
        if self.ocr:
            self.ocr.after = 0.
        self.changed_at = self.input_at
        req = self.committed
        if req:
            stamp = self.current.step_dispatch or self.current.dispatch
            if not stamp or stamp < self.decision_at:
                stamp = self.input_at
            self.flow.dispatch(req, self.current.steps - self.steps_before)
            self.session.timeline.dispatched(self.scene, req.serial, self.speech_id, stamp)
        self.ui_next = 0
        self.cache = None
        self._abort("prepare")
        if refresh := getattr(self.screen, "request_frame", None):
            refresh()

    def before_verify(self, turn):
        if turn is self.current and not self.done.is_set():
            if self.device.enabled:
                streaming = self.stream_speech is not None and self.stream_speech.on_board
                if streaming or self.committed.key_scope == "board":
                    detail = dict(turn=turn.token, index=self.intent, step=turn.steps,
                                  capability_reused=self.key_reused, check_ms=self.key_check_ms,
                                  grid_located=self.board_grid is not None,
                                  grid_hint_hit=self.grid_hint_hit, grid_check_ms=self.grid_check_ms,
                                  baseline_valid=turn.board_sample_valid,
                                  crossed_repaint=self.committed.scene != self.scene)
                    if streaming:
                        received = self.stream_times[self.intent-1]
                        detail["transcript_to_dispatch_ms"] = round((turn.step_dispatch-received)*1000, 2)
                    self.log.write("board_key", detail)
                self._after_input()
            self.phase = "verifying"

    async def _desktop_task(self, turn, action):
        if not isinstance(action, Action):
            from .papers import Task
            # Native document tasks verify their own page and control identities.
            if self.device.focus() != turn.window:
                return "lost_focus"
            return await Task(self, turn, action).run()

        def current(window=None):
            return (self.accepting and self.current is turn and not self.done.is_set() and
                    self.ready.is_set() and clock() < self.deadline(turn) and
                    self.device.focus() == (turn.window if window is None else window) and not self.device.quit())

        await self.ready.wait()
        if not current():
            return "lost_focus"
        self._check(self.committed, local=self.committed.fixed_search(action))
        if self.stream_speech is not None:
            if action.name != "browser_history" or not self._web_target(self.stream_speech):
                raise ValueError("target_changed")
        if self.committed.desktop or action.name == "calculate":
            ticket = self.committed

            def alive():
                return (self.accepting and self.current is turn and self.committed is ticket
                        and not self.done.is_set() and self.ready.is_set()
                        and clock() < self.deadline(turn) and not self.device.quit())

        if action.name == "calculate":
            plan = calculation.parse(tasks.EXPLICIT.sub("", ticket.goal))
            self.emit("action", "Windows Calculator" if self.device.enabled else "Preview  ·  Calculator")
            status, result = await self.device.calculate(turn, plan, current, alive, self.deadline(turn))
            if alive() and status == "verified":
                self.emit("answer", plan.expression + " = " + result)
            return status
        if self.committed.desktop:
            snapshot = self.committed.desktop
            target = snapshot.bind(action.name, action.args)
            prefix = "" if self.device.enabled else "Preview  ·  "
            self.emit("action", prefix + self.action_label + "  ·  " + target.label)
            return await self.device.desktop_action(turn, snapshot, action,
                                                    lambda: alive() and current(), alive)
        if self.committed.choices:
            choice = self.committed.choices[action.args["index"]]
            self.emit("action", ("Switch to  ·  " if self.device.enabled else "Preview  ·  ") + choice.label)
            return await self.device.switch_choice(turn, choice, current)
        if action.name == "word_control":
            target = action.args["target"]
            label = word.LABELS[target][-1]
            app = word.editor(turn.window)
            if not app:
                raise ValueError("lost_focus")
            self.log.write("office", dict(turn=turn.token, editor=app, control=target))
            summary = app + "  ·  " + label
            self.emit("action", ("" if self.device.enabled else "Preview  ·  ") + summary)
            result = await word.execute(self.device, turn, target, current, document=self.document)
            if result == "save_prompt":
                self.emit("action", summary + "  ·  Check the save dialog")
            elif current() and result in ("verified", "dispatched"):
                status = "Verified" if result == "verified" else "Shortcut sent"
                self.emit("action", summary + "  ·  " + status)
            return result
        if action.name in WEB:
            label = {"open_site": "Open website", "web_search": "Search the web",
                     "type_text": "Fill focused web field", "browser_history": "Browser"}[action.name]
            if action.name == "browser_history":
                label += " " + action.args["direction"]
            if action.name == "web_search":
                req = self.committed
                explicit = tasks.search.targeted(tasks.EXPLICIT.sub("", req.goal))
                if explicit and explicit[0] in tasks.search.PROVIDERS:
                    state = Environment(turn.window)
                else:
                    state = await self._environment(turn.window)
                if not current():
                    return "lost_focus"
                self._check(req, local=req.fixed_search(action))
                plan = self.session.search_plan(req, action.args["query"], state)
                if req.work and req.work.count and self.workflow_engine:
                    # A detail page or a focused site search box must not reroute
                    # a return to the original results. Keep the current tab guard.
                    plan = tasks.search.Plan(self.workflow_engine, "task_engine", state.address)
                action = replace(action, search_plan=plan)
                label += "  ·  " + plan.engine
                self.log.write("search_route", dict(turn=turn.token, engine=plan.engine, source=plan.source))
            self.emit("action", ("" if self.device.enabled else "Preview  ·  ") + label)
            result = await self.device.web_action(turn, action, current)
            if turn is self.current and not self.done.is_set() and result == "page_ready":
                if action.name == "open_site":
                    self.session.verified_page(turn.token, self.device.focus(), action.args["site"])
                elif action.name == "web_search" and action.search_plan.engine in tasks.search.PROVIDERS:
                    if self.work and self.work.count:
                        self.workflow_engine = action.search_plan.engine
                    url = tasks.search.PROVIDERS[action.search_plan.engine].endpoint
                    self.session.verified_page(turn.token, self.device.focus(), url)
            return result
        if action.name == "switch_tab":
            target = action.args["target"]
            self.emit("action", ("Switch tab  ·  " if self.device.enabled else "Preview tab  ·  ")
                      + target.removeprefix("title:"))
            status, title = await self.device.switch_tab(turn, target, current)
            if self.current is turn and not self.done.is_set():
                self.emit("action", ("Selected  ·  " if self.device.enabled else "Preview  ·  ")+title)
            return status
        from pathlib import Path
        folders = getattr(self.args, "document_dirs", (Path.home()/"Documents", Path.home()/"Desktop"))
        ref = (self._document_binding(self.committed, action.args)
               if getattr(self.args, "phase3", False) else None)
        if not ref:
            path = await asyncio.to_thread(resolve_document, action.args, self.document,
                                           getattr(self.args, "notes_dir", "runs/notes"), folders)
        await self.ready.wait()
        if not current():
            return "lost_focus"
        if ref:
            if not any(o is ref for o in self._outputs(action.args["query"])):
                return "target_changed"
            path = ref.checked()
        self.emit("action", ("Opening  ·  " if self.device.enabled else "Preview  ·  ")+path.name)
        if not self.device.enabled:
            if ref:
                self.emit("agent_output", ref.job)
            return "preview"
        status = await self.device.open_document(turn, path, current)
        if self.current is turn and not self.done.is_set() and status in ("document_ready", "dispatched"):
            self.document = path
            self.emit("opened_document", str(path))
        return status

    async def prepare_key(self, turn, action, index):
        req = self.committed
        if req is None or turn is not self.current:
            raise ValueError("stale_request")
        if req.key_scope == "board":
            if action.name not in ("arrow", "press_key") or action.args["key"] != req.direction:
                raise ValueError("action_mismatch")
            locate = getattr(self.device, "board_evidence", None)
            self.grid_check_ms = 0.
            self.grid_hint_hit = False
            turn.board_sample_valid = None
            if locate and self.device.enabled:
                # Geometry is evidence only. Resolve it off the audio loop and
                # perform the native focus check last, immediately before input.
                frame = self.screen.read()
                if frame.window != turn.window or self.device.focus() != turn.window:
                    raise ValueError("lost_focus")
                hint = self.board_grid
                if (not hint and action.name == "press_key" and self.board_hint
                        and self.board_hint[:2] == (req.context, req.viewport)):
                    hint = self.board_hint[2]
                started = clock()
                async with asyncio.timeout(self.deadline(turn) - clock()):
                    grid = await asyncio.to_thread(locate, frame, req.viewport, hint)
                if req is not self.committed:
                    raise ValueError("stale_request")
                self.grid_check_ms = round((clock()-started)*1000, 2)
                self.grid_hint_hit = bool(hint and grid is hint)
                self.board_grid = grid
                if grid is None and action.name == "arrow":
                    raise ValueError("board_not_located")
            await self._confirm_direction(req, turn)
            return replace(action, input_scope="board", evidence_box=self.board_grid)
        # Ordinary shortcuts must stay in the original editor, terminal, web field
        # or Word control. No refocusing or implicit switching into a game.
        read = getattr(self.device, "read_key_focus", None)
        if read:
            async with asyncio.timeout(self.deadline(turn) - clock()):
                state = await asyncio.to_thread(read, turn.window)
            if req is not self.committed:
                raise ValueError("stale_request")
            expected = self.key_focus or req.ui_state
            if not state or (expected and state != expected):
                raise ValueError("key_focus_changed")
            self.key_focus = state
        return replace(action, input_scope="focused")

    async def _confirm_direction(self, req, turn):
        """One native check per key. A cached binding only avoids rediscovering the target."""
        self.key_reused = False
        self.key_check_ms = 0.
        confirm = getattr(self.device, "confirm_board", None)
        if not confirm:
            return
        await self.ready.wait()
        if req is not self.committed:
            return
        started = clock()
        binding = self.key_capabilities
        recheck = getattr(self.device, "recheck_board", None)
        bind = getattr(self.device, "bind_board", None)
        expected = req.ui_state[5] if req.ui_state and len(req.ui_state) == 6 else None
        recovered = False
        deadline = self.deadline(turn)

        def current():
            return (self.accepting and req is self.committed and self.current is turn
                    and not self.done.is_set() and self.ready.is_set() and not self.device.quit()
                    and self.flow.context_scene <= req.scene and self.device.focus() == turn.window
                    and self._same_context(req, turn.window) and clock() < deadline)

        if binding and not binding.allows(req, self.flow.context_scene):
            raise ValueError("board_context_changed")
        try:
            async with asyncio.timeout(deadline - started):
                if binding and recheck:
                    identity = await asyncio.to_thread(recheck, turn.window, binding.identity)
                elif bind and not binding:
                    identity, recovered = await asyncio.to_thread(bind, turn.window, expected, current)
                else:
                    identity = await asyncio.to_thread(confirm, turn.window)
        except (ValueError, OSError) as exc:
            # Report only fixed reason codes, never an address, UI text or a native ID.
            if req is self.committed:
                reason = str(exc) if isinstance(exc, ValueError) and str(exc).isidentifier() else "board_unavailable"
                self.log.write("board_guard", dict(turn=req.turn, index=req.intent,
                               stage="recheck" if binding else "bind", reason=reason,
                               check_ms=round((clock()-started)*1000, 2)))
            raise
        if req is not self.committed:
            return
        if not self.ready.is_set() or self.device.quit():
            raise ValueError("interrupted")
        if req.key_scope and (not isinstance(identity, tuple) or not identity):
            raise ValueError("board_unavailable")
        if binding and identity != binding.identity:
            raise ValueError("board_document_changed")
        if req.key_scope and req.ui_state and len(req.ui_state) == 6 and identity != req.ui_state[5]:
            raise ValueError("board_document_changed")
        if req.key_scope and (not binding or binding.context != req.context):
            self.key_capabilities = KeyCapabilities(req.key_scope, BOARD_KEYS, req.turn,
                                                    self.flow.context_scene, req.context,
                                                    req.viewport, identity)
        self.key_reused = binding is not None
        self.key_check_ms = round((clock() - started) * 1000, 2)
        if recovered:
            self.log.write("board_guard", dict(turn=req.turn, index=req.intent, stage="bind",
                           reason="focus_restored", check_ms=self.key_check_ms))

    async def _refresh_link(self, req, turn, action):
        try:
            return await self._refresh_gpt_link(req, turn, action)
        except ValueError as exc:
            if str(exc) != "target_changed" or not action.control.indexed:
                raise
        # A numbered result may have shifted as a late image loaded. Retry
        # observation once, only before any hover or input has been sent.
        old = action.control
        self._check(req, local=True)
        if req is not self.committed or not self._owned(req) or not self.ready.is_set():
            raise ValueError("stale_request")
        if not old.identity or not old.href or not req.work or req.pointer or action.mark or action.visual:
            raise ValueError("target_changed")
        async with asyncio.timeout(min(1.3, self.deadline(turn)-clock())):
            state = await self._environment(turn.window)
            if not state.browser or state.window != turn.window or state.address != old.page:
                self.click_info["link_change"] = "page"
                raise ValueError("target_changed")
            links = await asyncio.to_thread(self.device.visible_links, turn.window, same_site=False)
            matches = [c for c in links if c.identity == old.identity and c.window == old.window
                       and c.kind == old.kind and c.href == old.href and c.name == old.name]
            if len(matches) != 1:
                self.click_info["link_change"] = "identity_or_destination"
                raise ValueError("target_changed")
            current = matches[0]
            dx, dy = current.point[0]-old.point[0], current.point[1]-old.point[1]
            if (not 0 < max(abs(dx), abs(dy)) <= 12
                    or tuple(a-b for a, b in zip(current.bounds, old.bounds)) != (dx, dy, dx, dy)):
                self.click_info["link_change"] = "geometry_or_hit"
                raise ValueError("target_changed")
            start = clock()
            await asyncio.to_thread(self.device.check_control, turn.window, current)
            if await self._environment(turn.window) != state:
                self.click_info["link_change"] = "page"
                raise ValueError("target_changed")
        self._check(req, local=True)
        fresh = self.latest
        if req is not self.committed or not self._owned(req) or not self.ready.is_set():
            raise ValueError("stale_request")
        if (not captured_after(fresh, max(start, self.input_at, self.ui_changed))
                or not self.device.safe_video(fresh) or not self._same_context(req, turn.window)):
            raise ValueError("stale_screen")
        rect = getattr(self.screen, "rect", None)
        if not rect or not unchanged_control(req.frame, fresh, old.bounds, current.bounds, rect):
            self.click_info["link_change"] = "pixels"
            raise ValueError("target_changed")
        self.click_info["link_change"] = "translation_verified"
        rebound = _GPTLink(**vars(current), page=old.page, indexed=True)
        return fresh, replace(action, control=rebound, args={"x": current.x, "y": current.y},
                              candidate=(current.name, fresh))

    async def _refresh_gpt_link(self, req, turn, action):
        """Renew the execution frame, keeping the original ticket and target evidence."""
        link = action.control
        if (not link.identity or not link.href or req.pointer or action.mark or action.visual
                or action.candidate or getattr(req.frame, "inset", None)):
            # A pointer, inset or independently cached target retains its
            # original frame and all existing age limits.
            return req.frame, action
        self.before_step(turn, req.frame, action, 0)
        state = await self._environment(turn.window)
        if not state.browser or state.window != turn.window or state.address != link.page:
            raise ValueError("target_changed")
        if req is not self.committed or not self._owned(req) or not self.ready.is_set():
            raise ValueError("stale_request")
        started = clock()
        # Desktop.check_control forces a new capture, then hit-tests the exact
        # runtime ID, name, href, rectangle and focused document at the old point.
        # Controller._perform repeats that check after hover, before dispatch.
        try:
            async with asyncio.timeout(min(self.args.timeout, self.deadline(turn) - started)):
                await asyncio.to_thread(self.device.check_control, turn.window, link)
        except TimeoutError as exc:
            raise ValueError("label_unavailable") from exc
        if req is not self.committed or not self._owned(req) or not self.ready.is_set():
            raise ValueError("stale_request")
        self.before_step(turn, req.frame, action, 0)
        fresh = self.latest
        if not captured_after(fresh, max(started, self.input_at, self.ui_changed)):
            raise ValueError("stale_screen")
        if not self.device.safe_video(fresh) or not self._same_context(req, turn.window):
            raise ValueError("target_changed")
        self.click_info["gpt_reference_age_ms"] = round((clock()-req.frame.at)*1000, 3)
        # Screen.point compares the entire control against both frames, even
        # if a label well outside the 36px center patch changed during planning.
        return fresh, replace(action, candidate=(link.name, req.frame))

    async def execute(self):
        while True:
            req, turn, action = await self.commands.get()
            if req is not self.committed or not self.flow.acquire(req):
                continue
            baseline = (turn.steps, turn.dispatch, turn.step_dispatch)
            name = self.last_action
            try:
                if (req.ui_state is not None and isinstance(action, Action)
                        and action.name in ("move", "click", "word_control", "type_text")):
                    async with asyncio.timeout(min(.5, self.args.timeout)):
                        state = await asyncio.to_thread(self.device.read_ui_state, turn.window)
                    if req is not self.committed:
                        continue
                    if state != req.ui_state:
                        raise ValueError("target_changed")
                if isinstance(action, Action) and action.name not in ("switch_tab", "switch_window", "open_document", "word_control", "calculate", *WEB, *DESKTOP_TOOLS):
                    if action.visual:
                        async with asyncio.timeout(self.args.timeout):
                            await asyncio.to_thread(self.device.check_visual, turn.window, action.visual)
                    elif action.name == "click" and action.mark is None and action.control is None:
                        async with asyncio.timeout(self.args.timeout):
                            target = await asyncio.to_thread(self.device.bind_click, turn, req.frame,
                                                             action, navigation=req.general)
                        if not isinstance(target, NamedControl) or target.window != turn.window:
                            raise ValueError("unsafe_target")
                        action = replace(action, control=target)
                    if action.name == "press_key":
                        key = action.args["key"].title()
                        self.emit("action", ("Press  ·  " if self.device.enabled else "Preview  ·  ")
                                  + key + (f" × {action.count}" if action.count > 1 else ""))
                    frame = req.frame
                    if action.name == "click" and isinstance(action.control, _GPTLink):
                        frame, action = await self._refresh_link(req, turn, action)
                    status = await self._perform(turn, frame, action)
                    if action.name == "press_key" and turn is self.current and not self.done.is_set():
                        if status == "verified":
                            self.emit("action", key + "  ·  Board changed")
                        elif status == "board_stalled":
                            self.emit("action", key + "  ·  Board unchanged. Try another direction.")
                        elif status == "dispatched":
                            self.emit("action", key + "  ·  Key sent to foreground app")
                else:
                    async with asyncio.timeout_at(asyncio.get_running_loop().time() +
                                                  max(0, self.deadline(turn)-clock())):
                        self.active_task = turn_job(turn, self._desktop_task(turn, action))
                        try:
                            status = await self.active_task
                        except asyncio.CancelledError:
                            if asyncio.current_task().cancelling():
                                raise
                            continue
                        finally:
                            self.active_task = None
            except TimeoutError:
                status = "task_limit"
            except (ValueError, OSError) as exc:
                status = str(exc) if isinstance(exc, ValueError) and str(exc).isidentifier() else "os_error"
            except Exception as exc:
                self.log.write("action_error", {"error": type(exc).__name__})
                status = "document_error" if not isinstance(action, Action) else "os_error"
            window = self.device.focus()
            if req.choices and status == "verified" and window != req.choices[action.args["index"]].window.hwnd:
                status = "lost_focus"
            receipt = self.flow.live
            result = recovery.ExecutionResult.observe(
                status, action=name, window=window, inputs=max(0, turn.steps-baseline[0]),
                dispatched=((turn.dispatch, turn.step_dispatch) != baseline[1:]
                            or bool(receipt and receipt.request == req.serial
                                    and receipt.state in ("saved", "dispatched"))),
                arguments=action.args.copy() if isinstance(action, Action) else {})
            self.post(Event("executed", req, result))

    async def dispatch(self):
        try:
            while True:
                self.tick()
                if self.device.quit():
                    raise Shutdown()
                try:
                    _, _, event = await asyncio.wait_for(self.events.get(), .015)
                except TimeoutError:
                    continue
                self.handle(event)
        finally:
            self.accepting = False
            if self.ocr:
                self.ocr.close()
            if self.voice:
                self.voice.cancel_review()
                self.voice.drop_prefix()
            self.cancel("session_closed")
            for job in list(self.jobs):
                job.cancel()
            await asyncio.gather(*self.jobs, return_exceptions=True)
