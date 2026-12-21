"""Live voice intake. Acoustic onset pauses input; semantic commitment replaces a task."""
import asyncio
from array import array
from collections import deque
from dataclasses import dataclass, field, replace
import math
import re
import unicodedata

from .audio import Chunk, MS, PERIOD, SILENCE, Vad
from .metrics import clock
from .intent import Intent, resolve
from . import academic, conversation, diagnostics, objectives, recovery, relay
from .papers import copies_abstract, openreview_stage
from .qwen_asr import GEMINI_MODEL
from .intent_plan import Plan, browser_prefix
from .routing import BLOCK, NEGATIVE, SEPARATOR, STOP, label_key, personal_label, phrase, route
from .shortcuts import DIRECTIONS, direct, history_direction, keyboard
from .switching import request as switch_request
from .apps import KNOWN_NAMES, normalize as app_name, public_label
from .search import targeted
from .tasks import describes_app
from .desktop_actions import window_intent, element_intent
from . import calculation, command_library, desktop_actions
from .tasks import SENSITIVE, TASK, destination, shortcut
from .word import command as word_command


FILLERS = {"", "um", "uh", "hmm", "ah", "oh", "ok", "okay", "嗯", "啊", "呃", "哦", "唉", "喂"}
# The full ACL → Word command takes about 15 s even with the default Windows voice.
MAX_UTTERANCE_SECONDS = 28
REVIEW_FRAMES = 8000 // MS
CHOICE_SECONDS = 8
OPTION_NUMBERS = {word: i for i, words in enumerate(zip("一二三四", "1234", ("one", "two", "three", "four")))
                  for word in words}
FAST_MODEL = "gemini-transcribe-live-1"
BOARD_HISTORY_MS = 80
EARLY_GUARD = .20
PREFIX = {"open", "click", "click on", "move to", "go to", "please", "can you", "play",
          "打开", "帮我打开", "请帮我", "帮我", "点一下", "点击", "帮我点击", "帮我玩", "移动到"}
COMMAND = re.compile(
    r"^(?:(?:open|go to|switch|launch|bring|start|click|tap|single|left|move|hover|point|scroll|"
    r"page|next|previous|play|continue|keep|help|search|find|look|show|locate|read|select|navigate|"
    r"run|press|type|close|go|visit|tell|which|what|how|where|why|repeat|pause|resume|pick|choose|"
    r"copy|save|write|append|replace|change|summari[zs]e|explain)\b|"
    r"(?:请|帮我|给我|你|找|搜|打|开|启动|切|点|选|移|指|滑|滚|上|下|往|向|翻|进|回|到|看|读|"
    r"玩|开始|继续|自动|页面|网页|屏幕|把|让|告诉|在|按|输入|用|试|再|去|显示|查看|关闭|定位|放|如何|怎么|"
    r"替我|随便|随机|将|复制|保存|总结|解释|概括|写入|拷贝))")
STOP_WORDS = STOP | {"暂停", "先停下", "别点了", "停一下吧", "stop now", "please stop", "stop it",
                     "stop playing", "stop scrolling", "stop please", "cancel that", "never mind"}

# Whole-utterance homophones only, gated again at dispatch on the same board.
BOARD_TRANSCRIPTS = {"享有": "向右", "向佑": "向右", "向佐": "向左", "相左": "向左"}

# Interim transcripts are cumulative. Only consume a complete sequence of
# direction words, never a direction embedded in a longer desktop command.
_BOARD_WORD = re.compile(r"(?:向|往)?\s*([上下左右])|(?:up|down|left|right)(?![a-z])")
_BOARD_SEPARATOR = re.compile(r"[\s,.!?。！？、;；]*")


def board_directions(text, *, partial=False, counted=False):
    if not partial:
        seed = command_library.lookup(text, board=True)
        if seed and seed.kind == "direction":
            text = seed.command
        elif counted and seed and seed.kind == "repeat":
            # Only an exact, complete phrase can extend an already issued
            # prefix. Leave the strict partial grammar unchanged.
            _, params = keyboard(seed.command)
            return [params["key"]] * params["count"]
    text = normalize(text)
    if partial:
        # A partial may already include the start of the *next* word.
        text = re.sub(r"(?:[向往]|\b(?:u|d|do|dow|l|le|lef|r|ri|rig|righ))$", "", text)
    keys = []
    pos = 0
    while pos < len(text):
        word = _BOARD_WORD.match(text, pos)
        if not word or len(keys) >= 32:
            return []
        keys.append(DIRECTIONS[word[1]] if word[1] else word[0])
        pos = _BOARD_SEPARATOR.match(text, word.end()).end()
    return keys


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split()).strip(" 。,.!?，！？…")


_WEB_BREAK = re.compile(r"(" + SEPARATOR.pattern + r"|再(?=前进|后退|上滚|下滚)|[,。.;、；!?]+"
                        r"|(?<=前进|后退|滚动|滑动)\s*(?=前|后|[向往]|[上下][滚滑]))")
_WEB_TAIL = re.compile(r"然|接|再|向|往|前|后|[向往]?[上下]|go|scroll|and|and then")


def web_units(text, *, partial=False):
    """Canonical history steps and individual wheel ticks in a cumulative transcript."""
    text = normalize(text)
    if not text or len(text) > 400 or BLOCK.search(text) or NEGATIVE.search(text):
        return []
    if partial:
        # A count may arrive before its classifier, e.g. 向下滚动三 → 向下滚动三格.
        text = re.sub(r"(?<=[滚滑动])[一两二三四五六七八九十\d]+$", "", text)
    pieces = _WEB_BREAK.split(text)
    units = []
    explicit = False
    clauses = 0
    for index, piece in enumerate(pieces):
        piece = piece.strip()
        if index % 2:
            explicit |= bool(SEPARATOR.search(piece) or piece.startswith("再"))
            continue
        if not piece or (partial and index == len(pieces)-1 and _WEB_TAIL.fullmatch(piece)):
            continue
        clauses += 1
        if clauses > 5 or re.search(r"(?<!一)点|按", piece):
            return []
        goal = phrase(piece)
        if direction := history_direction(goal):
            # Repeated ASR words count once unless an explicit connector separates them.
            if units and direction == units[-1] and not explicit:
                continue
            units.append(direction)
        elif re.search(r"[上下][滚滑]|\b(?:up|down)\b", goal):
            try:
                owner, action = route(goal, None, "", ())
            except ValueError:
                return []
            if (owner != "local" or not action or action.name != "scroll"
                    or not 1 <= action.args["steps"] <= 20):
                return []
            units.extend(["scroll " + action.args["direction"]] * action.args["steps"])
        else:
            return []
        explicit = False
    return units


def classify(text, intent=None):
    norm = normalize(text)
    if norm in STOP_WORDS:
        return "stop"
    if norm in FILLERS:
        return "noise"
    if norm in PREFIX or norm.endswith((" then", "然后", "接着")):
        return "prefix"
    try:
        intent = resolve(text, intent)
        parts = intent.parsed
        if isinstance(parts, Plan):
            return "command"
        if (intent.write or intent.draft or direct(parts[0]) or word_command(parts[0]) or switch_request(parts[0])
                or intent.calculation or (parts[0] != text and calculation.parse(parts[0])) or desktop_actions.outcome_request(text)
                or window_intent(parts[0]) or element_intent(parts[0])
                or personal_label(parts[0]) or targeted(parts[0])):
            return "command"
    except ValueError as exc:
        return "check" if str(exc) == "voice_check" else "blocked"
    if parts == ("停止",):
        return "stop"
    if re.match(r"^(?:abstract|摘要|粘贴|paste\b)", norm) and copies_abstract(text):
        return "command"
    return "command" if COMMAND.match(parts[0].casefold()) or TASK.match(parts[0]) else "unknown"


class Gate:
    """Estimate the noise floor on quiet frames only. Preserve low-energy word endings."""
    def __init__(self):
        self.floor = 36.
        self.hang = 0

    def apply(self, frame):
        samples = array("h", frame.pcm)
        rms = math.sqrt(sum(x*x for x in samples)/len(samples))
        threshold = max(72., self.floor*2.6)
        if rms < threshold:
            self.floor = max(16., min(360., self.floor*.96 + rms*.04))
        if rms > threshold:
            self.hang = 9
        else:
            self.hang = max(0, self.hang-1)
        return (frame if self.hang else Chunk(SILENCE, frame.end)), min(1., rms/2400), rms > threshold


@dataclass(eq=False)
class Speech:
    start: float
    last: float
    window: int
    audio: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(
        maxsize=MAX_UTTERANCE_SECONDS * 1000 // MS + 20))
    endpoint: float | None = None
    sent: float | None = None
    stopped: bool = False
    queued: bool = False
    queued_at: float | None = None
    dequeued_at: float | None = None
    final_at: float | None = None
    discarded: bool = False
    mark: object = None
    on_board: bool = False
    on_web: bool = False
    quick: bool = False
    transient: bool = False
    tentative: list[str] = field(default_factory=list)
    stream_units: list[str] = field(default_factory=list)
    review_at: float | None = None
    window_title: str | None = field(default=None, repr=False)
    sequence: int = 0
    view: object = field(default=None, repr=False)
    first_partial: float | None = None
    detected_at: float | None = None
    ended: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    channel: int | None = None
    asr_stage: str = "queued"
    first_sent: float | None = None
    acoustic: float = 0.
    short_endpoint: bool = False
    preview: object = field(default=None, repr=False)
    preview_count: int = 0
    review_audio: list[Chunk] | None = field(default=None, repr=False)
    trace: dict = field(default_factory=dict, repr=False)

    resolved: Intent | None = field(default=None, repr=False)

    def resolve(self, text):
        self.resolved = resolve(text, self.resolved)
        return self.resolved

    def follows_board(self, earlier):
        """Only extend an already recognized direction sequence in the same game."""
        return (self.quick and self.on_board and earlier is not None and earlier.quick
                and earlier.on_board and earlier.window == self.window
                and bool(earlier.stream_units) and earlier.endpoint is not None
                and earlier.start < self.start and not earlier.stopped)


@dataclass(frozen=True)
class SpeechQuestion:
    options: tuple = field(repr=False)
    window: int
    title: str | None = field(repr=False)
    generation: int
    scene: int
    revision: int
    expires: float
    require_intent: bool = False
    numbered_only: bool = False
    paper: object = field(default=None, repr=False)
    parent_speech_id: int = 0

    def resolve(self, text):
        reply = normalize(text)
        if not reply or BLOCK.search(reply) or NEGATIVE.search(reply):
            return None
        if self.paper:
            if classify(text) == "unknown" or re.match(r"^(?:主题是|主题为|关于|有关)", text):
                return academic.topic(text) or None
            return None
        if m := re.fullmatch(r"(?:选(?:择)?)?第([一二三四1-4])个|(?:choose |option )(one|two|three|four|[1-4])", reply):
            index = OPTION_NUMBERS[m[1] or m[2]]
            return self.options[index][1] if index < len(self.options) else None
        if self.numbered_only:
            return None
        return next((original for label, original in self.options
                     if label_key(reply) == label_key(label)), None)


class Voice:
    """One audio queue per utterance. Only accepted transcripts get a desktop turn."""
    def __init__(self, ctrl):
        self.ctrl = ctrl
        # Retain the longest onset history. Select the portion to send once
        # we know the foreground window and speech provider.
        self.racing = getattr(ctrl.args, "asr_lanes", 1) > 1
        self.raw_history = deque(maxlen=500 // MS) if getattr(ctrl.args, "asr_lanes", 1) == 4 else None
        self.vad = Vad(ctrl.args.silence_ms, ctrl.args.vad, history_ms=500 if self.racing else 320)
        self.gate = Gate()
        self.pending = set()
        self.queue = asyncio.Queue(maxsize=4)
        self.active = None
        self.prefix = None
        self.reviewing = None
        self.command_epoch = 0
        self.question = self.question_timer = None
        self.strong = 0
        self.frame_end = self.meter_at = 0
        self.since = float("-inf")
        self.signal = getattr(ctrl.args, "speech_event", lambda *args: None)

    def can_stream(self, speech):
        return all(p is speech or speech.follows_board(p) for p in self.pending)

    def update_hold(self):
        # Only the command sequence owning the current turn may run while
        # speech is pending. A new onset still pauses all input immediately.
        owner = self.ctrl.stream_speech
        if self.prefix or self.question or (self.pending and (owner is None or not self.can_stream(owner))):
            self.ctrl.ready.clear()
        else:
            self.ctrl.ready.set()

    def _rearm(self):
        self.active = None
        self.vad = Vad(self.ctrl.args.silence_ms, self.ctrl.args.vad, history_ms=500)
        self.gate.hang = self.strong = 0
        if self.raw_history is not None:
            self.raw_history.clear()

    def feed(self, frame):
        self.frame_end = frame.end
        # Preserve the short review clip before the noise gate substitutes silence.
        # VAD and the live lanes keep their existing timing and noise filtering.
        if self.raw_history is not None:
            if not self.vad.active:
                self.raw_history.append(frame)
            elif self.active and self.active.review_audio is not None:
                if len(self.active.review_audio) < REVIEW_FRAMES:
                    self.active.review_audio.append(frame)
                else:
                    self.active.review_audio = None  # never replay a clipped prefix
        frame, level, strong = self.gate.apply(frame)
        if frame.end-self.meter_at >= .08:
            self.signal("level", level)
            self.meter_at = frame.end
        self.strong = self.strong+1 if strong else 0
        active = self.active
        if active and active.short_endpoint and strong:
            # A continuation revokes the short boundary even before ASR catches up.
            active.short_endpoint = False
            self.vad.silence = max(600, self.ctrl.args.silence_ms) // MS
        if self.racing and active and active.discarded and active.stopped:
            if strong:
                active.acoustic = frame.end
            elif active.acoustic and frame.end - active.acoustic >= .099:
                # The recognizer can finish STOP before WebRTC exits its hangover.
                # Flush both histories and the native detector, never replay STOP.
                self._rearm()
                return
        if not self.vad.active and not strong:
            frame = Chunk(SILENCE, frame.end)
        # WebRTC can report speech for seconds on the gate's *digital zeros*.
        # Keep the normal tail for soft endings. After 280 ms without a strong
        # frame, do not let detector hangover restart the desktop silence timer.
        muted_tail = (self.racing and frame.pcm == SILENCE and not self.gate.hang
                      and (not active or (not active.quick and active.acoustic
                                          and frame.end - active.acoustic >= .279)))
        event = self.vad.push(frame, gated_silence=muted_tail)
        if not event:
            return
        kind, frames = event
        if kind == "start":
            if self.racing:
                self.ctrl.ready.clear()
                self.vad.silence = max(600, self.ctrl.args.silence_ms) // MS
            speech = self.active = Speech(frames[-2].end-PERIOD, frame.end, self.ctrl.device.focus())
            if self.raw_history is not None:
                speech.review_audio = list(self.raw_history)
                self.raw_history.clear()
            speech.detected_at = clock()
            session = self.ctrl.session.timeline
            speech.sequence = next(session.serials)
            speech.view = session.anchor(speech.start, speech.window)
            session.add("voice_started", speech.view.scene if speech.view else self.ctrl.scene,
                        at=speech.start, speech=speech.sequence)
            if speech.window and getattr(self.ctrl.device, "is_word", lambda _: False)(speech.window):
                # WPS can switch documents without changing its window handle.
                speech.window_title = self.ctrl.device.win.title(speech.window)
            if getattr(self.ctrl.device, "on_board", None):
                speech.on_board = self.ctrl.device.on_board(speech.window)
            if (not speech.on_board and speech.window
                    and getattr(self.ctrl.device, "on_web", lambda _: False)(speech.window)):
                speech.on_web = True
                speech.window_title = self.ctrl.device.win.title(speech.window)
            speech.quick = (not self.prefix and (speech.on_board or speech.on_web)
                            and (self.racing or self.ctrl.args.transcribe_model in (GEMINI_MODEL, FAST_MODEL)))
            history = (BOARD_HISTORY_MS if speech.quick else 320) if speech.on_board else 200
            if not self.racing:
                frames = frames[-(history // MS):]
            self.pending.add(speech)
            self.update_hold()
            self.signal("phase", "Hearing")
            self.energy_frames = min(self.strong, 2)
        else:
            speech = self.active
            if speech is None:
                return
            self.energy_frames += int(strong)
            if kind == "voice":
                speech.last = frame.end
        if speech.discarded:
            if kind == "end":
                self.active = None
            return
        if strong or kind == "start":
            speech.acoustic = frame.end
        if speech.audio.full() or frame.end-speech.start > MAX_UTTERANCE_SECONDS:
            self.reject(speech, "speech_too_long")
            return
        speech.audio.put_nowait((kind, frames))
        # Start transport one frame sooner. A two-frame noise burst still
        # cannot issue any input, even if the recognizer guesses a direction.
        speech.transient = self.energy_frames < 3
        early = not self.racing and speech.quick and speech.on_board and self.energy_frames >= 2
        if (not speech.transient or early) and not speech.queued:
            self.cancel_review()
            if self.queue.full():
                self.reject(speech, "audio_backlog")
                return
            speech.queued = True
            speech.queued_at = clock()
            self.queue.put_nowait(speech)
        if kind == "end":
            speech.endpoint = clock()
            speech.ended.set()
            self.ctrl.session.timeline.add("voice_ended", self.ctrl.scene, at=speech.last, speech=speech.sequence)
            self.active = None
            if not speech.queued:
                self.complete(speech, "noise")
                return
            if self.ctrl.timeline:
                speech.mark = self.ctrl.timeline.resolve(speech.window, speech.start, speech.last, self.since)
            self.since = speech.endpoint
            self.signal("phase", "Transcribing")

    def complete(self, speech, status):
        if (getattr(self.ctrl.args, "phase3", False)
                and status not in ("accepted", "noise", "check", "prefix", "superseded", "stopped",
                                   "repeat", "clarifying")):
            recovery.report(self.ctrl.log, recovery.ExecutionResult("speech", status, speech.window),
                            stage="intake", route="stop", request=speech.sequence,
                            speech_id=speech.sequence, reason="intake_ended")
        self.cancel_preview(speech)
        if status in ("superseded", "stopped"):
            self.clear_question()
        speech.review_audio = None
        speech.discarded = True
        if self.racing:
            speech.ended.set()
            if (self.active is speech and speech.stopped and speech.acoustic
                    and self.frame_end - speech.acoustic >= .099):
                self._rearm()
        self.pending.discard(speech)
        self.update_hold()
        now = clock()
        row = dict(status=status, speech_id=speech.sequence, voice_ms=round((speech.last-speech.start)*1000),
                   final_ms=round(((speech.review_at or now)-speech.endpoint)*1000) if speech.endpoint else None)
        if speech.detected_at is not None:
            row["start_to_detection_ms"] = round((speech.detected_at-speech.start)*1000)
        if speech.queued_at is not None and speech.dequeued_at is not None:
            row["asr_queue_ms"] = round((speech.dequeued_at-speech.queued_at)*1000)
        if speech.channel is not None:
            row["asr_channel"] = speech.channel
        if speech.first_sent is not None:
            row["start_to_first_send_ms"] = round((speech.first_sent-speech.start)*1000)
        if speech.first_partial is not None:
            row["start_to_partial_ms"] = round((speech.first_partial-speech.start)*1000)
        if speech.view is not None:
            row["anchor_age_ms"] = round((speech.start-speech.view.at)*1000)
            row["anchor_scene"] = speech.view.scene
        if speech.sent is not None and speech.final_at is not None:
            row["asr_end_to_final_ms"] = round((speech.final_at-speech.sent)*1000)
        if speech.review_at:
            row["interpret_ms"] = round((now-speech.review_at)*1000)
        if getattr(self.ctrl.args, "phase3", False):
            row.update(speech.trace)
            row.setdefault("route", "stream" if speech.stream_units else "intake")
        self.ctrl.log.write("speech", row)
        if not self.pending and not self.prefix and status != "accepted":
            self.signal("phase", "Listening" if self.ctrl.done.is_set() or not self.ctrl.current else "Working")

    def drop_prefix(self):
        if self.prefix:
            self.prefix[2].cancel()
            self.prefix = None
        self.update_hold()

    def clear_question(self):
        if self.question_timer:
            self.question_timer.cancel()
        self.question = self.question_timer = None
        self.update_hold()

    def _expire_question(self):
        paper = self.question and self.question.paper
        self.clear_question()
        if not self.pending and self.ctrl.accepting:
            self.signal("phase", "Listening")
            self.signal("action", "主题等待已结束，请重新说出检索指令。" if paper else
                        "Choice expired. Say the full command again.")

    def submit_research(self, speech, agents, spec):
        if spec.platform:
            speech.trace.update(platform=spec.platform, requested_count=spec.count)
        if spec.platform and not spec.topic:
            ctrl = self.ctrl
            self.clear_question()
            self.drop_prefix()
            speech.trace.update(route="research_topic")
            self.complete(speech, "clarifying")
            if self.pending or not ctrl.accepting:
                return
            self.question = SpeechQuestion((), speech.window, speech.window_title, ctrl.generation,
                                           ctrl.scene, ctrl.session.timeline.revision, clock()+15,
                                           paper=spec, parent_speech_id=speech.sequence)
            self.question_timer = asyncio.get_running_loop().call_later(15, self._expire_question)
            self.update_hold()
            self.signal("phase", "Choose")
            self.signal("question", f"要在{academic.LABELS[spec.platform]}找哪方面的 {spec.count} 篇文章？请直接说主题。")
            return
        task = agents.submit(spec)
        speech.trace.update(route="background", task=task)
        if task:
            speech.trace["end_to_submit_ms"] = round((clock() - (speech.acoustic or speech.last)) * 1000, 2)
        if task and spec.steps:
            speech.trace["delivery"] = spec.steps
            if "open_document" in spec.steps:
                self.ctrl.follow_export(agents, task, speech.window, speech.sequence)
        self.complete(speech, "accepted")
        self.signal("phase", "Listening")

    def reject(self, speech, reason, *, conflict=""):
        self.clear_question()
        self.cancel_review()
        self.drop_prefix()
        self.ctrl.cancel(reason)
        self.complete(speech, reason)
        self.signal("issue", "asr_" + conflict if conflict else reason)

    def clarify(self, speech, kind, *, choices=(), require_intent=False, rule=""):
        """A speech disagreement requests information. It is not a failed action."""
        ctrl = self.ctrl
        self.clear_question()
        self.cancel_review()
        self.drop_prefix()
        if self.newer(speech) or not ctrl.accepting or ctrl.device.quit():
            self.complete(speech, "superseded")
            return
        # A previous stream must not append more inputs while the user is
        # answering. Never present already issued input as an executable choice.
        if kind == "correction":
            ctrl.cancel("stopped")
        elif speech.stream_units or ctrl.stream_speech:
            ctrl.cancel("stream_paused")
        self.complete(speech, "clarifying")
        current = (not self.pending and speech.window
                and ctrl.device.focus() == speech.window and not speech.stream_units
                and (speech.view is None or (speech.view.scene == ctrl.scene and
                     speech.view.revision == ctrl.session.timeline.revision)))
        if not current:
            choices = ()
        ctrl.log.write("asr_clarify", dict(speech_id=speech.sequence, kind=kind,
                                          rule=rule or kind, count=len(choices)))
        if choices:
            numbered = kind != "target"
            self.question = SpeechQuestion(choices, speech.window, speech.window_title, ctrl.generation,
                                           ctrl.scene, ctrl.session.timeline.revision, clock()+CHOICE_SECONDS,
                                           require_intent, numbered)
            self.question_timer = asyncio.get_running_loop().call_later(CHOICE_SECONDS, self._expire_question)
            self.update_hold()
            labels = "  /  ".join(f"{i} {label}" for i, (label, _) in enumerate(choices, 1))
            self.signal("phase", "Choose")
            prompt = (f"Which command?  {labels}  ·  Say “option 1” or another number." if numbered
                      else f"Which target?  {labels}  ·  Say a label or “option 1”.")
            self.signal("question", prompt)
            ctrl.log.write("asr_choice", dict(speech_id=speech.sequence, status="asked", count=len(choices)))
        else:
            detail = rule if rule in ("stream_pending", "sequence", "write_or_revision",
                                      "different_operands", "shorter_prefix") else kind
            self.signal("issue", "asr_" + detail)

    def newer(self, speech):
        return any(p.sequence > speech.sequence and p.queued and not p.transient
                   for p in self.pending)

    def cancel_preview(self, speech):
        if preview := getattr(speech, "preview", None):
            preview.job.cancel()
            speech.preview = None

    def preview(self, speech, text):
        if hasattr(self.ctrl, "preview_voice"):
            self.ctrl.preview_voice(speech, text)

    def _stop(self, text):
        """Stop foreground input and uncommitted changes, never detached jobs."""
        self.ctrl.cancel("stopped")
        agents = getattr(self.ctrl.brain, "agents", None)
        if agents and hasattr(agents, "interrupt_controls"):
            agents.interrupt_controls()

    def partial(self, speech, text, *, preview=False):
        if not self.ctrl.accepting or speech not in self.pending or speech.stopped or speech.transient:
            return
        if normalize(text) not in STOP_WORDS and self.newer(speech):
            return
        if speech.first_partial is None:
            speech.first_partial = clock()
        self.ctrl.session.timeline.add("voice_partial", self.ctrl.scene, speech=speech.sequence,
                              at=speech.last)
        self.signal("partial", text)
        if preview:
            return
        if normalize(text) in STOP_WORDS:
            # A single streaming recognizer must preserve the suffix of
            # "cancel task 2" just like the multi-lane ballot.
            agents = getattr(self.ctrl.brain, "agents", None)
            if (not self.racing and agents and agents.jobs
                    and normalize(text) in ("取消", "停止", "停", "cancel", "stop")):
                self.cancel_preview(speech)
                self.ctrl.cancel("speech_revision")
                return False
            speech.stopped = True
            self.clear_question()
            self.cancel_review()
            self.drop_prefix()
            self._stop(text)
            self.signal("issue", "stopped")
            return True  # Explicit interrupt. No final transcript is needed.
        elif (speech.on_board or speech.on_web) and not self.prefix and self.can_stream(speech):
            parse = board_directions if speech.on_board else web_units
            units = parse(text, partial=True)
            if speech.quick:
                previous, speech.tentative = speech.tentative, units
                committed = speech.stream_units
                # The browser grammar already requires a scroll verb. Bare
                # English history guesses sometimes precede a Chinese command.
                guard = speech.on_board or normalize(text) in ("back", "forward")
                if (guard and clock()-speech.last < EARLY_GUARD and len(units) > len(committed)
                        and units[:len(committed)] == committed):
                    # Ignore a lone early guess. During continuous speech a
                    # growing transcript can confirm the preceding command.
                    if len(previous) > len(committed) and units[:len(previous)] == previous:
                        units = previous
                    elif speech.on_board and len(units) > len(committed)+1:
                        units = units[:-1]
                    else:
                        return
            if units:
                self.ctrl.stream_update(speech, units, final=False)
            elif speech.stream_units and self.ctrl.stream_speech is speech:
                # "往左" may grow into "往左走两步". Hold that same prefix
                # without dispatching the count on an interim transcript.
                if (speech.on_board and board_directions(text, counted=True)[:len(speech.stream_units)]
                        == speech.stream_units):
                    return
                self.ctrl.cancel("board_revision" if speech.on_board else "web_revision")

    def wait_for_clause(self, speech, text, stage):
        """One short, cancellable window for a split OpenReview dictation."""
        loop = asyncio.get_running_loop()

        def expire():
            if self.pending:
                self.prefix = (speech, text, loop.call_later(.15, expire))
                return
            self.pending.add(speech)
            self.drop_prefix()
            if not self.ctrl.accepting or self.ctrl.device.quit():
                self.reject(speech, "interrupted")
            elif stage == "analysis":
                self.reject(speech, "incomplete")
            else:
                # Re-enter the normal focus, transcript age and intent checks.
                self.final(speech, text, settled=True)

        delay = .65 if stage == "site" else 1.25
        self.pending.discard(speech)
        self.prefix = (speech, text, loop.call_later(delay, expire))
        self.update_hold()
        self.signal("phase", "Listening for the next step")

    def follow_browser(self, speech, text):
        """A sentence pause can yield two VAD segments and two final responses.

        Rebind only an adjacent browser request, never a cancelled task, a
        different window or an unrelated utterance. Do not delay the first one.
        """
        ctrl = self.ctrl
        turn = ctrl.current
        if (not turn or turn.interrupted or turn.window != speech.window
                or not 0 <= speech.start - turn.last_voice <= 1.65
                or (ctrl.done.is_set() and turn.status not in ("app_ready", "app_already_active"))
                or (not ctrl.done.is_set() and (turn.dispatch is not None or turn.steps))):
            return None
        previous = browser_prefix(ctrl.spoken)
        if not previous:
            return None
        joined = previous + " " + text
        plan = speech.resolve(joined).parsed
        if not isinstance(plan, Plan):
            return None
        # If the first segment already brought this browser to the foreground,
        # continue from its verified window instead of launching a second time.
        if (ctrl.done.is_set() and ctrl.last_action == "open_application"
                and plan.steps[0].action == "open_application" and len(plan.steps) > 1
                and getattr(ctrl.device, "is_browser", lambda _: False)(turn.window)):
            plan = replace(plan, steps=plan.steps[1:])
        return joined, plan

    def final(self, speech, text, *, settled=False, require_intent=False):
        if not self.ctrl.accepting or speech not in self.pending:
            return
        if not settled:
            self.ctrl.session.timeline.add("voice_final", self.ctrl.scene, at=speech.last, speech=speech.sequence)
        if speech.transient:
            self.complete(speech, "noise")
            return
        if self.reviewing and self.reviewing[0] is speech:
            return
        self.cancel_review()
        ctrl = self.ctrl
        status = classify(text, speech.resolve(text))
        if not settled and status not in ("noise", "check"):
            self.command_epoch += 1
        if not settled and getattr(ctrl.args, "phase3", False):
            speech.trace.update(classification=status, disputed=bool(require_intent))
            if getattr(ctrl.args, "log_transcripts", False):
                diagnostics.record_text(speech.trace, heard=text)
        if speech.stopped or status == "stop":
            self.clear_question()
            self.drop_prefix()
            if not speech.stopped:
                self._stop(text)
            self.signal("heard", text)
            if not speech.stopped:
                self.signal("issue", "stopped")
            self.complete(speech, "stopped")
            return
        if self.question and status != "noise":
            # Only the next utterance can answer. A fresh command supersedes it.
            question = self.question
            self.clear_question()
            original = question.resolve(text) if not speech.stream_units and not require_intent else None
            if original:
                valid = (clock() <= question.expires and ctrl.accepting and not self.newer(speech)
                         and speech.window == question.window == ctrl.device.focus()
                         and speech.window_title == question.title and ctrl.generation == question.generation
                         and (question.paper or ctrl.scene == question.scene)
                         and ctrl.session.timeline.revision == question.revision)
                ctrl.log.write("asr_choice", dict(speech_id=speech.sequence,
                                                status="resolved" if valid else "stale"))
                if not valid:
                    self.reject(speech, "target_changed")
                    return
                # Re-enter the standard command path. Never retain a target ID or coordinate.
                self.cancel_preview(speech)
                if question.paper:
                    agents = getattr(ctrl.brain, "agents", None)
                    if not agents:
                        self.reject(speech, "source_missing")
                        return
                    if not self.valid_context(speech):
                        return
                    self.signal("heard", text)
                    speech.trace["parent_speech_id"] = question.parent_speech_id
                    spec = replace(question.paper, topic=original, goal=question.paper.goal+"，主题是"+original)
                    self.submit_research(speech, agents, spec)
                    return
                text, status = original, classify(original, speech.resolve(original))
                require_intent = question.require_intent
        if require_intent:
            # Never splice disputed text onto a previous request or use it
            # as a local shortcut, including after a numbered reply.
            if self.prefix or speech.stream_units or status not in ("unknown", "command"):
                self.clarify(speech, "utterance", rule="incomplete_context")
                return
            self.signal("heard", text)
            if SENSITIVE.search(text):
                self.clarify(speech, "protected", rule="sensitive")
                return
            if self.valid_context(speech):
                self.check_intent(speech, text, disputed=True)
            return
        if speech.stream_units:
            # Even an interrupted or failed early turn owns this ASR segment.
            # Never hand its final transcript back to the ordinary command path.
            self.signal("heard", text)
            if ctrl.stream_speech is speech:
                if self.can_stream(speech):
                    units = board_directions(text, counted=True) if speech.on_board else web_units(text)
                    ctrl.stream_update(speech, units, final=True)
                elif all(p is speech or p.follows_board(speech) for p in self.pending):
                    # Preserve accepted keys, never append a late tail behind
                    # a new utterance. A correction still stops unsent keys.
                    keys = board_directions(text, counted=True)
                    ctrl.stream_update(speech, keys[:len(speech.stream_units)], final=True)
                else:
                    ctrl.cancel("superseded")
            self.complete(speech, "accepted")
            return
        if status == "noise":
            self.complete(speech, "noise")
            return
        if self.prefix:
            first, previous, _ = self.prefix
            self.drop_prefix()
            if first.window == speech.window and speech.start-first.endpoint < 1.65:
                joined = previous.strip(" 。,，.!?") + " " + text
                if not openreview_stage(previous) or openreview_stage(joined):
                    text = joined
                    status = classify(text, speech.resolve(text))
                    speech.trace["prefix_speech_id"] = first.sequence
        if not settled:
            self.signal("heard", text)
        correction = BOARD_TRANSCRIPTS.get(normalize(text))
        if correction and speech.on_board:
            if not ctrl.device.on_board(speech.window):
                self.reject(speech, "board_missing")
                return
            text = correction
            status = "command"
            self.signal("action", "2048  ·  Interpreted as " + correction)
        if status == "prefix":
            def expire():
                if self.pending and self.prefix:
                    self.prefix = (speech, text, asyncio.get_running_loop().call_later(.25, expire))
                    return
                self.drop_prefix()
                ctrl.cancel("incomplete")
                self.signal("issue", "incomplete")
            self.prefix = (speech, text, asyncio.get_running_loop().call_later(1.65, expire))
            self.complete(speech, "prefix")
            return
        if status == "check":
            self.complete(speech, status)
            self.signal("issue", "voice_check")
            return
        agents = getattr(ctrl.brain, "agents", None)
        unified = getattr(ctrl.brain, "explicit_delegation", False)
        if agents or unified:
            from .intake import choose
            decision = choose(text, status, speech, selected=bool(getattr(ctrl, "document", None)),
                              has_results=bool(agents and agents.jobs))
            speech.trace.update(intake_owner=decision.owner, intake_reason=decision.reason)
            if decision.owner == "stop":
                self.reject(speech, "ambiguous_or_blocked")
                return
            if decision.owner != "foreground":
                if not self.valid_context(speech):
                    return
                if self.newer(speech):
                    self.complete(speech, "superseded")
                    return
                if decision.owner == "semantic":
                    self.check_intent(speech, text)
                    return
                if not agents:
                    self.reject(speech, "background_unavailable")
                    return
                if decision.owner == "background":
                    self.submit_research(speech, agents, decision.value)
                    return
                command = decision.value
                task = agents.command(command, text)
                speech.trace.update(route="session_command", operation=command[0], task=task,
                                    requested_task=command[1])
                self.complete(speech, "accepted")
                self.signal("phase", "Listening")
                return
        if status not in ("unknown", "command") or (status == "unknown" and SENSITIVE.search(text)):
            self.reject(speech, "ambiguous_or_blocked")
            return
        if not self.valid_context(speech):
            return
        # Expand only an entire, accepted final. Literal text, search queries
        # and compounds never undergo substring replacement. Retain the heard
        # transcript in the UI and pass ordinary commands to the same gates.
        seed = command_library.lookup(text, board=speech.on_board, web=speech.on_web,
                                      word=speech.window_title is not None and not speech.on_web, desktop=True)
        if seed:
            speech.trace.update(library_kind=seed.kind, library_scope=seed.scope,
                                library_match="exact" if seed.command == text else "alias")
            if seed.kind == "application":
                # The canonical name is a local constant, never a transcript or a path.
                speech.trace["library_app"] = public_label(seed.command.removeprefix("打开"))
        if seed and seed.command != text:
            if seed.scope in ("board", "browser") and speech.on_board and not ctrl.device.on_board(speech.window):
                self.reject(speech, "board_missing")
                return
            if seed.scope in ("web", "browser") and speech.on_web and not ctrl._web_target(speech):
                self.reject(speech, "target_changed")
                return
            # The Office executor checks the original title and records a
            # target_changed receipt if WPS switched documents in the same HWND.
            if seed.scope == "word" and not getattr(ctrl.device, "is_word", lambda _: False)(speech.window):
                self.reject(speech, "target_changed")
                return
            if seed.scope == "desktop" and getattr(ctrl.device, "is_web_window", lambda _: True)(speech.window):
                seed = None
            if seed:
                text = seed.command
                status = classify(text, speech.resolve(text))
                ctrl.log.write("command_library", dict(speech_id=speech.sequence, scope=seed.scope, kind=seed.kind))
        intent = speech.resolve(text)
        if status == "command" and intent.write:
            self.accept(speech, text)
            return

        if not settled and status == "command":
            stage = openreview_stage(text)
            if stage and stage != "saved":
                self.wait_for_clause(speech, text, stage)
                return
        # A keyword list and an entity's detail have different completion criteria.
        # Resolve this once per final utterance, before a local search consumes it.
        brief = intent.research
        if not unified and brief and brief.count and getattr(ctrl.brain, "can_manage", False):
            self.accept(speech, text)
            return
        if hasattr(ctrl.brain, "plan") and intent.inquiry[0]:
            if intent.explicit_search:
                # The explicit search is already authorized. Resolve only the
                # stopping point in parallel, never a speculative click.
                self.accept(speech, text)
                return
            status = "unknown"
        # A complete, grounded plan takes priority over interpreting the text
        # after "open" as a single application name. Never plan from an interim.
        if status == "command":
            try:
                if isinstance(intent.parsed, Plan):
                    self.accept(speech, text)
                    return
                joined = self.follow_browser(speech, text)
            except ValueError:
                self.reject(speech, "ambiguous_or_blocked")
                return
            if joined:
                command, plan = joined
                self.accept(speech, plan, original=command)
                return
        if (speech.on_board or speech.on_web) and self.can_stream(speech):
            # A short burst can finish before the first interim arrives.
            units = board_directions(text) if speech.on_board else web_units(text)
            if units and (speech.on_board or speech.quick or len(units) > 1):
                ctrl.stream_update(speech, units, final=True)
                self.complete(speech, "accepted")
                return
        if intent.draft or intent.calculation or (desktop_actions.outcome_request(text)
                and hasattr(ctrl.device, "is_web_window") and not ctrl.device.is_web_window(speech.window)):
            self.accept(speech, text)
            return
        # A plain destination and an indirect request for the same destination
        # should reach the same resolver. Keep exact app/URL shortcuts local.
        word_request = word_command(text) and getattr(ctrl.device, "is_word", lambda _: False)(speech.window)
        target = "" if word_request or personal_label(text) or targeted(text) else destination(text)
        if target:
            key = app_name(target)
            try:
                reserved = direct(normalize(text)) or direct("打开" + key)
                catalog = getattr(getattr(ctrl.device, "apps", None), "catalog", None)
                known = (key in KNOWN_NAMES or (catalog and catalog.contains(key))
                         or (not reserved and shortcut("打开" + target)))
            except ValueError as exc:
                speech.trace["destination"] = "invalid"
                self.reject(speech, str(exc))
                return
            speech.trace["destination"] = "reserved" if reserved else "known" if known else "unresolved"
            if known and not reserved:
                self.accept(speech, "打开" + target, original=text)
                return
            if not reserved and describes_app(target):
                speech.trace["destination"] = "app_description"
                self.accept(speech, "任务模式 " + text, original=text)
                return
            if not reserved and re.fullmatch(r"[\w -]+", target):
                status = "unknown"
        if (agents and status == "command" and not seed and not speech.on_board
                and not (word_request or SENSITIVE.search(text))):
            from .intake import bound_desktop
            try:
                if not bound_desktop(intent.parsed, text, has_results=bool(agents.jobs)):
                    status = "unknown"
            except ValueError:
                # The foreground validator reports malformed commands or
                # missing marks. Neither can be reinterpreted as a new task.
                pass
        if status == "unknown":
            self.check_intent(speech, text)
            return
        self.accept(speech, text)

    def valid_context(self, speech):
        if not speech.endpoint or not speech.sent or clock()-speech.endpoint > self.ctrl.args.timeout:
            self.reject(speech, "asr_timeout")
            return False
        if not speech.window or self.ctrl.device.focus() != speech.window:
            self.reject(speech, "lost_focus")
            return False
        return True

    def check_intent(self, speech, text, *, disputed=False):
        # Keep the existing turn paused until there is an actual command.
        if any(other.start > speech.start for other in self.pending):
            self.complete(speech, "superseded")
            return
        ctrl = self.ctrl
        self.signal("phase", "Checking intent")
        if getattr(ctrl.args, "phase3", False):
            speech.trace.update(intake_owner="semantic")
            speech.trace.setdefault("intake_reason", "disputed" if disputed else "unresolved")
        speech.trace.update(route="intent_review", reviewed=True)
        speech.review_at = clock()
        job = asyncio.create_task(self.review(speech, text, ctrl.generation, disputed=disputed))
        self.reviewing = speech, job
        ctrl.jobs.add(job)
        job.add_done_callback(ctrl.jobs.discard)

    def cancel_review(self):
        if self.reviewing:
            speech, job = self.reviewing
            self.reviewing = None
            job.cancel()
            self.complete(speech, "superseded")

    async def review(self, speech, text, generation, *, disputed=False):
        ctrl = self.ctrl
        error = "not_command"
        try:
            # A text-only review can use a fresh planning budget. It is not
            # authority to send any input from an expired observation.
            read_only = speech.trace.get("read_only_review")
            budget = ctrl.args.timeout - (clock()-speech.endpoint if disputed and not read_only else 0)
            async with asyncio.timeout(budget):
                command = await ctrl.interpret(speech, text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Only known validation codes are safe to log. SDK messages can contain speech or keys.
            reason = str(exc) if isinstance(exc, ValueError) and str(exc) in (
                "invalid_proposal", "invalid_intent", "invalid_arguments", "action_mismatch",
                "wrong_request", "unexpected_proposal", "cancelled_proposal", "session_expired",
                *relay.ERRORS, "partial_response", "invalid_site", "invalid_contract",
                "stale_request") else "provider_failure"
            speech.trace["review_error"] = reason
            ctrl.log.write("provider_error", dict(stage="interpret", error=type(exc).__name__, reason=reason,
                           speech_id=speech.sequence, request=speech.trace.get("review_request")))
            command = None
            error = reason if reason in ("invalid_contract", "stale_request", *relay.ERRORS) else "model_error"
        if not self.reviewing or self.reviewing[0] is not speech:
            return
        self.reviewing = None
        if (not ctrl.accepting or generation != ctrl.generation or speech.stopped or self.newer(speech)
                or speech not in self.pending or ctrl.device.quit()):
            self.complete(speech, "superseded")
        elif disputed and not read_only and clock()-speech.endpoint >= ctrl.args.timeout:
            self.reject(speech, "asr_timeout")
        elif isinstance(command, conversation.Answer) and not read_only:
            self.respond(speech, command)
        elif ctrl.device.focus() != speech.window:
            self.reject(speech, "lost_focus")
        elif read_only and command and (not isinstance(command, academic.Search)
                                       or command.steps or command.previous or not command.subject):
            self.reject(speech, "asr_conflict")
        elif disputed and not command and error == "not_command":
            self.clarify(speech, "unclear", rule="model_clarification")
        elif not command:
            self.complete(speech, error)
            self.signal("issue", error)
        else:
            self.accept(speech, command, original=text)

    def respond(self, speech, answer):
        """Terminal response. The answer can never be parsed as another command."""
        speech.trace.update(route="answer", task=answer.task or None, source_revision=answer.revision,
                            item=answer.item, response_field=answer.field)
        self.complete(speech, "accepted")
        self.signal("phase", "Listening")
        self.signal("answer", answer.text)
        if answer.task:
            self.ctrl.brain.agents.last_read = conversation.Read(
                answer.task, answer.revision, answer.item, answer.field)
            self.signal("agent_answer", dict(task=answer.task, revision=answer.revision, text=answer.text))

    def accept(self, speech, text, *, original=None):
        ctrl = self.ctrl
        if not ctrl.accepting:
            return
        if isinstance(text, academic.Search):
            from .agent_jobs import Spec
            agents = getattr(ctrl.brain, "agents", None)
            if not original or not agents or self.newer(speech) or ctrl.device.focus() != speech.window:
                self.complete(speech, "superseded")
                return
            self.submit_research(speech, agents, Spec(original, text.count, text.subject, platform=text.provider,
                                                       steps=text.steps, previous=text.previous,
                                                       assignment=text.assignment))
            return
        if isinstance(text, objectives.ResultRevision):
            agents = getattr(ctrl.brain, "agents", None)
            if not original or not agents or self.newer(speech) or ctrl.device.focus() != speech.window:
                self.complete(speech, "superseded")
                return
            speech.trace.update(route="revision", task=agents.revise(original, text))
            self.complete(speech, "accepted")
            self.signal("phase", "Listening")
            return
        plan = text if isinstance(text, Plan) else None
        if plan:
            text = original
        if ctrl.repeats_history(speech, text):
            self.complete(speech, "repeat")
            return

        if speech.preview:
            ctrl.retain_preview(speech, text)
        t = ctrl.start(speech.start, speech.last)
        speech.trace.update(route="foreground", turn=t.token)
        ctrl.bind_speech(speech)
        if speech.preview:
            ctrl.voice_preview, speech.preview = speech.preview, None
        ctrl.resolved = speech.resolve(text)
        ctrl.planned = plan
        ctrl.intent_reviewed = original is not None
        ctrl.spoken = original or text
        if original:
            ctrl.task_until = speech.endpoint + 90
        t.board_only = speech.on_board
        t.window, t.endpoint, t.sent = speech.window, speech.endpoint, speech.sent
        t.voice_window_title = speech.window_title
        if speech.mark is not None:
            ctrl.candidate = speech.mark
        self.complete(speech, "accepted")
        self.signal("phase", "Working")
        ctrl.transcript(t.token, text, final=True)
