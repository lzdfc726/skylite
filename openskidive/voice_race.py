"""Share a PCM clock between recognizers. Only the arbiter can call Voice.final."""
import asyncio
from dataclasses import dataclass, replace

from google.genai import types

from . import diagnostics, dictation
from .asr_decision import Policy, Snapshot, single_board_input
from .asr_semantics import atomic_key, candidate, choice_label, confirmed_lane, short_silence, signature, units_for, veto
from .audio import MS, SILENCE
from .live_asr import Channel, FINAL_WAIT, IDLE_LIMIT
from .metrics import clock
from .local_speech import BOARD_WORDS, LocalSpeech
from .qwen_asr import GEMINI_MODEL
from .speech import FAST_MODEL, MAX_UTTERANCE_SECONDS, STOP_WORDS, normalize


@dataclass(frozen=True)
class Lane:
    name: str
    history: int
    silence: int
    model: str = FAST_MODEL


LANES = (Lane("A", 100, 120), Lane("B", 200, 220),
         Lane("C", 320, 350), Lane("D", 500, 600, GEMINI_MODEL))
REVIEW = Lane("R", 500, 600)
REVIEW_TIMEOUT = 1.5
STABLE_INTERIM = .16
RECOVERY_AFTER = .50
SLOW_AFTER = 1.0
# Keep listening for corrections after an early key, but never let a stalled
# socket hold a short, recognized game move for the full speech deadline.
BOARD_FINAL_WAIT = .32
BOARD_SHORT_SECONDS = 1.8


SHORT_SECONDS = 2.5
SHORT_FINAL_WAIT = 3.
EARLY_SPEECH = .8
FAST_TAIL = SILENCE * (320 // MS)


class Ballot:
    """One replaceable hypothesis per lane. Never splice text across recognizers."""
    def __init__(self, voice, speech, lanes, policy=None):
        self.policy = policy if policy is not None else getattr(voice.ctrl.args, "asr_policy", None) or Policy()
        self.history = {}
        self.changed_at = {}
        self.replay = self.replay_final = None
        self.by_name = {lane.name: lane for lane in lanes}
        self.voice, self.speech, self.lanes = voice, speech, lanes
        self.latest, self.finals, self.cutoffs = {}, {}, {}
        self.observed = {}
        self.failed = set()
        self.shown = ""
        self.local = ()
        self.local_board = False
        self.quiet_at = 0.
        self.stop_prefix = False
        self.observed_at = {}
        self.next_check = 0.
        self.rejoined = set()
        self.rejoin = None

    def short_ms(self, *, deadline=False):
        """Only shorten silence. The ordinary final vote still owns execution."""
        s, v = self.speech, self.voice
        if (s.quick or s.stream_units or s.transient or s.stopped or s.discarded or self.stop_prefix
                or v.prefix or v.question or not v.ctrl.accepting or v.newer(s)
                or (s.acoustic or s.last) - s.start > SHORT_SECONDS):
            return 0
        live = [c for c in self.snapshot().eligible if c.normalized]
        if deadline and len(live) >= 2:
            # Conflicting navigation variants must keep the ordinary vote (and
            # may require clarification), but a stuck socket should not spend a
            # research turn's budget. Do not truncate a task, correction or write.
            nav = [c for c in live if c.final and short_silence(c) == 200]
            if nav and any(c.long for c in nav) and all(
                    short_silence(c) == 200 or
                    (not (c.veto or c.guard or c.sensitive or c.destination or c.fragment or c.units)
                     and c.kind in ("raw", "key") and not c.final and
                     any(n.normalized.startswith(c.normalized) for n in nav)) for c in live):
                return 200
        if not live or any(c.key != live[0].key for c in live):
            return 0
        ms = short_silence(live[0])
        if not ms or any(short_silence(c) != ms for c in live[1:]):
            return 0
        finals = sum(c.final for c in live)
        if deadline:
            return ms if finals or len(live) >= 2 else 0
        if finals >= 2 and (ms == 200 or any(c.long for c in live)):
            return ms
        if len(self.lanes) != 4 or len(live) < 2:
            return 0
        # A continuing voice invalidates old interim evidence even if it takes
        # the recognizer a while to revise it. Never shorten on one model alone.
        now = clock()
        stable = [c for c in live if c.final or (
            now - self.changed_at.get(self.by_name[c.lane], now) >= STABLE_INTERIM
            and self.observed_at.get(self.by_name[c.lane]) == s.acoustic)]
        if (len({c.family for c in stable}) < 2 or not any(c.long for c in stable)
                or (ms != 200 and (not finals or len(stable) < 3))):
            return 0
        return ms

    def shorten(self):
        s, v = self.speech, self.voice
        if v.active is not s or s.short_endpoint or s.ended.is_set():
            return
        if ms := self.short_ms():
            s.short_endpoint = True
            v.vad.silence = ms // MS

    def revoke_shortening(self):
        s, v = self.speech, self.voice
        if s.short_endpoint and v.active is s:
            s.short_endpoint = False
            v.vad.silence = max(600, v.ctrl.args.silence_ms) // MS

    def reset_lane(self, lane):
        # A retry replaces a truncated lane, never adds a vote or inherits its text.
        self.revoke_shortening()
        self.rejoined.add(lane)
        for table in (self.latest, self.observed, self.history, self.changed_at,
                      self.observed_at, self.finals, self.cutoffs):
            table.pop(lane, None)
        self.failed.discard(lane)

    def task_stop(self, expired):
        """Only exact, agreed cancellation finals bypass the ordinary correction veto.

        Return None for the ordinary policy, wait for more lanes, reject a conflict,
        or return one unmodified final lane. Never turn a veto into a desktop action.
        """
        agents = getattr(self.voice.ctrl.brain, "agents", None)
        if not (agents and agents.jobs):
            return None
        from .agent_jobs import control
        eligible = self.eligible()
        votes = {}
        for lane, (text, _, _) in self.finals.items():
            if lane not in eligible or not text:
                continue
            cmd = control(text)
            if cmd and cmd[0] == "cancel_task":
                votes[lane] = cmd[1]
            elif normalize(text) in STOP_WORDS:
                votes[lane] = "foreground"
            else:
                votes[lane] = None
        if not self.stop_prefix and not any(votes.values()):
            return None
        if len(votes) >= 2 and len(set(votes.values())) == 1 and all(votes.values()):
            return next(iter(votes))
        if not expired and eligible.difference(self.finals):
            return "wait"
        return "reject"

    def eligible(self):
        return {lane for lane in self.lanes if lane not in self.failed
                and self.cutoffs.get(lane, float("inf")) >= (self.speech.acoustic or self.speech.last)}

    def key(self, text):
        question = self.voice.question
        if question and (original := question.resolve(text)):
            return "choice", original
        return signature(text)

    def units(self, text):
        s = self.speech
        return units_for(text, board=s.quick and s.on_board, web=s.quick and s.on_web)

    def has_receipt(self):
        return bool(self.speech.stream_units and self.voice.ctrl.stream_receipt(self.speech))

    def short_board_wait(self):
        s = self.speech
        if (not s.endpoint or not s.ended.is_set() or not s.quick or not s.on_board
                or s.last-s.start > BOARD_SHORT_SECONDS or len(s.stream_units) > 1
                or self.voice.prefix or self.voice.question):
            return False
        eligible = self.snapshot().eligible
        return (single_board_input(eligible) and
                (bool(s.stream_units) or any(c.final and c.units for c in eligible)))

    def snapshot(self, expired=False):
        s = self.speech
        observed = []
        end = s.acoustic or s.last
        now = clock()
        for lane in self.lanes:
            if lane in self.failed:
                continue
            text = self.latest.get(lane, "")
            cutoff = self.cutoffs.get(lane, end)
            coverage = 1. if cutoff >= end else min(.999999, max(0., cutoff-s.start)/max(.001, end-s.start))
            # Keep just the current evidence per lane in this utterance. A new
            # frame on one lane must not reparse every other final.
            history = self.history.get(lane, ())
            board, web = s.quick and s.on_board, s.quick and s.on_web
            state = (text, lane in self.finals, coverage, history, board, web, self.voice.question)
            previous, item = self.observed.get(lane, (None, None))
            if previous != state:
                item = candidate(lane.name, lane.model, text, self.key(text), final=lane in self.finals,
                                 long=lane.silence >= 350, coverage=coverage, history=history, board=board, web=web)
                self.observed[lane] = state, item
            if (not item.final and item.reversible
                    and now - self.changed_at.get(lane, now) >= STABLE_INTERIM):
                item = replace(item, steady=True)
            observed.append(item)
        return Snapshot(tuple(observed), len(self.lanes), s.ended.is_set(), expired,
                        tuple(s.stream_units), self.has_receipt(),
                        board=bool(s.quick and s.on_board and not self.voice.question and not self.voice.prefix),
                        replay=self.replay)

    def confirm(self, text, sent):
        # A replay is evidence, not a fifth primary lane. Keep it out of the
        # normal vote, stream preview, and conflict tie-break.
        self.replay_final = text, sent, clock()
        self.replay = candidate(REVIEW.name, REVIEW.model, text, self.key(text), final=True,
                                long=True, coverage=1., history=(),
                                board=self.speech.quick and self.speech.on_board, web=False)

    def update(self, lane, text, final, sent):
        s, v = self.speech, self.voice
        if final:
            self.finals[lane] = text, sent, clock()
        if lane not in self.eligible() or s.discarded or v.newer(s) or s.transient:
            return
        if final or text:
            self.latest[lane] = text
        self.revoke_shortening()
        if normalize(text) in STOP_WORDS:
            agents = getattr(v.ctrl.brain, "agents", None)
            if agents and agents.jobs and normalize(text) in ("取消", "停止", "停", "cancel", "stop"):
                # This may be the first syllable of "取消任务一". Interrupt
                # foreground input now, defer the scope of background cancellation.
                self.stop_prefix = True
                v.cancel_preview(s)
                v.ctrl.cancel("speech_revision")
                v.partial(s, text, preview=True)
                return
            if v.partial(s, text):
                v.signal("heard", text)
                v.complete(s, "stopped")
            return
        if not text:
            return
        key = self.key(text)
        if not final:
            self.observed_at[lane] = s.acoustic
            units = self.units(text)
            group = ("stream", units) if units else key
            previous = self.history.get(lane, ())
            if not previous or previous[-1] != group:
                self.changed_at[lane] = clock()
            self.history[lane] = (*previous[-2:], group)
        live = tuple(c for c in self.snapshot().eligible if c.normalized)
        preview = self.policy.preview(live, key)
        if preview or not self.shown or len(text) > len(self.shown):
            if self.shown != text:
                v.partial(s, text, preview=True)
                self.shown = text
        if any(c.veto for c in live):
            v.cancel_preview(s)
            if s.stream_units and v.ctrl.stream_speech is s and not self.has_receipt():
                v.ctrl.cancel("speech_revision")
            return
        if preview:
            self.shorten()
            v.preview(s, text)
        self.fast_path(live)

    def fast_path(self, live=None):
        s, v = self.speech, self.voice
        if (self.stop_prefix or s.discarded or s not in v.pending or s.stopped or s.transient or v.newer(s) or not v.ctrl.accepting
                or not s.quick or not v.can_stream(s) or v.prefix or v.question):
            return
        if live is None:
            live = tuple(c for c in self.snapshot().eligible if c.normalized)
        local = self.local[1] if self.local and self.local[0] == s.acoustic else ()
        ready = self.policy.early_units(live, board=s.on_board, web=s.on_web, local=local,
                            local_board=self.local_board, quiet=bool(
                                (self.quiet_at and self.quiet_at == s.acoustic) or
                                (s.on_board and s.ended.is_set() and s.endpoint)),
                            silence=clock()-s.acoustic, issued=tuple(s.stream_units))
        if ready:
            if s.on_board and not s.stream_units:
                v.ctrl.log.write("board_match", dict(speech_id=s.sequence, local=local == ready,
                                 matching=sum(c.units == ready for c in live),
                                 fragments=sum(c.fragment for c in live), before_endpoint=not s.endpoint))
            v.ctrl.stream_update(s, list(ready), final=False)
            if v.active is s and s.stream_units:
                v.vad.silence = 220 // MS if s.on_board else 320 // MS

    def choose(self, *, expired=False):
        """Only expose ordinary winners to callers without an intent gate."""
        decision = self.policy.decide(self.snapshot(expired))
        if decision.action == "wait":
            return None
        return self.by_name.get(decision.lane, False) if decision.action == "accept" else False

    def deadline_review(self, snapshot, decision):
        """One final corroborated by another lane may request read-only review.

        A partial is never selected or spliced. Neither desktop input nor a
        document operation can be granted by this weaker ballot.
        """
        s, v = self.speech, self.voice
        if (decision.action != "reject" or decision.reason != "timeout" or not snapshot.ended
                or not getattr(v.ctrl.brain, "agents", None) or s.on_board or s.stream_units
                or s.stopped or s.transient or v.prefix or v.question or self.stop_prefix):
            return decision
        live = [c for c in snapshot.eligible if c.normalized]
        finals = [c for c in live if c.final]
        if len(finals) != 1 or any(c.veto or c.sensitive or c.units for c in live):
            return decision
        winner = finals[0]
        if (winner.kind not in ("raw", "search") or len(winner.normalized) < 6
                or not any(not c.final and c.normalized == winner.normalized for c in live)
                or any(not winner.normalized.startswith(c.normalized) for c in live)):
            return decision
        s.trace["read_only_review"] = True
        return replace(decision, action="interpret", lane=winner.lane, rule="corroborated_final")

    def conflict(self, expired=False):
        return self.policy.decide(self.snapshot(expired)).reason

    def click_choices(self, decision=None):
        decision = decision or self.policy.decide(self.snapshot())
        if decision.reason != "target" or self.voice.prefix or self.voice.newer(self.speech):
            return ()
        options = []
        for name in decision.alternatives:
            text = self.finals[self.by_name[name]][0]
            label = choice_label(text)
            if not label:
                return ()
            options.append((label, text))
        return tuple(options) if sum(len(label) for label, _ in options) <= 48 else ()

    def review_candidates(self, decision=None):
        s = self.speech
        if (len(self.lanes) != 4 or s.stream_units or s.stopped or s.discarded or s.transient
                or not s.review_audio or not s.endpoint or not s.ended.is_set()
                or s not in self.voice.pending or self.voice.prefix or self.voice.newer(s)):
            return {}
        decision = decision or self.policy.decide(self.snapshot())
        lanes = (self.by_name[name] for name in decision.alternatives)
        return {signature(self.finals[lane][0]): lane for lane in lanes}

    def phrase_choices(self, decision):
        """Only display complete, reviewable options. Never expose dictated values."""
        if (not (decision.requires_intent or decision.reason == "query"
                 or decision.rule in ("board_direction", "known_application"))
                or len(decision.alternatives) < 2 or self.voice.prefix
                or self.voice.question or self.voice.newer(self.speech)):
            return ()
        texts = tuple(dict.fromkeys(self.finals[self.by_name[name]][0] for name in decision.alternatives))
        # Leave space for option numbers and instructions on the five-line overlay.
        if len(texts) < 2 or not all(t.isprintable() for t in texts) or sum(len(t) for t in texts) > 100:
            return ()
        return tuple((t, t) for t in texts)


class Race:
    def __init__(self, voice, client, config, *, policy=None):
        self.policy = policy if policy is not None else getattr(voice.ctrl.args, "asr_policy", None) or Policy()
        self.voice, self.ctrl = voice, voice.ctrl
        self.lanes = LANES[:self.ctrl.args.asr_lanes]
        self.slots = []
        self.running = {}
        self.local = LocalSpeech(self.ctrl.log)
        self.local_jobs = set()
        self.refill = asyncio.Event()

        def add(model):
            channel = Channel(len(self.slots), lambda: client.live.connect(model=model, config=config),
                              self.ctrl.args.timeout)
            channel.model = model
            self.slots.append(channel)

        # Leave a full set available while a superseded turn closes.
        for lane in self.lanes * 2:
            add(lane.model)

    async def warm(self):
        while True:
            for ch in self.slots:
                if ch.job or (ch.warming and not ch.warming.done()):
                    continue
                if not ch.session or clock() - ch.last_use > IDLE_LIMIT:
                    ch.requested.clear()
                    ch.warming = asyncio.create_task(ch.prewarm(.01))
            try:
                async with asyncio.timeout(2):
                    await self.refill.wait()
            except TimeoutError:
                pass
            self.refill.clear()

    def lease(self, lane, *, exclude=()):
        free = [ch for ch in self.slots if not ch.job and ch.model == lane.model and ch not in exclude]
        if free:
            return max(free, key=lambda ch: (ch.session is not None, ch.last_final))
        return None

    async def exchange(self, channel, lane, speech, frames, results):
        clean = False
        sent = first = partial = None
        status = "cancelled"
        try:
            session = await channel.ready()
            await session.send_realtime_input(activity_start=types.ActivityStart())

            async def receive():
                nonlocal partial
                async for msg in session.receive():
                    if msg.go_away:
                        raise ConnectionResetError()
                    if not (content := msg.server_content):
                        continue
                    interim = content.interim_input_transcription
                    if interim and interim.text:
                        partial = partial or clock()
                        results.put_nowait((lane, interim.text, False, None))
                    final = content.input_transcription
                    if final and final.finished is not False:
                        if sent is None:
                            raise RuntimeError("unsolicited_final")
                        return final.text or ""
                raise ConnectionResetError()

            async with asyncio.TaskGroup() as group:
                receiver = group.create_task(receive())
                while (batch := await frames.get()) is not None:
                    first = first or clock()
                    speech.first_sent = speech.first_sent or first
                    await session.send_realtime_input(audio=types.Blob(
                        data=b"".join(f.pcm for f in batch), mime_type="audio/pcm;rate=16000"))
                if (len(self.lanes) == 4 and lane in LANES[:2] and not speech.quick
                        and not speech.ended.is_set() and speech.acoustic - speech.start <= SHORT_SECONDS):
                    # Let early recognizers flush a weak trailing syllable. This
                    # silence is transport-only and never counts as real coverage.
                    await session.send_realtime_input(audio=types.Blob(
                        data=FAST_TAIL, mime_type="audio/pcm;rate=16000"))
                sent = clock()
                await session.send_realtime_input(activity_end=types.ActivityEnd())
                text = await receiver
            channel.last_final = channel.last_use = clock()
            clean, status = True, "final"
            results.put_nowait((lane, text, True, sent))
        except Exception as exc:
            while isinstance(exc, ExceptionGroup):
                exc = exc.exceptions[0]
            status = type(exc).__name__
            results.put_nowait((lane, None, False, None))
        finally:
            self.ctrl.log.write("asr_lane", dict(speech_id=speech.sequence, lane=lane.name,
                                model=lane.model, status=status, channel=channel.number,
                                first_send_ms=round((first-speech.start)*1000) if first else None,
                                partial_ms=round((partial-speech.start)*1000) if partial else None,
                                end_to_final_ms=round((clock()-sent)*1000) if clean else None))
            try:
                if not clean:
                    await channel.close()
            finally:
                channel.job = channel.speech = None
                if status == "cancelled":
                    self.refill.set()

    async def keyword(self, ballot, pcm, acoustic):
        s = ballot.speech
        started = clock()
        text, score, check = await self.local.recognize(pcm)
        stale = (s.discarded or s not in self.voice.pending or s.acoustic != acoustic or s.transient
                 or not self.ctrl.accepting or self.voice.newer(s))
        if s.quick and s.on_board:
            status = ("stale" if stale else "no_match" if not text else
                      "weak" if score < 900 or check < 350 else "matched")
            self.ctrl.log.write("board_probe", dict(speech_id=s.sequence, status=status,
                                elapsed_ms=round((clock()-started)*1000)))
        if stale or not text:
            return
        self.ctrl.log.write("local_keyword", dict(speech_id=s.sequence, score=score, check=check,
                            elapsed_ms=round((clock()-started)*1000)))
        if score >= 950 and check >= 500 and normalize(text) in STOP_WORDS:
            if self.voice.partial(s, text):
                self.voice.signal("heard", text)
                self.voice.complete(s, "stopped")
        elif score >= 900 and check >= 350:
            # Bare syllables and expanded phrases always need a network match.
            ballot.local_board = text in BOARD_WORDS and len(text) > 1 and min(score, check) >= 950
            ballot.local = acoustic, ballot.units(text)
            ballot.fast_path()

    async def fanout(self, ballot, inputs, results):
        s = ballot.speech
        # A pause after the destination is common in multi-clause requests.
        # Keep two independent streams through the local endpoint for longer
        # phrases. Retain the short cutoffs for rapid game and scroll commands.
        full = tuple(inputs)[-2:] if len(inputs) >= 3 else tuple(inputs)[-1:]
        local_frames = []
        history = []
        last_probe = 0.
        while not s.discarded:
            kind, frames = await s.audio.get()
            quiet = frames[-1].end - s.acoustic if s.acoustic else 0.
            if (not s.quick and not s.ended.is_set() and len(inputs) == 4
                    and frames[-1].end - s.start <= SHORT_SECONDS and not ballot.stop_prefix):
                # If an early socket ended inside a word, replay the short prefix
                # once and let the replacement hear the rest of the same turn.
                if (ballot.rejoin and quiet >= .079 and not self.voice.prefix and not self.voice.question
                        and not s.stopped and not s.transient and not self.voice.newer(s)):
                    for lane in self.lanes[:2]:
                        if (lane not in ballot.rejoined and lane in ballot.cutoffs
                                and ballot.cutoffs[lane] < s.acoustic and history):
                            ballot.rejoin(lane, history)
                history.extend(frames)
                # Reconsider stable interims even when no new network event arrives.
                if (quiet >= .159 and not s.short_endpoint and frames[-1].end >= ballot.next_check
                        and results.empty()):
                    ballot.next_check = frames[-1].end + .039
                    ballot.shorten()
            if frames[-1].end - s.start <= BOARD_SHORT_SECONDS:
                local_frames.extend(f.pcm for f in frames[-8:])
            if quiet >= .079 and ballot.quiet_at != s.acoustic:
                ballot.quiet_at = s.acoustic
                ballot.fast_path()
                if (self.local.idle and frames[-1].end-s.start <= BOARD_SHORT_SECONDS
                        and s.acoustic-last_probe > .18):
                    last_probe = s.acoustic
                    job = asyncio.create_task(self.keyword(ballot, b"".join(local_frames), last_probe))
                    self.local_jobs.add(job)
                    job.add_done_callback(self.local_jobs.discard)
                    job.add_done_callback(lambda _: results.put_nowait(None))
            for lane, queue in inputs.items():
                if lane in ballot.cutoffs or lane in ballot.failed:
                    continue
                queue.put_nowait(frames[-(lane.history // MS):] if kind == "start" else frames)
                cutoff = quiet >= lane.silence/1000-.001
                if kind != "end":
                    if not cutoff or lane == full[-1]:
                        continue
                    # The first short gap is often inside a word. Avoid spending
                    # both fast streams on a prefix before a complete action is
                    # even plausible. Preserve the dedicated web/game paths.
                    if (len(inputs) == 4 and not s.quick and lane not in full
                            and s.acoustic - s.start < EARLY_SPEECH and quiet < .339
                            and not s.short_endpoint):
                        continue
                    if lane in full and (s.acoustic - s.start >= EARLY_SPEECH or
                                         any(dictation.destination(t) for t in ballot.latest.values())):
                        continue
                ballot.cutoffs[lane] = s.acoustic or s.last
                queue.put_nowait(None)
            if kind == "end":
                self.ctrl.log.write("asr_endpoint", dict(
                    speech_id=s.sequence, threshold_ms=self.voice.vad.silence * MS,
                    since_strong_ms=round(quiet*1000), vad_tail_ms=round((s.last-s.acoustic)*1000)
                    if s.acoustic else None))
                results.put_nowait(None)
                return

    @staticmethod
    def release(channel, job):
        # A burst of new speech can cancel a worker before its first await.
        if channel.job is job:
            channel.job = channel.speech = None

    def _replay_audio(self, ch, speech, results):
        frames = asyncio.Queue()
        for i in range(0, len(speech.review_audio), 5):
            frames.put_nowait(speech.review_audio[i:i+5])
        frames.put_nowait(None)
        ch.speech = speech
        job = ch.job = asyncio.create_task(self.exchange(ch, REVIEW, speech, frames, results))
        job.add_done_callback(lambda task: self.release(ch, task))
        return job

    def _recover(self, ballot, snapshot, used, results):
        s = ballot.speech
        if (not s.review_audio or s.transient or s.stopped or s.discarded or s.stream_units
                or s not in self.voice.pending or self.voice.newer(s) or self.voice.prefix
                or self.voice.question or (snapshot.board and s.last-s.start > BOARD_SHORT_SECONDS)
                or not self.policy.recoverable(snapshot) or self.ctrl.device.focus() != s.window):
            return None
        ch = self.lease(REVIEW, exclude=used)
        if ch is None:
            return None
        self.ctrl.log.write("asr_recovery", dict(speech_id=s.sequence, status="started",
                            endpoint_ms=round((clock()-s.endpoint)*1000)))
        return self._replay_audio(ch, s, results)

    async def review(self, ballot, used, decision=None):
        """One bounded replay on a spare socket. It can only confirm an original final."""
        s = ballot.speech
        decision = decision or self.policy.decide(ballot.snapshot())
        def skipped(reason):
            self.ctrl.log.write("asr_review_skipped", dict(speech_id=s.sequence, reason=reason))
            return None

        if not self.ctrl.accepting or self.ctrl.device.focus() != s.window:
            return skipped("context_changed")
        if not s.review_audio:
            return skipped("no_full_audio")
        candidates = ballot.review_candidates(decision)
        if not candidates:
            return skipped("ineligible_" + ballot.conflict())
        # A longer full-utterance replay can take longer than a short menu label.
        # This budget is local to recovery. It never extends the original turn deadline.
        extra = .6 if all(key[0] in ("click", "key") for key in candidates) else 2.
        allowance = REVIEW_TIMEOUT + min(extra, len(s.review_audio)*MS/2000)
        timeout = min(allowance, s.endpoint + self.ctrl.args.timeout - clock())
        ch = self.lease(REVIEW, exclude=used)
        if not ch or timeout <= 0:
            return skipped("no_spare" if not ch else "deadline")
        results = asyncio.Queue()
        self.voice.signal("phase", "Recheck")
        self.voice.signal("action", "Rechecking the full audio…")
        start = clock()
        job = self._replay_audio(ch, s, results)
        status = "cancelled"
        try:
            async with asyncio.timeout(timeout):
                while True:
                    _, text, final, _ = await results.get()
                    if text is None:
                        status = "unavailable"
                        return None
                    if not final:
                        continue
                    if (not self.ctrl.accepting or s.discarded or s.stopped or self.voice.newer(s)
                            or s not in self.voice.pending or self.ctrl.device.focus() != s.window):
                        return None
                    winner = confirmed_lane(candidates, text, for_intent=decision.requires_intent)
                    status = "confirmed" if winner else "unresolved"
                    return winner
        except TimeoutError:
            status = "timeout"
        finally:
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)
            self.release(ch, job)
            self.ctrl.log.write("asr_review", dict(speech_id=s.sequence, status=status,
                                elapsed_ms=round((clock()-start)*1000)))

    async def process(self, speech):
        ballot = Ballot(self.voice, speech, self.lanes, self.policy)
        results, inputs, jobs = asyncio.Queue(), {}, []
        used = set()
        attempts = {}

        def launch(ch, lane):
            used.add(ch)
            inputs[lane] = asyncio.Queue()
            attempts[lane] = lane
            ch.speech = speech
            ch.job = asyncio.create_task(self.exchange(ch, lane, speech, inputs[lane], results))
            ch.job.add_done_callback(lambda job, slot=ch: self.release(slot, job))
            jobs.append(ch.job)

        def rejoin(lane, history):
            # Only use a warm spare. Keep the two long streams intact and
            # never wait for a socket on the audio path.
            ch = self.lease(lane, exclude=used)
            if not ch or not ch.session or clock()-ch.last_use > IDLE_LIMIT:
                return
            ballot.reset_lane(lane)
            launch(ch, replace(lane))
            prefix = [f for f in history if f.end > speech.start - lane.history / 1000]
            for i in range(0, len(prefix), 5):
                inputs[lane].put_nowait(prefix[i:i+5])
            self.ctrl.log.write("asr_rejoin", dict(speech_id=speech.sequence, lane=lane.name))

        ballot.rejoin = rejoin
        try:
            for lane in self.lanes:
                ch = self.lease(lane)
                if not ch:
                    ballot.failed.add(lane)
                    continue
                launch(ch, lane)
            self.ctrl.log.write("asr_capacity", dict(speech_id=speech.sequence, requested=len(self.lanes),
                                leased=len(inputs), degraded=len(inputs) < len(self.lanes)))
            jobs.append(asyncio.create_task(self.fanout(ballot, inputs, results)))
            checks = (STABLE_INTERIM, RECOVERY_AFTER, SLOW_AFTER) if len(self.lanes) == 4 else ()
            recovery = None
            slow = False
            while not speech.discarded and self.ctrl.accepting:
                expired = False
                budget = FINAL_WAIT
                board_wait = ballot.short_board_wait()
                if board_wait:
                    budget = BOARD_FINAL_WAIT
                elif speech.stream_units:
                    # Preserve the previous correction window for keys and
                    # scrolling that have already started before the endpoint.
                    budget = 5. if speech.last-speech.start >= 5 else 3.
                elif speech.endpoint and ballot.short_ms(deadline=True):
                    budget = min(budget, SHORT_FINAL_WAIT)
                budget = min(self.ctrl.args.timeout, budget)
                until = (speech.endpoint + budget if speech.endpoint
                         else speech.start + MAX_UTTERANCE_SECONDS + 4)
                # Re-evaluate without waiting for another socket. Timers never
                # extend the original deadline or postpone an already-ready vote.
                wake = until
                if checks and speech.endpoint and not board_wait and not speech.stream_units:
                    wake = min(until, speech.endpoint + checks[0])
                try:
                    async with asyncio.timeout(max(0., wake-clock())):
                        event = await results.get()
                    if event:
                        lane, text, final, sent = event
                        # The replacement has the same logical lane but a new
                        # object identity. Discard delayed partials and finals.
                        if lane is not REVIEW and attempts.get(lane) is not lane:
                            continue
                        if lane is REVIEW:
                            if (text and normalize(text) in STOP_WORDS and not self.voice.newer(speech)
                                    and self.voice.partial(speech, text)):
                                self.voice.complete(speech, "stopped")
                            elif final and text:
                                ballot.confirm(text, sent)
                                if ballot.replay.veto and not self.voice.newer(speech):
                                    self.voice.reject(speech, "asr_correction", conflict="correction")
                        elif text is None:
                            ballot.revoke_shortening()
                            ballot.failed.add(lane)
                        else:
                            ballot.update(lane, text, final, sent)
                except TimeoutError:
                    expired = wake == until
                    if not expired:
                        checks = checks[1:]
                if speech.discarded:
                    return
                # Process already queued corrections/STOP before committing a quorum.
                # Never sleep for another packet when the queue is empty.
                if not expired and (not speech.ended.is_set() or not results.empty()):
                    continue
                stop = ballot.task_stop(expired)
                if stop == "wait":
                    continue
                if stop is not None:
                    if self.voice.newer(speech) or not self.ctrl.accepting:
                        self.voice.complete(speech, "superseded")
                    elif stop == "reject" or speech.stream_units or self.voice.prefix or self.voice.question:
                        self.voice.reject(speech, "asr_conflict")
                    else:
                        text, speech.sent, speech.final_at = ballot.finals[stop]
                        self.ctrl.log.write("asr_winner", dict(speech_id=speech.sequence, lane=stop.name,
                                            available=len(ballot.eligible()), finals=len(ballot.finals)))
                        self.voice.final(speech, text)
                    return
                snapshot = ballot.snapshot(expired)
                decision = self.policy.decide(snapshot)
                if expired:
                    decision = ballot.deadline_review(snapshot, decision)
                if decision.action == "wait":
                    if len(self.lanes) == 4 and speech.endpoint and not board_wait and not speech.stream_units:
                        elapsed = clock() - speech.endpoint
                        retry_after = STABLE_INTERIM if snapshot.board else RECOVERY_AFTER
                        if not recovery and elapsed >= retry_after and until - clock() > .1:
                            recovery = self._recover(ballot, snapshot, used, results)
                            if recovery:
                                jobs.append(recovery)
                        if (not slow and elapsed >= SLOW_AFTER and not self.voice.newer(speech)
                                and speech in self.voice.pending):
                            slow = True
                            self.voice.signal("phase", "Rechecking speech" if recovery else "Waiting for speech")
                    continue
                if getattr(self.ctrl.args, "log_transcripts", False):
                    diagnostics.record_text(speech.trace, lanes={
                        lane.name: value[0] for lane, value in ballot.finals.items() if value[0]})
                self.ctrl.log.write("asr_decision", dict(speech_id=speech.sequence,
                                    final_wait_ms=round(budget * 1000), expired=expired,
                                    board_deadline=board_wait and expired,
                                    final_lanes=sum(c.final and bool(c.normalized) for c in snapshot.eligible),
                                    **decision.metrics()))
                winner = REVIEW if decision.lane == REVIEW.name else ballot.by_name.get(decision.lane)
                if recovery:
                    self.ctrl.log.write("asr_recovery", dict(speech_id=speech.sequence,
                                        status="confirmed" if decision.rule == "replay_confirmed" else "unused",
                                        endpoint_ms=round((clock()-speech.endpoint)*1000)))
                if decision.action == "review":
                    winner = await self.review(ballot, used, decision)
                    if not winner:
                        decision = self.policy.unconfirmed(decision)
                elif decision.action == "reject":
                    skipped = "deadline" if expired else "ineligible_" + decision.reason
                    self.ctrl.log.write("asr_review_skipped", dict(speech_id=speech.sequence, reason=skipped))
                if speech.discarded or not self.ctrl.accepting:
                    return
                if self.voice.newer(speech):
                    self.voice.complete(speech, "superseded")
                elif decision.rule in ("board_committed", "web_committed"):
                    # No new units, no second dispatch. Let the serial executor
                    # finish the already selected steps, even during UIA.
                    if self.ctrl.stream_speech is speech:
                        self.ctrl.stream_update(speech, speech.stream_units, final=True)
                    self.voice.complete(speech, "stream_settled")
                elif decision.action == "settle":
                    # The serial execution loop has verified every issued unit.
                    # Close that turn without calling the input path a second time.
                    self.ctrl.settle_stream(speech)
                    self.voice.complete(speech, "stream_settled")
                    self.voice.signal("action", "Earlier input sent. No additional action.")
                elif decision.action == "clarify":
                    options = ballot.click_choices(decision) or ballot.phrase_choices(decision)
                    self.voice.clarify(speech, decision.reason, choices=options,
                                       require_intent=decision.requires_intent, rule=decision.rule)
                elif not winner:
                    kind = decision.reason
                    reason = {"timeout": "asr_timeout", "unavailable": "asr_error"}.get(kind, "asr_" + kind)
                    eligible = ballot.eligible()
                    keys = [ballot.key(t) for lane, (t, _, _) in ballot.finals.items()
                            if t and lane in eligible]
                    self.ctrl.log.write("asr_rejected", dict(speech_id=speech.sequence, reason=reason, kind=kind,
                                        eligible=len(eligible), votes=len(keys), variants=len(set(keys)),
                                        support=max((keys.count(k) for k in keys), default=0), expired=expired))
                    self.voice.reject(speech, reason, conflict=kind)
                else:
                    if winner is REVIEW:
                        text, speech.sent, speech.final_at = ballot.replay_final
                        speech.channel = None
                    else:
                        text, speech.sent, speech.final_at = ballot.finals[winner]
                        speech.channel = self.lanes.index(winner)
                    self.ctrl.log.write("asr_winner", dict(speech_id=speech.sequence, lane=winner.name,
                                        available=len(ballot.eligible()), finals=len(ballot.finals)))
                    if decision.requires_intent:
                        self.voice.final(speech, text, require_intent=True)
                    else:
                        self.voice.final(speech, text)
                return
        finally:
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)

    async def run(self):
        try:
            async with asyncio.TaskGroup() as group:
                group.create_task(self.warm())
                group.create_task(self.local.warm())
                while True:
                    speech = await self.voice.queue.get()
                    if speech.discarded:
                        continue
                    speech.dequeued_at = clock()
                    for old, job in list(self.running.items()):
                        if old.discarded or old.sequence >= speech.sequence:
                            continue
                        if (self.ctrl.stream_speech is old and not speech.follows_board(old)
                                and not self.ctrl.settle_stream(old)):
                            self.ctrl.cancel("superseded")
                        self.voice.complete(old, "superseded")
                        job.cancel()
                    job = self.running[speech] = group.create_task(self.process(speech))
                    job.add_done_callback(lambda _, key=speech: self.running.pop(key, None))
        finally:
            self.voice.clear_question()
            extra = list(self.local_jobs)
            for job in extra:
                job.cancel()
            await asyncio.gather(*extra, return_exceptions=True)
            await self.local.close()
            warming = [ch.warming for ch in self.slots if ch.warming is not None]
            for job in warming:
                job.cancel()
            await asyncio.gather(*warming, return_exceptions=True)
            await asyncio.gather(*(ch.close() for ch in self.slots), return_exceptions=True)
