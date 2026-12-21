"""Pure ASR policy. No clock, audio, SDK, UI or scheduler dependencies.

One immutable snapshot per decision. Lane IDs refer to the caller's original
transcripts. Evidence scores are ranking heuristics, not probabilities.
"""
from collections import Counter
from dataclasses import dataclass, field, replace
from math import isclose
from typing import Literal


@dataclass(frozen=True)
class Candidate:
    lane: str
    family: str
    key: tuple = field(repr=False)
    normalized: str = field(repr=False)
    final: bool = True
    long: bool = False
    coverage: float = 1.
    stability: float = .5
    safe: bool = False
    veto: bool = False
    sensitive: bool = False
    fragment: bool = False
    destination: str = field(default="", repr=False)
    units: tuple = ()
    # None excludes this transcript from recovery. Empty means no protected
    # operands. Only the adapter knows the language and application grammar.
    intent_scope: tuple | None = field(default=None, repr=False)
    # Comparison only, never input to an executor or model.
    comparison: tuple = field(default=(), repr=False)
    guard: str = ""
    pause: bool = False
    # Explicit, final-only arrow shortcuts (including counts) are not partials.
    board_keys: tuple = field(default=(), repr=False)
    # Scope and operand for a local tie-break only. Never log or synthesize input from it.
    operand: tuple = field(default=(), repr=False)
    steady: bool = False  # The latest interim effect has stopped changing.

    @property
    def kind(self):
        return self.key[0]

    @property
    def reversible(self):
        return self.kind in ("tab_navigation", "page_navigation", "scroll")

    @property
    def group(self):
        return ("stream", self.units) if self.units else self.key


@dataclass(frozen=True)
class Snapshot:
    candidates: tuple[Candidate, ...]
    lanes: int = 4
    ended: bool = True
    expired: bool = False
    issued: tuple = ()
    verified: bool = False
    board: bool = False
    replay: Candidate | None = None  # Full-audio confirmation, never an extra majority vote.

    @property
    def eligible(self):
        # A clipped lane cannot outvote a later correction, regardless of score.
        return tuple(c for c in self.candidates if c.coverage >= 1)


@dataclass(frozen=True)
class Rank:
    lane: str
    votes: int
    score: float


@dataclass(frozen=True)
class Decision:
    action: Literal["wait", "accept", "interpret", "review", "clarify", "reject", "settle"]
    reason: str
    lane: str = ""
    ranking: tuple[Rank, ...] = ()
    alternatives: tuple[str, ...] = ()
    on_confirm: Literal["accept", "interpret"] = "accept"
    rule: str = ""
    threshold: float | None = None
    evidence: tuple[tuple[str, str], ...] = ()

    @property
    def requires_intent(self):
        return self.action == "interpret" or (self.action in ("review", "clarify") and self.on_confirm == "interpret")

    @property
    def margin(self):
        return self.ranking[0].score - self.ranking[1].score if len(self.ranking) > 1 else None

    def metrics(self):
        # Never log transcripts, comparison keys, field values or user labels.
        return dict(outcome=self.action, reason=self.reason, requires_intent=self.requires_intent,
                    rule=self.rule or self.reason,
                    threshold=round(self.threshold, 4) if self.threshold is not None else None,
                    evidence=[dict(lane=lane, check=check) for lane, check in self.evidence],
                    margin=round(self.margin, 4) if self.margin is not None else None,
                    ranks=[dict(lane=r.lane, votes=r.votes, score=round(r.score, 4)) for r in self.ranking])


@dataclass(frozen=True)
class Policy:
    agreement: float = .40
    coverage: float = .25
    stability: float = .15
    completeness: float = .10
    reliability: float = .10
    family_share: float = .20
    minimum: float = .65
    margin: float = .09
    tie_margin: float = .12
    # Only independently labelled history belongs here. Never train on our own winners.
    lane_accuracy: tuple[tuple[str, float], ...] = ()
    # Turn off only for callers that explicitly want replay and clarification.
    select_conflicts: bool = True

    def __post_init__(self):
        weights = (self.agreement, self.coverage, self.stability, self.completeness, self.reliability)
        if not isclose(sum(weights), 1.) or not all(0 <= v <= 1 for v in (
                *weights, self.minimum, self.margin, self.tie_margin, self.family_share,
                *(value for _, value in self.lane_accuracy))):
            raise ValueError("invalid_asr_policy")

    def early_units(self, live, **context):
        return early_units(live, **context)

    def preview(self, live, key):
        """Speculation is text only. Never authorize input from a partial."""
        return not any(c.veto or c.sensitive for c in live) and sum(c.key == key for c in live) >= 2

    def rank(self, votes, *, for_intent=False):
        """One score per distinct effect. Correlated lanes share part of their vote."""
        groups = {}
        families = Counter(c.family for c in votes)
        accuracy = dict(self.lane_accuracy)
        for c in votes:
            key = c.comparison if for_intent and c.comparison else c.group
            groups.setdefault(key, []).append(c)
        ranking = []
        for group in groups.values():
            size = len(group)
            family_vote = sum(1 / families[c.family] for c in group) / len(families)
            support = (1-self.family_share)*size/len(votes) + self.family_share*family_vote
            features = sum(
                self.coverage*c.coverage + self.stability*c.stability
                + self.completeness*float(c.kind != "raw" or bool(c.units))
                + self.reliability*accuracy.get(c.lane, .5) for c in group) / size
            # Select an actual original. Prefer full endpoints, then the more stable lane.
            best = max(group, key=lambda c: (for_intent and not c.pause, c.long, c.stability, c.lane))
            ranking.append(Rank(best.lane, size, self.agreement*support + features))
        return tuple(sorted(ranking, key=lambda r: (-r.score, -r.votes, r.lane)))

    def recoverable(self, snapshot):
        """Replay stalled, reversible commands only. Do not retry conflicting writes."""
        if snapshot.lanes != 4 or snapshot.issued or not snapshot.ended:
            return False
        active = snapshot.eligible
        if snapshot.board:
            return bool(agreed_board_direction(active)) and not any(c.final and c.units for c in active)
        signals = tuple(c for c in active if c.reversible and c.normalized)
        if not signals or (len(signals) < 2 and not signals[0].final):
            return False
        return (len({c.group for c in signals}) == 1
                and all(_compatible(c, signals) for c in active)
                and all(not c.final or _check(c) in ("ok", "pause") for c in signals))

    def decide(self, snapshot):
        active = snapshot.eligible
        if not snapshot.ended and not snapshot.expired:
            return Decision("wait", "listening")
        if len({c.lane for c in active}) != len(active):
            raise ValueError("duplicate_asr_lane")
        votes = tuple(c for c in active if c.final and c.normalized)
        pending = tuple(c for c in active if not c.final)
        # End a complete single move as soon as the full-coverage finals
        # agree. An outstanding receipt belongs to the stream, never replay it.
        if snapshot.board and snapshot.ended and pending:
            direction = agreed_board_direction(active)
            if direction and snapshot.issued in ((), direction):
                matching = tuple(c for c in votes if c.units == direction)
                replay = snapshot.replay
                confirmed = (not snapshot.issued and replay and replay.final and replay.coverage >= 1
                             and single_board_input((replay,)) and replay.units == direction)
                if len(matching) >= 2 or confirmed:
                    ranking = self.rank(matching or (replay,))
                    return Decision("accept", "agreement", ranking[0].lane, ranking,
                                    rule="board_agreement" if len(matching) >= 2 else "replay_confirmed",
                                    evidence=tuple((c.lane, _check(c)) for c in snapshot.candidates))
        # A streamed prefix already responded to the user. Leave the ballot
        # open for a late correction without blocking the next utterance.
        quorum = _final_quorum(snapshot, votes, pending) if pending else ""
        if pending and not quorum:
            quorum = _navigation_quorum(snapshot, votes, pending)
            replay = snapshot.replay
            if (not quorum and replay and replay.final and replay.coverage >= 1
                    and _navigation_quorum(snapshot, (*votes, replay), pending)):
                # Prefer the original final. If all four are stalled, only a new
                # full-audio final matching stable independent lanes may win.
                quorum = "replay_confirmed"
                votes = votes or (replay,)
        ready = snapshot.ended and not snapshot.issued and _ready(votes, pending)
        if (pending and not quorum and not snapshot.expired
                and not ready):
            return Decision("wait", "awaiting_finals")
        ranking = self.rank(votes)
        reason = _conflict(snapshot, active, votes, () if ready else pending)
        decision = None
        if quorum and reason != "correction":
            decision = Decision("accept", "agreement", ranking[0].lane, ranking, rule=quorum)
        if (snapshot.board and snapshot.ended and reason != "correction"
                and (len(ranking) > 1 or reason == "timeout")):
            decision = self._board_choice(votes)
        if decision is None:
            decision = self._resolve(snapshot, votes, ranking, reason)
        if (self.select_conflicts and snapshot.ended and reason != "correction"
                and len(ranking) > 1 and decision.rule != "board_choice"
                and (reason != "timeout" or all(_compatible(c, votes) for c in pending))):
            decision = self._choose_original(votes, decision)
        if snapshot.issued:
            winner = next((c for c in votes if c.lane == decision.lane), None)
            if not winner or winner.units[:len(snapshot.issued)] != snapshot.issued:
                # Never replay a verified prefix, append disputed steps or overwrite its receipt.
                if ((snapshot.board or self.select_conflicts) and not snapshot.verified
                        and reason != "correction"):
                    # The early winner already owns the input queue. Seal the
                    # sequence and let its actual receipt determine the result.
                    decision = Decision("settle", "action", ranking=ranking,
                                        rule="board_committed" if snapshot.board else "web_committed")
                else:
                    decision = Decision("settle" if snapshot.verified else "clarify", reason, ranking=ranking,
                                        rule="stream_verified" if snapshot.verified else "stream_pending")
        # Evidence codes come from the adapter. Never include a comparison key or a field value.
        return replace(decision, evidence=tuple((c.lane, _check(c)) for c in snapshot.candidates))

    def _choose_original(self, votes, decision):
        """Break remaining ties on complete original commands, never on control coordinates."""
        usable = tuple(c for c in votes if not (c.veto or c.sensitive)
                       and c.guard not in ("filler", "prefix", "invalid", "correction", "sensitive"))
        # Differently phrased originals may agree on the period or the digits.
        # Only pool votes with the same operation and destination. In a tie,
        # retain the usual deterministic ranking. No wait, replay or new model.
        if (usable and all(c.operand for c in usable)
                and len({c.operand[:-1] for c in usable}) == 1
                and len({c.operand[-1] for c in usable}) > 1):
            counts = Counter(c.operand[-1] for c in usable)
            value, support = counts.most_common(1)[0]
            if support * 2 > len(usable):
                original = tuple(c for c in usable if c.operand[-1] == value)
                if decision.alternatives:
                    original = tuple(c for c in original if c.lane in decision.alternatives)
                if original:
                    best = self.rank(original)[0]
                    return Decision("accept", decision.reason, best.lane, decision.ranking, rule="operand_majority")
        if any(c.lane == decision.lane for c in usable):
            # Use the same intent and target checks as an unambiguous original.
            return replace(decision, action="accept", on_confirm="accept")
        # A document-opening prefix is not an alternative to the full dictation.
        # A replay constrained to a supported number must keep that constraint.
        if decision.alternatives:
            allowed = {c.group for c in usable if c.lane in decision.alternatives}
            usable = tuple(c for c in usable if c.group in allowed)
        if not usable:
            return Decision("reject", "protected", ranking=decision.ranking, rule="no_valid_final")
        ranked = tuple(sorted(self.rank(usable), key=lambda r: (-r.votes, -r.score, r.lane)))
        return Decision("accept", decision.reason, ranked[0].lane, ranked, rule="conflict_choice")

    def _board_choice(self, votes):
        """Pick one complete original from the game's finite direction vocabulary."""
        directions = {}
        for c in votes:
            keys = c.units or c.board_keys
            if (not keys or c.veto or c.sensitive or c.destination
                    or not all(key in ("up", "down", "left", "right") for key in keys)):
                continue
            # Compare equivalent spoken directions and explicit shortcuts
            # together. Only the original winning lane is ever executed.
            directions[c.lane] = c if c.units else replace(c, units=keys)
        if not directions:
            return None
        ranked = self.rank(tuple(directions.values()))
        ranked = tuple(sorted(ranked, key=lambda r: (-r.votes, -r.score,
                              len(directions[r.lane].units), r.lane)))
        return Decision("accept", "action", ranked[0].lane, ranked, rule="board_choice")

    def _resolve(self, snapshot, votes, ranking, reason):
        if reason == "timeout" and len(ranking) > 1:
            return Decision("clarify", "coverage", ranking=ranking, rule="pending_finals")
        if not ranking or reason == "timeout":
            return Decision("reject", reason, ranking=ranking)
        if reason == "correction":
            return Decision("clarify" if len(ranking) > 1 else "reject", reason, ranking=ranking)
        best = ranking[0]
        lone_write = (snapshot.lanes == 4 and len(votes) == 1 and votes[0].kind == "dictate")
        if len(ranking) == 1 and not lone_write:
            return Decision("accept", "agreement" if len(votes) > 1 else "single", best.lane, ranking)
        complete = len(votes) == len(snapshot.eligible)
        if len(ranking) > 1:
            comparable = _comparable(votes)
            if comparable and self._leading(votes, ranking):
                return Decision("accept", "weighted", best.lane, ranking)
            if complete and not snapshot.issued and all(c.kind == "open_application"
                    and not (c.guard or c.sensitive or c.destination) for c in votes):
                if self._leading(votes, ranking) and best.votes * 2 > len(votes):
                    return Decision("accept", "weighted", best.lane, ranking, rule="known_application")
                return Decision("review", "action", ranking=ranking,
                                alternatives=tuple(r.lane for r in ranking), rule="known_application")
            if complete and not snapshot.issued and comparable and any(c.units for c in votes):
                options = tuple(r.lane for r in ranking if any(c.lane == r.lane and c.units for c in votes))
                return Decision("review", "action", ranking=ranking, alternatives=options, rule="board_direction")
            # A paraphrase may have been understood by the local grammar on
            # only some lanes. Preserve the specialized content and stream paths.
            if (not snapshot.issued and any(c.kind == "raw" for c in votes)
                    and all(c.kind in ("raw", "click", "search", "open_application", "key", "scroll")
                            for c in votes)):
                return self._intent(votes, ranking)
        options = _review_options(votes) if complete else ()
        if options:
            return Decision("review", reason, ranking=ranking, alternatives=options)
        return Decision("clarify", reason, ranking=ranking, rule="needs_detail")

    def _intent(self, votes, original):
        # Fillers carry no command. They cannot veto the others or create a majority.
        usable = tuple(c for c in votes if c.guard != "filler" or c.veto or c.sensitive or c.destination)
        if not usable:
            return Decision("clarify", "utterance", ranking=original, rule="no_command")
        # A pause at an established verb/argument boundary may have hidden
        # an otherwise identical shortcut. Use a real, parsed original only.
        parsed = tuple(c for c in usable if c.kind != "raw")
        if (len(parsed) >= 2 and len(parsed) * 2 > len(votes)
                and all((c.comparison or c.group) == parsed[0].group for c in usable)
                and all(not (c.veto or c.sensitive or c.units or c.fragment or c.destination)
                        and (not c.guard or c.guard == "bound_pause" or
                             c.kind == "click" and c.guard == "protected_operation"
                             and all(v.kind == "click" or v.guard == "bound_pause" for v in votes))
                        for c in usable)):
            lane = self.rank(parsed)[0].lane
            return Decision("accept", "agreement", lane, original, rule="matched_shortcut")
        if barrier := _intent_barrier(usable):
            reason, rule = barrier
            return Decision("clarify", reason, ranking=original, rule=rule)
        ranks = self.rank(usable, for_intent=True)
        best = ranks[0]
        # Even full agreement after folding formatting authorizes only a
        # read-only intent check, never the ordinary shortcut path.
        if len(ranks) == 1 and best.votes >= 2 and 2*best.votes >= len(votes):
            return Decision("interpret", "equivalent", best.lane, ranks, rule="same_meaning")
        threshold = self.minimum
        rule = "insufficient_support"
        if len(ranks) > 1:
            rival = ranks[1]
            margin = best.score - rival.score
            winner = next(c for c in usable if c.lane == best.lane)
            group = winner.comparison or winner.group
            families = {c.family for c in usable if (c.comparison or c.group) == group}
            # Discount only the part of the lead above the ordinary margin,
            # and only when different model families corroborate the leader.
            # A tied rival or a single observation still requires fresh evidence.
            if len(families) > 1:
                threshold = max(0., threshold - self.family_share * max(0., margin - self.margin))
            support = best.votes >= 2 and best.votes > rival.votes and best.votes * 2 >= len(votes)
            if support and (2*best.votes > len(votes) or len(families) > 1):
                if margin >= self.margin and best.score > rival.score and best.score >= threshold:
                    return Decision("interpret", "weighted_utterance", best.lane, ranks,
                                    rule="corroborated" if len(families) > 1 else "majority",
                                    threshold=threshold)
                rule = "narrow_margin" if margin < self.margin else "weak_evidence"
        return Decision("review", "utterance", ranking=ranks, alternatives=tuple(r.lane for r in ranks),
                        on_confirm="interpret", rule=rule, threshold=threshold)

    def unconfirmed(self, decision):
        """A missing or inconclusive replay is not a negative user answer."""
        if decision.action != "review":
            raise ValueError("unexpected_review")
        return replace(decision, action="clarify", rule=decision.rule or "needs_choice")

    def _leading(self, votes, ranking):
        best, second = ranking[:2]
        gap = self.tie_margin if best.votes == second.votes else self.margin
        leader = next(c for c in votes if c.lane == best.lane)
        return (not leader.fragment and best.votes >= 2 and 2*best.votes >= len(votes)
                and (2*best.votes > len(votes) or len(ranking) == 2)
                and best.score >= self.minimum and best.score > second.score
                and best.score-second.score >= gap)


def _check(c):
    if c.coverage < 1:
        return "clipped"
    if c.veto:
        return "veto"
    if c.sensitive:
        return "sensitive"
    if c.destination:
        return "document"
    if c.units or c.fragment:
        return "stream" if c.units else "fragment"
    if not c.final or not c.normalized:
        return "pending" if not c.final else "empty"
    if c.guard:
        return c.guard
    if c.kind in ("click", "search") and not c.safe:
        return "protected_operand"
    return "pause" if c.pause else "ok"


def _intent_barrier(votes):
    if any(c.units or c.fragment for c in votes):
        return "action", "stream_conflict"
    groups = {c.comparison or c.group for c in votes}
    checks = {_check(c) for c in votes} - {"ok", "pause"}
    # A complete sequence is comparable only when every clause matches.
    # This never permits a short command to win over an additional step.
    if len(groups) == 1 and not any(c.veto or c.sensitive for c in votes):
        checks.discard("sequence")
        if len({c.destination for c in votes}) == 1 and not any(c.guard for c in votes):
            checks.discard("document")
    if checks:
        rule = sorted(checks)[0]
        return ("coverage" if rule in ("prefix", "sequence") else "protected"), rule
    if any(c.intent_scope is None for c in votes):
        return "protected", "missing_scope"
    if any(c.intent_scope != votes[0].intent_scope for c in votes):
        return "content", "different_operands"
    if len(groups) > 1 and (len({c.kind for c in votes}) > 1 or len({g[0] for g in groups}) > 1
                            or any(g[0] not in ("raw", "click", "search") for g in groups)):
        return "action", "mixed_actions"
    phrases = {g[-1] for g in groups if isinstance(g[-1], str)}
    if any(a != b and a.startswith(b) for a in phrases for b in phrases):
        return "coverage", "shorter_prefix"


def _compatible(c, votes):
    """Silence or a bare switch verb cannot introduce a competing target."""
    if c.veto or c.sensitive or c.destination or c.fragment:
        return False
    if c.guard == "tab_prefix":
        return all(v.kind == "tab_navigation" and v.normalized.startswith(c.normalized) for v in votes)
    return not c.guard and (not c.normalized or any(c.group == v.group for v in votes))


def _navigation_quorum(snapshot, votes, pending):
    """Only reversible navigation can use a stable interim as corroboration."""
    if (snapshot.lanes != 4 or not snapshot.ended or snapshot.issued or snapshot.board or not votes
            or not votes[0].reversible):
        return ""
    if any(c.group != votes[0].group or _check(c) not in ("ok", "pause") for c in votes):
        return ""
    unresolved = [c for c in pending if not _compatible(c, votes)]
    if unresolved:
        # A fast socket sometimes stalls on the first syllables. Only two
        # independent, full-length navigation finals may supersede such a
        # prefix. A replay, a different operand or a growing clause cannot.
        full = [v for v in votes if v.long and v.lane != "R" and not v.pause]
        if (votes[0].kind not in ("page_navigation", "scroll")
                or len({v.family for v in full}) < 2):
            return ""
        for c in unresolved:
            if (c.long or c.guard or c.veto or c.sensitive or c.fragment or c.destination
                    or c.units or not c.normalized or c.kind not in ("raw", "key")
                    or not all(len(c.normalized) < len(v.normalized)
                               and v.normalized.startswith(c.normalized) for v in full)):
                return ""
        return "navigation_full_prefix"
    if len(votes) >= 2:
        return "navigation_finals"
    stable = [c for c in pending if c.steady and c.group == votes[0].group and c.normalized]
    if len(stable) >= 2 and (votes[0].long or any(c.long for c in stable)):
        return "navigation_confirmed"
    return ""


def _final_quorum(snapshot, votes, pending):
    """Only full-coverage finals vote. A matching interim can never add support."""
    if (snapshot.lanes != 4 or not snapshot.ended or snapshot.issued or snapshot.board
            or len(votes) < (2 if snapshot.expired else 3)):
        return ""
    group = votes[0].group
    if any(c.group != group or (not c.reversible and c.kind not in ("raw", "key", "open_application", "click", "search"))
           or _check(c) not in ("ok", "pause") for c in votes):
        return ""
    # A growing clause, correction or different operand still needs its final.
    if any(c.veto or c.sensitive or c.destination or c.fragment or c.guard
           or (c.normalized and c.group != group) for c in pending):
        return ""
    return "deadline_agreement" if snapshot.expired else "three_finals"


def _ready(votes, pending):
    """Two complete, matching finals suffice if every interim is compatible."""
    if len(votes) < 2 or len({c.group for c in votes}) != 1:
        return False
    if any(c.destination or c.veto or c.sensitive for c in (*votes, *pending)):
        return False
    if votes[0].units:
        return not any(c.normalized for c in pending)
    if votes[0].kind == "click" and any(c.normalized for c in pending):
        # A visible target can still be qualified by a trailing clause.
        return False
    # Keep the full ballot for writes, literals, risky controls and fragments.
    if any(c.fragment or c.guard not in ("", "sequence")
           or not (c.safe or c.kind in ("raw", "key", "scroll", "open_application"))
           for c in votes):
        return False
    for c in pending:
        if not c.normalized or c.group == votes[0].group:
            continue
        # A shorter transcription may simply lag behind. Do not ignore a
        # distinct parsed target, an extra clause, a new number or a veto.
        if (c.kind != "raw" or c.units
                or not any(v.normalized.startswith(c.normalized) for v in votes)):
            return False
    return True


def _conflict(snapshot, active, votes, pending):
    if any(c.veto for c in active):
        return "correction"
    if snapshot.expired and (pending or not snapshot.ended):
        return "timeout"
    if not active and snapshot.candidates:
        return "coverage"
    if not votes:
        return "unavailable"
    kinds = {c.kind for c in votes}
    if kinds & {"literal", "number", "dictate"}:
        return "content"
    if kinds == {"click"}:
        return "target" if all(c.safe for c in votes) else "protected"
    if kinds == {"search"}:
        return "query"
    return "utterance" if "raw" in kinds else "action"


def _comparable(votes):
    """Scoring is allowed only within the same low-risk action and scope."""
    if any(c.veto or c.sensitive or c.destination for c in votes):
        return False
    if all(c.units or c.fragment for c in votes):
        # No guesses about a growing sequence or scroll count. Single board
        # directions are scoped by the caller to an already recognized game.
        return any(c.units for c in votes) and all(c.fragment or (
            len(c.units) == 1 and c.units[0] in ("up", "down", "left", "right")) for c in votes)
    if not all(c.safe for c in votes):
        return False
    if all(c.kind == "click" for c in votes):
        labels = {c.key[1] for c in votes}
    elif all(c.kind == "search" for c in votes) and len({c.key[1] for c in votes}) == 1:
        labels = {c.key[2] for c in votes}
    else:
        return False
    return not any(a != b and a.startswith(b) for a in labels for b in labels)


def _review_options(votes):
    """Return original lane IDs only. Nothing here can compose a new command."""
    if not votes or any(c.veto or c.sensitive for c in votes):
        return ()
    writes = [c for c in votes if c.kind == "dictate"]
    if writes:
        source = writes[0].key[1]
        if any((c.key[1] if c.kind == "dictate" else c.destination) != source for c in votes):
            return ()
        bodies = [c.key[2] for c in writes]
        if len(set(bodies)) > 1 and not all(s.isascii() and s.isdigit() for s in bodies):
            return ()
        return tuple({c.key: c.lane for c in writes
                      if (len(set(bodies)) == 1 or len(bodies) == 2 or bodies.count(c.key[2]) >= 2)
                      and not any(b != c.key[2] and b.startswith(c.key[2]) for b in bodies)}.values())
    groups = {c.key: c.lane for c in votes}
    if len(groups) == 2 and all(c.kind == "number" for c in votes):
        if len({(c.key[1], len(c.key[2])) for c in votes}) == 1:
            counts = Counter(c.key for c in votes)
            return tuple(lane for key, lane in groups.items() if len(votes) == 2 or counts[key] >= 2)
    if len(groups) > 1 and all(c.kind in ("click", "search") for c in votes) and _comparable(votes):
        return tuple(groups.values())
    return ()


def _board_barrier(c):
    # A final hesitation (e.g. 嗯) is labelled as a filler by the intent
    # parser. It is not a correction or a vote for another direction.
    return (c.sensitive or c.destination or c.pause
            or (c.guard and not (c.guard == "filler" and c.fragment)))


def single_board_input(live):
    """Only directions and short unparsed sounds. Never collapse a growing command."""
    seen = False
    for c in live:
        if c.veto or _board_barrier(c) or c.board_keys:
            return False
        if c.units:
            if len(c.units) != 1 or c.units[0] not in ("up", "down", "left", "right"):
                return False
            seen = True
        elif c.normalized and not c.fragment:
            if c.final or c.normalized not in ("向", "往", "朝"):
                return False
    return seen


def agreed_board_direction(live):
    """Return one uncontested direction. A fragment is never a vote."""
    if not single_board_input(live):
        return ()
    directions = {c.units for c in live if c.units}
    return next(iter(directions)) if len(directions) == 1 else ()


def early_units(live, *, board, web, local, local_board, quiet, silence, issued):
    """Return only the confirmed stream prefix. No dispatch or VAD changes here."""
    if any(c.veto or (board and _board_barrier(c)) for c in live):
        return ()
    if board and not issued and (direction := agreed_board_direction(live)):
        # fanout signals the first quiet interval once. Requiring a longer
        # interval here can defer a corroborated key until another ASR packet.
        votes = [c for c in live if c.units == direction]
        if local_board and local and local != direction:
            return ()
        if len(votes) + int(local == direction) >= 2 and (quiet or any(c.final for c in votes)):
            return direction
        return ()
    if board and any(c.normalized and not c.units and not c.fragment
                     and c.normalized not in ("向", "往", "朝") for c in live):
        return ()
    parsed = [c.units for c in live]
    if board and local_board and len(local) == 1:
        units = local
        if any(not c.units and c.normalized not in ("向", "往") for c in live):
            return ()
    elif any(parsed):
        match = max((c for c in live if c.units), key=lambda c: (parsed.count(c.units), len(c.normalized)))
        units = match.units
        if parsed.count(units) + int(local == units) < 2:
            if (not web or len(units) != 1 or not units[0].startswith("scroll ")
                    or not quiet or silence < .14 or len(live) < 2 or match.normalized != units[0]
                    or any(c.normalized not in ("scroll", units[0]) for c in live)):
                return ()
        if any(not c.units and len(c.normalized) >= len(match.normalized) for c in live):
            return ()
    else:
        return ()
    if any(u and u != units[:len(u)] for u in parsed):
        return ()
    confirmed = any(c.final and c.units == units for c in live)
    ready = units if confirmed or quiet else (units[:-1] if board else ())
    return ready if len(ready) > len(issued) and ready[:len(issued)] == issued else ()
