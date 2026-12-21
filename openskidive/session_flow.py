"""Pure scene policy and the per-session action ledger. Only the scheduler writes these."""
from collections import deque
from dataclasses import asdict, dataclass, replace

from .metrics import clock


READY = ("verified", "app_ready", "document_ready", "app_already_active", "page_ready")
CHECKS = ("verify_only", "goal_evidence")
MODES = ("legacy", "shadow", "active")
MAX_REOBSERVATIONS = 5


@dataclass(frozen=True)
class KeyCapabilities:
    """Turn-local methods for an explicitly bound target, never a queued OS event.

    Only the adapter that confirmed the target can revalidate it for another key.
    No coordinates, COM objects or model choices can be stored here.
    """
    scope: str
    keys: frozenset[str]
    turn: str
    context_scene: int
    context: tuple
    viewport: tuple | None
    identity: tuple

    def allows(self, req, context_scene):
        if (self.scope != req.key_scope or (getattr(req, "direction", "") or req.goal) not in self.keys
                or self.turn != req.turn
                or not self.context_scene == context_scene <= req.scene or self.viewport != req.viewport):
            return False
        if self.context == req.context:
            return True
        # A first tab-strip sample can arrive after binding the focused document.
        # Only add a missing tab ID, never drop or replace an existing one.
        return bool(self.scope == "board" and len(self.context) == len(req.context) == 4
                    and self.context[:3] == req.context[:3] and self.context[3] is None and req.context[3]
                    and req.ui_state and len(req.ui_state) == 6 and req.ui_state[4] == req.context[3]
                    and req.ui_state[5] == self.identity)


@dataclass(frozen=True)
class Change:
    reason: str
    dependency: str
    same_window: bool
    same_context: bool
    same_input: bool
    retryable: bool
    step: int
    attempts: int


def decide(change, active):
    """No model, clock or desktop access. Safe to run against recorded events."""
    if change.dependency == "background":
        return "invalidate"
    if not active:
        if (change.retryable and change.same_window and change.attempts < 2 and change.step < 15):
            return "insert"
        return "stop"
    if not (change.same_window and change.same_context and change.same_input):
        return "stop"
    if change.dependency == "live_evidence" and change.reason == "local":
        return "recheck"
    if change.dependency in ("verification", "live_evidence"):
        return "verify"
    if change.reason == "local" and change.dependency in ("point", "named", "goal"):
        return "recheck"
    if change.retryable and change.dependency in ("goal", "board", "search"):
        return "observe"
    return "stop"


def replay(rows):
    """Counterfactual decisions on identical inputs, never a simulation of subsequent OS effects."""
    for row in rows:
        if row.get("event") == "scene_policy":
            event = Change(**row["facts"])
            yield dict(turn=row["turn"], request=row["request"], legacy=decide(event, False),
                       active=decide(event, True), applied=row["applied"])


@dataclass(frozen=True)
class Receipt:
    turn: str
    request: int
    step: int
    action: str
    state: str
    status: str = ""
    inputs: int = 0


@dataclass(frozen=True)
class Refresh:
    request: object
    kind: str
    since: float
    control: object = None


class SessionFlow:
    """One execution owner per session, even during verification or a new turn."""
    def __init__(self, mode="active", log=None):
        if mode not in MODES:
            raise ValueError("invalid_session_policy")
        self.mode, self.log = mode, log
        self.scene = self.hard_scene = self.context_scene = 0
        self.receipts = deque(maxlen=128)
        self.live = self.checking = self.refresh = None
        self.turn = ""
        self.attempts = 0

    @property
    def active(self):
        return self.mode == "active"

    def emit(self, event, **fields):
        if self.log:
            self.log.write(event, dict(at=round(clock(), 6), turn=self.turn, **fields))

    def start(self, turn):
        self.turn = turn
        self.clear()
        self.emit("goal_state", state="started")

    def clear(self):
        self.refresh = self.checking = None
        self.attempts = 0

    def observed(self, scene, reason):
        self.scene = scene
        if reason != "local":
            self.hard_scene = scene
        if reason in ("window", "uia"):
            self.context_scene = scene

    def compatible(self, req, scene, *, text=False):
        if req.scene == scene:
            return True
        boundary = self.context_scene if text else self.hard_scene
        return self.active and scene == self.scene and boundary <= req.scene < scene

    def route(self, req, change):
        legacy, active = decide(change, False), decide(change, True)
        choice = active if self.active else legacy
        self.emit("scene_policy", scene=self.scene, request=req.serial if req else 0,
                  policy=self.mode, facts=asdict(change), legacy=legacy, active=active, applied=choice)
        return choice

    def defer(self, req, kind, control=None):
        if self.live is not None or self.refresh is not None:
            return False
        if self.attempts >= MAX_REOBSERVATIONS:
            return False
        self.refresh = Refresh(req, kind, clock(), control)
        return True

    def take(self, now, changed_at):
        """Coalesce a burst of repaints. Do not wait for permanent animations to stop."""
        item = self.refresh
        if not item or (now-changed_at < .09 and now-item.since < .40):
            return None
        self.refresh = None
        self.attempts += 1
        self.emit("observation_retry", request=item.request.serial, step=item.request.intent,
                  attempt=self.attempts, kind=item.kind)
        return item

    def _record(self, receipt):
        self.receipts.append(receipt)
        self.emit("action_state", request=receipt.request, step=receipt.step, action=receipt.action,
                  state=receipt.state, status=receipt.status, inputs=receipt.inputs)
        return receipt

    def commit(self, req, action):
        if self.live or self.refresh or self.checking or req.turn != self.turn:
            raise ValueError("executor_busy")
        if any(row.request == req.serial for row in self.receipts):
            raise ValueError("stale_request")
        self.live = self._record(Receipt(req.turn, req.serial, req.intent, action, "committed"))

    def acquire(self, req):
        """A duplicated queue entry may never start another OS call."""
        if (not self.live or self.live.request != req.serial or self.live.turn != req.turn
                or self.live.state != "committed"):
            return False
        self.live = self._record(replace(self.live, state="executing"))
        return True

    def dispatch(self, req, inputs):
        if self.live and self.live.request == req.serial and self.live.turn == req.turn:
            self._dispatch(inputs)

    def _dispatch(self, inputs):
        if inputs > self.live.inputs:
            self.live = self._record(replace(self.live, state="dispatched", inputs=inputs))

    def result(self, req, status, inputs):
        if not self.live or self.live.request != req.serial:
            return
        if status != "preview":
            self.dispatch(req, inputs)
        if status == "preview":
            state = "preview"
        elif status in READY:
            state = "verified"
        elif status == "copy_saved":
            state = "viewer_unconfirmed" if self.live.state == "saved" else "saved"
        elif inputs or status in ("interrupted_after_dispatch", "dispatched", "dispatch_uncertain"):
            state = "uncertain"
        else:
            state = "not_sent"
        self._record(replace(self.live, state=state, status=status))
        self.live = None
        self.attempts = 0

    def saved(self, turn, inputs):
        """Keep a successful file write separate from the optional viewer launch."""
        if self.live and self.live.turn == turn.token:
            self._dispatch(inputs)
            self.live = self._record(replace(self.live, state="saved", status="copy_saved"))

    def verify(self, req):
        if not self.receipts:
            return
        receipt = self.receipts[-1]
        if receipt.turn == req.turn and receipt.request == req.serial and receipt.state == "uncertain":
            self.checking = self._record(replace(receipt, state="verifying"))

    def finish(self, status):
        if self.checking:
            verified = status == "goal_reached"
            self._record(replace(self.checking, state="verified" if verified else "uncertain", status=status))
        self.emit("goal_state", state="finished", status=status)
        self.clear()


def main():
    """Summarize only policy decisions from one or more local JSONL logs."""
    import argparse
    import json
    from collections import Counter
    from pathlib import Path

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    counts = Counter()
    for path in parser.parse_args().logs:
        with path.open(encoding="utf-8-sig") as stream:
            for n, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    for row in replay([json.loads(line)]):
                        counts[row["legacy"], row["active"], row["applied"]] += 1
                except (ValueError, KeyError, TypeError, AttributeError):
                    parser.error(f"{path.name} line {n} is not a valid session log entry")
    print(json.dumps(dict(events=counts.total(), decisions=[
        dict(legacy=old, active=new, applied=applied, count=n)
        for (old, new, applied), n in counts.most_common()])))


if __name__ == "__main__":
    main()
