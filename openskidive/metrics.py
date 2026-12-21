"""Per-utterance monotonic timestamps. Never persist audio, pixels or tool arguments."""
import asyncio
from contextvars import ContextVar, copy_context
import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

clock = time.perf_counter
request_turn = ContextVar("request_turn", default=None)


def turn_job(turn, coro):
    # asyncio.to_thread propagates this context to the actual relay POST.
    # Detached or cancelled jobs cannot charge a subsequent utterance.
    context = copy_context()
    context.run(request_turn.set, turn)
    return asyncio.create_task(coro, context=context)


@dataclass
class Turn:
    token: str
    start: float
    onset: float
    window: int
    last_voice: float
    reference_end: float | None = None
    endpoint: float | None = None
    sent: float | None = None
    tool: float | None = None
    dispatch: float | None = None
    handled: float | None = None
    visible: float | None = None
    finished: float | None = None
    feedback: float | None = None
    interrupted: float | None = None
    name: str = ""
    status: str = "listening"
    steps: int = 0
    frame_age: float | None = None
    relay_start: float | None = None
    relay_end: float | None = None
    relay_requests: int = 0
    app_route: str | None = None
    window_ready: float | None = None
    mark_kind: str | None = None
    mark_at: float | None = None
    mark_frame_at: float | None = None
    mark_zoom: bool = False
    board_only: bool = False
    streaming_board: bool = False
    step_dispatch: float | None = None
    verify_change: bool = False
    board_sample_valid: bool | None = None
    speech_id: int | None = None
    app_info: dict = field(default_factory=dict, repr=False)

    def report(self):
        def ms(start, end):
            if start is not None and end is not None:
                return round((end - start) * 1000, 2)

        tail = self.reference_end or self.last_voice
        return dict(
            turn=self.token, status=self.status, action=self.name, steps=self.steps,
            **({"speech_id": self.speech_id} if self.speech_id is not None else {}),
            endpoint_source="pcm_energy" if self.reference_end else "last_vad_frame",
            timestamps_s={k: v for k, v in vars(self).items() if isinstance(v, float)
                          and k != "frame_age"},
            onset_ms=ms(self.start, self.onset),
            start_to_feedback_ms=ms(self.start, self.feedback),
            end_to_feedback_ms=ms(tail, self.feedback),
            start_to_finish_ms=ms(self.start, self.finished),
            end_to_finish_ms=ms(tail, self.finished),
            vad_tail_ms=ms(tail, self.last_voice),
            end_to_endpoint_ms=ms(tail, self.endpoint),
            endpoint_to_sent_ms=ms(self.endpoint, self.sent),
            sent_to_tool_ms=ms(self.sent, self.tool),
            relay_requests=self.relay_requests,
            relay_ms=ms(self.relay_start, self.relay_end),
            tool_to_dispatch_ms=ms(self.tool, self.dispatch),
            end_to_dispatch_ms=ms(tail, self.dispatch),
            start_to_dispatch_ms=ms(self.start, self.dispatch),
            dispatch_to_handler_ms=ms(self.dispatch, self.handled),
            dispatch_to_visible_ms=ms(self.dispatch, self.visible),
            end_to_visible_ms=ms(tail, self.visible),
            app_route=self.app_route,
            dispatch_to_window_ms=ms(self.dispatch, self.window_ready),
            end_to_window_ms=ms(tail, self.window_ready),
            frame_age_ms=ms(0, self.frame_age),
            mark_kind=self.mark_kind,
            mark_zoom=self.mark_zoom,
            mark_to_voice_end_ms=ms(self.mark_at, self.last_voice),
            mark_to_frame_ms=ms(self.mark_at, self.mark_frame_at),
        )


class Log:
    def __init__(self, mode, config):
        self.mode = mode
        self.path = Path("runs") / (time.strftime("%Y%m%d-%H%M%S") + f"-{mode}-{time.time_ns()%1000000}.jsonl")
        self.path.parent.mkdir(exist_ok=True)
        self.rows = []
        self.phase3 = bool(config.get("phase3"))
        self.sequence = self.voice_generation = 0
        self.write("config", config)
        print(f"Log: {self.path}", flush=True)

    def write(self, event, data):
        # The logger owns these fields. A payload collision must never abort a turn.
        row = {**data, "mode": self.mode, "event": event}
        if self.phase3:
            if event == "voice_session":
                self.voice_generation = data["generation"]
            self.sequence += 1
            row.update(seq=self.sequence, at_local=datetime.now().astimezone().isoformat(timespec="milliseconds"),
                       voice_generation=self.voice_generation)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def finish(self, t):
        row = t.report()
        self.write("turn", row)
        self.rows.append(row)
        if t.name == "open_application":
            print(f"[{t.token}] open_application {t.app_route or '-'} {t.status} | "
                  f"end -> dispatch {row['end_to_dispatch_ms']} ms | "
                  f"end -> foreground {row['end_to_window_ms']} ms", flush=True)
            return
        print(f"[{t.token}] {t.name} {t.status} | end -> dispatch "
              f"{row['end_to_dispatch_ms']} ms | end -> visible {row['end_to_visible_ms']} ms", flush=True)


def summary(rows):
    accepted = [r for r in rows if r["status"] in (
        "verified", "dispatched", "app_ready", "document_ready", "app_already_active", "page_ready")]
    reported = sum(r["status"] == "goal_reached" for r in rows)
    if reported:
        print(f"Model-reported goals (separate from verified inputs): {reported}")
    print(f"Success: {len(accepted)}/{len(rows)}  (nearest-rank percentiles, ms)")
    print(f"{'metric':28} {'n':>4} {'p50':>9} {'p95':>9}")
    for key in (rows[0] if rows else {}):
        if not key.endswith("_ms"):
            continue
        values = sorted(r[key] for r in accepted if r.get(key) is not None)
        if values:
            print(f"{key:28} {len(values):4d} {values[math.ceil(.50*len(values))-1]:9.2f} "
                  f"{values[math.ceil(.95*len(values))-1]:9.2f}")
