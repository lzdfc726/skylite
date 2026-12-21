"""Short cursor glides. The renderer never gets access to the input device."""
import asyncio
from dataclasses import dataclass
from math import hypot

from .metrics import clock


@dataclass(frozen=True)
class Cue:
    action: str
    preview: bool
    origin: tuple | None = None
    target: tuple | None = None
    duration: float = 0
    started: float = 0
    detail: str = ""


def position(start, end, t):
    """Minimum-jerk movement with zero speed and acceleration at both ends."""
    t = min(1., max(0., t))
    fraction = t ** 3 * (10 + t * (6*t - 15))
    return tuple(round(a + (b-a)*fraction) for a, b in zip(start, end))


def duration(start, end, preview):
    distance = hypot(end[0]-start[0], end[1]-start[1])
    if distance < 10:
        return 0
    return min(.48, .24 + distance / 7000) if preview else min(.18, .07 + distance / 12000)


async def glide(win, window, cue, current, deadline):
    """Only intermediate positions. The executor rechecks the scene and sends
    the final, validated event itself. Never synthesize a click in this loop.
    """
    if cue.preview or not cue.duration:
        return
    last = cue.origin
    if win.under(*cue.target) != window:
        raise ValueError("target_outside_window")
    inside = win.under(*last) == window
    while True:
        await asyncio.sleep(.008)
        if not current():
            return
        now = clock()
        if now > deadline:
            raise ValueError("outside_turn")
        if win.foreground() != window or win.escape_down():
            raise ValueError("lost_focus")
        if win.cursor() != last:
            raise ValueError("user_input")
        progress = (now-cue.started)/cue.duration
        if progress >= 1:
            return
        point = position(cue.origin, cue.target, progress)
        if point != last and point != cue.target:
            # A command can start with the pointer over a different window.
            # Keep the initial part virtual until it enters the active window.
            if not inside:
                inside = win.under(*point) == window
                if not inside:
                    continue
            win.inject("move", {}, window, point)
            last = point
