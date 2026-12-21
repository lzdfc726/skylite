"""Scheduler-owned, bounded history. Never persist pixels, speech or UIA strings."""
from collections import deque
from dataclasses import dataclass, field
from itertools import count

from PIL import Image, ImageChops

from .metrics import clock


@dataclass(frozen=True)
class Entry:
    sequence: int
    kind: str
    occurred_at: float
    received_at: float
    scene: int
    revision: int
    speech: int = 0
    action: int = 0
    parent: int = 0
    status: str = ""


@dataclass(frozen=True)
class View:
    at: float
    window: int
    scene: int
    revision: int
    thumbnail: Image.Image = field(repr=False, compare=False)


class SessionTimeline:
    """Events are appended in arrival order. Audio anchors use acquisition time."""

    def __init__(self):
        self.events = deque(maxlen=1024)
        self.views = deque(maxlen=192)
        self.serials = count(1)
        self.revision = 0
        self.last_input = 0

    def add(self, kind, scene, *, at=None, speech=0, action=0, parent=0, status=""):
        now = clock()
        entry = Entry(next(self.serials), kind, now if at is None else at, now, scene,
                      self.revision, speech, action, parent, status)
        self.events.append(entry)
        return entry.sequence

    def dispatched(self, scene, action, speech, at):
        self.revision += 1
        self.last_input = action
        self.add("action_dispatched", scene, at=at, action=action, speech=speech)

    def remember(self, frame, scene, thumb):
        # Reuse the representation of a stable scene across consecutive captures.
        last = self.views[-1] if self.views else None
        if last and frame.at <= last.at:
            return
        thumbnail = (last.thumbnail if last and last.scene == scene
                     and last.revision == self.revision else thumb.convert("L"))
        self.views.append(View(frame.at, frame.window, scene, self.revision, thumbnail))
        while self.views and self.views[0].at < frame.at - 3:
            self.views.popleft()
        self.add("frame", scene, at=frame.at, action=self.last_input)

    def anchor(self, at, window):
        # Never reach back through another window or forward into an ASR delay.
        for view in reversed(self.views):
            if view.at <= at:
                if view.window == window and at - view.at <= .25:
                    return view
                break


def visual_change(before, after, *, localized=False):
    """Detect global repaint or a concentrated change in a small set of pixels."""
    mask = ImageChops.difference(before, after).convert("L").point([0]*33 + [255]*223)
    count_changed = mask.histogram()[255]
    if count_changed > mask.width * mask.height * .03:
        # A compact banner can exceed the old 3% threshold. Restrict this
        # distinction to a tight bounding box, never a distributed repaint.
        if localized:
            left, top, right, bottom = mask.getbbox()
            if ((right-left)*(bottom-top) <= mask.width*mask.height*.12
                    and max((right-left)/mask.width, (bottom-top)/mask.height) <= .55):
                return "local"
        return "global"
    if count_changed >= 24:
        # BOX reports the fraction changed per roughly 16x16 tile. Ignore a
        # blinking insertion caret or a few unrelated pixels on the desktop.
        grid = (max(1, mask.width // 16), max(1, mask.height // 16))
        if mask.resize(grid, Image.Resampling.BOX).getextrema()[1] >= 51:
            return "local"
    return ""
