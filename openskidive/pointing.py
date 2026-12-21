"""Short-lived, primary-screen-relative pointer and image history. No disk I/O."""
from collections import deque
from dataclasses import dataclass
from math import hypot
from threading import Lock

from PIL import Image, ImageChops, ImageDraw


HISTORY = 3.0
TILE = (512, 384)
OVERVIEW = (384, 240)


@dataclass(frozen=True)
class Sample:
    at: float
    x: int
    y: int
    held: bool


@dataclass(frozen=True)
class Snapshot:
    at: float
    size: tuple
    overview: Image.Image
    tile: Image.Image
    origin: tuple


def overview(image):
    w, h = image.size
    scale = min(1, OVERVIEW[0]/w, OVERVIEW[1]/h)
    return image.resize((max(1, round(w*scale)), max(1, round(h*scale))),
                        Image.Resampling.NEAREST)


def changed(a, b, threshold, limit):
    hist = ImageChops.difference(a, b).convert("L").histogram()
    return sum(hist[threshold+1:]) > limit


@dataclass(frozen=True)
class Mark:
    kind: str
    path: tuple
    window: int
    epoch: int
    shot: Snapshot
    at: float

    @property
    def bounds(self):
        xs = [p.x for p in self.path]
        ys = [p.y for p in self.path]
        return min(xs), min(ys), max(xs), max(ys)

    @property
    def center(self):
        l, t, r, b = self.bounds
        return (l+r)//2, (t+b)//2

    def validate(self, frame, epoch, now):
        s = self.shot
        if (epoch != self.epoch or frame.window != self.window or not self.window
                or frame.pixels.size != s.size or now-s.at > 5 or frame.at < s.at):
            raise ValueError("stale_mark")
        # A nearby patch alone cannot distinguish the same icon on two pages.
        if changed(s.overview, overview(frame.pixels), 32, s.overview.width*s.overview.height*.08):
            raise ValueError("scene_changed")
        x, y = self.center
        u, v = s.origin
        l, t, r, b = self.bounds
        box = (max(u, min(x-20, l)), max(v, min(y-20, t)),
               min(u+s.tile.width, max(x+20, r+1)), min(v+s.tile.height, max(y+20, b+1)))
        old = s.tile.crop((box[0]-u, box[1]-v, box[2]-u, box[3]-v))
        if changed(old, frame.pixels.crop(box), 24, 25):
            raise ValueError("target_changed")

    def describe(self, turn, zoom):
        w, h = self.shot.size
        x, y = self.center
        l, t, r, b = self.bounds
        return (f"[pointer turn_id={turn.token} mark_id={turn.token} kind={self.kind} "
                f"start_ms={round((self.path[0].at-turn.start)*1000)} "
                f"end_ms={round((self.path[-1].at-turn.start)*1000)} "
                f"anchor_ms={round((self.at-turn.start)*1000)} "
                f"center={x*1000//w},{y*1000//h} "
                f"bounds={l*1000//w},{t*1000//h},{r*1000//w},{b*1000//h} "
                f"zoom={int(zoom)}]")

    def annotate(self, preview):
        """Draw on a copy. A zoom box never changes the full-screen coordinate system."""
        im = preview.copy()
        w, h = im.size
        sx, sy = w/self.shot.size[0], h/self.shot.size[1]
        x, y = self.center
        cx, cy = int(x*sx), int(y*sy)
        draw = ImageDraw.Draw(im)
        color = "#00ac99"
        inset = None
        if self.kind != "point":
            draw.line([(round(p.x*sx), round(p.y*sy)) for p in self.path], color, 3)
            # Use native pixels from the time of the gesture, not a resized preview.
            u, v = self.shot.origin
            a, b = min(320, w//3), min(208, h//3)
            if a >= 96 and b >= 64:
                left = max(0, min(x-u-a//2, self.shot.tile.width-a))
                top = max(0, min(y-v-b//2, self.shot.tile.height-b))
                tile = self.shot.tile.crop((left, top, left+a, top+b))
                dx, dy = (w-a-5 if cx < w//2 else 5), (h-b-5 if cy < h//2 else 5)
                im.paste(tile, (dx, dy))
                inset = (dx-4, dy-4, dx+a+3, dy+b+3)
                draw.rectangle(inset, outline="#ff9000", width=4)
        for radius, ink in ((11, "white"), (9, color)):
            draw.ellipse((cx-radius, cy-radius, cx+radius, cy+radius), outline=ink, width=2)
        return im, inset


def _gesture(points):
    """Classify a completed stroke. A normal straight mouse transit is not a mark."""
    xs = [p.x for p in points]
    ys = [p.y for p in points]
    w, h = max(xs)-min(xs), max(ys)-min(ys)
    if max(w, h) < 16:
        return None
    first, last = points[0], points[-1]
    gap = hypot(last.x-first.x, last.y-first.y)
    if min(w, h) >= 16 and gap <= max(w, h)*.32 and len(points) >= 7:
        # Signed area distinguishes a loop from travelling out and back.
        area = sum(a.x*b.y-a.y*b.x for a, b in zip(points, points[1:]+points[:1]))
        if abs(area) >= .75*w*h:
            return "circle"
    if first.held:
        return "line" if min(w, h) <= max(10, .18*max(w, h)) else "box"


def _stroke(points):
    if not points:
        return
    kind = _gesture(points)
    if points[0].held:
        if kind:
            yield kind, points
        return
    # A circle can be embedded in a longer motion, with no pause at either end.
    # Drop stationary samples and only test paths that return near an earlier point.
    moving = []
    for p in points:
        if not moving or hypot(p.x-moving[-1].x, p.y-moving[-1].y) >= 4:
            moving.append(p)
    # Prefer the compact loop to a loop plus the approach/departure along
    # the same line. Prefix sums keep each area/perimeter estimate O(1).
    length, area = [0.], [0.]
    for a, b in zip(moving, moving[1:]):
        length.append(length[-1]+hypot(b.x-a.x, b.y-a.y))
        area.append(area[-1]+a.x*b.y-a.y*b.x)
    best, score = None, 0
    for j in range(len(moving)-1, 5, -1):
        p = moving[j]
        if best and p.at < best[0].at:
            break
        for i in range(j-6, -1, -1):
            q = moving[i]
            if abs(p.x-q.x) <= 14 and abs(p.y-q.y) <= 14:
                perimeter = length[j]-length[i]+hypot(p.x-q.x, p.y-q.y)
                quality = abs(area[j]-area[i]+p.x*q.y-p.y*q.x)/perimeter**2
                if quality > score and _gesture(moving[i:j+1]) == "circle":
                    best, score = moving[i:j+1], quality
    if best:
        yield "circle", best
    elif kind:
        yield kind, points


def _candidates(points):
    """Split at pauses, button edges and sampling gaps. Yield closed gestures and dwells."""
    stroke, dwell = [], []
    for p in points:
        if stroke and (p.held != stroke[-1].held or p.at-stroke[-1].at > .12):
            yield from _stroke(stroke)
            if dwell and not dwell[0].held and dwell[-1].at-dwell[0].at >= .18:
                yield "point", dwell
            stroke, dwell = [], []
        if not dwell or hypot(p.x-dwell[0].x, p.y-dwell[0].y) > 6:
            if dwell and not dwell[0].held and dwell[-1].at-dwell[0].at >= .18:
                yield "point", dwell
            dwell = []
        dwell.append(p)
        stroke.append(p)
        if not p.held and p.at-dwell[0].at >= .12:
            yield from _stroke(stroke)
            stroke = [p]
    yield from _stroke(stroke)
    if dwell and not dwell[0].held and dwell[-1].at-dwell[0].at >= .18:
        yield "point", dwell


class Timeline:
    """At most 3 seconds, 15 image pairs/s and 100 pointer samples/s plus endpoints."""
    def __init__(self):
        self.lock = Lock()
        self.window = 0
        self.epoch = 0
        self.points = deque(maxlen=301)
        self.images = deque(maxlen=46)

    def _focus(self, window):
        if self.window != window:
            self.window = window
            self.epoch += 1
            self.points.clear()
            self.images.clear()

    def sample(self, at, window, x, y, held=False):
        with self.lock:
            self._focus(window)
            if not window:
                return
            self.points.append(Sample(at, x, y, held))
            for queue in (self.points, self.images):
                while queue and queue[0].at < at-HISTORY:
                    queue.popleft()

    def remember(self, frame):
        with self.lock:
            if (not self.points or frame.window != self.window or
                    (self.images and frame.at-self.images[-1].at < 1/15 - .002)):
                return
            p = min(self.points, key=lambda item: abs(item.at-frame.at))
            epoch = self.epoch
        w, h = frame.pixels.size
        if abs(frame.at-p.at) > .12 or not (0 <= p.x < w and 0 <= p.y < h):
            return
        tw, th = min(w, TILE[0]), min(h, TILE[1])
        u = max(0, min(p.x-tw//2, w-tw))
        v = max(0, min(p.y-th//2, h-th))
        shot = Snapshot(frame.at, (w, h), overview(frame.pixels),
                        frame.pixels.crop((u, v, u+tw, v+th)), (u, v))
        with self.lock:
            if self.epoch == epoch:
                self.images.append(shot)

    def resolve(self, window, start, end, since):
        with self.lock:
            if not window or window != self.window:
                return None
            epoch = self.epoch
            points = [p for p in self.points if max(since, start-HISTORY) <= p.at <= end]
            images = tuple(self.images)
        if not points or not images:
            return None
        # A recent explicit mark wins over an incidental pause after moving away.
        # For a passive pointer, prefer a dwell overlapping speech onset.
        candidates = [(kind, path) for kind, path in _candidates(points)
                      if kind != "point" or path[-1].at >= start-.1]
        def rank(candidate):
            kind, path = candidate
            if kind != "point":
                return 1, path[-1].at
            return 0, -max(0, path[0].at-start, start-path[-1].at)
        if not candidates:
            return None
        kind, path = max(candidates, key=rank)
        when = max(path[0].at, min(path[-1].at, start)) if kind == "point" else path[-1].at
        xs, ys = [p.x for p in path], [p.y for p in path]
        x, y = (min(xs)+max(xs))//2, (min(ys)+max(ys))//2
        def covers(s):
            return (s.at >= since and abs(s.at-when) <= .16 and
                    s.origin[0] <= max(0, x-20) and s.origin[1] <= max(0, y-20) and
                    s.origin[0]+s.tile.width >= min(s.size[0], x+20) and
                    s.origin[1]+s.tile.height >= min(s.size[1], y+20))
        shot = min((s for s in images if covers(s)), key=lambda s: abs(s.at-when), default=None)
        if shot:
            return Mark(kind, tuple(path), window, epoch, shot, when)
