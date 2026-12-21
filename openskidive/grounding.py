"""Read-only local OCR. One worker owns the engine and a single foreground image."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import re

from PIL import ImageChops

from .apps import normalize
from .desktop_actions import element_intent, safe_label
from .metrics import clock
from .routing import BLOCK, NEGATIVE, pointer_intent


@dataclass(frozen=True)
class Line:
    text: str
    box: tuple[int, int, int, int]
    score: float

    @property
    def center(self):
        l, t, r, b = self.box
        return (l+r)//2, (t+b)//2


@dataclass(frozen=True)
class Evidence:
    window: int
    region: tuple
    bounds: tuple  # screen-image pixels, relative to the capture origin
    point: tuple
    label: str
    source: str
    score: float


def overlaps(a, b):
    return a[0] < b[2] and a[1] < b[3] and a[2] > b[0] and a[3] > b[1]


def expand(box, region, dx, dy):
    l, t, r, b = box
    return (max(region[0], l-dx), max(region[1], t-dy),
            min(region[2], r+dx), min(region[3], b+dy))


def union(a, b):
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def contains(box, xy):
    return box[0] <= xy[0] < box[2] and box[1] <= xy[1] < box[3]


def allowed(goal, query):
    """Only explicit, literal, low-risk native clicks can use a pixel fallback."""
    op, _ = pointer_intent(goal)
    parsed = element_intent(goal)
    key = normalize(query)
    return bool(op == "click" and 2 <= len(key) <= 48 and
                parsed and parsed.operation == "invoke_element" and normalize(parsed.query) == key
                and safe_label(query) and not BLOCK.search(key) and not NEGATIVE.search(goal)
                and not re.search(r"拒绝|接受|同意|批准|共享|录制|拨打|邀请|上传|发布|签名|转发|退出|"
                                  r"reject|accept|approve|share|record|invite|upload|publish|joinnow|"
                                  r"sign(in|out)|allow|discard|purchase|confirm|delete|submit", key))


def names_for(query, title):
    """Remove an explicit foreground app qualifier only when its title agrees."""
    key, app = normalize(query), normalize(title)
    result = {key}
    if not 3 <= len(app) <= 24 or app not in key:
        return result
    if key.startswith(app):
        result.add(key[len(app):].removeprefix("里").removeprefix("的"))
    # "加入腾讯会议" can match "加入会议" in a window titled "腾讯会议".
    if key.endswith(app) and len(key) > len(app) and re.fullmatch(r"[一-龥]+", app):
        result.update(key[:-len(app)] + app[i:] for i in range(1, len(app)-1))
    return {s for s in result if len(s) >= 2}


def read_lines(engine, pixels, region):
    l, t, r, b = region
    result = engine(pixels.crop(region), use_cls=False)
    lines = []
    if result.txts:
        for text, pts, score in zip(result.txts, result.boxes, result.scores):
            xs, ys = zip(*pts)
            box = (max(l, l+int(min(xs))), max(t, t+int(min(ys))),
                   min(r, l+int(max(xs))+1), min(b, t+int(max(ys))+1))
            if box[2] > box[0] and box[3] > box[1]:
                lines.append(Line(text, box, float(score)))
    return tuple(lines)


def engine():
    from rapidocr import RapidOCR
    return RapidOCR(params={"Global.use_cls": False, "Global.log_level": "error",
                            "EngineConfig.onnxruntime.intra_op_num_threads": 3,
                            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                            "Det.limit_type": "max", "Det.limit_side_len": 1280})


class Index:
    """No ASR, scheduler or OS handles on the worker. Results never trigger actions."""
    def __init__(self, reader=None):
        self.reader = reader
        self.last = None
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="desktop-ocr")
        self.prefetch = None
        self.after = 0.
        self.disabled = False

    def close(self):
        if self.prefetch:
            self.prefetch.cancel()
        self.worker.shutdown(wait=False, cancel_futures=True)

    def read(self, pixels, box):
        if self.reader is None:
            model = engine()
            self.reader = lambda img, roi: read_lines(model, img, roi)
        return self.reader(pixels, box)

    def scan(self, frame, region, revision):
        key = (frame.window, region, revision, frame.pixels.size)
        roi, kept, mode = region, (), "full"
        if self.last and self.last[0] == key:
            _, prev, old = self.last
            delta = ImageChops.difference(prev.crop(region), frame.pixels.crop(region)).getbbox()
            if not delta:
                return old, "cached"
            l, t, r, b = delta
            roi = expand((l+region[0], t+region[1], r+region[0], b+region[1]), region, 100, 36)
            # Do not cut through existing text when updating a menu or badge.
            while True:
                previous = roi
                for item in old:
                    if overlaps(item.box, roi):
                        roi = union(roi, expand(item.box, region, 8, 6))
                if roi == previous:
                    break
            kept = tuple(x for x in old if not overlaps(x.box, roi))
            mode = "partial" if roi != region else "full"
        lines = kept + self.read(frame.pixels, roi)
        self.last = (key, frame.pixels, lines)
        return lines, mode

    def schedule(self, frame, region, revision, now, log):
        if self.disabled or now < self.after or self.prefetch and not self.prefetch.done():
            return
        self.after = now + .55

        async def run():
            start = clock()
            try:
                lines, mode = await asyncio.get_running_loop().run_in_executor(
                    self.worker, self.scan, frame, region, revision)
                if mode != "cached":
                    log.write("ocr_scan", dict(scan_mode=mode, count=len(lines),
                                              elapsed_ms=round((clock()-start)*1000)))
            except Exception as exc:
                self.disabled = True
                log.write("ocr_unavailable", dict(error=type(exc).__name__))

        self.prefetch = asyncio.create_task(run())

    def resolve(self, frame, region, revision, query, title, hints):
        lines, mode = self.scan(frame, region, revision)
        names = names_for(query, title)
        matches = [item for item in lines if normalize(item.text) in names]
        if len(matches) != 1:
            raise ValueError("ambiguous_target" if matches else "label_not_found")
        chosen = matches[0]
        if not .93 <= chosen.score <= 1 or not safe_label(chosen.text) or BLOCK.search(normalize(chosen.text)):
            raise ValueError("uncertain_target")
        # Fresh, tightly cropped second pass. Do not recover text from model coordinates.
        crop = expand(chosen.box, region, 44, 24)
        again = [x for x in self.read(frame.pixels, crop)
                 if normalize(x.text) == normalize(chosen.text)]
        if (len(again) != 1 or not .93 <= again[0].score <= 1 or not contains(chosen.box, again[0].center)
                or not contains(again[0].box, chosen.center)):
            raise ValueError("uncertain_target")
        box = union(chosen.box, again[0].box)
        point, source = chosen.center, "ocr"
        if any(x is not chosen and overlaps(x.box, box) for x in lines):
            raise ValueError("ambiguous_target")
        if hints:
            ref, items = hints
            hits = [h for h in items if h.label in names]
            if len(hits) == 1:
                hint = hits[0]
                w, h = frame.pixels.size
                xy = (hint.x*w//1000, hint.y*h//1000)
                # A nearby icon is admissible only with a separately grounded label
                # anchor and a clear, unchanged path to that label.
                anchor = getattr(hint, "anchor", None)
                if anchor:
                    anchor = (anchor[0]*w//1000, anchor[1]*h//1000)
                extent = min(90, (box[3]-box[1])*3)
                area = union(box, expand((*xy, xy[0]+1, xy[1]+1), region, 9, 9))
                invalid = (not contains(region, xy) or not contains(expand(box, region, 8, extent), xy)
                        or (not contains(box, xy) and not (anchor and contains(box, anchor)))
                        or any(x is not chosen and overlaps(x.box, area) for x in lines)
                        or ref.window != frame.window or ref.pixels.size != frame.pixels.size
                        or ImageChops.difference(ref.pixels.crop(area), frame.pixels.crop(area)).getbbox())
                # Discard stale icon coordinates. The unique, independently
                # re-read text still has to pass both foreground hit tests.
                if not invalid:
                    point, box, source = xy, area, "ocr_vl"
        return Evidence(frame.window, region, box, point, chosen.text, source,
                        min(chosen.score, again[0].score)), mode

    async def lookup(self, frame, region, revision, query, title, hints):
        if self.disabled:
            raise ValueError("ocr_unavailable")
        try:
            return await asyncio.get_running_loop().run_in_executor(
                self.worker, self.resolve, frame, region, revision, query, title, hints)
        except ValueError as exc:
            if str(exc) in ("ambiguous_target", "uncertain_target", "label_not_found", "target_changed"):
                raise
            raise ValueError("ocr_unavailable") from None
        except Exception:
            raise ValueError("ocr_unavailable") from None
