"""Win32 input primitives. No clipboard, shell, arbitrary keys or elevation."""
import ctypes as c
from ctypes import wintypes as w
from dataclasses import dataclass
from io import BytesIO
import threading
import time

import mss
from PIL import Image, ImageChops

from .metrics import clock
from .pointing import Timeline


class Mouse(c.Structure):
    _fields_ = [("x", w.LONG), ("y", w.LONG), ("data", w.DWORD),
                ("flags", w.DWORD), ("time", w.DWORD), ("extra", c.c_size_t)]


class Key(c.Structure):
    _fields_ = [("vk", w.WORD), ("scan", w.WORD), ("flags", w.DWORD),
                ("time", w.DWORD), ("extra", c.c_size_t)]


class Payload(c.Union):
    _fields_ = [("mouse", Mouse), ("key", Key)]


class Input(c.Structure):
    _fields_ = [("kind", w.DWORD), ("payload", Payload)]


user = c.WinDLL("user32", use_last_error=True)
user.SetProcessDpiAwarenessContext(c.c_void_p(-4))  # per-monitor v2, before Tk/MSS
user.GetForegroundWindow.restype = w.HWND
user.GetAncestor.argtypes = [w.HWND, w.UINT]
user.GetAncestor.restype = w.HWND
user.WindowFromPoint.argtypes = [w.POINT]
user.WindowFromPoint.restype = w.HWND
user.GetAsyncKeyState.restype = w.SHORT
user.SendInput.argtypes = [w.UINT, c.POINTER(Input), c.c_int]
user.PostMessageW.argtypes = [w.HWND, w.UINT, w.WPARAM, w.LPARAM]
user.GetClientRect.argtypes = [w.HWND, c.POINTER(w.RECT)]
user.ClientToScreen.argtypes = [w.HWND, c.POINTER(w.POINT)]


def foreground():
    return user.GetForegroundWindow() or 0


def escape_down():
    return bool(user.GetAsyncKeyState(0x1B) & 0x8000)


def cursor():
    point = w.POINT()
    if not user.GetCursorPos(c.byref(point)):
        raise c.WinError(c.get_last_error())
    return point.x, point.y


def under(x, y):
    return user.GetAncestor(user.WindowFromPoint(w.POINT(x, y)), 2)


def bounds(window):
    rect, origin = w.RECT(), w.POINT()
    if not user.GetClientRect(window, rect) or not user.ClientToScreen(window, origin):
        raise ValueError("lost_focus")
    return origin.x, origin.y, rect.right, rect.bottom


def title(window):
    text = c.create_unicode_buffer(512)
    user.GetWindowTextW(w.HWND(window), text, len(text))
    return text.value


def document_active(window, path):
    cls = c.create_unicode_buffer(128)
    user.GetClassNameW(w.HWND(window), cls, len(cls))
    if cls.value not in ("OpusApp", "KWordMainWindow", "SALFRAME"):
        return False
    heading = title(window).casefold().lstrip("* ")
    return any(heading == name or heading.startswith((name+" - ", name+" [", name+" (", name+" – "))
               for name in (path.name.casefold(), path.stem.casefold()))


def scroll_target(window):
    left, top, width, height = bounds(window)
    x, y = cursor()
    if (left <= x < left+width and top+height//5 <= y < top+height and under(x, y) == window):
        return x, y
    # Keep the physical cursor where the user left it. The message carries
    # its own screen point inside the foreground browser's visible content.
    for dx in (.5, .35, .65):
        p = left+int(width*dx), top+int(height*.56)
        if under(*p) == window:
            return p
    raise ValueError("pointer_outside_window")


def browser_key(window, key):
    if foreground() != window or escape_down():
        raise ValueError("lost_focus")
    scan = user.MapVirtualKeyW(key, 0)
    bits = 1 | (scan << 16) | (1 << 24)
    if not user.PostMessageW(window, 0x100, key, bits):
        raise OSError("Key down failed")
    if not user.PostMessageW(window, 0x101, key, bits | 0xc0000000):
        raise OSError("Key up failed")


def mouse(flags, data=0):
    return Input(0, Payload(mouse=Mouse(0, 0, data, flags, 0, 0)))


def send(*events):
    inputs = (Input * len(events))(*events)
    if user.SendInput(len(events), inputs, c.sizeof(Input)) != len(events):
        raise OSError("SendInput rejected by Windows")


_ARROWS = {"left": 37, "up": 38, "right": 39, "down": 40}
_KEYS = {**_ARROWS, "tab": 9, "enter": 13, "space": 32, "shift": 16, "ctrl": 17,
         "alt": 18, **{c: ord(c.upper()) for c in "acfvsl"}}


def press_key(window, key, *, board=False):
    from .shortcuts import KEY_NAMES
    if key not in KEY_NAMES:
        raise ValueError("invalid_arguments")
    if board:
        if key not in _ARROWS or "2048" not in title(window):
            raise ValueError("board_missing")
        browser_key(window, _ARROWS[key])
        return
    _send_chord(window, [_KEYS[name] for name in key.split("+")])


def word_new(window):
    from .word import is_word
    if not is_word(window):
        raise ValueError("lost_focus")
    _send_chord(window, [_KEYS["ctrl"], ord("N")])


def owned_dialog(window, active):
    return bool(active and window != active and user.GetAncestor(w.HWND(active), 3) == window)


def office_key(window, target):
    from .word import WPS_TABS, editor
    app = editor(window)
    if not app or foreground() != window or escape_down():
        raise ValueError("lost_focus")
    if any(user.GetAsyncKeyState(vk) & 0x8000 for vk in (1, 2, 16, 17, 18, 91, 92)):
        raise ValueError("user_input")
    if target == "save":
        press_key(window, "ctrl+s")
    elif app == "WPS" and target in WPS_TABS:
        _send_chord(window, [_KEYS["alt"], ord(WPS_TABS[target])])
    elif app == "WPS" and target == "dismiss_tips":
        _send_chord(window, [_KEYS["alt"]])
    elif app == "WPS" and target == "blank":
        word_new(window)
    else:
        raise ValueError("invalid_arguments")


def _send_chord(window, keys):
    if any(user.GetAsyncKeyState(vk) & 0x8000 for vk in keys):
        raise ValueError("user_input")
    if foreground() != window or escape_down():
        raise ValueError("lost_focus")
    events = [Input(1, Payload(key=Key(vk, 0, flag | int(vk in _ARROWS.values()), 0, 0)))
              for group, flag in ((keys, 0), (reversed(keys), 2)) for vk in group]
    send(*events)


def inject(name, args, window, point):
    if not window or window != foreground() or escape_down():
        raise ValueError("lost_focus")
    if any(user.GetAsyncKeyState(key) & 0x8000 for key in (1, 2, 16, 17, 18, 91, 92)):
        raise ValueError("user_input")
    if name == "scroll":
        if point is not None:
            x, y = point
            if under(x, y) != window or foreground() != window or escape_down():
                raise ValueError("lost_focus")
            delta = 120 if args["direction"] == "up" else -120
            if not user.PostMessageW(window, 0x020A, (delta & 0xffff) << 16,
                                     ((y & 0xffff) << 16) | (x & 0xffff)):
                raise OSError("Scroll failed")
            return
        if under(*cursor()) != window:
            raise ValueError("pointer_outside_window")
        send(mouse(0x0800, 120 if args["direction"] == "up" else -120))
    elif name in ("arrow", "press_key"):
        press_key(window, args["key"], board=name == "arrow")
    elif name == "navigate":
        key = {"page_up": 33, "page_down": 34, "home": 36, "end": 35}[args["key"]]
        send(*(Input(1, Payload(key=Key(key, 0, flag, 0, 0))) for flag in (0, 2)))
    elif name in ("move", "click"):
        if under(*point) != window:
            raise ValueError("target_outside_window")
        if not user.SetCursorPos(*point) or cursor() != point:
            raise ValueError("pointer_blocked")
        if name == "click":
            if foreground() != window or under(*point) != window or escape_down():
                raise ValueError("target_changed")
            send(mouse(0x0002), mouse(0x0004))
    else:
        raise ValueError("unsupported")


@dataclass(frozen=True)
class Frame:
    pixels: Image.Image
    at: float
    window: int
    inset: tuple | None = None
    started_at: float | None = None

    def preview(self):
        width, height = self.pixels.size
        scale = min(1, 1280/width, 800/height)
        if scale == 1:
            return self.pixels
        size = max(1, round(width*scale)), max(1, round(height*scale))
        return self.pixels.resize(size, Image.Resampling.BILINEAR)

    def jpeg(self):
        out = BytesIO()
        self.preview().save(out, format="JPEG", quality=75)
        return out.getvalue()

    def marked_jpeg(self, mark):
        image, inset = mark.annotate(self.preview())
        out = BytesIO()
        image.save(out, format="JPEG", quality=88, subsampling=0)
        return out.getvalue(), Frame(self.pixels, self.at, self.window, inset)


class Screen:
    def __init__(self, fps, rect=None, *, pointing=False):
        self.fps = fps
        self.rect = rect
        self.latest = None
        self.sent = None
        self.error = None
        self.stop = threading.Event()
        self.capture_requested = threading.Event()
        self.thread = threading.Thread(target=self._capture, daemon=True)
        self.timeline = Timeline() if pointing else None
        self.pointer_thread = None

    def _pointer(self):
        try:
            area = self.rect
            while not self.stop.is_set():
                hwnd = foreground()
                x, y = cursor()
                held = any(user.GetAsyncKeyState(vk) & 0x8000 for vk in (1, 17))
                if not hwnd or under(x, y) != hwnd:
                    hwnd = 0
                x, y = x-area["left"], y-area["top"]
                if not (0 <= x < area["width"] and 0 <= y < area["height"]):
                    hwnd = 0
                self.timeline.sample(clock(), hwnd, x, y, held)
                self.stop.wait(.012)
        except Exception as exc:
            self.error = exc
            self.stop.set()

    def _capture(self):
        try:
            with mss.MSS() as source:
                area = self.rect or next((m for m in source.monitors[1:] if m.get("is_primary")),
                                         source.monitors[1])
                self.rect = area
                if self.timeline:
                    self.pointer_thread = threading.Thread(target=self._pointer, daemon=True)
                    self.pointer_thread.start()
                while not self.stop.is_set():
                    self.capture_requested.clear()
                    at = clock()
                    hwnd = foreground()
                    raw = source.grab(area)
                    sampled = (at + clock())/2
                    im = Image.frombytes("RGB", raw.size, raw.raw, "raw", "BGRX")
                    if hwnd == foreground():
                        self.latest = Frame(im, sampled, hwnd, started_at=at)
                        if self.timeline:
                            self.timeline.remember(self.latest)
                    self.capture_requested.wait(max(0, 1/self.fps - (clock()-at)))
        except Exception as exc:
            self.error = exc

    def read(self):
        if self.error:
            raise self.error
        if self.latest is None or clock() - self.latest.at > max(.5, 2/self.fps):
            raise RuntimeError("Screen capture unavailable or stalled")
        return self.latest

    def request_frame(self):
        self.capture_requested.set()

    def refresh(self):
        """In a worker, wait for a capture that began after the pointer settled."""
        start = clock()
        self.request_frame()
        while not self.stop.is_set() and clock() - start < .5:
            frame = self.latest
            if frame and (frame.started_at or frame.at) > start:
                return
            if self.error or self.stop.wait(.005):
                break
        raise ValueError("stale_screen")

    def __enter__(self):
        self.thread.start()
        for _ in range(150):
            if self.latest or self.error:
                break
            time.sleep(.02)
        try:
            self.read()
        except Exception:
            self.stop.set()
            raise
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.request_frame()
        self.thread.join(timeout=2)
        if self.pointer_thread:
            self.pointer_thread.join(timeout=2)
        if self.timeline:
            self.timeline.sample(clock(), 0, 0, 0)

    def mark_point(self, mark, window):
        if not self.timeline or mark.window != window or window != foreground():
            raise ValueError("stale_mark")
        mark.validate(self.read(), self.timeline.epoch, clock())
        x, y = mark.center
        return self.rect["left"]+x, self.rect["top"]+y

    def point(self, ref, window, x, y, *, bounds=None, candidate=None):
        current = self.read()
        if (not ref or current.window != window or ref.window != window or
                clock() - ref.at > 5 or current.pixels.size != ref.pixels.size):
            raise ValueError("stale_screen")
        width, height = ref.pixels.size
        if ref.inset:
            l, t, r, b = ref.inset
            scale = min(1, 1280/width, 800/height)
            if (l-2 <= x*round(width*scale)/1000 <= r+2 and
                    t-2 <= y*round(height*scale)/1000 <= b+2):
                raise ValueError("inset_not_interactive")
        box = (x*width//1000-18, y*height//1000-18, x*width//1000+18, y*height//1000+18)
        dif = ImageChops.difference(ref.pixels.crop(box), current.pixels.crop(box))
        if dif.convert("L").point(lambda v: 255 if v > 24 else 0).histogram()[255] > 25:
            raise ValueError("target_changed")
        if bounds is not None:
            # UIA reports physical screen pixels. Check the entire visible control,
            # including labels far from a blank center, against both source frames.
            left, top, right, bottom = bounds
            dx, dy = self.rect["left"], self.rect["top"]
            rw, rh = self.rect["width"], self.rect["height"]
            if not (dx <= left < right <= dx+rw and dy <= top < bottom <= dy+rh):
                raise ValueError("target_changed")
            box = ((left-dx)*width//rw, (top-dy)*height//rh,
                   ((right-dx)*width+rw-1)//rw, ((bottom-dy)*height+rh-1)//rh)
            now = current.pixels.crop(box)
            for source in (ref, candidate):
                if source is None or source is current:
                    continue
                if source.window != window or source.pixels.size != current.pixels.size:
                    raise ValueError("target_changed")
                delta = ImageChops.difference(source.pixels.crop(box), now)
                if sum(delta.convert("L").histogram()[25:]) > 25:
                    raise ValueError("target_changed")
        return (self.rect["left"] + x*self.rect["width"]//1000,
                self.rect["top"] + y*self.rect["height"]//1000)
