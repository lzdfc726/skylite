"""Two small per-pixel-alpha, input-transparent Win32 sprites, owned by Tk's GUI thread."""
import ctypes as c
from ctypes import wintypes as w
from functools import lru_cache
import math
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .metrics import clock
from . import relay
from .motion import position

user = c.WinDLL("user32", use_last_error=True)
gdi = c.WinDLL("gdi32", use_last_error=True)


def api(dll, name, result, *args):
    method = getattr(dll, name)
    method.argtypes, method.restype = args, result
    return method


create = api(user, "CreateWindowExW", w.HWND, w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD,
             c.c_int, c.c_int, c.c_int, c.c_int, w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID)
destroy = api(user, "DestroyWindow", w.BOOL, w.HWND)
affinity = api(user, "SetWindowDisplayAffinity", w.BOOL, w.HWND, w.DWORD)
show = api(user, "ShowWindow", w.BOOL, w.HWND, c.c_int)
update = api(user, "UpdateLayeredWindow", w.BOOL, w.HWND, w.HDC, c.POINTER(w.POINT),
             c.POINTER(w.SIZE), w.HDC, c.POINTER(w.POINT), w.DWORD, w.LPVOID, w.DWORD)
newdc = api(gdi, "CreateCompatibleDC", w.HDC, w.HDC)
freedc = api(gdi, "DeleteDC", w.BOOL, w.HDC)
dib = api(gdi, "CreateDIBSection", w.HBITMAP, w.HDC, w.LPVOID, w.UINT,
          c.POINTER(c.c_void_p), w.HANDLE, w.DWORD)
select = api(gdi, "SelectObject", w.HANDLE, w.HDC, w.HANDLE)
delete = api(gdi, "DeleteObject", w.BOOL, w.HANDLE)

VIOLET = "#8054FF"
GREEN = "#00A684"


class Layer:
    def __init__(self):
        # WS_EX_NOACTIVATE | LAYERED | TRANSPARENT | TOOLWINDOW | TOPMOST
        self.hwnd = create(0x080800A8, "STATIC", "", 0x80000000,
                           0, 0, 1, 1, None, None, None, None)
        if not self.hwnd:
            raise c.WinError(c.get_last_error())
        self.excluded = bool(affinity(self.hwnd, 0x11))
        self.dc = newdc(None)
        self.bitmap = None
        self.size = None
        self.visible = False

    def draw(self, im, x, y, alpha):
        if self.size != im.size:
            header = (w.DWORD * 10)(40, im.width, -im.height, (32 << 16) | 1)
            address = c.c_void_p()
            bitmap = dib(self.dc, header, 0, c.byref(address), None, 0)
            if not bitmap:
                raise c.WinError(c.get_last_error())
            old = select(self.dc, bitmap)
            if self.bitmap:
                delete(old)
            else:
                self.original = old
            self.size, self.bitmap, self.address = im.size, bitmap, address
        r, g, b, a = im.convert("RGBa").split()
        bgra = Image.merge("RGBA", (b, g, r, a)).tobytes()
        c.memmove(self.address, bgra, len(bgra))
        blend = (c.c_ubyte * 4)(0, 0, round(255 * min(1., max(0., alpha))), 1)
        if not update(self.hwnd, None, w.POINT(round(x), round(y)), w.SIZE(*im.size),
                      self.dc, w.POINT(0, 0), 0, blend, 2):
            raise c.WinError(c.get_last_error())
        if not self.visible:
            show(self.hwnd, 4)  # SW_SHOWNOACTIVATE
            self.visible = True

    def hide(self):
        if self.visible:
            show(self.hwnd, 0)
            self.visible = False

    def close(self):
        if self.hwnd:
            if self.bitmap:
                select(self.dc, self.original)
                delete(self.bitmap)
            freedc(self.dc)
            destroy(self.hwnd)
            self.hwnd = None


def reduce(im, scale):
    return im.resize(tuple(round(x * scale / 3) for x in im.size), Image.Resampling.LANCZOS)


@lru_cache(maxsize=32)
def halo(scale, ink, phase):
    im = Image.new("RGBA", (300, 300))
    pen = ImageDraw.Draw(im)
    r = 63 + 76*phase/15
    rgb = tuple(bytes.fromhex(ink[1:]))
    pen.ellipse((150-r, 150-r, 150+r, 150+r), fill=rgb + (22,), outline=rgb + (105,), width=4)
    for radius, color, width in [(62, "#FFFFFF", 11), (60, ink, 7)]:
        pen.ellipse((150-radius,)*2 + (150+radius,)*2, outline=color, width=width)
    pen.ellipse((140, 140, 160, 160), fill=ink, outline="white", width=4)
    return reduce(im, scale)


@lru_cache(maxsize=64)
def badge(scale, text, ink, arrow, right=True, below=True):
    font = ImageFont.truetype(str(Path(os.environ["WINDIR"])/"Fonts"/"seguisb.ttf"), 39)
    length = round(font.getlength(text)) + 114
    x = 33 if arrow else 0
    y = 33 if arrow else 0
    width, height = (length + 114, 204) if arrow else (length + 6, 102)
    im = Image.new("RGBA", (width, height))
    pen = ImageDraw.Draw(im)
    if arrow:
        if not right:
            x = width - 95
        if not below:
            y = height - 99
        points = [(x+dx, y+dy) for dx, dy in ((0, 0), (12, 72), (32, 46), (71, 34))]
        pen.polygon(points, fill=ink)
        pen.line(points + [points[0]], fill="white", width=7, joint="curve")
    left = (100 if right else 5) if arrow else 3
    top = (99 if below else 3) if arrow else 3
    pen.rounded_rectangle((left, top, left+length, top+94), radius=47,
                          fill="#17172A", outline=(255, 255, 255, 220), width=4)
    pen.ellipse((left+30, top+35, left+54, top+59), fill=ink)
    pen.text((left+72, top+44), text, fill="white", font=font, anchor="lm")
    return reduce(im, scale), round(x*scale/3), round(y*scale/3)


@lru_cache(maxsize=3)
def caption_font(name, size):
    return ImageFont.truetype(str(Path(os.environ["WINDIR"])/"Fonts"/name), size)


def progress_lines(progress):
    """Use completed milestones, never predicted time or number of clicks."""
    plan, step, stage = progress["plan"], progress["completed"], progress["stage"]
    label = {"planning": "正在规划", "running": "执行中", "replanning": "正在调整",
             "complete": "已完成", "interrupted": "已打断", "blocked": "未完成"}.get(stage, "执行中")
    reason = progress["reason"]
    hint = {**relay.ERRORS, "action_mismatch": "动作与指令不符", "missing_evidence": "未核实正文或引用",
            "duplicate_source": "来源重复", "invalid_contract": "计划格式不符",
            "unverified_milestone": "步骤尚未核实", "label_not_found": "没找到匹配的链接",
            "invalid_proposal": "动作不可用", "unverified_step": "无法确认操作结果",
            "target_changed": "页面已变化", "lost_focus": "窗口已切换",
            "preview": "仅预览，未执行", "model_error": "模型未返回有效步骤",
            "stopped": "没有可继续执行的动作", "task_limit": "已达任务上限"}.get(reason, reason)
    if stage == "complete":
        hint = "已核对全部步骤"
    elif stage == "interrupted":
        hint = "已停止后续动作"
    elif not hint and step + 1 < len(plan):
        hint = "下一步  " + plan[step+1]
    return label, progress["current"] or ("任务完成" if stage == "complete" else "正在拆解任务"), hint


def caption(scale, live, phase, words, level, action="", answer="", progress=None):
    """Render a single ephemeral caption. Cache fonts only, never the text."""
    w, h = 1308, 185 + (60 if action else 0)
    small = caption_font("msyh.ttc", 34)
    def wrap(value, face, count):
        rows = []
        while value and len(rows) < count:
            lo, hi = 1, len(value)
            while lo < hi:
                mid = (lo+hi+1)//2
                if face.getlength(value[:mid]) <= w-98:
                    lo = mid
                else:
                    hi = mid-1
            if lo < len(value) and value[lo-1:lo+1].isascii():
                split = value.rfind(" ", 0, lo)
                if split > lo//2:
                    lo = split
            if lo > 2 and lo < len(value) and value[lo] in "。！？、，）.,?!":
                lo -= 1
            rows.append(value[:lo].rstrip())
            value = value[lo:].lstrip()
        if value:
            rows[-1] = rows[-1][:-3] + "…"
        return rows
    text = " ".join(words.split())[-140:] or "Say a command…"
    font = caption_font("segoeui.ttf" if text.isascii() else "msyh.ttc", 41)
    if w-98 < font.getlength(text) <= (w-98)*1.10:
        font = caption_font("segoeui.ttf" if text.isascii() else "msyh.ttc", 37)
    spoken = wrap(text, font, 8)
    if len(spoken) > 2:
        spoken = ["…"+spoken[-2][2:], spoken[-1]]
    extra = 54*(len(spoken)-1)
    h += extra
    h += 94 if progress else 0
    lines = wrap(answer.replace("\n", " "), small, 5)
    if lines:
        h += 48*len(lines)+12
    im = Image.new("RGBA", (w, h))
    pen = ImageDraw.Draw(im)
    accent = "#76F0CE" if live else "#BDABFF"
    pen.rounded_rectangle((2, 2, w-3, h-3), 48, fill=(19, 19, 40, 246),
                          outline=(153, 150, 191, 170), width=3)
    label = caption_font("seguisb.ttf", 33)
    pen.text((44, 44), "LIVE" if live else "PREVIEW", font=label, anchor="lm", fill=accent)
    pen.text((220, 44), phase, font=label, anchor="lm", fill="#E1E2EE")
    pen.text((w-45, 44), "Esc to stop", font=label, anchor="rm", fill="#B2B3CD")
    for i, amplitude in enumerate((.5,.9,1.3,.65,1,.84,.42)):
        r = 5+round(amplitude*min(1, level)*19)
        x = w-342+i*16
        pen.rounded_rectangle((x,46-r,x+9,46+r), radius=4, fill=accent if level>.04 else "#666985")
    for i, part in enumerate(spoken):
        pen.text((44, 122+54*i), part, font=font, anchor="lm", fill="white")
    if action:
        action = " ".join(action.split())[:100]
        if small.getlength(action)>w-92:
            while action and small.getlength(action+"…")>w-92:
                action = action[:-1]
            action += "…"
        pen.text((44, 186+extra), action, font=small, anchor="lm", fill=accent)
    if progress:
        state, current, hint = progress_lines(progress)
        done, total = progress["completed"], progress["total"]
        color = "#FFCA83" if progress["stage"] in ("blocked", "replanning", "interrupted") else accent
        y = 190+extra+(60 if action else 0)
        counter = f" {done}/{total}" if total else ""
        detail = hint if progress["reason"] else current
        pen.text((44, y), wrap(state + counter + "    " + detail, small, 1)[0],
                 font=small, anchor="lm", fill=color)
        for i in range(total or 1):
            step = (w-80)/(total or 1)
            pen.rounded_rectangle((44+i*step, y+37, 34+(i+1)*step, y+48), 5,
                                  fill=accent if i < done else "#555774")
        extra += 94
    for i, line in enumerate(lines):
        pen.text((44, 190+extra+(60 if action else 0)+48*i), line, font=small, anchor="lm", fill="#E1E2EE")
    return reduce(im, scale)


class Overlay:
    def __init__(self, root):
        self.root = root
        self.scale = root.winfo_fpixels("1i")/96
        self.bounds = (user.GetSystemMetrics(0), user.GetSystemMetrics(1))
        self.ring = Layer()
        try:
            self.cursor = Layer()
            self.speech = Layer()
        except OSError:
            if hasattr(self, "cursor"):
                self.cursor.close()
            self.ring.close()
            raise
        self.excluded = self.ring.excluded and self.cursor.excluded
        self.timer = None
        self.cue = None

    def subtitle(self, live, phase, words, level, action="", answer="", progress=None):
        if self.speech.excluded:
            im = caption(self.scale, live, phase, words, level, action, answer, progress)
            self.speech.draw(im, (self.bounds[0]-im.width)//2,
                             self.bounds[1]-im.height-round(64*self.scale), 1)

    def hide(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        self.cue = None
        self.ring.hide()
        self.cursor.hide()

    def play(self, cue):
        self.hide()
        self.cue = cue
        self.start = clock() if cue.preview else cue.started
        self.tick()

    def tick(self):
        cue = self.cue
        self.timer = None
        if not cue:
            return
        age = clock() - self.start
        rest = age - cue.duration
        if rest > 1.15:
            self.hide()
            return
        alpha = min(1., (1.15-rest)/.25)
        ink = VIOLET if cue.preview else GREEN
        text = ("Preview" if cue.preview else "Live") + "  ·  " + (
            cue.detail or {"move": "Move", "click": "Click"}.get(cue.action, "Target"))
        if cue.action == "notice":
            ink, text = "#FFB855", cue.detail
        w0, h0 = self.bounds
        if cue.target:
            x, y = cue.target
            phase = round(15 * (.5-.5*math.cos(10*rest)))
            im = halo(self.scale, ink, phase)
            self.ring.draw(im, x-im.width//2, y-im.height//2, alpha)
            px, py = position(cue.origin, cue.target, age/cue.duration if cue.duration else 1)
            im, dx, dy = badge(self.scale, text, ink, True,
                               cue.action != "demo" and x + self.scale*190 < w0, y + self.scale*70 < h0)
            self.cursor.draw(im, px-dx, py-dy, alpha)
        else:
            im, _, _ = badge(self.scale, text, ink, False)
            self.cursor.draw(im, (w0-im.width)//2, self.scale*(32-8*max(0., 1-age*6)), alpha)
        self.timer = self.root.after(12 if rest < 0 else 30, self.tick)

    def close(self):
        self.hide()
        self.speech.close()
        self.cursor.close()
        self.ring.close()
