"""DPI-aware Tk control surface. Artwork is drawn locally at 3x resolution."""
from functools import lru_cache
import math
import os
from pathlib import Path
import tkinter as tk

from PIL import Image, ImageDraw, ImageFont, ImageTk


BG = "#F5F6FB"
TEXT = "#1C1D34"
MUTED = "#656980"
PURPLE = "#6048EE"
LILAC = "#F0EDFF"
TEAL = "#007E68"
DARK = "#191832"
FONTS = Path(os.environ["WINDIR"]) / "Fonts"
WIDTH, HEIGHT = 504, 781


@lru_cache(maxsize=32)
def face(size, bold):
    family = "seguisb.ttf" if bold else "segoeui.ttf"
    return ImageFont.truetype(str(FONTS/family), round(size*3))


class Art:
    def __init__(self, width, height, bg):
        self.im = Image.new("RGB", (width*3, height*3), bg)
        self.d = ImageDraw.Draw(self.im)

    def rect(self, x, y, w, h, r, color, stroke=None):
        self.d.rounded_rectangle((x*3, y*3, (x+w)*3-1, (y+h)*3-1), radius=r*3,
                                 fill=color, outline=stroke, width=3)

    def text(self, x, y, value, size=13, color=TEXT, bold=False, anchor="lm"):
        self.d.text((round(3*x), round(3*y)), value, font=face(size, bold),
                    fill=color, anchor=anchor)

    def line(self, points, color, width=1.6):
        self.d.line([(round(x*3), round(y*3)) for x, y in points], fill=color,
                    width=round(width*3), joint="curve")

    def arrow(self, x, y, s, color, border):
        pts = [(round(3*(x+dx*s)), round(3*(y+dy*s)))
               for dx, dy in [(0, 0), (6, 32), (14, 21), (29, 15)]]
        self.d.polygon(pts, fill=color)
        self.d.line(pts+[pts[0]], fill=border, width=round(4.5*s), joint="curve")

    def icon(self, name, x, y, color):
        if name == "mic":
            self.rect(x-3, y-9, 6, 12, 3, color)
            self.d.arc(((x-6)*3, (y-7)*3, (x+6)*3, (y+6)*3), 0, 180, color, width=5)
            self.line([(x, y+5), (x, y+9)], color)
            self.line([(x-3, y+9), (x+3, y+9)], color)
        elif name == "spark":
            pts = []
            for n in range(80):
                a = math.tau*n/80
                pts.append(((x+9*math.cos(a)**3)*3, (y+9*math.sin(a)**3)*3))
            self.d.polygon(pts, fill=color)
        elif name == "orbit":
            for angle in range(0, 360, 120):
                pts = [(x+7*math.cos(math.radians(t)), y+7*math.sin(math.radians(t)))
                       for t in range(angle+18, angle+132, 4)]
                self.line([(x, y)] + pts + [(x, y)], color, 1.8)
        elif name == "cube":
            pts = [(x+8*math.sin(t*math.pi/3), y-8*math.cos(t*math.pi/3)) for t in range(7)]
            self.line(pts, color)
            self.line([pts[1], (x, y), pts[-2]], color)
            self.line([(x, y), pts[3]], color)
        elif name == "stop":
            self.rect(x-6, y-6, 12, 12, 3, color)
        elif name == "play":
            self.d.polygon([((x-4)*3, (y-6)*3), ((x+5)*3, y*3),
                            ((x-4)*3, (y+6)*3)], fill=color)
        elif name == "check":
            self.line([(x-6, y), (x-2, y+4), (x+6, y-5)], color, 2)


def brand(size):
    a = Art(36, 36, BG)
    a.rect(0, 0, 36, 36, 11, PURPLE)
    a.arrow(9, 8, .64, "#FFFFFF", "white")
    a.icon("spark", 25, 11, "#8BFADD")
    return a.im.resize((size, size), Image.Resampling.LANCZOS)


def banner(pointer=True):
    """A field of curved wave lines, with a pointer at the focal point."""
    a = Art(460, 142, DARK)
    for i in range(660):
        x = i+720
        mix = .5-.5*math.cos(math.pi*i/660)
        a.d.line((x, 0, x, 426), fill=(25+int(50*mix), 24+int(28*mix), 50+int(105*mix)))
    before_waves = a.im.copy()
    for u in range(32):
        f = u / 31
        points = []
        for x in range(178, 463, 2):
            t = (x-178)/285
            y = 110 - 46*t + 24*math.sin(6.1*t + f*1.6) + (f-.5)*(28 + 88*t)
            points.append((x, y))
        color = (80+round(70*f), 65+round(65*f), 145+round(90*f))
        a.line(points, color, .55)
    fade = Image.new("L", (a.im.width, 1))
    fade.putdata([round(255*min(1., max(0., (i/3-178)/92))**1.5) for i in range(a.im.width)])
    a.im.paste(before_waves, (0, 0), fade.point(lambda v: 255-v).resize(a.im.size))
    for i in range(3):
        x, y, r = 355, 60, 29 + i*18
        a.d.ellipse(((x-r)*3, (y-r)*3, (x+r)*3, (y+r)*3), outline=("#C8B8FF", "#9888F0", "#695ABA")[i], width=3)
    for x, y, s, col in ((283, 26, 3, "#A99AFF"), (422, 102, 3, "#8BFAE4"),
                         (322, 92, 3, "#F9FDFF"), (388, 24, 2, "#AEABFF")):
        a.rect(x-s, y-s, 2*s, 2*s, s, col)
    a.icon("spark", 410, 44, "#A0FFEC")
    if pointer:
        a.arrow(356, 59, 1.38, "#9179FF", "#29245A")
        a.arrow(354, 56, 1.38, "#FAFCFF", "#EEE9FF")
    mask = Image.new("L", a.im.size)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, 1379, 425), radius=54, fill=255)
    a.im = Image.composite(a.im, Image.new("RGB", a.im.size, BG), mask)
    return a.im


class Studio:
    """Image-backed native buttons keep keyboard navigation and a visible focus ring."""
    def __init__(self, root, scale):
        self.root, self.scale = root, scale
        self.cache = {}
        root.configure(bg=BG)
        root.geometry(f"{self.px(WIDTH)}x{self.px(HEIGHT)}")
        root.resizable(False, False)
        base = Art(WIDTH, HEIGHT, BG)
        base.im.paste(brand(96), (66, 54))
        base.text(64, 32, "OpenSkidive", 21, bold=True)
        base.im.paste(banner(), (66, 198))
        base.rect(22, 224, 460, 233, 18, "#FFFFFF", "#E6E7F1")
        base.text(40, 246, "Decision model", 13, bold=True)
        base.text(464, 246, "Speech  ·  Gemini Transcribe Live", 11, MUTED, anchor="rm")
        base.text(40, 321, "Desktop access", 13, bold=True)
        base.text(464, 321, "Live access requires confirmation", 11, MUTED, anchor="rm")
        base.line([(40, 391), (464, 391)], "#ECECF4", 1)
        base.rect(22, 566, 460, 154, 15, "#FFFFFF", "#E6E7F1")
        base.text(40, 586, "Transcript & actions", 13, bold=True)
        self.background = self.picture(base.im)
        self.surface = tk.Label(root, image=self.background, borderwidth=0)
        self.surface.place(x=0, y=0)
        base.im.paste(banner(False), (66, 198))
        self.clean = self.picture(base.im)
        self.logo = ImageTk.PhotoImage(brand(64))
        root.iconphoto(True, self.logo)

    def px(self, value):
        return round(value*self.scale)

    def picture(self, im):
        return ImageTk.PhotoImage(im.resize(tuple(self.px(x/3) for x in im.size), Image.Resampling.LANCZOS))

    def tile(self, x, y, width, height, bg, command=None):
        if command:
            widget = tk.Button(self.root, command=command, bg=bg, borderwidth=0, relief="flat",
                               highlightthickness=0, activebackground=bg, takefocus=True, cursor="hand2")
            widget.bind("<Return>", lambda e: widget.invoke())
            for key, state in (("<Enter>", True), ("<Leave>", False),
                               ("<FocusIn>", True), ("<FocusOut>", False)):
                widget.bind(key, lambda e, on=state: self.hover(e.widget, on))
        else:
            widget = tk.Label(self.root, bg=bg, borderwidth=0)
        widget.place(x=self.px(x), y=self.px(y), width=self.px(width), height=self.px(height))
        widget.box = (width, height, bg)
        return widget

    def hover(self, widget, active):
        if hasattr(widget, "normal"):
            widget.configure(image=widget.hot if active and widget["state"] != "disabled" else widget.normal)

    def set(self, widget, art):
        widget.normal = self.picture(art.im)
        widget.configure(image=widget.normal)

    def button(self, widget, title, kind="choice", selected=False, icon="", disabled=False):
        key = (widget.box, title, kind, selected, icon, disabled)
        if key not in self.cache:
            w, h, bg = widget.box
            images = []
            for hover in (False, True):
                a = Art(w, h, bg)
                if kind == "switch":
                    a.rect(0, 0, w, h, 10, "#F5F5FB" if hover else bg)
                    a.text(8, h/2, title, 13, MUTED if disabled else TEXT, True)
                    a.rect(w-42, (h-20)//2, 36, 20, 10, PURPLE if selected else "#CBCFDF")
                    a.rect(w-23 if selected else w-39, (h-14)//2, 14, 14, 7, "white")
                else:
                    fill, color, stroke, radius, size = "#F6F7FB", MUTED, None, 10, 12
                    if selected:
                        fill, color, stroke = LILAC, "#563BCC", "#A99AFB"
                    if hover:
                        fill, stroke = "#E8E4FF", "#8674FA"
                    if kind in ("start", "stop"):
                        fill = ("#4E34DA" if hover else PURPLE) if kind == "start" else (
                            "#AC304C" if hover else "#CB3658")
                        color, stroke, radius, size = "white", None, 13, 15
                    if kind == "secondary":
                        fill, color, stroke, radius, size = ("#EBE8FF" if hover else "white"), TEXT, "#DADDEA", 13, 14
                    if kind == "demo":
                        fill, color, stroke, radius = ("#554A91" if hover else "#39335F"), "white", "#756FA6", 15
                    if disabled:
                        color = "#9699AE"
                    a.rect(0, 0, w, h, radius, fill, stroke)
                    tw = face(size, True).getlength(title)/3
                    if icon:
                        a.icon(icon, w/2-tw/2-5, h/2, color)
                    a.text(w/2+(11 if icon else 0), h/2-.6, title, size, color, True, "mm")
                images.append(self.picture(a.im))
            self.cache[key] = images
        widget.normal, widget.hot = self.cache[key]
        widget.configure(image=widget.normal, text=title, state="disabled" if disabled else "normal",
                         cursor="arrow" if disabled else "hand2")
