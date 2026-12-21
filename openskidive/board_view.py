"""Locate a regular grid in a local capture, never use its geometry to click."""
from collections import Counter
import re

from PIL import Image, ImageChops

_RUN = re.compile(rb"\x00{9,}")


def _lines(image):
    # Look for low local contrast, not identical colors. A tile can have a
    # gradient or a shadow without losing the four regular gutter edges.
    # Measure rows in both orientations so a toolbar cannot stand in for a grid.
    width, height = image.size
    delta = ImageChops.difference(image, ImageChops.offset(image, 1, 0))
    data = delta.point(lambda value: 0 if value < 6 else 255).tobytes()
    hits = Counter()
    for pos in range(0, height, 3):
        start = pos * width
        # A run of N low-contrast pairs covers N+1 pixels.
        runs = [(m.start(), m.end()+1) for m in _RUN.finditer(data[start+1:start+width])]
        for j in range(len(runs)-3):
            a, b = runs[j]
            size = b-a
            # A wide gutter can itself be a monochrome run.
            next_cells = [(x, y) for x, y in runs[j+1:j+9] if y-x >= size*.8][:3]
            if len(next_cells) < 3:
                continue
            gap = next_cells[0][0]-b
            if gap < 1 or gap > size*.45:
                continue
            pitch = size + gap
            if not all(abs((r-l)-size) <= max(2, size*.09) and abs(l-a-i*pitch) <= max(3, pitch*.10)
                       for i, (l, r) in enumerate(next_cells, 1)):
                continue
            hits[a, next_cells[-1][1]] += 1
    return [(x, y) for (x, y), count in hits.most_common(24) if count >= 3]


def locate(image, viewport):
    """Return one observed 4x4 square, or no evidence. Never guess a center."""
    l, t, r, b = viewport
    w, h = r-l, b-t
    if min(w, h) < 120 or l < 0 or t < 0 or r > image.width or b > image.height:
        return None
    scale = min(1., 1100/w, 700/h)
    patch = image.resize((round(w*scale), round(h*scale)), Image.Resampling.NEAREST,
                         box=viewport).convert("L")
    cols = _lines(patch)
    if not cols:
        return None
    rows = _lines(patch.transpose(Image.Transpose.TRANSPOSE))
    matches = []
    for x1, x2 in cols:
        for y1, y2 in rows:
            size = x2-x1
            if abs(y2-y1-size) > max(4, size*.04):
                continue
            if size < max(56, min(patch.size)*.16):
                continue
            if not _gutters(patch.crop((x1, y1, x2, y2))):
                continue
            box = (l+round(x1*w/patch.width), t+round(y1*h/patch.height),
                   l+round(x2*w/patch.width), t+round(y2*h/patch.height))
            if matches and max(abs(a-b) for a, b in zip(matches[0], box)) > size*.08/scale:
                return None
            matches.append(box)
    return matches[0] if matches else None


def _gutters(square):
    # Gutter centers form a connected background. Exclude text at tile centers.
    im = square.resize((100, 100), Image.Resampling.NEAREST)
    dividers = (24, 50, 75)
    samples = [im.getpixel((x, y)) for x in dividers for y in range(5, 100, 10)]
    samples += [im.getpixel((y, x)) for x in dividers for y in range(5, 100, 10)]
    base = sorted(samples)[len(samples)//2]
    if sum(abs(p-base) < 8 for p in samples) < 44:
        return False
    # A blank page margin one cell wide can masquerade as an extra row
    # or column. Require some divider evidence inside every occupied band.
    for band in ((5, 15), (35, 45), (55, 65), (85, 95)):
        if not any(abs(im.getpixel((d, p))-base) < 8 for d in dividers for p in band):
            return False
        if not any(abs(im.getpixel((p, d))-base) < 8 for d in dividers for p in band):
            return False
    cells = [im.getpixel((x, y)) for x in (5, 31, 57, 83) for y in (5, 31, 57, 83)]
    return sum(abs(p-base) >= 10 for p in cells) >= 10


def sample(image, grid):
    """Measure only the 16 tile interiors. A moved or covered grid is not a receipt."""
    if not grid:
        return None
    square = image.resize((100, 100), Image.Resampling.BILINEAR, box=grid)
    if not _gutters(square.convert("L")):
        # locate() tests the divider centers with nearest-neighbor sampling.
        # At fractional scales, bilinear filtering can blend a thin divider
        # into its neighbors. Check the same grid on this frame, using the
        # original geometry test, but keep filtered pixels for tile changes.
        geometry = image.resize((100, 100), Image.Resampling.NEAREST, box=grid)
        if not _gutters(geometry.convert("L")):
            return None
    cells = Image.new("RGB", (64, 64))
    for row in range(4):
        for col in range(4):
            x, y = 4+col*25, 4+row*25
            cells.paste(square.crop((x, y, x+16, y+16)), (col*16, row*16))
    return cells


def changed(before, after):
    """A tile must change. Small pointer/caret artifacts are insufficient."""
    if before is None or after is None:
        return False
    diff = ImageChops.difference(before, after).convert("L")
    for x in range(0, 64, 16):
        for y in range(0, 64, 16):
            if sum(diff.crop((x, y, x+16, y+16)).histogram()[12:]) >= 24:
                return True
    return False
