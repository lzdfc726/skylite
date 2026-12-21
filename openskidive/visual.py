"""Visual confirmation of viewport displacement and stable board transitions."""
import asyncio
from PIL import Image, ImageChops

from .metrics import clock
from . import board_view


def sample(image, box):
    left, top, right, bottom = box
    width, height = right-left, bottom-top
    if width < 100 or height < 100:
        raise ValueError("target_outside_window")
    crop = (left+width//10, top+height//5, right-width//10, bottom-height//20)
    return image.crop(crop).resize((96, 144), Image.Resampling.BILINEAR).convert("L")


def _difference(a, b):
    # Mean absolute error, measured on the overlap only.
    counts = ImageChops.difference(a, b).histogram()
    return sum(i*n for i, n in enumerate(counts))/(a.width*a.height)


def visually_changed(before, after):
    """A changed viewport is evidence to re-observe, never proof of task completion."""
    hist = ImageChops.difference(before, after).histogram()
    return sum(hist[14:]) >= 36


def click_sample(image, region, screen, point):
    """Keep adjacent menu pixels even when the main viewport omits the toolbar."""
    x, y = point[0] - screen["left"], point[1] - screen["top"]
    left, top, right, bottom = region
    bounds = max(left, x-200), max(top, y-180), min(right, x+200), min(bottom, y+240)
    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        return None
    patch = image.crop(bounds).convert("L")
    # A click cue or caret at the cursor alone is not a menu opening.
    u, v = x-bounds[0], y-bounds[1]
    patch.paste(0, (u-32, v-32, u+32, v+32))
    return patch.resize((96, 96), Image.Resampling.BOX)


def moved(before, after, direction):
    """Require vertical translation in the expected direction, not just a repaint."""
    if direction == "up":
        before, after = after, before
    baseline = _difference(before, after)
    if baseline < 1:
        return False
    w, h = before.size
    for dy in range(2, h//2):
        error = _difference(before.crop((0, dy, w, h)), after.crop((0, 0, w, h-dy)))
        if error < baseline*.58:
            return True
    return False


async def verify(device, turn, kind, expected, sent):
    def visible(frame):
        # This is the first verified capture, not a proxy based on the input time.
        if getattr(turn, "visible", None) is None:
            turn.visible = frame.at
        return "verified"

    previous = stable = stable_local = None
    dialog = expected[4] if kind == "change" and len(expected) > 4 else None
    popup = None
    translated = False
    # A spoken direction already specifies the next move. Unlike autoplay,
    # it does not need a settled board for a new model decision.
    manual = kind == "arrow" and getattr(turn, "streaming_board", False)
    if kind == "arrow" and (len(expected) < 3 or expected[1] is None or not expected[2]):
        return "board_unverified"
    observed_grid = False
    refresh = getattr(device.screen, "request_frame", None) if manual else None
    while clock()-sent < (.36 if manual else 1.15):
        await asyncio.sleep(.025)
        if turn.interrupted or device.quit():
            return "interrupted"
        active = device.focus()
        if active != turn.window:
            if not dialog or not dialog.matches(turn.window, active):
                return "lost_focus"
            if popup is None:
                popup = (active, clock())
            if popup[0] != active:
                return "lost_focus"
            # A frame captured before the click or during activation may
            # still belong to the parent. Bind only a stable, fresh dialog.
            frame = device.screen.read()
            if (frame.window == active and (getattr(frame, "started_at", None) or frame.at) > popup[1]
                    and clock() - popup[1] >= .05 and device.focus() == active):
                turn.window = active
                return visible(frame)
            continue
        if popup is not None:
            return "lost_focus"
        frame = device.screen.read()
        if frame.window != turn.window:
            return "lost_focus"
        # The immediate post-key grab often precedes the animation. Ask once
        # for the first usable receipt instead of waiting a whole capture period.
        if refresh and clock()-sent >= .09 and frame.at-sent < .09:
            refresh()
            refresh = None
        if (getattr(frame, "started_at", None) or frame.at) <= sent or frame.at == previous:
            continue
        previous = frame.at
        if kind in ("arrow", "change"):
            if kind == "arrow" and "2048" not in device.win.title(turn.window):
                return "lost_focus"
            if frame.at-sent < (.09 if manual else .22):
                continue
            box, original = expected[:2]
            if box != device.region(turn.window):
                return "lost_focus"
            if kind == "arrow":
                now = board_view.sample(frame.pixels, expected[2])
                if now is None:
                    stable = None
                    continue
                observed_grid = True
                if board_view.changed(original, now) and (manual or (
                        stable is not None and not board_view.changed(stable, now))):
                    return visible(frame)
                stable = now
                continue
            now = sample(frame.pixels, box)
            if kind == "change" and len(expected) > 3 and expected[3] is not None:
                local = click_sample(frame.pixels, box, device.screen.rect, expected[2])
                if (local is not None and stable_local is not None
                        and visually_changed(expected[3], local)
                        and not visually_changed(stable_local, local)
                        and not visually_changed(stable, now)):
                    return visible(frame)
                stable_local = local
            if kind == "change" and expected[2] and stable is None and not visually_changed(original, now):
                # Focusing an edit often only paints a blinking caret.
                from .browser import focused_field
                if await asyncio.to_thread(focused_field, turn.window, expected[2]):
                    return "verified" if device.focus() == turn.window else "lost_focus"
            if (stable is not None and visually_changed(original, now)
                    and not visually_changed(stable, now)):
                return visible(frame)
            stable = now
        else:
            box, first, last, direction = expected
            if box != device.region(turn.window):
                return "lost_focus"
            now = sample(frame.pixels, box)
            translated = translated or moved(last, now, direction) or (
                last is not first and moved(first, now, direction))
            if translated and stable is not None and _difference(stable, now) < 2:
                return visible(frame)
            stable = now
    if manual and (previous is None or previous-sent < .09):
        return "unverified_step"
    if kind == "arrow" and not observed_grid:
        return "board_unverified"
    return {"arrow": "board_stalled", "change": "unverified_step"}.get(kind, "scroll_unchanged")
