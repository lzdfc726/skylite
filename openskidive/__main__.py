import argparse
import asyncio
import json
import os
from contextlib import AsyncExitStack, ExitStack
from pathlib import Path
import sys

from dotenv import load_dotenv

from .audio import microphone
from .control import Controller, Shutdown
from .metrics import Log, Turn, clock, summary


class Desktop:
    def __init__(self, screen, enabled, *, verify_moves=False, feedback=None, animate=True):
        from . import windows
        self.screen = screen
        self.win = windows
        self.enabled = enabled
        self.verify_moves = verify_moves
        self.move_target = None
        self.pending_visual = None
        self.pending_scroll = None
        self.feedback = feedback
        self.animate = animate
        self.apps = None

    def safe_video(self, frame):
        return True

    def focus(self):
        return self.win.foreground()

    def quit(self):
        return self.win.escape_down()

    def is_browser(self, window):
        from .browser import is_browser
        return is_browser(window)

    def is_web_window(self, window):
        from .winapps import browser_window
        return browser_window(window)

    def desktop_snapshot(self, window, serial, intent):
        from . import uia
        return uia.snapshot(window, serial, intent, getattr(self.apps, "catalog", None))

    def check_visual(self, window, visual):
        from . import uia
        if self.region(window) != visual.region or window != visual.window:
            raise ValueError("target_changed")
        offset = self.screen.rect
        point = (visual.point[0]+offset["left"], visual.point[1]+offset["top"])
        uia.check_visual(window, point, visual.label)
        self.screen.refresh()

    async def desktop_action(self, turn, snapshot, action, current, alive):
        from . import uia
        return await uia.execute(turn, snapshot, action.name, action.args, self.enabled, current, alive)

    async def calculate(self, turn, plan, current, alive, deadline):
        from . import calculator_ui
        return await calculator_ui.execute(self, turn, plan, current, alive, deadline)

    def environment(self, window):
        from . import browser, winapps
        from .session import Environment
        if self.focus() != window:
            raise ValueError("lost_focus")
        is_web = winapps.browser_window(window)
        url, role = browser.page_context(window) if is_web else ("", "")
        if self.focus() != window:
            raise ValueError("lost_focus")
        return Environment(window, is_web, url, winapps.application_name(window), role)

    def is_word(self, window):
        from .word import is_word
        return is_word(window)

    def read_key_focus(self, window):
        """Bind shortcuts to the actual focused element, including native editors."""
        return self.read_ui_state(window, keyboard=True)

    def read_ui_state(self, window, *, keyboard=False):
        """Off-loop UIA identity for Word/WPS and web controls. No editable values."""
        from . import browser, word
        if self.focus() != window or not (keyboard or self.is_browser(window) or self.is_word(window)):
            return None
        window_title = self.win.title(window)
        title = hash(window_title)
        board_doc = None
        with browser._automation() as (module, api):
            focused = api.GetFocusedElement()
            if not focused or not word._belongs(api, focused, window):
                return None
            if keyboard and (focused.CurrentIsPassword or not focused.CurrentIsEnabled):
                raise ValueError("key_focus_changed")
            kind = focused.CurrentControlType
            selected = None
            if kind == module.UIA_TabItemControlTypeId:
                selected = bool(focused.GetCurrentPropertyValue(module.UIA_SelectionItemIsSelectedPropertyId))
            identity = tuple(focused.GetRuntimeId())
            if "2048" in window_title and self.on_board(window):
                # Preserve raw focus identity for clicks. Only bound game
                # directions may compare the enclosing document identities.
                try:
                    doc = self._board_focus(module, api, focused, allow_button=True)
                    if self._game_address(module, doc):
                        board_doc = tuple(doc.GetRuntimeId())
                except Exception:
                    # Missing evidence must never make two focus changes equivalent.
                    board_doc = None
            tab = None
            if self.is_browser(window) and hasattr(api, "ElementFromHandle"):
                # Distinguish two same-title tabs when Chromium exposes the
                # selected native tab. Ignore document ARIA tabs and text.
                try:
                    root = api.ElementFromHandle(window)
                    matches = api.CreateAndCondition(
                        api.CreatePropertyCondition(module.UIA_ControlTypePropertyId, module.UIA_TabItemControlTypeId),
                        api.CreateAndCondition(
                            api.CreatePropertyCondition(module.UIA_SelectionItemIsSelectedPropertyId, True),
                            api.CreateOrCondition(*(
                                api.CreatePropertyCondition(module.UIA_ClassNamePropertyId, value)
                                for value in ("Tab", "TabView")))))
                    item = root.FindFirst(module.TreeScope_Descendants, matches)
                    if item and word._belongs(api, item, window):
                        tab = tuple(item.GetRuntimeId())
                except Exception:
                    # Optional identity. Losing a previously known ID
                    # invalidates any bound action at its final UIA check.
                    tab = None
        if identity and self.focus() == window and hash(self.win.title(window)) == title:
            state = title, kind, identity, selected
            if board_doc:
                return *state, tab, board_doc
            return (*state, tab) if tab else state

    def research_page(self, window):
        title = self.win.title(window).casefold()
        return "openreview" in title or "acl anthology" in title

    def on_board(self, window):
        # Electron editors can share the browser class and have a file named 2048.py.
        if not window or "2048" not in self.win.title(window) or not self.is_web_window(window):
            return False
        from .native_windows import modal
        return not modal(window)

    def on_web(self, window):
        from .winapps import browser_window
        return bool(window and browser_window(window) and not self.on_board(window))

    def confirm_board(self, window):
        """Bind the outer game document once. Never move a UIA object between threads."""
        from .browser import same_page
        from .reading import _document
        from .tasks import SITES
        game = "https://" + SITES["2048"] + "/"
        with _document(window, accepts=lambda url: same_page(game, url)) as (m, ui, doc, _):
            return self._board_identity(m, ui, doc)

    def bind_board(self, window, expected, current):
        """One binding attempt, optionally transfer focus to the verified outer document.

        Never invoke the button, click a coordinate, or move focus out of an edit,
        menu, dialog, iframe, another tab or another application.
        """
        from .browser import same_page
        from .reading import _document
        from .tasks import SITES
        game = "https://" + SITES["2048"] + "/"
        with _document(window, accepts=lambda url: same_page(game, url)) as (m, ui, doc, _):
            identity = tuple(doc.GetRuntimeId())
            if not identity or (expected and identity != expected):
                raise ValueError("board_document_changed")
            try:
                return self._board_identity(m, ui, doc), False
            except ValueError as exc:
                if str(exc) != "board_control_focused" or not self.enabled:
                    raise
            focused = ui.GetFocusedElement()
            if not focused or focused.CurrentControlType != m.UIA_ButtonControlTypeId:
                raise ValueError("board_control_focused")
            owner = self._board_focus(m, ui, focused, allow_button=True)
            if not ui.CompareElements(owner, doc) or not self._game_address(m, doc):
                raise ValueError("board_document_changed")
            self._board_visible(m, ui, doc)
            if (not self.on_board(window) or self.focus() != window
                    or not ui.CompareElements(focused, ui.GetFocusedElement()) or not current()):
                raise ValueError("board_context_changed")
            try:
                doc.SetFocus()
            except Exception as exc:
                raise ValueError("board_focus_unverified") from exc
            # Some providers complete SetFocus before publishing the new focus.
            import time
            end = clock() + .12
            while current() and self.focus() == window and self.on_board(window):
                node = ui.GetFocusedElement()
                if node and not ui.CompareElements(focused, node):
                    if not self._game_address(m, doc) or self._board_identity(m, ui, doc) != identity:
                        raise ValueError("board_document_changed")
                    return identity, True
                if clock() >= end:
                    raise ValueError("board_focus_unverified")
                time.sleep(.01)
            raise ValueError("interrupted")

    def recheck_board(self, window, identity):
        """Validate the focused element's document, even across identical tabs."""
        from .browser import _automation
        if self.focus() != window:
            raise ValueError("lost_focus")
        with _automation() as (m, ui):
            doc = self._board_focus(m, ui, ui.GetFocusedElement())
            if tuple(doc.GetRuntimeId()) != identity:
                raise ValueError("board_document_changed")
            if not self._game_address(m, doc):
                raise ValueError("unsupported_page")
            return self._board_identity(m, ui, doc)

    @staticmethod
    def _game_address(m, doc):
        from .browser import same_page
        from .tasks import SITES
        address = doc.GetCurrentPropertyValue(m.UIA_ValueValuePropertyId)
        return isinstance(address, str) and same_page("https://" + SITES["2048"] + "/", address)

    @staticmethod
    def _board_focus(m, ui, node, *, allow_button=False):
        """Walk only passive descendants. Stop at the first document, never cross an iframe."""
        for depth in range(24):
            if not node:
                raise ValueError("board_focus_missing")
            kind = node.CurrentControlType
            if kind == m.UIA_DocumentControlTypeId:
                return node
            if kind == m.UIA_EditControlTypeId or node.CurrentIsPassword:
                raise ValueError("board_input_focused")
            if allow_button and depth == 0 and kind == m.UIA_ButtonControlTypeId:
                if (not node.CurrentIsEnabled or node.CurrentIsOffscreen
                        or (node.CurrentAriaRole or "").casefold() not in ("", "button")
                        or node.GetCurrentPropertyValue(m.UIA_IsValuePatternAvailablePropertyId)
                        or node.GetCurrentPropertyValue(m.UIA_IsTextEditPatternAvailablePropertyId)):
                    raise ValueError("board_control_focused")
                node = ui.RawViewWalker.GetParentElement(node)
                continue
            if (kind not in (m.UIA_GroupControlTypeId, m.UIA_PaneControlTypeId, m.UIA_TextControlTypeId,
                             m.UIA_ImageControlTypeId, m.UIA_CustomControlTypeId)
                    or not node.CurrentIsEnabled or node.CurrentIsOffscreen):
                raise ValueError("board_control_focused")
            role = (node.CurrentAriaRole or "").strip().lower()
            if role in ("dialog", "alertdialog"):
                raise ValueError("board_overlay")
            if (role in ("textbox", "searchbox", "combobox", "spinbutton")
                    or node.GetCurrentPropertyValue(m.UIA_IsTextEditPatternAvailablePropertyId)
                    or node.GetCurrentPropertyValue(m.UIA_IsValuePatternAvailablePropertyId)):
                raise ValueError("board_input_focused")
            if (role not in ("", "none", "presentation", "group", "generic", "region",
                             "main", "text", "paragraph", "img", "section", "article", "banner")
                    or node.GetCurrentPropertyValue(m.UIA_IsInvokePatternAvailablePropertyId)
                    or node.GetCurrentPropertyValue(m.UIA_IsRangeValuePatternAvailablePropertyId)):
                raise ValueError("board_control_focused")
            node = ui.RawViewWalker.GetParentElement(node)
        raise ValueError("board_focus_missing")

    @staticmethod
    def _board_visible(m, ui, doc):
        if not doc or doc.CurrentIsOffscreen or not doc.CurrentIsEnabled:
            raise ValueError("board_unavailable")
        # A modal or end-of-game message can cover the board without changing the URL.
        blocked = None
        for prop, value in ((m.UIA_AriaRolePropertyId, "dialog"),
                            (m.UIA_AriaRolePropertyId, "alertdialog"),
                            (m.UIA_ClassNamePropertyId, "game-message game-over"),
                            (m.UIA_ClassNamePropertyId, "game-message game-won")):
            condition = ui.CreatePropertyCondition(prop, value)
            blocked = ui.CreateOrCondition(blocked, condition) if blocked else condition
        visible = ui.CreatePropertyCondition(m.UIA_IsOffscreenPropertyId, False)
        if doc.FindFirst(m.TreeScope_Descendants, ui.CreateAndCondition(visible, blocked)):
            raise ValueError("board_overlay")

    @staticmethod
    def _board_identity(m, ui, doc):
        Desktop._board_visible(m, ui, doc)
        # Re-read after the UIA lookup. Comparing only the window or URL would
        # allow a different tab, a browser toolbar or an embedded frame.
        owner = Desktop._board_focus(m, ui, ui.GetFocusedElement())
        if not ui.CompareElements(owner, doc):
            raise ValueError("board_document_changed")
        identity = tuple(doc.GetRuntimeId())
        if not identity:
            raise ValueError("board_unavailable")
        return identity

    def board_key(self, window, action):
        return (action.name == "arrow" or
                (action.name == "press_key" and action.args["key"] in ("left", "right", "up", "down")
                 and self.on_board(window)))

    def open_acl_collection(self):
        from .reading import ACL_COLLECTION
        os.startfile(ACL_COLLECTION)

    def locate_label(self, window, label, *, navigation=False):
        from .browser import locate
        return locate(window, label, self.screen.rect, navigation=navigation)

    def check_control(self, window, control):
        from .browser import check_control
        self.screen.refresh()
        check_control(window, control)

    def confirm_detail(self, window, evidence, *, constraints=()):
        from .browser import confirm_detail
        return confirm_detail(window, evidence, constraints=constraints)

    def visible_links(self, window, *, same_site):
        from .browser import visible_links
        return visible_links(window, self.screen.rect, same_site=same_site)

    def bind_click(self, turn, frame, action, *, navigation):
        from .browser import bind_click
        point = self.target(turn, frame, action)
        return bind_click(turn.window, point, action.args, navigation=navigation,
                          label=action.candidate[0] if action.candidate else "")

    async def browser_history(self, turn, direction, current):
        from . import browser, winapps
        from .shortcuts import HISTORY_KEYS
        window = turn.window
        if not isinstance(direction, str) or direction not in HISTORY_KEYS:
            raise ValueError("invalid_arguments")
        if not current():
            return "lost_focus"
        if not winapps.browser_window(window):
            raise ValueError("browser_required")
        if not self.enabled:
            return "preview"

        # A slow accessibility provider must not block speech or delay the key indefinitely.
        original_title = self.win.title(window)
        try:
            async with asyncio.timeout(.75):
                before = await asyncio.to_thread(browser.document_address, window)
        except TimeoutError:
            before = None
        if not current():
            return "lost_focus"
        if self.win.title(window) != original_title or not winapps.browser_window(window):
            return "target_changed"
        self.win.inject("press_key", {"key": HISTORY_KEYS[direction]}, window, None)
        sent = clock()
        turn.step_dispatch = sent
        turn.dispatch = turn.dispatch or sent
        turn.steps += 1
        if not before:
            return "history_unverified"

        # Never retry the key: a second dispatch could skip the intended page.
        previous = None
        try:
            async with asyncio.timeout(2):
                while current():
                    await asyncio.sleep(.08)
                    address = await asyncio.to_thread(browser.document_address, window)
                    if not current():
                        return "lost_focus"
                    if address and address != before and address == previous:
                        turn.window_ready = clock()
                        return "verified"
                    previous = address
        except TimeoutError:
            if not current():
                return "lost_focus"
            return "history_unchanged" if previous == before else "history_unverified"
        return "lost_focus"

    async def _search_in_place(self, turn, plan, query, current):
        from . import browser, winapps
        window = turn.window
        if not current() or not winapps.browser_window(window):
            raise ValueError("browser_required")
        if not self.enabled:
            return "preview"
        if plan.engine == "page":
            address = await asyncio.to_thread(browser.document_address, window)
            if address != plan.address or not current():
                raise ValueError("target_changed")
            self.win.inject("press_key", {"key": "ctrl+f"}, window, None)
            turn.dispatch = turn.dispatch or clock()
            turn.steps += 1
            for _ in range(10):
                await asyncio.sleep(.035)
                if not current():
                    return "interrupted"
                if await asyncio.to_thread(browser.document_address, window) != plan.address:
                    return "target_changed"
                matched = await asyncio.to_thread(browser.fill_find_bar, window, query, current)
                if matched is not None:
                    return "verified" if matched else "unverified_step"
            return "unsafe_field"
        sent, submitted = await asyncio.to_thread(browser.search_site, window, plan.address, query, current)
        turn.dispatch = turn.dispatch or sent
        turn.steps += 1
        if not submitted:
            return "unverified_step"
        from urllib.parse import unquote_plus
        from .search import host
        while clock() - sent < 5:
            await asyncio.sleep(.10)
            if not current():
                return "interrupted"
            url = await asyncio.to_thread(browser.document_address, window)
            if (url and url != plan.address and host(url) == host(plan.address)
                    and query.casefold() in unquote_plus(url).casefold() and current()):
                turn.window_ready = clock()
                return "page_ready"
        return "page_unverified"

    async def web_action(self, turn, action, current):
        from . import browser
        from .tasks import website, search_url
        if action.name == "browser_history":
            return await self.browser_history(turn, action.args["direction"], current)
        if action.name == "type_text":
            if (not self.is_browser(turn.window) or self.apps is None
                    or not self.apps.backend.ready(self.apps.browser())):
                raise ValueError("browser_required")
            if not self.enabled:
                return "preview"
            sent, matched = await asyncio.to_thread(browser.fill, turn.window, action.args["text"], current)
            turn.dispatch = turn.dispatch or sent
            turn.steps += 1
            return "verified" if matched else "unverified_step"

        plan = action.search_plan
        if plan and plan.engine in ("site", "page"):
            return await self._search_in_place(turn, plan, action.args["query"], current)
        url = (website(action.args["site"]) if action.name == "open_site"
               else search_url(action.args["query"], plan.engine if plan else None))
        app = self.apps.browser()
        if not self.enabled:
            return "preview"

        def launch():
            if plan and plan.address and browser.document_address(turn.window) != plan.address:
                raise ValueError("target_changed")
            if not current():
                raise ValueError("interrupted")
            self.apps.backend.browse(app, url)
            return clock()

        sent = await asyncio.to_thread(launch)
        turn.dispatch = turn.dispatch or sent
        turn.steps += 1
        while clock()-sent < 8:
            if turn.interrupted or self.quit():
                return "interrupted"
            window = self.focus()
            if window and self.apps.backend.ready(app):
                if await asyncio.to_thread(browser.page_ready, window, url):
                    if self.focus() != window or not self.apps.backend.ready(app):
                        return "lost_focus"
                    turn.window_ready = clock()
                    return "page_ready"
            elif window and window != turn.window:
                return "lost_focus"
            await asyncio.sleep(.10)
        return "page_unverified"

    def list_windows(self):
        from .winapps import list_windows
        return list_windows()

    def application_name(self, window):
        from .winapps import application_name
        return application_name(window)

    def list_tabs(self, window):
        from .browser import list_tabs
        return list_tabs(window)

    async def switch_choice(self, turn, choice, current):
        from . import browser, winapps
        window, tab = choice.window, choice.tab
        dest = window.hwnd
        winapps.check_window(window)
        if not current():
            return "lost_focus"
        if not self.enabled:
            return "preview"
        if dest != turn.window:
            # A background tab may have closed while the model was deciding.
            if tab and tab not in await asyncio.to_thread(self.list_tabs, dest):
                return "target_changed"
            sent = clock()
            winapps.activate_window(window, current)
            turn.dispatch = turn.dispatch or sent
            turn.steps += 1
            while not current(dest) or self.win.user.IsIconic(dest):
                if self.focus() not in (turn.window, dest) or not (current() or current(dest)):
                    return "lost_focus"
                if clock() - sent >= 1.5:
                    return "app_focus_denied"
                await asyncio.sleep(.025)
            winapps.check_window(window)
        if tab:
            _, sent = await asyncio.to_thread(browser.select_tab, dest, tab, True, lambda: current(dest))
            if sent:
                turn.dispatch = turn.dispatch or sent
                turn.steps += 1
        winapps.check_window(window, same_title=tab is None)
        if not current(dest):
            return "lost_focus"
        turn.window_ready = clock()
        return "verified"

    async def switch_tab(self, turn, target, current):
        from .browser import select_tab
        if not self.is_browser(turn.window):
            raise ValueError("browser_required")
        title, sent = await asyncio.to_thread(select_tab, turn.window, target, self.enabled, current)
        if sent:
            turn.dispatch = turn.dispatch or sent
            turn.steps += 1
        return ("verified" if self.enabled else "preview"), title

    async def open_document(self, turn, path, current):
        if (path.suffix.casefold() != ".docx" or not path.is_file() or
                path.resolve() != path or path.is_symlink()):
            raise ValueError("document_missing")
        if not current():
            return "lost_focus"
        turn.dispatch = turn.dispatch or clock()
        os.startfile(str(path))
        turn.steps += 1
        start = clock()
        while clock()-start < 6:
            if turn.interrupted or self.quit():
                return "interrupted"
            active = self.focus()
            if active and self.win.document_active(active, path):
                turn.window_ready = clock()
                return "document_ready"
            await asyncio.sleep(.075)
        return "dispatched"

    def region(self, window):
        x, y, w, h = self.win.bounds(window)
        rect = self.screen.rect
        x, y = x-rect["left"], y-rect["top"]
        return max(0, x), max(0, y), min(rect["width"], x+w), min(rect["height"], y+h)

    def game_region(self, window):
        if self.focus() != window or not self.on_board(window):
            raise ValueError("board_missing")
        box = self.region(window)
        if box[2]-box[0] < 180 or box[3]-box[1] < 180:
            raise ValueError("board_missing")
        return box

    @staticmethod
    def board_evidence(frame, viewport, cached):
        from . import board_view
        if cached and board_view.sample(frame.pixels, cached) is not None:
            return cached
        return board_view.locate(frame.pixels, viewport)

    def check(self, action):
        from .shortcuts import BROWSER_KEYS
        if ((action.name == "switch_tab" and "target" in action.args) or (action.name == "press_key" and
                action.args["key"] in BROWSER_KEYS)) and not self.is_browser(self.focus()):
            raise ValueError("browser_required")
        if action.name in ("open_application", "open_site", "web_search") and self.apps is None:
            raise ValueError("app_action_disabled")

    def target(self, turn, frame, action):
        if action.visual:
            proof = action.visual
            if (self.focus() != turn.window or proof.window != turn.window
                    or self.region(turn.window) != proof.region):
                raise ValueError("target_changed")
            dx, dy = self.screen.rect["left"], self.screen.rect["top"]
            l, t, r, b = proof.bounds
            self.screen.point(frame, turn.window, action.args["x"], action.args["y"],
                              bounds=(l+dx, t+dy, r+dx, b+dy))
            point = proof.point[0]+dx, proof.point[1]+dy
            if self.win.under(*point) != turn.window:
                raise ValueError("target_changed")
            return point
        if action.control:
            if action.control.window != turn.window or self.focus() != turn.window:
                raise ValueError("lost_focus")
            # Keep the fresh-frame and pixel checks, then use the exact native center.
            self.screen.point(frame, turn.window, action.args["x"], action.args["y"],
                              bounds=action.control.bounds,
                              candidate=action.candidate[1] if action.candidate else None)
            return action.control.point
        if action.mark is not None:
            return self.screen.mark_point(action.mark, turn.window)
        if action.name in ("move", "click"):
            return self.screen.point(frame, turn.window, action.args["x"], action.args["y"])

    async def guide(self, turn, frame, action, current, deadline):
        from .motion import Cue, duration, glide
        point = self.target(turn, frame, action)
        origin = self.win.cursor() if point else None
        seconds = duration(origin, point, not self.enabled) if point and self.animate else 0
        detail = ""
        if action.name == "scroll":
            detail = f"Scroll {action.args['direction']} × {action.count}"
        elif action.name == "arrow":
            detail = f"2048  ·  {action.args['key'].title()}  ·  {turn.steps+1}"
        elif action.name == "press_key":
            detail = "Press " + action.args["key"].title()
            if action.count > 1:
                detail += f" × {action.count}"
        elif action.name == "navigate":
            detail = {"page_up": "Page up", "page_down": "Page down", "home": "Home",
                      "end": "End"}[action.args["key"]]
        cue = Cue(action.name, not self.enabled, origin, point, seconds, clock(), detail)
        self.feedback(cue)
        # A hover can redraw a custom control before injection. Keep the visual cue
        # but leave the real cursor in place until the final pixel check.
        if seconds and self.enabled and not action.visual:
            await glide(self.win, turn.window, cue, current, deadline)

    def step(self, turn, frame, action):
        args = action.args
        point = self.target(turn, frame, action)
        if self.enabled:
            self.pending_visual = None
            board = self.board_key(turn.window, action)
            if action.input_scope and board != (action.input_scope == "board"):
                raise ValueError("key_focus_changed")
            if (action.name == "press_key" and turn.board_only
                    and args["key"] in ("left", "right", "up", "down") and not board):
                raise ValueError("target_changed")
            if board:
                from . import board_view
                if action.input_scope != "board":
                    raise ValueError("board_unavailable")
                box = self.game_region(turn.window)
                current = self.screen.read()
                if current.window != turn.window:
                    raise ValueError("target_changed")
                original = board_view.sample(current.pixels, action.evidence_box)
                turn.board_sample_valid = original is not None
                if action.name == "arrow":
                    # Autoplay decisions depend on the exact board used for planning.
                    planned = board_view.sample(frame.pixels, action.evidence_box)
                    if planned is None or original is None:
                        raise ValueError("board_not_located")
                    if board_view.changed(planned, original):
                        raise ValueError("target_changed")
                    original = planned
            elif self.verify_moves and getattr(turn, "verify_change", False):
                from .visual import click_sample, sample
                box = self.region(turn.window)
                pixels = self.screen.read().pixels
                local = click_sample(pixels, box, self.screen.rect, point) if point else None
                dialog = None
                if action.name == "click" and action.visual and not self.is_web_window(turn.window):
                    from .winapps import expect_dialog
                    dialog = expect_dialog(turn.window, action.visual.label)
                self.pending_visual = ("change", (box, sample(pixels, box), point, local, dialog), clock())
            elif (self.verify_moves and action.name in ("scroll", "navigate") and
                  self.is_browser(turn.window)):
                from .visual import sample
                if action.name == "scroll":
                    point = self.win.scroll_target(turn.window)
                box = self.region(turn.window)
                direction = args.get("direction") or ("up" if args["key"] in ("page_up", "home") else "down")
                original = sample(self.screen.read().pixels, box)
                if self.pending_scroll is None or self.pending_scroll[0] is not action:
                    self.pending_scroll = (action, original)
                self.pending_visual = ("scroll", (box, self.pending_scroll[1], original, direction), clock())
            self.win.inject("arrow" if board else action.name, args, turn.window, point)
            if self.pending_visual:
                self.pending_visual = (*self.pending_visual[:2], clock())
            if board:
                # Never credit a capture taken before or during keyboard injection.
                self.pending_visual = ("arrow", (box, original, action.evidence_box), clock())
            self.move_target = point if action.name == "move" else None
        elif not turn.steps:
            print(f"[preview] {turn.name} mark={action.mark.kind}" if action.mark else
                  f"[preview] {action.name} {args}", flush=True)

    async def verify(self, turn):
        if self.pending_visual is not None:
            from .visual import verify
            pending, self.pending_visual = self.pending_visual, None
            self.pending_scroll = None
            return await verify(self, turn, *pending)
        if self.verify_moves and self.move_target is not None:
            if self.win.foreground() != turn.window or self.win.cursor() != self.move_target:
                return "pointer_changed"
            return "verified"
        return "dispatched"


def options(argv=None):
    p = argparse.ArgumentParser(prog="skylite")
    cmds = p.add_subparsers(required=True, dest="command")
    cmds.add_parser("studio", help="Open Skylite Voice Studio")
    cmds.add_parser("doctor", help="Check local dependencies and devices, no network")
    apps = cmds.add_parser("apps", help="List or match local application commands without network or screen capture")
    app_input = apps.add_mutually_exclusive_group()
    app_input.add_argument("command_text", nargs="?", help="An exact command, e.g. 打开腾讯会议")
    app_input.add_argument("--stdin", action="store_true", help="Read one complete UTF-8 command per line")
    apps.add_argument("--execute", action="store_true", help="Activate or launch the matching application")
    stat = cmds.add_parser("report", help="Print P50/P95 for a single run")
    stat.add_argument("path", type=Path)
    run = cmds.add_parser("run", help="Live microphone + primary monitor. Preview by default")
    run.add_argument("--device", type=int, help="PortAudio input index, see doctor")
    run.add_argument("--execute", action="store_true", help="Allow actual desktop input")
    run.add_argument("--allow-click", action="store_true", help="Also expose left click")
    run.add_argument("--pointing", action=argparse.BooleanOptionalAction, default=True,
                     help="Align recent pointer gestures with speech and send visual hints (default on)")
    run.add_argument("--scheduler", action="store_true",
                     help="Separate Transcribe Live, local routing and model decisions")
    run.add_argument("--unified", action="store_true", help=argparse.SUPPRESS)
    run.add_argument("--auto", dest="unified", action="store_true",
                     help="Auto scheduler with isolated tasks, scoped research and four ASR lanes")
    run.add_argument("--phase3", action="store_true", help="Gemini Live tools and isolated background agents (Auto)")
    run.add_argument("--log-transcripts", action="store_true",
                     help="Record filtered short speech finals locally for this Auto session")
    run.add_argument("--background-tasks", action=argparse.BooleanOptionalAction, default=None,
                     help="Allow read-only GPT tasks and public paper requests independently of desktop input")
    run.add_argument("--decision", choices=("auto", "gemini", "qwen", "gpt"),
                     help="Decision provider for --scheduler. Default auto may send text and images to the GPT relay")
    from .session_flow import MODES
    run.add_argument("--session-policy", choices=MODES, default="active",
                     help="Desktop scene handling. Shadow records both decisions but runs legacy only.")
    run.add_argument("--transcribe-model")
    run.add_argument("--fast-research", action="store_true", help="Use Live for scoped Auto research navigation")
    run.add_argument("--asr-lanes", type=int, choices=(1, 2, 4))
    run.add_argument("--local-ocr", action="store_true",
                     help="Cache visible native controls with local PP-OCRv6 (requires [vision])")
    run.add_argument("--precompute", action="store_true",
                     help="Prepare targets on scene changes, including while idle (--scheduler)")
    run.add_argument("--early-move", action="store_true",
                     help="Allow a matched mouse move on interim text (--scheduler)")
    bench = cmds.add_parser("bench", help="Isolated Windows scroll latency benchmark")
    bench.add_argument("--live", action="store_true", help="Use Gemini Live in place of the offline fixture")
    bench.add_argument("--relay", action="store_true",
                       help="Require a GPT-6.1 Terra Computer Use action on the isolated board")
    source = bench.add_mutually_exclusive_group()
    source.add_argument("--wav", type=Path, help="16 kHz mono PCM16 speech saying scroll down one step")
    source.add_argument("--mic", action="store_true", help="Use real microphone speech (requires --live)")
    bench.add_argument("--device", type=int, help="PortAudio input index for --mic")
    bench.add_argument("--count", type=int, default=5)
    interrupt = cmds.add_parser("interrupt", help="Offline barge-in probe, no window or desktop input")
    interrupt.add_argument("--count", type=int, default=10)
    interrupt.add_argument("--scheduler", action="store_true", help="Probe scheduled scroll cancellation")
    interrupt.add_argument("--wav", type=Path)
    interrupt.add_argument("--vad", type=int, default=2, choices=range(4))
    interrupt.set_defaults(silence_ms=500, timeout=10)
    for cmd in (run, bench):
        cmd.add_argument("--silence-ms", type=int, default=500, help="200..1500, multiples of 20")
        cmd.add_argument("--fps", type=int, default=15, help="Local screen capture rate (1-60)")
        cmd.add_argument("--vad", type=int, default=2, choices=range(4))
        cmd.add_argument("--timeout", type=float, help="Tool deadline (default 10s, 30s with --relay)")
    p.set_defaults(allow_click=False, execute=False, live=False, relay=False)
    args = p.parse_args(argv)
    if args.command == "run":
        if args.unified:
            args.scheduler = args.phase3 = args.fast_research = True
        if args.asr_lanes is None:
            args.asr_lanes = 4 if args.unified else 1
        if not args.scheduler and args.local_ocr:
            p.error("--local-ocr requires --scheduler")
        if not args.scheduler and (args.decision or args.precompute or args.early_move):
            p.error("--decision, --precompute and --early-move require --scheduler")
        args.decision = args.decision or ("auto" if args.scheduler else "gemini")
        if args.phase3 and (not args.scheduler or args.decision != "auto"):
            p.error("--phase3 requires --scheduler and --decision auto")
        if args.log_transcripts and not args.phase3:
            p.error("--log-transcripts requires --phase3")
        if args.background_tasks is not None and not args.phase3:
            p.error("--background-tasks requires --phase3")
        if args.background_tasks is None:
            args.background_tasks = args.phase3
        if not args.scheduler and args.session_policy != "active":
            p.error("--session-policy requires --scheduler")
        if args.asr_lanes > 1:
            from .speech import FAST_MODEL
            if (not args.scheduler or args.early_move or args.transcribe_model not in (None, FAST_MODEL)):
                p.error("Parallel ASR requires --scheduler, Gemini Transcribe Live 1 and no --early-move")
            args.transcribe_model = FAST_MODEL
        args.transcribe_model = args.transcribe_model or "gemini-3.5-transcribe-live"
    if getattr(args, "count", 1) < 1:
        p.error("Count must be positive")
    if args.command == "bench" and args.mic and not args.live:
        p.error("--mic requires --live to recognize actual commands")
    if args.command in ("bench", "run"):
        if args.timeout is None:
            args.timeout = 30 if args.relay else 10
        if not (1 <= args.fps <= 60 and 200 <= args.silence_ms <= 1500 and args.silence_ms%20 == 0
                and 1 <= args.timeout <= 60):
            p.error("Invalid --fps, --silence-ms, --timeout or --count")
    args.model = os.environ.get("GEMINI_MODEL") or "gemini-4-live"
    return args


def doctor(key, args):
    import sounddevice as sd
    from .windows import Screen
    from .gemini import config
    config(pointing=True)
    print("Gemini SDK and tool schemas OK | model", args.model, "| key", "configured" if key else "missing")
    print("Audio inputs:")
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"]:
            print(i, d["name"])
    sd.check_input_settings(channels=1, samplerate=16000, dtype="int16")
    print("Default audio input supports 16 kHz mono PCM")
    with Screen(15) as screen:
        frame = screen.read()
        print("Primary screen:", (screen.rect["width"], screen.rect["height"]),
              "preview:", frame.preview().size, "JPEG bytes:", len(frame.jpeg()))


async def listen(ctrl):
    options = {"barrier": ctrl.ready} if getattr(ctrl.args, "asr_lanes", 1) > 1 else {}
    async with microphone(ctrl.args.device, **options) as stream:
        if getattr(ctrl.args, "scheduler", False):
            ctrl.log.write("listening", {})
        print("Listening. Esc or Ctrl+C exits. Speak again to interrupt.", flush=True)
        bench = ctrl.args.command == "bench"
        if bench:
            print("请说“向下滚动一格”，等窗口变色再说下一条。", flush=True)
        async for frame in stream:
            if bench and len(ctrl.log.rows) >= ctrl.args.count:
                return
            ctrl.feed(frame)


async def local_apps(args):
    from .winapps import registry
    started = clock()
    apps = await asyncio.to_thread(registry)
    labels = sorted(apps.catalog.labels)
    print(f"Indexed {len(labels)} applications in {(clock()-started)*1000:.0f} ms", flush=True)
    if args.stdin:
        if hasattr(sys.stdin, "reconfigure"):
            sys.stdin.reconfigure(encoding="utf-8-sig")
        status = 0
        for line in sys.stdin:
            if line.strip():
                try:
                    status |= await local_command(apps, line.strip(), args.execute)
                except (ValueError, OSError) as exc:
                    print(str(exc) if isinstance(exc, ValueError) else "os_error", flush=True)
                    status = 1
        return status
    if not args.command_text:
        print(" / ".join(labels))
        return 0
    return await local_command(apps, args.command_text, args.execute)


async def local_command(apps, text, execute):
    from .apps import from_command
    start = clock()
    name = from_command(text)
    turn = Turn("local", start, start, 0, start, name="open_application")
    status = await apps.open(name, turn, execute, lambda: True, deadline=start + 10)
    print(f"{turn.app_route} / {status} | local command to result {(clock()-start)*1000:.2f} ms",
          flush=True)
    if turn.dispatch:
        print(f"command -> dispatch {(turn.dispatch-start)*1000:.2f} ms")
    if turn.window_ready:
        print(f"command -> foreground {(turn.window_ready-start)*1000:.2f} ms", flush=True)
    return int(status not in ("preview", "app_ready", "app_already_active"))


async def run_tasks(ctrl, transport, chunks):
    async with asyncio.TaskGroup() as group:
        jobs = [group.create_task(fn(transport)) for fn in (ctrl.send_audio, ctrl.video, ctrl.execute)]
        jobs.extend([group.create_task(ctrl.monitor()), group.create_task(transport.receive())])
        if ctrl.args.command == "bench":
            from .bench import benchmark
            jobs.append(group.create_task(ctrl.device.pump()))
        try:
            async with asyncio.timeout(5):
                while not ctrl.screen.sent:
                    await asyncio.sleep(.01)
            if chunks:
                await benchmark(ctrl, chunks)
            else:
                await listen(ctrl)
        finally:
            ctrl.accepting = False
            ctrl.cancel("session_closed")
            for job in jobs:
                job.cancel()


async def _foreground(args, client, screen, device, log, session):
    from .providers import transcribe
    from .model_router import DecisionRouter
    from .scheduler import Scheduler

    ctrl = Scheduler(args, screen, device, log, None)
    if session:
        from .phase3 import Phase3Router
        session.ctrl = ctrl
        brain = ctrl.brain = Phase3Router(client, args, log, ctrl, session=session)
    else:
        brain = ctrl.brain = DecisionRouter(client, args, log, ctrl.retry_allowed)

    def run_component(name, call):
        return session.guard(name, call) if session else call()

    try:
        brain.prewarm()
        async with asyncio.TaskGroup() as group:
            jobs = [group.create_task(run_component("scheduler", ctrl.dispatch)),
                    group.create_task(run_component("executor", ctrl.execute)),
                    group.create_task(run_component("transcription", lambda: transcribe(ctrl, client)))]
            try:
                await run_component("microphone", lambda: listen(ctrl))
            finally:
                ctrl.accepting = False
                ctrl.cancel("session_closed")
                for job in jobs:
                    job.cancel()
    except* Shutdown:
        pass
    finally:
        await brain.close()


async def scheduled_run(args, key, screen, device, log):
    from google import genai

    async with genai.Client(api_key=key, http_options={"api_version": "v1beta"}).aio as client:
        try:
            if not getattr(args, "phase3", False):
                await _foreground(args, client, screen, device, log, None)
            else:
                from .phase3_session import Phase3Session
                from .windows import Screen
                from .winapps import registry
                session = Phase3Session(args, log)
                if ready := getattr(args, "session_ready", None):
                    ready(session)

                async def foreground(owner):
                    if screen is not None:
                        return await _foreground(args, client, screen, device, log, owner)
                    # The background manager outlives all capture and input devices.
                    # A reconnect must never inherit an old screenshot or speech queue.
                    apps = await asyncio.to_thread(registry)
                    with Screen(args.fps, pointing=args.pointing) as capture:
                        desktop = Desktop(capture, args.execute, verify_moves=True,
                                          feedback=getattr(args, "feedback", None),
                                          animate=getattr(args, "animate", True))
                        desktop.apps = apps
                        await _foreground(args, client, capture, desktop, log, owner)

                await session.run(foreground)
        finally:
            summary(log.rows)
    return 0


async def run(args, key, *, log_factory=Log):
    from .windows import Screen
    is_bench = args.command == "bench"
    offline = is_bench and not args.live
    if not offline and not key:
        raise RuntimeError("Missing GEMINI_API_KEY. Configure .env or use bench without --live.")
    mode = ("offline" if offline else "gemini") + ("-bench" if is_bench else "-desktop")
    relay = None
    relay_settings = {}
    if not is_bench and args.scheduler:
        mode = "scheduler-desktop"
        relay_settings.update(app_goals=True, calculator_verification=True, phase3=getattr(args, "phase3", False),
                              log_transcripts=getattr(args, "log_transcripts", False),
                              background_tasks=getattr(args, "background_tasks", False),
                              session_policy=getattr(args, "session_policy", "active"))
        relay_settings.update(asr=args.transcribe_model, decision=args.decision, asr_lanes=getattr(args, "asr_lanes", 1),
                              precompute=args.precompute, local_ocr=getattr(args, "local_ocr", False),
                              early_move=args.early_move)
    if is_bench and args.relay:
        from .relay import Relay, MODEL, REASONING
        relay = Relay()
        mode = "relay-bench" if offline else "gemini-relay-bench"
        relay_settings = {"relay_model": MODEL, "reasoning": REASONING}
    log = log_factory(mode, dict(model=None if offline else args.model, silence_ms=args.silence_ms,
                         fps=args.fps, vad=args.vad, timeout_s=args.timeout,
                         audio="mic" if not is_bench or args.mic else "wav",
                         execute=args.execute, allow_click=args.allow_click,
                         pointing=not is_bench and args.pointing, **relay_settings))
    chunks = None
    with ExitStack() as stack:
        if is_bench:
            from .bench import Board, Offline, fixture
            if not args.mic:
                chunks = fixture(args.wav)
            device = stack.enter_context(Board())
            screen = stack.enter_context(Screen(args.fps, device.rect))
            device.screen = screen
        else:
            from .winapps import registry
            if args.scheduler:
                target = {"auto": "Gemini Live and the configured GPT relay",
                          "gemini": "Gemini Live"}.get(args.decision, f"relay ({args.decision})")
                print(f"Microphone -> Transcribe Live. Transcript and primary screen -> {target}.")
                if args.precompute:
                    print("Background screen analysis enabled, including while idle.")
            else:
                print("Sending microphone speech and primary screen to Gemini Live.")
            print("DESKTOP INPUT ENABLED" if args.execute else "DESKTOP INPUT DISABLED")
            if getattr(args, "background_tasks", False):
                print("Read-only GPT tasks and public paper retrieval enabled.")
            if args.pointing and not args.scheduler:
                print("Pointer hints ON: 3 s local history, gesture coordinates and marked image to Gemini.")
            if args.scheduler and getattr(args, "phase3", False):
                return await scheduled_run(args, key, None, None, log)
            indexing = asyncio.get_running_loop().run_in_executor(None, registry)
            screen = stack.enter_context(Screen(args.fps, pointing=args.pointing))
            device = Desktop(screen, args.execute, verify_moves=args.scheduler,
                             feedback=getattr(args, "feedback", None), animate=getattr(args, "animate", True))
            if args.scheduler:
                device.apps = await indexing
                return await scheduled_run(args, key, screen, device, log)
        ctrl = Controller(args, screen, device, log, relay=relay)
        async with AsyncExitStack() as network:
            if offline:
                print("Scripted speech intent + online Terra." if relay else
                      "OFFLINE: scripted tool response. No speech recognition or cloud inference.")
                transport = Offline(ctrl)
            else:
                from .gemini import connect
                transport = await network.enter_async_context(connect(ctrl, key))
            if not is_bench:
                device.apps = await indexing
                print(f"Indexed {len(device.apps.catalog.labels)} local applications", flush=True)
            try:
                await run_tasks(ctrl, transport, chunks)
            except* Shutdown:
                pass
            finally:
                summary(log.rows)
    if is_bench and (len(log.rows) != args.count or any(row["status"] != "verified" for row in log.rows)):
        return 1
    return 0


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    load_dotenv(Path.cwd()/".env")
    args = options()
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if args.command == "report":
        rows = [json.loads(s) for s in args.path.read_text(encoding="utf-8").splitlines()]
        print(rows[0])
        summary([r for r in rows if r["event"] == "turn"])
        return 0
    if sys.platform != "win32":
        raise SystemExit("Windows required for desktop control")
    try:
        if args.command == "studio":
            from .launcher import main as launch_studio
            launch_studio()
            return 0
        if args.command == "doctor":
            doctor(key, args)
            return 0
        if args.command == "apps":
            return asyncio.run(local_apps(args))
        if args.command == "interrupt":
            from .bench import interruption_trials
            return asyncio.run(interruption_trials(args))
        return asyncio.run(run(args, key))
    except KeyboardInterrupt:
        return 130
    except Exception as err:
        while isinstance(err, ExceptionGroup):
            err = err.exceptions[0]
        msg = str(err) or "Operation timed out. Check network, audio input or test-window visibility."
        if key:
            msg = msg.replace(key, "<redacted>")
        print(f"{type(err).__name__}: {msg}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
