"""Local Windows test panel. Opening the panel does not start a session."""
import asyncio
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox

from dotenv import dotenv_values, load_dotenv

from . import __main__ as cli
from .metrics import Log, clock
from .motion import Cue
from .overlay import Overlay, progress_lines
from . import relay
from .studio import Art, Studio, BG, DARK, TEAL, MUTED, PURPLE, HEIGHT, WIDTH


TITLE = "OpenSkidive · Voice Studio · Unified"
# The runtime can link just its package to the Git checkout. Keep its own logs and settings.
ROOT = Path(__file__).parents[1].resolve()
MODE_FILE = ROOT / "runs" / "studio-access.txt"
MODELS = ("Auto", "Gemini Live", "Qwen3-VL-Plus", "GPT-6.1 Terra")
PROVIDERS = ("auto", "gemini", "qwen", "gpt")
MODES = ("Preview", "Live control without clicks", "Live control with left clicks")
ACTIONS = {"scroll": "Scroll", "navigate": "Navigate", "open_application": "Open app",
           "calculate": "Calculate and verify",
           "window_control": "Window control", "invoke_element": "Invoke control",
           "select_element": "Select item", "expand_element": "Expand", "collapse_element": "Collapse",
           "set_value": "Fill field", "toggle_element": "Toggle switch",
           "open_site": "Open website", "web_search": "Search the web", "type_text": "Fill field",
           "open_document": "Open document", "switch_tab": "Switch tab", "press_key": "Keyboard",
           "switch_window": "Switch window", "browser_history": "Browser history",
           "create_document": "Create Word document",
           "write_document": "Write to Word",
           "edit_document": "Word edit", "word_control": "Word control",
           "read_paper": "Paper", "select_venue": "Select venue",
           "move": "Move pointer", "move_to_mark": "Move to mark",
           "click": "Click", "click_mark": "Click mark", "stop": "Stop", "arrow": "2048 move"}
RESULTS = {"verified": "Verified", "preview": "Preview", "dispatched": "Input sent",
           "goal_reached": "Model reports goal reached", "page_ready": "Web page open",
           "page_unverified": "Could not verify the destination. Check the browser.",
           "history_unchanged": "Page unchanged. This tab may have no further history.",
           "history_unverified": "History key sent. Could not verify the page change.",
           "invalid_site": "Use an HTTPS domain or ask for a web search.",
           "task_stalled": "Repeated step stopped. Give a new direction.",
           "unsafe_target": "Choose a safe, accessible target.",
           "unsafe_field": "Choose an empty, non-sensitive field.",
           "number_missing": "Say the field name and the full number, including any leading zeros.",
           "document_ready": "Document open", "document_missing": "Word file not found. Use Choose Word file.",
           "ambiguous_document": "Several files match. Choose a Word file first.",
           "invalid_document": "Say the document name without a path.",
           "browser_required": "Switch to a browser first.", "tab_missing": "Tab not found in this window.",
           "word_control_missing": "This Word or WPS control is unavailable.",
           "save_prompt": "Save needs your input. Check the document window.",
           "word_unverified": "Word did not confirm the change. Check the active document.",
           "tab_unavailable": "Could not read the browser tab strip.",
           "window_unavailable": "Could not read open windows.",
           "switch_missing": "No matching open tab or window. Try part of its title.",
           "ambiguous_switch": "Multiple matches. Say a more specific title or the tab number.",
           "only_tab": "This browser window has only one tab.",
           "ambiguous_tab": "Multiple tabs match. Say the tab number.",
           "tab_unverified": "Could not verify the selected tab.",
           "browser_challenge": "Complete the browser check, then repeat.",
           "unsupported_page": "当前页面与任务目标不匹配，请确认页面或任务来源",
           "context_submitted": "已关联上轮结果，进度见任务面板",
           "page_loading": "Waiting for page content timed out.",
           "paper_missing": "No matching paper on this page.",
           "abstract_missing": "No readable abstract found.",
           "analysis_failed": "Could not verify the Chinese analysis and highlights. No file saved.",
           "acl_unavailable": "No public ACL main paper found on OpenReview. Try another year.",
           "document_changed": "The selected Word file changed. No copy saved.",
           "choose_document": "没有确定要打开的文档。请指定任务编号或选择 Word 文件。",
           "text_not_found": "Text not found in the document.",
           "complex_text": "Cannot safely edit this Word field.",
           "document_error": "Could not verify the Word file.",
           "summary_failed": "Abstract saved. Summary unavailable.",
           "draft_failed": "Could not generate the document. Check the model connection and try again.",
           "copy_saved": "Saved. Use Open document to view the new file.",
           "app_ready": "Window ready", "app_already_active": "App already in focus",
           "interrupted": "Interrupted", "stale_scene": "Screen changed. Try again.",
           "scene_unstable": "The view is still changing. No further input sent.",
           "dispatch_uncertain": "Input may have been sent. Check the result.",
           "lost_focus": "Active window changed", "click_disabled": "Clicks are disabled",
           "unknown_mark": "Point to the target again", "target_changed": "Target changed",
           "scheduler_timeout": "Timed out", "ambiguous_target": "Multiple targets match",
           "ambiguous_or_blocked": "Command unclear or blocked", "asr_error": "Transcription failed",
           "model_error": "No valid action returned", "unverified_step": "Previous action unverified",
           "ungrounded_candidate": "无法把建议动作绑定到原指令中的目标，未执行。",
           "invalid_contract": "Planner reply did not match the request",
           **relay.ERRORS,
           "stale_request": "Context changed during planning",
           "pointer_changed": "Pointer moved", "user_input": "Manual input detected",
           "pointer_outside_window": "Bring the page into view",
           "scroll_unchanged": "No visible scroll. Check the page or its edge.",
           "board_missing": "Show the full 2048 board in the active browser",
           "board_not_located": "Cannot locate the full game grid. No move sent.",
           "board_unverified": "Key sent. Could not confirm the grid. Further keys stopped.",
           "board_unavailable": "Could not verify the active 2048 board.",
           "board_overlay": "Dismiss the dialog or game message before moving.",
           "board_focus_missing": "Click the game board to give it keyboard focus.",
           "board_focus_unverified": "Could not return keyboard focus to the game. No key sent.",
           "key_focus_changed": "Keyboard target changed. No further input sent.",
           "board_input_focused": "An input field has focus. Click the game board.",
           "board_control_focused": "A control has focus. Click the game board.",
           "board_document_changed": "The game document changed. Check the active tab.",
           "board_context_changed": "The game window, tab or keyboard focus changed.",
           "board_stalled": "Board unchanged. Check the game and try again.",
           "direction_unchanged": "Board unchanged. Try a different direction.",
           "app_focus_denied": "Windows did not switch apps. Bring the target window forward.",
           "task_limit": "Task limit reached. Give a new command to continue.",
           "not_command": "No clear command. Check the transcript.",
           "stopped": "Stopped",
           "incomplete": "Command incomplete. Please repeat.",
           "asr_timeout": "Speech timed out before confirmation. Please repeat.",
           "asr_unavailable": "No usable transcript. Check the mic or connection and repeat.",
           "asr_coverage": "Part of the command was missing. Repeat the whole command.",
           "asr_correction": "Stopped for a possible correction. Say the new command.",
           "asr_content": "What exact text or number should I use? Include it in the command.",
           "asr_target": "Which target? Repeat the click command with the full label.",
           "asr_protected": "Which operation should I perform, and on what?",
           "asr_query": "What should I search for, and where?",
           "asr_utterance": "What would you like me to do next?",
           "asr_unclear": "Which action and target did you mean?",
           "asr_action": "Which action should I take?",
           "asr_stream_pending": "Some input may already have reached the app. What should I do next?",
           "asr_sequence": "Which steps should I perform, in order?",
           "asr_write_or_revision": "What exact change should I make, and where?",
           "asr_different_operands": "Which value, location or direction should I use?",
           "asr_shorter_prefix": "What is the full command, including the last step?",
           "speech_too_long": "Voice input too long. Try a shorter command.",
           "target_outside_window": "Target outside the active window",
           "app_not_indexed": "App unavailable", "app_ambiguous": "Multiple apps match",
           "app_launch_failed": "Windows could not activate the installed application.",
           "window_missing": "No matching application window is open.",
           "window_unverified": "Window request sent. Check the window or save prompt.",
           "window_dialog": "Window is waiting for your decision. Check the dialog.",
           "window_denied": "Windows declined the window request.",
           "ambiguous_window": "Multiple or unclear windows. Select one and say current window.",
           "desktop_unavailable": "Could not inspect desktop controls.",
           "calc_not_active": "Switch to Calculator or say 'use Calculator' to open it.",
           "calc_unavailable": "Check the Windows Calculator controls and mode.",
           "calc_in_progress": "Calculator has unfinished input. Finish or clear it first.",
           "calc_unverified": "Could not confirm the result. Check Calculator.",
           "calc_divide_zero": "Division by zero. No input sent.",
           "calc_unsupported": "Try a shorter calculation or split mixed operations.",
           "unsupported_control": "This operation is unavailable on the selected control.",
           "search_context_lost": "Could not verify the active page. Name the search engine.",
           "search_unavailable": "This page has no accessible search field.",
           "invalid_search_engine": "Check OPENSKIDIVE_SEARCH_ENGINE.",
           "click_not_requested": "No explicit click command recognized",
           "background_unavailable": "后台任务不可用，请检查 Auto 模式和 GPT 配置。",
           "voice_check": "I hear you. Try saying Page down.",
           "label_not_found": "No visible match. Bring the target into view and try again.",
           "uncertain_target": "Local OCR could not verify this label. No click sent.",
           "ocr_unavailable": "Local OCR is unavailable. Check the vision dependencies.",
           "label_unavailable": "Could not read the active window",
           "action_mismatch": "The proposed action did not match your command",
           "invalid_proposal": "Unsupported action", "stale_mark": "Point again",
           "outside_turn": "Command expired", "stale_screen": "Screen changed. Try again."}


def load_config():
    local = ROOT / ".env"
    if local.is_file():
        load_dotenv(local)
    elif source := os.getenv("OPENSKIDIVE_ENV_FILE"):
        # Only the separate launch script opts into reading a sibling configuration.
        config = dotenv_values(source)
        for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_MODEL", "RELAY_BASE_URL",
                    "RELAY_API_KEY", "MY_OWN_BASE_URL", "MY_OWN_API_KEY", "RELAY_ASR_WS_URL",
                    "HTTPS_PROXY", "HTTP_PROXY",
                    "ALL_PROXY", "NO_PROXY", "OPENSKIDIVE_SEARCH_ENGINE"):
            if config.get(key):
                os.environ.setdefault(key, config[key])


def flags(model=0, mode=0, prepare=False, *, background=True, log_transcripts=False):
    policy = os.getenv("OPENSKIDIVE_SESSION_POLICY", "active")
    argv = ["run", "--scheduler", "--decision", PROVIDERS[model], "--asr-lanes", "4",
            "--session-policy", policy if policy in ("legacy", "shadow", "active") else "active"]
    if model == 0:
        argv.append("--unified")
        if log_transcripts:
            argv.append("--log-transcripts")
        argv.append("--background-tasks" if background else "--no-background-tasks")
    if mode in (1, 2):
        argv.append("--execute")
    # A dry-run click only highlights the intended point. It never injects input.
    if mode in (0, 2):
        argv.append("--allow-click")
        if os.getenv("OPENSKIDIVE_LOCAL_OCR", "1") != "0":
            argv.append("--local-ocr")
    if prepare:
        argv.append("--precompute")
    return argv


class Panel:
    def __init__(self, root):
        self.root = root
        self.messages = queue.Queue()
        self.worker = self.loop = self.task = None
        self.stopping = self.closing = False
        self.voice_owner = None
        self.background_only = False
        self.model = self.mode = 0
        self.auto_hidden = False
        self.caption = self.action = self.answer = ""
        self.progress = None
        self.document = None
        self.level = 0.
        self.mic_on = False
        try:
            self.mode = {"1": 1, "2": 2}.get(MODE_FILE.read_text(encoding="ascii").strip(), 0)
        except (OSError, UnicodeError):
            pass
        self.prepare = False
        self.animate = True
        self.demo_exit = None
        self.phase = "Idle"
        root.title(TITLE)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda e: self.stop("escape"))
        from .agent_panel import AgentPanel, PANE
        scale = min(root.winfo_fpixels("1i")/96, (root.winfo_screenheight()-96) / HEIGHT,
                    (root.winfo_screenwidth()-40) / (WIDTH + PANE))
        ui = self.ui = Studio(root, scale)
        self.agents = None
        self.agent_panel = AgentPanel(root, ui, self.cancel_agent, self.resume_agent)
        try:
            saved = MODE_FILE.with_name("studio-background.txt").read_text(encoding="ascii").strip()
            self.agent_panel.background.set(saved != "0")
        except (OSError, UnicodeError):
            pass
        self.agent_panel.switch.configure(command=self.render)
        try:
            self.overlay = Overlay(root)
        except OSError:
            self.overlay = None

        def segment(y, name, count):
            step = 432 // count
            return [ui.tile(40+i*step, y, step-8, 36, "white", lambda i=i: self.choose(name, i))
                    for i in range(count)]

        self.models = segment(263, "model", len(MODELS))
        self.modes = segment(338, "mode", len(MODES))
        self.prediction = ui.tile(34, 400, 200, 46, "white", lambda: self.choose("prepare", not self.prepare))
        self.motion = ui.tile(260, 400, 210, 46, "white", lambda: self.choose("animate", not self.animate))
        self.status = ui.tile(355, 19, 127, 28, BG)
        self.headline = ui.tile(44, 80, 212, 69, DARK)
        self.demo = ui.tile(44, 156, 129, 32, DARK, self.demonstrate)
        self.task_card = tk.Canvas(root, bg=DARK, highlightthickness=0, borderwidth=0)
        self.start_button = ui.tile(22, 470, 307, 47, BG, self.toggle)
        self.offline = ui.tile(341, 470, 141, 47, BG, lambda: self.start(True))
        self.notice = ui.tile(22, 520, 460, 42, BG)
        self.metric = ui.tile(260, 574, 202, 22, "white")
        self.choose_doc = ui.tile(22, 731, 162, 34, BG, self.pick_document)
        self.clear_doc = ui.tile(191, 731, 115, 34, BG, self.clear_document)
        self.show_doc = ui.tile(313, 731, 169, 34, BG, self.show_document)
        self.transcript = tk.Label(root, text="Waiting for speech", fg="#5945D2", bg="white",
                                   anchor="w", font=("Segoe UI Semibold", -ui.px(13)))
        self.transcript.place(x=ui.px(40), y=ui.px(599), width=ui.px(424), height=ui.px(23))
        self.lines = tk.Text(root, state="disabled", relief="flat", borderwidth=0, highlightthickness=0,
                             font=("Segoe UI", -ui.px(13)), fg="#51576F", bg="white",
                             wrap="word", spacing3=ui.px(3), padx=0, pady=0)
        self.lines.place(x=ui.px(40), y=ui.px(629), width=ui.px(424), height=ui.px(77))
        self.render()
        self.timing()
        self.note("Auto · “停”只停前台。“取消任务一”或“取消全部任务”控制后台。"
                  if self.agent_panel.background.get() else "后台已关闭。可在右栏打开只读检索和分析。")
        self.note("桌面仅预览。需要键盘或鼠标操作时请选择 Live。"
                  if not self.mode else "Live access requires confirmation each time you start.")
        if not self.overlay or not self.overlay.excluded:
            self.note("Overlay disabled during sessions to keep it out of screenshots.")
        root.after(16, self.poll)

    def pick_document(self):
        if self.worker:
            return
        path = filedialog.askopenfilename(parent=self.root, title="Choose a Word document to copy",
                                          filetypes=[("Word documents", "*.docx")])
        if path and Path(path).suffix.lower() == ".docx":
            self.document = Path(path)
            self.note("Editing a copy of " + self.document.name)
            self.render()

    def clear_document(self):
        self.document = None
        self.note("The next abstract will go into a new Word file.")
        self.render()

    def show_document(self):
        if self.document and self.document.is_file():
            os.startfile(str(self.document))

    def timing(self, ms=None):
        art = Art(202, 22, "white")
        text = f"Decision  {ms:.0f} ms" if ms is not None else "Press Esc to stop"
        art.text(201, 10, text, 11, PURPLE if ms is not None else MUTED, anchor="rm")
        self.ui.set(self.metric, art)

    def render(self):
        ui = self.ui
        busy = self.worker is not None
        self.agent_panel.permissions(self.model == 0, busy)
        for i, button in enumerate(self.models):
            ui.button(button, MODELS[i], selected=self.model == i, icon="spark" if i == 0 else "",
                      disabled=busy and self.model != i)
        for i, button in enumerate(self.modes):
            ui.button(button, ("Desktop preview", "Live · No clicks", "Live · Allow clicks")[i],
                      selected=self.mode == i, disabled=busy and self.mode != i)
        ui.button(self.prediction, "Cloud prefetch", "switch", self.prepare, disabled=busy)
        ui.button(self.motion, "Smooth motion", "switch", self.animate, disabled=busy)
        ui.button(self.demo, "Cursor demo", "demo", icon="play", disabled=busy or not self.overlay)
        start = "Start live control" if self.mode else ("Start voice + research" if
                      self.model == 0 and self.agent_panel.background.get() else "Start voice preview")
        stop = "Stop mic" if self.model == 0 and self.agent_panel.background.get() else "Stop session"
        active = busy and not self.background_only
        ui.button(self.start_button, stop if active else "Resume voice" if busy else start,
                  "stop" if active else "start", icon="stop" if active else "mic")
        ui.button(self.offline, "Offline test", "secondary", disabled=busy)
        ui.button(self.choose_doc, "Choose Word file", "secondary", disabled=busy)
        ui.button(self.clear_doc, "New note", disabled=busy or not self.document)
        ui.button(self.show_doc, "Open document", selected=bool(self.document), disabled=not self.document)
        notice = Art(460, 42, BG)
        recipient = ("Gemini and the GPT relay", "Gemini", "the Qwen relay", "the GPT relay")[self.model]
        notice.text(230, 11, f"Audio to Gemini. Text and screenshots may go to {recipient}.", 11, MUTED, anchor="mm")
        notice.text(230, 28, "Cloud prefetch uploads screen changes while idle. Charges may apply." if self.prepare else
                    "Cloud usage may incur charges. Close sensitive windows first.", 11, "#995018" if self.prepare else MUTED, anchor="mm")
        ui.set(self.notice, notice)
        self.header(self.phase)

    def header(self, phase):
        self.phase = phase
        busy = self.worker is not None
        color = TEAL if busy and not self.stopping and not self.background_only else MUTED
        state = Art(127, 28, BG)
        state.rect(31, 0, 96, 28, 14, "#DDF6EF" if color == TEAL else "#E9EBF4")
        state.rect(45, 10, 8, 8, 4, color)
        state.text(86, 13, "Decoding" if phase == "Transcribing" else phase, 12, color, True, "mm")
        self.ui.set(self.status, state)
        title = Art(212, 69, DARK)
        detail = "Desktop preview · No input" if not self.mode else MODES[self.mode]
        if phase == "Testing":
            detail = "Offline · No cloud access"
        for i, size in enumerate((5, 11, 16, 8, 12, 5)):
            title.rect(i*4, 17-size/2, 2, size, 1, "#82F4E1")
        title.text(34, 16, detail, 12, "#C2C5EF")
        title.text(0, 48, {"Hearing": "Hearing you…", "Transcribing": "Transcribing…",
                           "Choose": "Which target?", "Recheck": "Checking audio…",
                           "Starting": "Starting mic…", "Testing": "Testing interrupts",
                           "Stopping": "Stopping mic…", "Working": "Processing…",
                           "Retry": "Reconnecting…", "Paused": "Mic off"}.get(
                               phase, "Point and speak"), 22, "#FAFAFF", True)
        self.ui.set(self.headline, title)

    def show_progress(self, progress):
        previous, self.progress = self.progress, progress
        card, px = self.task_card, self.ui.px
        card.delete("all")
        if not progress:
            card.place_forget()
            return
        state, current, hint = progress_lines(progress)
        plan, done = progress["plan"], progress["completed"]
        if plan and (not previous or previous["plan"] != plan):
            self.note("任务计划\n" + "\n".join(f"{i}. {item}" for i, item in enumerate(plan, 1)))
        if previous != progress:
            self.note(f"{state}  {done}/{len(plan)}  " + (hint if progress["reason"] else current)
                      if plan else state + "  " + (hint or current))
        card.place(x=px(40), y=px(76), width=px(424), height=px(118))
        tk.Misc.tkraise(card)
        color = "#FFC884" if progress["reason"] else "#82F4E1"

        def line(y, text, size, ink, bold=False):
            from tkinter.font import Font
            font = Font(root=self.root, family="Microsoft YaHei UI", size=-px(size),
                        weight="bold" if bold else "normal")
            if font.measure(text) > px(412):
                while text and font.measure(text+"…") > px(412):
                    text = text[:-1]
                text += "…"
            card.create_text(px(4), px(y), text=text, fill=ink, anchor="w", font=font)

        provider = "Gemini Live" if progress.get("provider") == "gemini" else "GPT-6.1"
        line(14, provider + "    ·    " + state, 13, color, True)
        if plan:
            card.create_text(px(418), px(14), text=f"{done} / {len(plan)}", fill="white",
                             anchor="e", font=("Segoe UI Semibold", -px(15)))
        line(44, current, 18, "#FAFAFF", True)
        line(73, hint, 13, "#C6C9ED")
        width = 420 / (len(plan) or 1)
        for i in range(len(plan) or 1):
            card.create_rectangle(px(4+width*i), px(96), px(width*(i+1)), px(102), outline="",
                                  fill="#82F4E1" if i < done else "#5B5D82" if i == done else "#414361")

    def choose(self, name, value):
        if not self.worker:
            setattr(self, name, value)
            self.render()

    def demonstrate(self):
        if self.worker or not self.overlay:
            return
        self.end_demo()
        self.ui.surface.configure(image=self.ui.clean)
        x, y = self.root.winfo_rootx(), self.root.winfo_rooty()
        dest = x+self.ui.px(377), y+self.ui.px(126)
        origin = x+self.ui.px(106), y+self.ui.px(172)
        self.overlay.play(Cue("demo", True, origin, dest, .58, detail="Click"))
        self.demo_exit = self.root.after(1750, self.end_demo)
        self.note("Violet previews actions. Teal shows live control.")

    def end_demo(self):
        if self.demo_exit:
            self.root.after_cancel(self.demo_exit)
            self.demo_exit = None
            self.ui.surface.configure(image=self.ui.background)
            self.overlay.hide()

    def note(self, text):
        self.lines.configure(state="normal")
        self.lines.insert("end", ("" if self.lines.index("end-1c") == "1.0" else "\n") + text)
        if int(self.lines.index("end-1c").split(".")[0]) > 120:
            self.lines.delete("1.0", "11.0")
        self.lines.yview_moveto(1)
        self.lines.configure(state="disabled")

    def resume_agent(self, task_id, revision, prompt):
        manager, loop = self.agents, self.loop
        if manager and loop and task_id and not self.stopping:
            try:
                loop.call_soon_threadsafe(manager.resume, task_id, revision, prompt)
            except RuntimeError:
                self.agent_panel.notice.configure(text="会话已结束")

    def cancel_agent(self, task_id):
        manager, loop = self.agents, self.loop
        if manager and loop and task_id and not self.stopping:
            try:
                loop.call_soon_threadsafe(manager.cancel, task_id, "panel_cancel")
            except RuntimeError:
                self.agent_panel.notice.configure(text="会话已结束")

    def toggle(self):
        if self.background_only and self.voice_owner and self.loop:
            if self.mode and not messagebox.askokcancel(
                    "Resume live control?", f"{MODES[self.mode]}\nResume microphone and desktop controls?",
                    default="cancel", parent=self.root):
                return
            if self.voice_owner and self.loop:
                try:
                    self.loop.call_soon_threadsafe(self.voice_owner.resume)
                except RuntimeError:
                    self.note("监听已结束，可重新启动。")
        elif self.worker:
            self.stop()
        else:
            self.start(False)

    def start(self, offline):
        if self.worker:
            return
        self.end_demo()
        if not offline and self.mode and not messagebox.askokcancel(
                "Enable live control?", f"{MODES[self.mode]}.\nVoice commands will control your desktop. "
                "Goals can open, close or arrange windows, use desktop controls, search and fill empty fields. "
                "Auto can run background GPT tasks and query arXiv or PubMed. "
                "Word edits create new files in runs/notes. Press Esc to stop.",
                default="cancel", parent=self.root):
            return
        if not offline:
            self.agent_panel.clear()
            if self.model != 0:
                self.agent_panel.notice.configure(text="当前为固定模型，切换到 Auto 后可分派后台任务")
            try:
                MODE_FILE.parent.mkdir(exist_ok=True)
                MODE_FILE.write_text(str(self.mode), encoding="ascii")
                MODE_FILE.with_name("studio-background.txt").write_text(
                    "1" if self.agent_panel.background.get() else "0", encoding="ascii")
            except OSError:
                self.note("Could not save your access selection.")
        if self.overlay:
            self.overlay.hide()
        self.stopping = False
        self.phase = "Testing" if offline else "Starting"
        self.timing()
        self.note("Running 3 offline interruption tests…" if offline else f"Starting {MODELS[self.model]}  ·  {MODES[self.mode]}")
        argv = (["interrupt", "--scheduler", "--count", "3"] if offline else
                flags(self.model, self.mode, self.prepare, background=self.agent_panel.background.get(),
                      log_transcripts=self.agent_panel.transcripts.get()))
        self.worker = threading.Thread(target=self.work, args=(argv,), daemon=True)
        self.render()
        self.worker.start()

    def work(self, argv):
        put = self.messages.put
        live = "--execute" in argv
        research = "--background-tasks" in argv

        class PanelLog(Log):
            parallel_request = None
            ocr_ready = False

            def write(self, event, data):
                super().write(event, data)
                if event == "listening":
                    put(("ready", "Live control on. Press Esc to stop." if live else
                         "后台任务已开启，桌面仅预览。" if research else "仅预览，未开启后台任务和桌面输入。"))
                elif event == "observation_retry":
                    label = {"verify": "Checking result again", "observe": "Refreshing view",
                             "locate": "Relocating control"}[data["kind"]]
                    put(("note", f"{label}  ·  Step {data['step']}  ·  Try {data['attempt']}"))
                elif event == "local_speech":
                    put(("note", "Local keyword check ready" if data["status"] == "ready" else
                         "Local keywords unavailable. Cloud recognition and interruption remain active."))
                elif event == "asr_winner":
                    put(("note", f"Speech {data['speech_id']}  ·  Transcript {data['lane']} selected"))
                elif event == "asr_review":
                    put(("note", f"Audio check  ·  {data['status'].capitalize()}  ·  {data['elapsed_ms']} ms"))
                elif event == "voice_preview_used":
                    put(("note", "Reused the plan prepared while listening"))
                elif event == "agent_tool":
                    put(("note", f"Gemini Live  ·  {data['tool']}  ·  {data['elapsed_ms']} ms"))
                elif event == "model_unavailable":
                    put(("note", "Auto · Gemini only. Check the MY_OWN or RELAY URL and key pair for GPT."))
                elif event == "model_route" and data["stage"] != "prepare":
                    label = MODELS[PROVIDERS.index(data["provider"])]
                    reason = data["reason"].replace("_", " ")
                    if data["reason"] == "task_intake":
                        put(("action", "Gemini Live  ·  确认任务目标"))
                    elif data["reason"] == "semantic_backup":
                        put(("action", "Gemini 规划未通过，GPT 正在复核原指令"))
                    elif data["reason"] == "task_manager":
                        put(("action", "GPT-6.1 Terra  ·  规划下一步"))
                    elif data["reason"] == "hedge_slow":
                        self.parallel_request = data["request"]
                        put(("action", "Checking screen  ·  Gemini Live + GPT-6.1 Terra"))
                    elif data["reason"] == "interactive":
                        self.parallel_request = None
                        put(("action", "Checking screen  ·  Gemini Live"))
                    elif data["reason"].startswith("fallback_"):
                        put(("action", f"Checking screen  ·  {label}"))
                    else:
                        put(("note", f"{label}  ·  {reason}"))
                elif (event == "model_result" and data["provider"] == "gemini"
                      and data["stage"] == "decide" and data["request"] == self.parallel_request
                      and data["status"] in ("timeout", "connection", "missing_proposal", "delegated")):
                    put(("action", "Waiting for GPT-6.1 Terra"))
                elif event == "model_selected":
                    self.parallel_request = None
                    label = MODELS[PROVIDERS.index(data["provider"])]
                    put(("note", f"{label}  ·  Selected in {data['elapsed_ms']} ms"))
                elif (event == "model_result" and data["provider"] == "gpt"
                      and data["stage"] != "prepare" and data["status"] != "cancelled"):
                    put(("note", f"GPT-6.1 Terra  ·  {data['status']}  ·  {data['elapsed_ms']} ms"))
                elif event == "ocr_scan" and not self.ocr_ready:
                    self.ocr_ready = True
                    put(("note", "Local OCR ready  ·  Waiting for a spoken target"))
                elif event == "ocr_unavailable":
                    put(("note", "Local OCR unavailable. Native controls remain active."))
                elif event == "decision":
                    source = {"local": "Local", "model": "Model", "precomputed": "Precomputed",
                              "browser": "Browser", "visual": "Local OCR"}[data["owner"]]
                    if data.get("click_source") == "ocr_vl":
                        source = "OCR + Vision"
                    name = ACTIONS.get(data["action"], data["action"])
                    if data["action"] == "window_control":
                        name += "  ·  " + data.get("operation", "").title()
                    put(("metric", data["decision_ms"]))
                    put(("note", f"{source}  ·  {name}"))
                    if data["action"] == "open_application" and data["status"] in (
                            "preview", "app_ready", "app_already_active"):
                        put(("cue", Cue("app", data["status"] == "preview", started=clock(), detail=name)))
                elif event == "turn":
                    self.parallel_request = None
                    status = data["status"]
                    result = RESULTS.get(status, status.replace("_", " ").capitalize())
                    if status in ("interrupted", "session_closed", "escape", "stopped"):
                        put(("clear", None))
                    elif status not in ("preview", "dispatched", "verified", "app_ready", "document_ready",
                                        "app_already_active", "page_ready", "goal_reached", "context_submitted"):
                        put(("cue", Cue("notice", False, started=clock(), detail=result)))
                    put(("listening", None))
                    latency = data.get("end_to_dispatch_ms")
                    timing = f"  ·  Speech to input {latency:.0f} ms" if latency is not None else ""
                    put(("note", f"Turn {data['turn']}  ·  {result}{timing}"))
                elif event in ("asr_error", "provider_error"):
                    if data.get("stage") == "prepare":
                        put(("note", "Background targets unavailable. Foreground controls remain active."))
                    elif data.get("reason") in relay.ERRORS:
                        put(("note", relay.ERRORS[data["reason"]]))
                    elif data.get("reason") in ("duplicate_source", "missing_evidence", "unverified_milestone",
                                                "invalid_contract", "invalid_proposal", "action_mismatch",
                                                "label_not_found", "target_changed"):
                        put(("note", "未执行该提议  ·  " + data["reason"].replace("_", " ")))
                    elif data.get("stage") == "interpret" and data.get("reason") != "provider_failure":
                        put(("note", "Intent check failed  ·  " + data["reason"].replace("_", " ")))
                    else:
                        put(("note", f"{data['error']}. Check your proxy, model access and API key."))

        async def launch():
            self.loop, self.task = asyncio.get_running_loop(), asyncio.current_task()
            args = cli.options(argv)
            if self.stopping:
                return
            if args.command == "interrupt":
                from .bench import interruption_trials
                result = await interruption_trials(args)
                put(("note", "Passed 3/3. No extra actions after interruption." if not result else "Test failed. Check the logs in runs."))
                return
            load_config()
            args = cli.options(argv)
            key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not key:
                put(("note", "Gemini API key missing. Check the project .env file."))
                return
            args.feedback = lambda cue: put(("cue", cue))
            args.document = self.document
            if args.phase3 and args.background_tasks:
                args.paper_exports = ROOT / "runs" / "notes"
            args.speech_event = lambda name, value: put((name, value))
            args.agent_ready = lambda agents: put(("agent_manager", agents))
            args.session_ready = lambda owner: put(("voice_owner", owner))
            args.animate = self.animate
            await cli.run(args, key, log_factory=PanelLog)

        try:
            asyncio.run(launch())
        except asyncio.CancelledError:
            pass
        except Exception as error:
            while isinstance(error, ExceptionGroup):
                error = error.exceptions[0]
            put(("note", f"{type(error).__name__}. Check audio, display and service settings."))
        finally:
            self.loop = self.task = None
            put(("end", None))

    def stop(self, reason="panel_stop"):
        if self.background_only and not self.closing:
            return
        self.end_demo()
        self.mic_on = False
        if self.overlay:
            self.overlay.speech.hide()
            self.overlay.hide()
        if not self.worker or (self.stopping and not self.closing):
            return
        self.stopping = True
        self.header("Stopping")
        loop, task = self.loop, self.task
        if loop and task:
            try:
                if self.voice_owner:
                    loop.call_soon_threadsafe(self.voice_owner.stop, reason)
                else:
                    loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass

    def destroy(self):
        if self.overlay:
            self.overlay.close()
        self.root.destroy()

    def close(self):
        self.closing = True
        if self.worker:
            self.stop("app_closed")
        else:
            self.destroy()

    def voice_status(self, event):
        state, reason = event["state"], event["reason"]
        if self.closing:
            return
        if state == "starting":
            if self.background_only:
                self.background_only = self.stopping = False
                self.phase = "Starting"
                self.render()
            return
        self.mic_on = False
        self.caption, self.action, self.answer, self.level = "", "", "", 0.
        self.show_progress(None)
        if self.overlay:
            self.overlay.hide()
            self.overlay.speech.hide()
        if state == "background":
            self.background_only, self.stopping = True, False
            self.phase = "Paused"
            self.render()
            if self.auto_hidden and self.root.state() == "iconic":
                self.root.deiconify()
            self.auto_hidden = False
            message = "监听已停，后台继续运行。可恢复监听或在右侧取消任务。"
            self.agent_panel.notice.configure(text=message)
        else:
            source = {"microphone":"音频输入", "transcription":"转写", "executor":"桌面执行器",
                      "scheduler":"调度器", "startup":"启动"}.get(event["source"], "监听")
            description = {"escape":"按下 Esc", "panel_stop":"停止按钮", "audio_overrun":"音频积压或丢帧",
                           "audio_device":"音频设备异常", "timeout":"等待超时", "connection":"连接中断",
                           "stream_ended":"音频流结束"}.get(reason, event["error"] or reason)
            if state == "retry":
                self.header("Retry")
                message = f"{source} · {description}，正在重连（第 {event['attempt']} 次）"
            else:
                message = f"监听结束 · {description}" if reason in ("escape", "panel_stop") else (
                    f"监听结束 · {source} · {description}")
            if event["pending"]:
                message += f"。保留 {event['pending']} 个后台任务"
        self.note(message)

    def poll(self):
        refresh = False
        while not self.messages.empty():
            kind, value = self.messages.get_nowait()
            if kind == "end":
                self.voice_owner = None
                self.background_only = False
                self.agents = None
                self.mic_on = False
                self.caption, self.action, self.answer, self.level = "", "", "", 0.
                self.show_progress(None)
                self.worker = None
                self.agent_panel.transcripts.set(False)
                if self.closing:
                    self.destroy()
                    return
                if self.overlay:
                    self.overlay.hide()
                    self.overlay.speech.hide()
                self.phase = "Idle"
                self.render()
                self.note("Mic off. Your access selection is unchanged.")
                if self.auto_hidden and self.root.state() == "iconic":
                    self.root.deiconify()
                self.auto_hidden = False
            elif kind == "voice_owner":
                self.voice_owner = value
            elif kind == "voice_session":
                self.voice_status(value)
            elif kind == "agent_manager":
                self.agents = value
            elif kind == "agent_output":
                self.agent_panel.show_output(value)
            elif kind == "agent_answer":
                if not self.stopping:
                    self.agent_panel.show_answer(value)
            elif kind == "agent_task":
                self.agent_panel.update_job(value)
                if value["stage"] in ("complete", "blocked", "cancelled", "preview"):
                    msg = f"后台任务 #{value['id']}  {value['status']}  {value['completed']}/{value['total']}"
                    if value.get("document"):
                        msg = f"任务 #{value['id']} 已保存至 runs/notes，点击「打开 Word」查看"
                    self.note(msg)
                    self.agent_panel.notice.configure(text=msg)
                    if self.overlay and self.overlay.excluded and not self.stopping:
                        self.overlay.play(Cue("notice", not self.mode, started=clock(), detail=msg))
            elif kind == "agent_notice":
                self.note(value)
                self.agent_panel.notice.configure(text=value)
                if self.overlay and self.overlay.excluded and not self.stopping:
                    self.overlay.play(Cue("notice", not self.mode, started=clock(), detail=value))
            elif kind == "task_progress":
                if not self.stopping:
                    self.show_progress(value)
                    refresh = True
            elif kind in ("level", "partial", "heard", "phase", "issue", "question", "action", "document", "opened_document", "answer"):
                if self.stopping:
                    continue
                if kind in ("document", "opened_document"):
                    self.document = Path(value)
                    self.action = ("Saved  ·  " if kind == "document" else "Document  ·  ") + self.document.name
                    self.note(self.action)
                    self.render()
                elif kind == "answer":
                    self.note(value)
                    self.answer = value
                elif kind == "action":
                    self.action = value
                    self.note(value)
                elif kind == "level":
                    new_level = round(value*24)/24
                    if self.level == new_level:
                        continue
                    self.level = new_level
                elif kind == "phase":
                    if self.phase == "Choose" and value != "Choose":
                        self.answer = ""
                    if value == "Working" and getattr(self, "progress", None) and self.progress["stage"] == "interrupted":
                        self.show_progress(None)
                    if value == "Hearing":
                        self.show_progress(None)
                        self.caption, self.action, self.answer = "", "", ""
                        self.transcript.configure(text="Hearing you…")
                    self.header(value)
                elif kind in ("issue", "question"):
                    message = value if kind == "question" else RESULTS.get(value, value.replace("_", " ").capitalize())
                    if kind == "question" or value.startswith("asr_"):
                        # The single-line action field can truncate choices and repeat instructions.
                        self.action, self.answer = "", message
                    else:
                        self.action = message
                    self.note(message)
                    if self.overlay and self.overlay.excluded:
                        self.overlay.play(Cue("notice", False, started=clock(), detail=message))
                else:
                    self.caption = value
                    self.transcript.configure(text=" ".join(value.split())[-54:])
                    if kind == "heard":
                        self.note("Heard   " + " ".join(value.split())[:180])
                refresh = True
            elif kind == "cue":
                if value:
                    self.action = value.detail or ACTIONS.get(value.action, value.action)
                    refresh = True
                if self.overlay and self.overlay.excluded and not self.stopping:
                    if value:
                        self.overlay.play(value)
                    else:
                        self.overlay.hide()
                if not value and not self.stopping:
                    self.header("Working")
            elif kind == "clear":
                if self.overlay:
                    self.overlay.hide()
            elif kind == "metric":
                self.timing(value)
            else:
                if kind in ("ready", "listening") and not self.stopping:
                    self.header("Listening")
                    refresh = True
                if kind == "ready" and not self.stopping:
                    self.mic_on = True
                    if (self.mode and self.overlay and self.overlay.speech.excluded and
                            self.root.focus_displayof() is not None and self.root.state() == "normal"):
                        self.auto_hidden = True
                        self.root.iconify()
                    if self.overlay and self.overlay.excluded:
                        self.overlay.play(Cue("notice", not self.mode, started=clock(), detail=value))
                if value:
                    self.note(value)
        if refresh and self.overlay and self.mic_on and not self.stopping:
            extra = {"progress": self.progress} if getattr(self, "progress", None) else {}
            self.overlay.subtitle(self.mode != 0, self.phase, self.caption, self.level,
                                  self.action, self.answer, **extra)
        self.root.after(12 if self.worker else 60, self.poll)


def main():
    os.chdir(ROOT)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.restype = wintypes.HANDLE
    mutex = kernel.CreateMutexW(None, False, r"Local\OpenSkidiveVoiceTestPanelUnified")
    user = ctypes.windll.user32
    if mutex and ctypes.get_last_error() == 183:
        user.FindWindowW.restype = wintypes.HWND
        hwnd = user.FindWindowW(None, TITLE)
        if hwnd:
            user.ShowWindow(wintypes.HWND(hwnd), 9)
            user.SetForegroundWindow(wintypes.HWND(hwnd))
        return
    user.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    root = tk.Tk()
    Panel(root)
    root.mainloop()


if __name__ == "__main__":
    main()
