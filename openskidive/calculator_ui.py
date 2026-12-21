"""Operate the real Calculator by accessibility ID, never by global text/key injection."""
import asyncio
from decimal import Decimal
import re
import time
import unicodedata

from .metrics import clock


APP_ID = "Microsoft.WindowsCalculator_8wekyb3d8bbwe!App"
BUTTONS = {**{str(i): f"num{i}Button" for i in range(10)},
           "+": "plusButton", "-": "minusButton", "*": "multiplyButton", "/": "divideButton",
           ".": "decimalSeparatorButton", "=": "equalButton", "C": "clearButton"}


def display_number(text):
    text = unicodedata.normalize("NFKC", text or "").translate(str.maketrans("−", "-"))
    text = text.replace("\u200e", "").replace("\u200f", "").replace("\u202a", "").replace("\u202c", "")
    text = re.sub(r"\s+(?:磅|point|dot)$", "", text, flags=re.I)
    match = re.fullmatch(r"[^0-9+.-]*?(-?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?)\s*", text.strip())
    if match:
        return Decimal(match[1].replace(",", ""))


def _equals(expression):
    return bool(re.search(r"=|等于|等於|equals?\b", expression, re.I))


def _close(value, expected):
    return value == expected or abs(value - expected) <= abs(expected) * Decimal("1e-14")


def _drive(panel, plan, turn, current, timeout=1.5):
    """Progress belongs to the position in this user's expression, not a button identity."""
    def check():
        if not current():
            raise ValueError("interrupted")

    def wait_for(predicate):
        deadline = clock() + timeout
        while True:
            check()
            value, expr = panel.read()
            if value is not None and predicate(value, expr):
                return value
            if clock() >= deadline:
                raise ValueError("calc_unverified")
            time.sleep(.025)

    check()
    initial, expression = panel.read()
    if initial is None:
        raise ValueError("calc_unavailable")
    if not _equals(expression) and (initial != 0 or re.search(r"\d|[+*/×÷−]", expression)):
        # Never erase a calculation in progress to make room for an unrelated one.
        raise ValueError("calc_in_progress")
    keys = ("C" if initial or _equals(expression) else "") + plan.expression + "="
    panel.prepare(set(keys))
    operand = ""
    for key in keys:
        check()
        before, previous_expr = panel.read()
        if before is None:
            raise ValueError("calc_unverified")
        check()
        panel.press(key, current)
        turn.steps += 1
        turn.dispatch = turn.dispatch or clock()
        if key == "C":
            wait_for(lambda value, expr: value == 0 and not _equals(expr))
        elif key in "+-*/":
            # Use the expression display for repeated digits such as the two 1s in 1+1.
            wait_for(lambda value, expr: bool(expr.strip()) and expr != previous_expr)
            operand = ""
        elif key == "=":
            answer = wait_for(lambda value, expr: _close(value, plan.expected)
                              and (_equals(expr) or (expr != previous_expr and value != before)))
            check()
            return format(answer, "f")
        else:
            operand += key
            expected = Decimal(operand)
            wait_for(lambda value, expr: value == expected)
    raise ValueError("calc_unverified")


class Panel:
    def __init__(self, m, api, hwnd):
        self.m, self.api, self.hwnd = m, api, hwnd
        self.root = api.ElementFromHandle(hwnd)
        self.display = self.find("CalculatorResults")
        self.expression = self.find("CalculatorExpression", hidden=True)
        self.buttons = {}

    def find(self, automation_id, *, hidden=False):
        m, api = self.m, self.api
        cond = api.CreatePropertyCondition(m.UIA_AutomationIdPropertyId, automation_id)
        found = self.root.FindAll(m.TreeScope_Descendants, cond)
        matches = []
        for i in range(found.Length):
            el = found.GetElement(i)
            if not el.CurrentIsPassword and (hidden or not el.CurrentIsOffscreen):
                matches.append(el)
        if len(matches) != 1:
            raise ValueError("calc_unavailable")
        return matches[0]

    def read(self):
        return display_number(self.display.CurrentName), self.expression.CurrentName or ""

    def prepare(self, keys):
        for key in keys:
            el = self.find(BUTTONS[key])
            if el.CurrentControlType != self.m.UIA_ButtonControlTypeId:
                raise ValueError("calc_unavailable")
            pattern = el.GetCurrentPattern(self.m.UIA_InvokePatternId)
            if not pattern:
                raise ValueError("calc_unavailable")
            self.buttons[key] = (el, pattern.QueryInterface(self.m.IUIAutomationInvokePattern))

    def press(self, key, current):
        el, pattern = self.buttons[key]
        if (el.CurrentAutomationId != BUTTONS[key] or el.CurrentIsOffscreen or not el.CurrentIsEnabled
                or el.CurrentIsPassword or self.display.CurrentIsOffscreen):
            raise ValueError("target_changed")
        if not current():
            raise ValueError("interrupted")
        pattern.Invoke()


def _run(hwnd, app, plan, turn, alive):
    from . import browser, winapps, windows
    pid = winapps._pid(hwnd)

    def current():
        return (alive() and not windows.escape_down() and windows.foreground() == hwnd
                and winapps._pid(hwnd) == pid and winapps._matches(hwnd, app))

    until = clock() + 2.5
    with browser._automation() as (m, api):
        while current():
            try:
                panel = Panel(m, api, hwnd)
                if panel.read()[0] is None:
                    raise ValueError("calc_unavailable")
            except ValueError as exc:
                if str(exc) != "calc_unavailable" or clock() >= until:
                    raise
                time.sleep(.06)
                continue
            return _drive(panel, plan, turn, current)
    raise ValueError("lost_focus")


async def execute(device, turn, plan, current, alive, deadline):
    if plan.error:
        return plan.error, None
    if device.apps is None:
        return "app_not_indexed", None
    app = device.apps.catalog.resolve("Calculator")
    if app.app_id != APP_ID or not current():
        return "calc_unavailable", None
    if not device.apps.backend.ready(app):
        if not plan.explicit_app:
            return "calc_not_active", None
        # Allow the original window to give way only to the requested Calculator.
        def launching():
            return alive() and (device.focus() == turn.window or device.apps.backend.ready(app))

        status = await device.apps.open(app.label, turn, device.enabled, launching, deadline=deadline)
        if status not in ("app_ready", "app_already_active"):
            return status, None
    if not device.enabled:
        return "preview", None
    hwnd = device.focus()
    if not alive() or not device.apps.backend.ready(app):
        return "lost_focus", None
    active = True
    try:
        answer = await asyncio.to_thread(_run, hwnd, app, plan, turn, lambda: active and alive())
    finally:
        active = False
    if not alive() or device.focus() != hwnd:
        return "lost_focus", None
    turn.window_ready = clock()
    return "verified", answer
