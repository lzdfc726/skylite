"""A bounded transcription grammar for a fresh calculation in Windows Calculator."""
from dataclasses import dataclass
from decimal import Decimal
import re
import unicodedata


@dataclass(frozen=True)
class Calculation:
    expression: str
    explicit_app: bool
    expected: Decimal | None
    error: str = ""


_DIGITS = str.maketrans("零〇一二两三四五六七八九点", "001223456789.")
_UNITS = {"千": 1000, "百": 100, "十": 10}
_TERMS = {"加上": "+", "加": "+", "减去": "-", "减": "-", "乘以": "*", "乘": "*",
          "除以": "/", "×": "*", "÷": "/", "−": "-", "✕": "*", "x": "*"}
_APP = re.compile(r"(?:(?:打开|启动|用|使用|在|让|调用|通过)(?:一下)?(?:系统|自带的|windows)?)*"
                  r"(?:计算器|calculator)(?:里[面]?|中|上)?(?:[,。]?(?:并且|然后|并|帮忙|来|给我|帮我|再|用它))*[,。]?")
_VERB = re.compile(r"(?:(?:请|麻烦)(?:你)?)?(?:帮我|替我|给我|我想要?|我要)?")
_CALC = re.compile(r"(?:计算一下|算一下|算一算|算算|计算|算出|算下|算|求一下|求|多少是)[:,]?")
_NUMBER = r"(?:[0-9零〇一二两三四五六七八九十百千]+(?:[.点][0-9零〇一二两三四五六七八九]+)?)"
_EXPR = re.compile(_NUMBER + r"(?:[+*/-]" + _NUMBER + r")+")
_TAIL = re.compile(r"(?:等于多少|等于几|是多少|得多少|结果是多少|的结果|结果|等于|是几|=)?(?:呢|吧|啊)?$")


def _number(text):
    integer, _, decimal = text.translate(_DIGITS).partition(".")
    if not integer.isdigit():
        # Chinese positional units. Reject ambiguous colloquial omissions like 一百二.
        total, previous, pending = 0, 10000, ""
        for ch in integer:
            if ch.isdigit():
                pending += ch
                continue
            unit = _UNITS[ch]
            if unit >= previous or (not pending and (total or unit != 10)) or len(pending.lstrip("0")) > 1:
                raise ValueError
            total += int(pending or "1") * unit
            previous, pending = unit, ""
        if pending and (len(pending.lstrip("0")) > 1 or previous > 10 and not pending.startswith("0")):
            raise ValueError
        integer = str(total + int(pending or 0))
    if len(integer) + len(decimal) > 12:
        raise ValueError
    return str(int(integer)) + ("." + decimal if decimal else "")


def _expression(body, explicit):
    parts = re.split(r"([+*/-])", body)
    if len(parts) > 15 or len(body) > 64:
        return Calculation("", explicit, None, "calc_unsupported")
    try:
        parts[::2] = [_number(v) for v in parts[::2]]
    except ValueError:
        return Calculation("", explicit, None, "calc_unsupported")
    operators = parts[1::2]
    # Standard and scientific mode use different precedence for these expressions.
    if any(a in "+-" and b in "*/" for a, b in zip(operators, operators[1:])):
        return Calculation("", explicit, None, "calc_unsupported")
    value = Decimal(parts[0])
    for op, term in zip(operators, parts[2::2]):
        n = Decimal(term)
        if op == "/" and not n:
            return Calculation("", explicit, None, "calc_divide_zero")
        if op == "+":
            value += n
        elif op == "-":
            value -= n
        elif op == "*":
            value *= n
        else:
            value /= n
        if abs(value) >= 10**15:
            return Calculation("", explicit, None, "calc_unsupported")
    return Calculation("".join(parts), explicit, value)


def parse(text):
    if not text or len(text) > 180:
        return None
    raw = unicodedata.normalize("NFKC", text).strip(" ,.。!?！？").casefold()
    raw = re.sub(r"^(?:please |can you |could you )", "", raw)
    raw = re.sub(r"^(?:what is|calculate|compute)\s+", "算", raw)
    raw = re.sub(r"^(?:use|open) (?:the )?calculator (?:and |to )?(?:calculate |compute )?", "用计算器算", raw)
    raw = re.sub(r"\s+(plus|minus|times|divided by)\s+",
                 lambda m: {"plus": "+", "minus": "-", "times": "*", "divided by": "/"}[m[1]], raw)
    raw = _VERB.sub("", "".join(raw.split()), count=1)
    app = _APP.match(raw)
    if app:
        raw = _VERB.sub("", raw[app.end():].lstrip(","), count=1)
    raw = _TAIL.sub("", _CALC.sub("", raw, count=1)).strip(",:")
    for term, op in _TERMS.items():
        raw = raw.replace(term, op)
    if _EXPR.fullmatch(raw):
        return _expression(raw, app is not None)
    return None
