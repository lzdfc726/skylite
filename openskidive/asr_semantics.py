"""Translate complete, original transcripts into evidence for the pure ASR policy."""
import re
import unicodedata

from .asr_decision import Candidate
from . import dictation, tasks
from .desktop_actions import number_entry, field_key, window_intent, protected_control
from .apps import from_command, public_label
from .intent import Intent
from .intent_plan import Plan, _PREFIX, bind_pause
from .switching import SWITCH_TO, app_identity
from .routing import NAV, NEGATIVE, BLOCK, SEPARATOR, browser_label, label_key, phrase, pointer_intent, route
from .shortcuts import keyboard
from .tasks import COMPOUND, SENSITIVE
from .speech import COMMAND, FILLERS, PREFIX, STOP_WORDS, board_directions, normalize, web_units


PROTECTED = re.compile(
    r"保存|清空|关闭|退出|确定|同意|拒绝|确认|接受|允许|发布|上传|分享|安装|加入|"
    r"save|clear|close|quit|agree|accept|reject|allow|share|install|join|publish|upload|"
    r"approve|post|sign|log.?out|ok$|yes$|revert|reset|discard|remove|丢弃", re.I)
NO_TIEBREAK = re.compile(PROTECTED.pattern + r"|[\d零一二三四五六七八九十两]", re.I)
# In a sentence, match an English operation as a word. Substrings such as
# "sign" in "design" and "post" in "poster" do not identify actions.
OPERATION = re.compile(r"(?<![a-z])(?:" + PROTECTED.pattern + r")(?![a-z])", re.I)

WRITE_OR_REVISION = re.compile(
    r"创建|新建|撰写|写|修改|编辑|替换|粘贴|复制|剪切|插入|改成|改为|换成|更正|"
    r"说错|算了|等等|先别|还是|而是|或者|如果|之前|之后|接着|"
    r"(?:^|\bplease |\byou )edit\b|\b(?:create|write|change|replace|paste|copy|cut|actually|correction|"
    r"wait|rather|before|after|if|but)\b", re.I)
NUMERALS = re.compile(r"[\d零〇一二三四五六七八九十百千万两]+|"
                      r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten)\b")


LITERAL = re.compile(r"""["'“”‘’「」]|输入|键入|写入|听写|\b(?:type|insert|dictate)\b|^enter\s+\S""", re.I)
CONTINUATION = re.compile(
    r"之前|之后|再|并|接着|先|直到|如果|改成|改为|或者|同时|接下来|换成|"
    r"打开|关闭|搜索|复制|粘贴|检查|告诉|找到|帮我|点击|点一下|"
    r"\b(?:before|after|also|next|until|if|actually|but|instead|while|with|for|to|"
    r"open|close|search|copy|paste|click|type|press|scroll)\b", re.I)
NAMED_CLICK = re.compile(r"(?:(?:请)?(?:帮我)?(?:点击|点一下|点开|点)\s*|"
                         r"(?:(?:left[- ]|single[- ])?click(?: on)?\s+))(.+)", re.I)


def atomic_key(text):
    """Vote on one complete action only. Never split a transcript or return executable text."""
    if not text or len(text) > 80 or LITERAL.search(text) or SENSITIVE.search(text):
        return None
    # Live ASR sometimes inserts a boundary between individual Chinese words.
    # Keep English boundaries for the full-command checks below.
    raw = re.sub(r"(?<=[一-鿿]) +(?=[一-鿿])", "", normalize(text))
    if not raw or raw in PREFIX or veto(raw) or SEPARATOR.search(raw) or COMPOUND.search(raw):
        return None
    goal = phrase(raw)
    if (key := keyboard(goal)) and key[0] == "press_key":
        args = key[1]
        if args.get("count", 1) == 1:
            return "key", args["key"]
    if re.search(r"\bscroll\b|[滚滑]", goal):
        try:
            owner, action = route(goal, None, "", ())
        except ValueError:
            return None
        if owner == "local" and action and action.name == "scroll" and 1 <= action.args["steps"] <= 20:
            return "scroll", action.args["direction"], action.args["steps"]
    # pointer_intent accepts arbitrary prose as its target. Restrict its entire
    # operand before removing spaces or parentheses, including in mixed speech.
    named = NAMED_CLICK.fullmatch(raw)
    if not named or not re.fullmatch(
            r"[一-鿿]{1,10}|[a-z][a-z-]*(?: +[a-z][a-z-]*){0,3}(?: *\([a-z -]+\))?", named[1]):
        return None
    # In a named click, "Open Folder" is a single menu caption. Never
    # discard a verb or a continuation later in the operand.
    if CONTINUATION.search(named[1].removeprefix("open ")):
        return None
    action, label = pointer_intent(goal)
    if action == "click" and label:
        return "click", label_key(label)


def _search_key(value):
    """Compare plain search phrases only. Never change the query sent to the browser."""
    scoped = tasks.search.targeted(value)
    if not scoped and not tasks.SEARCH_WEB.fullmatch(value):
        return None
    try:
        action = tasks.shortcut(value)
    except ValueError:
        return None
    if not action or action[0] != "web_search":
        return None
    query = action[1]["query"]
    # Keep English word boundaries, quoted strings, operators, symbols and URLs.
    if (not re.fullmatch(r"[a-zA-Z0-9一-鿿 ]+", query) or CONTINUATION.search(query)
            or SENSITIVE.search(query) or re.search(r"\b(?:OR|NOT|AND)\b", query)):
        return None
    words = re.sub(r"(?<=[一-鿿]) +| +(?=[一-鿿])", "", query.strip())
    return "search", scoped[0] if scoped else "", " ".join(words.casefold().split())


def _browser_effect(text):
    """Compare complete local actions, including scope. Never execute this key."""
    if len(text) > 400:
        return None
    if (page := NAV.get(normalize(text))) and page in ("page_up", "page_down"):
        return "page_navigation", page
    if not (_PREFIX.match(text) or SWITCH_TO.match(text)):
        return None
    try:
        plan = Intent(text).parsed
        if not isinstance(plan, Plan):
            if len(plan) == 1 and SWITCH_TO.match(text):
                owner, proposal = route(plan[0], None, "", ())
                if owner == "local" and proposal and proposal.name == "switch_tab":
                    return "tab_navigation", (("switch_tab", proposal.args["target"]),)
            return None
        if len(plan.steps) < 2 or plan.web_goal or plan.research:
            return None
        actions = []
        for step in plan.steps:
            if step.action == "click":
                label = browser_label(step.goal, scoped=True)
                if not label:
                    return None
                actions.append(("click", label))
                continue
            if step.action not in ("open_application", "switch_tab", "open_site", "web_search"):
                return None
            owner, proposal = route(step.goal, None, "", ())
            if owner != "local" or not proposal or proposal.name != step.action:
                return None
            actions.append((step.action, tuple(sorted(proposal.args.items())), step.current_only))
        # Clicks and searches can agree on the entire plan, but never qualify
        # for the lower threshold used for a reversible tab switch.
        if (tuple(step.action for step in plan.steps) == ("open_application", "switch_tab")
                and proposal.args["target"].startswith("title:")):
            return "tab_navigation", tuple(actions)
        return "browser_plan", tuple(actions)
    except ValueError:
        return None


def signature(text):
    """A comparison key, never execution text. Preserve every unknown or literal operand."""
    if not veto(text) and (write := dictation.request(text)):
        return "dictate", write.source, write.text
    if key := atomic_key(text):
        return key
    value = unicodedata.normalize("NFC", text.strip())
    if not veto(value) and (entry := number_entry(value)) and entry.query:
        return "number", field_key(entry.query), entry.value
    if LITERAL.search(value):
        return "literal", value
    value = re.sub(r"(?<!\.)\.$", "", value.rstrip("。！？!?，,")).strip()
    if not veto(value) and not SENSITIVE.search(value) and (effect := _browser_effect(value)):
        return effect
    if not veto(value) and not SENSITIVE.search(value) and not SEPARATOR.search(value):
        if (window := window_intent(value)) and (identity := app_identity(window.query)):
            return "window", window.operation, identity
        if key := _search_key(value):
            return key
        if tasks.OPEN.fullmatch(value):
            try:
                app = from_command(value)
            except ValueError:
                pass
            else:
                if identity := app_identity(app):
                    return "open_application", identity
    return "raw", re.sub(r"(?<=[一-鿿]) +(?=[一-鿿])", "", value)


def safe_click(key):
    return (key[0] == "click" and not NO_TIEBREAK.search(key[1])
            and not protected_control(key[1]))


def confirmed_lane(candidates, text, *, for_intent=False):
    """Match replay to one original lane. Never turn replay text into a new command."""
    key = signature(text)
    if key in candidates:
        return candidates[key]
    if key[0] == "raw":
        # A spoken menu caption may gain an initial capital on replay. Keep
        # operands, punctuation and English word boundaries otherwise intact.
        matches = [lane for original, lane in candidates.items()
                   if original[0] == "raw" and original[1].lower() == key[1].lower()]
        if len(matches) == 1:
            return matches[0]
    if for_intent:
        # Use the same comparison on replay as in the initial ballot. A new
        # target, an extra clause or an ambiguous match cannot win.
        compare = _intent_evidence(normalize(text), key).get("comparison")
        if compare:
            matches = [lane for original, lane in candidates.items() if original[0] == "raw"
                       and _intent_evidence(normalize(original[1]), original).get("comparison") == compare]
            if len(matches) == 1:
                return matches[0]


def veto(text):
    text = text.casefold()
    return NEGATIVE.search(text) or BLOCK.search(text)


def units_for(text, *, board, web, final=False):
    if not veto(text):
        if board:
            return tuple(board_directions(text, counted=final))
        if web:
            units = web_units(text)
            if all(unit.startswith("scroll ") for unit in units):
                return tuple(units)
    return ()


_PAUSE = re.compile(r"(?<!\d)[,，。](?!\d)")
_COURTESY = re.compile(r"^(?:(?:请|麻烦)?(?:帮我|给我|替我)|请|麻烦|"
                       r"(?:(?:can|could|would) you )?(?:please )|(?:can|could|would) you )")
_BOUNDARY = re.compile(r"(?<=[一-鿿]) +| +(?=[一-鿿])")
_SEQUENCE = re.compile(r"[;；,，。]|然后|并且|接着|之后再|再(?=点|打开|移动|往|向|翻|切换)|"
                       r"\b(?:and|then)\b")


def _intent_evidence(text, key):
    """Build a lossy comparison only after isolating literals and checking risk.

    The returned text is never used as a transcript. Pauses between English
    words become boundaries, and a comma inside a number remains significant.
    """
    if text in FILLERS:
        return dict(guard="filler")
    if not 1 <= len(text) <= 400 or not text.isprintable():
        return dict(guard="invalid")
    if LITERAL.search(text) or re.search(r"[/\\@]", text):
        return dict(guard="literal")
    spaced = " ".join(_PAUSE.sub(" ", text).split())
    value = re.sub(r"(?<=[一-鿿]) +(?=[一-鿿])", "", spaced)
    if veto(value) or value in STOP_WORDS:
        return dict(guard="correction", veto=True)
    if value in PREFIX or text.endswith((" then", "然后", "接着")):
        return dict(guard="prefix")
    if SENSITIVE.search(value):
        return dict(guard="sensitive", sensitive=True)
    if key[0] == "raw" and (bound := bind_pause(text)) != text:
        # Only the existing single-action grammar can certify a pause.
        if parsed := atomic_key(bound):
            if parsed[0] == "click" and not safe_click(parsed):
                return dict(guard="bound_pause", comparison=parsed, pause=True)
    if protected_control(value) or OPERATION.search(value):
        return dict(guard="protected_operation")
    if WRITE_OR_REVISION.search(value):
        return dict(guard="write_or_revision")
    sequence = _SEQUENCE.search(value)
    bare = _COURTESY.sub("", value).strip().removesuffix(" please")
    if not bare or bare in PREFIX:
        return dict(guard="prefix")
    if veto(bare) or bare in STOP_WORDS:
        return dict(guard="correction", veto=True)
    # A local parser can prove equivalence across a structured and an
    # unstructured lane. Never infer equivalence by substring similarity.
    comparison = key
    if key[0] == "raw":
        parsed = signature(bare) if not sequence else ("raw", bare)
        if (safe_click(parsed) or parsed[0] in ("search", "open_application", "key", "scroll")):
            comparison = parsed
        else:
            comparison = ("raw", _BOUNDARY.sub("", bare))
    scoped = tasks.search.targeted(bare)
    counts = tuple(NUMERALS.findall(re.sub(r"(?<=[点查找看搜])一下", "", bare)))
    scope = counts, scoped[0] if scoped else "", tasks.history_cue(bare)
    return dict(intent_scope=scope, comparison=comparison, pause=text != spaced,
                guard="sequence" if sequence else "")


def short_silence(item):
    """Local endpoint thresholds only. Never convert a hypothesis into an action."""
    if (not item.normalized or item.veto or item.destination or item.sensitive or item.fragment
            or item.guard or item.units or item.coverage < 1 or item.pause):
        return 0
    if not item.final and _intent_evidence(item.normalized, item.key).get("guard"):
        return 0
    if item.kind in ("page_navigation", "scroll") or (item.kind == "raw" and item.normalized in (
            "pageup", "pagedown", "scrollup", "scrolldown", "nextpage", "previouspage")):
        return 200
    if item.kind == "click" and item.safe and len(item.key[1]) >= 2:
        return 240
    if item.kind == "tab_navigation" and len(item.key[1]) == 1:
        return 320
    if item.kind in ("open_application", "raw"):
        # A registered app name is complete. A free-form title can still grow.
        try:
            if public_label(from_command(item.normalized)) != "other":
                return 320
        except ValueError:
            pass
    return 0


def candidate(lane, family, text, key, *, final, long, coverage, history, board, web):
    normalized = normalize(text)
    units = units_for(text, board=board, web=web, final=final)
    safe = safe_click(key) or (key[0] == "search" and not NO_TIEBREAK.search(key[2]))
    # Only a short unparsed sound on the active game can lose to a voted
    # direction. A recognized instruction, correction or second step cannot.
    fragment = bool(board and key[0] == "raw" and not units
                    and re.fullmatch(r"[一-鿿]{1,3}|[a-z]{1,6}", normalized)
                    and not CONTINUATION.search(normalized) and not NO_TIEBREAK.search(normalized)
                    and not WRITE_OR_REVISION.search(normalized) and normalized not in PREFIX
                    and not any(word.startswith(normalized) for word in STOP_WORDS)
                    and not COMMAND.match(normalized) and not re.search(r"不|改|换|等|撤|错|然后", normalized)
                    and not protected_control(normalized) and not keyboard(normalized))
    group = ("stream", units) if units else key
    stability = history.count(group)/len(history) if history else .5
    evidence = dict(veto=bool(veto(text)), sensitive=bool(SENSITIVE.search(text)))
    if final and key[0] in ("raw", "click", "search", "open_application", "key", "scroll",
                             "tab_navigation", "page_navigation") and not units:
        evidence.update(_intent_evidence(normalized, key))
        if key[0] == "tab_navigation" and evidence.get("guard") == "sequence":
            # Both steps have already been checked by the shared command parser.
            evidence["guard"] = ""
    if not final and key[0] == "raw" and (prefix := _PREFIX.fullmatch(text)):
        if SWITCH_TO.fullmatch(prefix["body"].strip()):
            evidence["guard"] = "tab_prefix"
    destination = dictation.destination(text) or ""
    if final and key[0] == "raw" and not destination and evidence.get("pause"):
        destination = dictation.destination(_PAUSE.sub(" ", normalized)) or ""
    board_keys = ()
    if board and final and not units and len(normalized) <= 80 and not evidence["veto"]:
        command = keyboard(phrase(normalized))
        if command and command[0] == "press_key" and command[1]["key"] in ("left", "right", "up", "down"):
            count = command[1].get("count", 1)
            if 1 <= count <= 20:
                board_keys = (command[1]["key"],) * count
    if final and key[0] == "raw" and "报" in normalized:
        periods = set(re.findall(r"日报|周报|月报|季报|年报", normalized))
        if len(periods) == 1:
            from .drafts import request
            draft = request(text)
            if draft:
                evidence["operand"] = ("period", draft.in_document, draft.needs_source, next(iter(periods)))
    elif final and key[0] in ("number", "dictate") and key[2].isdecimal():
        evidence["operand"] = key
    return Candidate(lane, family, key, normalized, final=final, long=long,
                     coverage=coverage, stability=stability, safe=bool(safe),
                     fragment=fragment, destination=destination, units=units, board_keys=board_keys,
                     **evidence)


def choice_label(text):
    named = NAMED_CLICK.fullmatch(text.strip(" 。,，.！!?？"))
    label = named[1].strip() if named else ""
    if (not label or len(label) > 32 or not label.isprintable()
            or protected_control(label) or signature(text) != ("click", label_key(label))):
        return ""
    return label
