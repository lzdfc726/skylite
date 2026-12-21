"""Bind complete browser instructions to the same actions used by the scheduler.

No network, desktop or model access. The scheduler resolves each goal independently
on the new foreground frame after the previous action's receipt.
"""
from dataclasses import dataclass
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .workflow import Brief

from . import switching, tasks
from .apps import BROWSER_NAMES, BROWSERS, PROFILES, from_command, normalize
from .shortcuts import keyboard, simplified, tab_request


@dataclass(frozen=True)
class Step:
    action: str
    goal: str
    current_only: bool = False


@dataclass(frozen=True)
class Plan:
    steps: tuple[Step, ...]
    web_goal: str = ""
    research: "Brief | None" = None

    @property
    def goals(self):
        return [s.goal for s in self.steps]

    def expected(self, index):
        # A visual goal may take several observations after the fixed steps.
        return self.steps[min(index, len(self.steps)-1)].action


# Aliases come from the app catalog and site registry. Never infer a domain
# from a noun, from screen text or from a partial match in a longer sentence.
_BROWSERS = {}
for _aliases in PROFILES.values():
    _names = {normalize(a) for a in _aliases}
    for _name in BROWSERS:
        if _name in _names:
            _BROWSERS.update(dict.fromkeys(_names, _name))
_NAMES = sorted(BROWSER_NAMES | _BROWSERS.keys(), key=len, reverse=True)
_NAME = "(?:" + "|".join(r"\s*".join(map(re.escape, name)) for name in _NAMES) + ")"
_PAUSE = r"[\s.。,，、;；:：!！]"
_END = " 。,，.！!、;；:：…"
_PREFIX = re.compile(
    rf"(?:(?:请)?(?:帮我|给我|替我)?(?:打开|启动|用|使用|在){_PAUSE}*"
    rf"|(?:(?:can|could|would) you )?(?:please[, ]+)?(?:open|launch|use|in){_PAUSE}+(?:the )?)"
    rf"(?P<browser>{_NAME})(?:里|中)?"
    rf"{_PAUSE}*(?:(?:然后再|然后|接着|并且|并|再|去|来|帮我|(?:and then|and|to|then)\b){_PAUSE}*)?"
    r"(?P<body>.+)", re.I)
_FOLLOW = re.compile(
    rf"{_PAUSE}*(?:然后|接着|并|再|\b(?:and then|then|and)\b){_PAUSE}*"
    rf"|[。,，;；.]+ *(?=点击|点一下|点开|按|click\b|press\b)", re.I)
_BIND = re.compile(
    r"((?:请)?(?:帮我|给我)?(?:点击|点一下|点开|打开|进入|访问|玩(?:一下|一局)?|按下|按)"
    r"|(?:click on|click|play|open|visit|press|go to))"
    r"\s*[.。,，、;；:：!！]+\s*(.+)", re.I)
_SIMPLE = re.compile(r"[\w -]{1,60}")
_CLICK = re.compile(r"(?:点击|点一下|点开|click (?:on )?)\s*(?:[\w -]{1,48}|(?:[a-z][. ]+){2,11}[a-z])", re.I)


def _site(value):
    key = normalize(value).replace("2,048", "2048")
    return key if key in tasks.SITES else None


def browser_prefix(text):
    """Only a standalone browser launch can supply a split command's context."""
    try:
        prefix = text.strip(_END)
        name = from_command(prefix)
    except ValueError:
        return ""
    return prefix if name in _NAMES else ""


def bind_pause(text):
    """Repair ASR punctuation only at a known verb/argument boundary.

    Never remove punctuation inside the argument, split arbitrary sentences,
    or rewrite a URL, a number, a search query or text to be entered.
    """
    m = _BIND.fullmatch(text)
    if not m:
        return text
    verb, arg = m.groups()
    if verb.casefold().endswith(("打开", "进入", "访问", "open", "visit", "go to")):
        if not _site(arg) and normalize(arg) not in _NAMES:
            return text
    return verb + (" " if verb.isascii() else "") + arg


def inquiry(text):
    """Unscoped natural language searches. The provider chooses the end state,
    never the query, search engine, browser or a made-up site."""
    raw = text.strip(_END)
    if tasks.search.targeted(raw) or tasks.SENSITIVE.search(raw):
        return "", ()
    prefix = ()
    if match := _PREFIX.fullmatch(raw):
        app = _BROWSERS.get(normalize(match["browser"]))
        prefix = (Step("open_application", "打开" + app),) if app else ()
        raw = match["body"].strip()
    terms = tasks.lookup_terms(raw)
    if not terms or not terms.isprintable() or len(terms) > 160:
        return "", ()
    return terms, prefix


def _after_navigation(text):
    text = bind_pause(text)
    goal = text.casefold() if text.isascii() else normalize(text)
    if _CLICK.fullmatch(goal) and re.fullmatch(
            r"(?:点击|点一下|点开|click (?:on )?)[a-z][a-z0-9. -]{1,48}", goal):
        return Step("click", goal)
    key = keyboard(goal)
    if key and key[0] == "press_key" and key[1]["key"] in ("left", "right", "up", "down"):
        return Step("press_key", goal)


# Only split a complete, explicitly browser-scoped command. In particular,
# never scan arbitrary dictation, page text or an app name for action words.
_JOIN = (r"[\s,，。;；、]*(?:(?:然后再|然后|接着|并且|并|再|"
         r"(?<![a-z0-9])(?:and then|then|and)\b)[\s,，。;；、]*)?")
_CLICK_START = r"(?:点击(?!率|量|次数)|点一下|点开|(?<![a-z0-9])click\b)"
_SEARCH_START = r"(?:搜索|搜一下|搜一搜|(?<![a-z0-9])search\b)"
_TAB_NEXT = re.compile(_JOIN + rf"(?={_SEARCH_START}|{_CLICK_START})", re.I)
_SEARCH_NEXT = re.compile(_JOIN + rf"(?={_CLICK_START})", re.I)
_CORRECTION = re.compile(r"改成|改为|或者|\b(?:instead|actually)\b", re.I)


def _named_click(text):
    # Use the same literal-label gate as the executor. Never infer coordinates.
    from .routing import browser_label
    from .desktop_actions import safe_label
    text = bind_pause(text)
    goal = text.casefold() if text.isascii() else normalize(text)
    label = browser_label(goal, scoped=True)
    if not label or not safe_label(label) or tasks.COMPOUND.search(text) or _CORRECTION.search(text):
        raise ValueError("ambiguous_or_blocked")
    return Step("click", goal)


def _search_pause(text):
    # A pause immediately after the verb belongs to the command, not the query.
    text = re.sub(r"^(搜索(?:一下)?|搜一下|搜一搜)(?:[。，,、]+ *|[.]+ +)(?=\w)", r"\1", text)
    return re.sub(r"^(search(?: the web)?(?: for)?)[.,。]+ +(?=\w)", r"\1 ", text, flags=re.I)


def _search_steps(text):
    match = tasks.SEARCH_WEB.fullmatch(text)
    if not match or tasks.search.targeted(text):
        return ()
    query = match[1].strip()
    if quoted := tasks.QUOTED_QUERY.match(query):
        if quoted.end() == len(query):
            return (Step("web_search", text),)
        boundary = _SEARCH_NEXT.match(query, quoted.end())
        if not boundary:
            raise ValueError("ambiguous_or_blocked")
    else:
        if query.startswith(('"', '“', '「')):
            raise ValueError("ambiguous_or_blocked")
        boundary = _SEARCH_NEXT.search(query)
        if not boundary:
            return ()
        # Keep natural language such as "how to click" and "如何点击" literal.
        # With no separator, require a Latin identifier followed by a Chinese verb.
        if not boundary[0].strip() and (
                query[boundary.end()].isascii() or not re.fullmatch(
                    r"[A-Za-z0-9][A-Za-z0-9_.+ -]{0,59}", query[:boundary.start()])):
            return ()
    terms = query[:boundary.start()].strip()
    goal = text[:match.start(1)] + terms
    if not terms or not tasks.shortcut(goal) or (not quoted and _CORRECTION.search(terms)):
        raise ValueError("ambiguous_or_blocked")
    return (Step("web_search", goal), _named_click(query[boundary.end():]))


def _tab_steps(text, *, pinned=False, explicit_only=False):
    verb = switching.SWITCH_TO.match(text)
    if not verb:
        return ()
    rest = text[verb.end():].lstrip(_END)
    boundary = _TAB_NEXT.search(rest, 1)
    target = (rest[:boundary.start()] if boundary else rest).strip(_END)
    if explicit_only and (not boundary or not tab_request(text[:verb.end()].casefold() + target.casefold())):
        return ()
    target = re.sub(r"^(?:标签页|选项卡)(?:叫做|名为)?\s*", "", target)
    if (not simplified(target) or len(target) > 80 or tasks.COMPOUND.search(target)
            or _CORRECTION.search(target) or target.casefold() in ("标签", "tab")
            or re.search(r"窗口|接着|打开|输入|切换|切回|滚动|\b(?:window|switch)\b", target, re.I)):
        raise ValueError("ambiguous_or_blocked")
    goal = ("switch to " if verb[0].isascii() else "切换到") + target.casefold()
    if not tab_request(goal):
        # Force tab-only lookup even if an application or a window has the same name.
        goal = "切换到" + target.casefold() + "的标签页"
        if tab_request(goal) != "title:" + simplified(target):
            raise ValueError("ambiguous_or_blocked")
    step = Step("switch_tab", goal, current_only=pinned)
    if not boundary:
        return (step,)
    tail = rest[boundary.end():]
    if re.match(_CLICK_START, tail, re.I):
        return (step, _named_click(tail))
    tail = _search_pause(tail)
    if more := _search_steps(tail):
        return (step, *more)
    search = tasks.shortcut(tail)
    if not search or search[0] != "web_search":
        raise ValueError("ambiguous_or_blocked")
    return (step, Step("web_search", tail))


def _web_goal(text, steps):
    pair = tasks.site_task(text)
    if pair:
        site, goal = pair
        if more := _search_steps(goal):
            return Plan((*steps, Step("open_site", "打开" + site), *more))
        if tasks.SEARCH_WEB.fullmatch(goal) and not tasks.COMPOUND.search(goal):
            return Plan((*steps, Step("open_site", "打开" + site), Step("web_search", goal)))
        # A specific control still goes through the native label resolver.
        follow = _after_navigation(goal)
        if follow:
            return Plan((*steps, Step("open_site", "打开" + site), follow))
        if tasks.SENSITIVE.search(goal):
            raise ValueError("ambiguous_or_blocked")
        return Plan((*steps, Step("open_site", "打开" + site),
                     Step("execute_goal", goal)), "on_site")
    terms = tasks.lookup_terms(text)
    # Keep ordinary keyword searches fast. A relation or an explicit lookup
    # describes an outcome, so a results page alone isn't the stopping point.
    if terms and (re.search(r".+的.+|['’]s\b|\b(?:of|about|for|by)\b", terms, re.I)
                  or re.match(r"^(?:(?:请)?(?:帮我|给我)?)?(?:查|look up )", text, re.I)):
        return Plan((*steps, Step("execute_goal", text)), "lookup")


def browser_plan(raw, play):
    """Called after the shared negation, stop and unsafe-command checks."""
    text = raw.strip(_END)
    match = _PREFIX.fullmatch(text)
    if not match:
        # Without a launch, require the speaker to identify a tab explicitly.
        # An unqualified switch can still refer to any desktop window.
        if actions := _tab_steps(text, explicit_only=True):
            if text.endswith(("?", "？")) or tasks.SENSITIVE.search(text):
                raise ValueError("ambiguous_or_blocked")
            return Plan(actions)
        return _web_goal(text, ())
    app = _BROWSERS.get(normalize(match["browser"]))
    body = match["body"].strip()
    if not body:
        return None
    if body.endswith(("?", "？")) or tasks.SENSITIVE.search(text):
        raise ValueError("ambiguous_or_blocked")
    # Open-site and search already launch the current/default browser. Pin a
    # named browser first so a different foreground browser cannot win.
    steps = [Step("open_application", "打开" + app)] if app else []
    body = _search_pause(bind_pause(body))
    actions = _tab_steps(body, pinned=bool(app))
    if re.match(_CLICK_START, body, re.I):
        actions = (_named_click(body),)
    if actions:
        launch = ("open " + (app or "browser") if text[:match.start("browser")].isascii()
                  else "打开" + (app or "浏览器"))
        return Plan((Step("open_application", launch), *actions))
    if actions := _search_steps(body):
        return Plan((*steps, *actions))
    if plan := _web_goal(body, steps):
        return plan
    goal = body.casefold() if body.isascii() else normalize(body)
    game = play.fullmatch(goal)
    if game:
        key = _site(game["en"] or game["zh"])
        if not key:
            return None
        steps.extend((Step("open_site", "打开" + key), Step("execute_goal", goal)))
        return Plan(tuple(steps))
    parts = _FOLLOW.split(body, maxsplit=1)
    target = tasks.OPEN.fullmatch(bind_pause(parts[0]))
    if target:
        site = _site(target[1])
        if site:
            steps.append(Step("open_site", "打开" + site))
            if len(parts) == 2:
                follow = _after_navigation(parts[1])
                if not follow:
                    return None  # Keep the entire goal for the existing task resolver.
                steps.append(follow)
            return Plan(tuple(steps))
        if len(parts) == 1 and _SIMPLE.fullmatch(target[1]):
            raise ValueError("ambiguous_or_blocked")
    # Keep query spelling and case. More complex search goals and site-specific
    # searches retain the existing search planner's scope and semantics.
    query = tasks.SEARCH_WEB.fullmatch(body)
    if (query and _SIMPLE.fullmatch(query[1]) and not tasks.COMPOUND.search(query[1])
            and not tasks.search.targeted(body)):
        steps.append(Step("web_search", body))
        return Plan(tuple(steps))
    if re.fullmatch(r"(?:玩|play )[\w .,，。-]+", body, re.I):
        raise ValueError("ambiguous_or_blocked")
    return None
