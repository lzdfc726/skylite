"""Pure command matching. Only the scheduler can admit an action to the executor."""
from dataclasses import dataclass
import re
import unicodedata

from .apps import BROWSER_NAMES, KNOWN_NAMES, from_command, normalize
from .control import validate
from .pointing import changed
from .shortcuts import direct, keyboard
from .intent_plan import Plan, bind_pause, browser_plan
from .intent import Intent
from . import switching, tasks, desktop_actions, calculation, drafts, dictation


@dataclass(frozen=True)
class Proposal:
    name: str
    args: dict
    more: bool = False


@dataclass(frozen=True)
class Target:
    label: str
    x: int
    y: int


@dataclass(frozen=True)
class AnchoredTarget(Target):
    anchor: tuple[int, int]


class AmbiguousTarget(ValueError):
    def __init__(self, candidates):
        super().__init__("ambiguous_target")
        self.candidates = tuple(candidates)


STOP = {"停", "停止", "停下", "停一下", "取消", "别动", "stop", "cancel"}
BLOCK = re.compile(r"不要|不用|(?<![识分])别|禁止|取消|不对|不是|先不|无需|停止|撤销|算了|"
                   r"发送|付款|支付|购买|删除|提交|授权|转账|确认订单|"
                   r"don't|donot|cancel|delete|purchase|submit|send|pay")
SEPARATOR = re.compile(r"[，,。；;]?(?:然后再|然后|接着|之后再|再(?=点|打开|移动|往|向|翻|切换))"
                       r"|[,.]?\s*\b(?:and\s+)?then\b[,\s]*")
NEGATIVE = re.compile(r"\b(?:dont|never|not|no|stop|except|instead|unless|avoid|undo|ignore|"
                      r"authorize|buy|remove|confirm|transfer|erase|or)\b|n['’]t\b")
NAV = {"翻到首页": "home", "回到顶部": "home", "到底部": "end",
       "上一页": "page_up", "下一页": "page_down", "向上翻页": "page_up", "向下翻页": "page_down",
       "page up": "page_up", "previous page": "page_up", "page down": "page_down",
       "next page": "page_down", "go to the top": "home", "scroll to the top": "home",
       "go to the bottom": "end", "scroll to the bottom": "end",
       "scroll to bottom": "end", "scroll to top": "home", "滚动到底部": "end",
       "滚到底": "end", "滚到顶部": "home", "滚动到顶部": "home", "向上翻一页": "page_up",
       "向下翻一页": "page_down", "往下翻一页": "page_down", "往上翻一页": "page_up"}
SEARCH = re.compile(r"(?:scroll(?: (?:up|down))? until .{1,100}|(?:请)?(?:帮我)?(?:往|向)?"
                    r"(?:上|下)?(?:滚动|滚|滑动)(?:直到|到(?!(?:底|顶部|底部)$)|找)(?:看到|找到)?.{1,80})")
PLAY = re.compile(r"(?:(?:start playing|play|keep playing|continue playing|help me play|play the game)"
                  r" (?P<en>2,?048|20 48|twenty forty[- ]eight|two zero four eight)(?: for me)?|"
                  r"(?:请)?(?:帮我|给我)?(?:开始|继续|自动)?玩(?:一下|一局)?(?:游戏)?"
                  r"(?P<zh>2,?048|二零四八|二〇四八|两千零四十八)(?:游戏)?)")
NUMBERS = {n: i for i, n in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split())}
NUMBERS.update(once=1, twice=2, a=1)
GREETINGS = {"hello", "hi", "hey", "can you hear me", "hello can you hear me",
             "hello, can you hear me", "你好", "能听到我说话吗", "能听见我说话吗", "你能听到我说话吗"}


def clean(text):
    return normalize(text).strip("。，,.！!")


def label_key(text):
    """Keep the qualifier in 'Accept (Oral)' distinct from 'Accept (Poster)'."""
    return re.sub(r"\(([a-z][a-z -]*)\)", r"\1", clean(text))


def phrase(text):
    # Keep English word boundaries for both model prompts and intent checks.
    text = text.strip(" 。,，.！!?？")
    if not re.match("[a-z]", text):
        return clean(text)
    text = re.sub(r"^(?:(?:can|could|would) you )?(?:please[, ]+)?", "", text)
    text = re.sub(r"[, ]+please$", "", text).strip()
    return {"pageup": "page up", "pagedown": "page down",
            "scrollup": "scroll up", "scrolldown": "scroll down"}.get(text, text)


def commands(text):
    result = parse_commands(text)
    return result.goals if isinstance(result, Plan) else result


def parse_commands(text):
    parsed = Intent(text).parsed
    return parsed if isinstance(parsed, Plan) else list(parsed)


def _parse(intent):
    text_original, raw = intent.text, intent.raw
    text = raw.casefold()
    whole = phrase(text)
    if whole in STOP:
        return ["停止"]
    if text.strip(" 。,，.！!?？") in GREETINGS:
        raise ValueError("voice_check")
    if not text or len(text) > 400 or BLOCK.search(clean(text)) or NEGATIVE.search(text) or re.search(
            r"[识分][\s，,。.!！?？、;；:：]+别", text):
        raise ValueError("ambiguous_or_blocked")
    if intent.write:
        return [text_original]
    if tasks.EXPLICIT.match(raw) or intent.draft:
        return [raw]
    if intent.calculation:
        return [raw]
    if plan := browser_plan(raw, PLAY):
        return plan
    if sequence := desktop_actions.window_sequence(raw):
        return sequence
    # In a complete shortcut such as 再往回退一步, 再 belongs to the command.
    if keyboard(whole):
        return [whole]
    # Short successive directional commands may share one speech segment.
    directions = clean(text)
    if re.fullmatch(r"[向往][上下左右](?:[、,。；;.]?[向往][上下左右]){1,4}", directions):
        return re.findall(r"[向往][上下左右]", directions)
    # Keep case and word boundaries in literal data. Preserve compound goals for vision.
    parts = []
    for piece in re.split(SEPARATOR.pattern, raw, flags=re.I):
        if not (tasks.TYPE.fullmatch(piece.strip()) or tasks.SEARCH_WEB.fullmatch(piece.strip())):
            piece = bind_pause(piece.strip(" 。,，.！!?？、;；:：…"))
        part = phrase(piece.casefold())
        original = re.sub(r"^(?:(?:can|could|would) you )?(?:please[, ]+)?", "",
                          piece.strip(" 。,，.！!?？"), flags=re.I)
        if (tasks.TYPE.fullmatch(original) or tasks.SEARCH_WEB.fullmatch(original)
                or ("输入" in original and desktop_actions.element_intent(original))
                or tasks.search.targeted(original)
                or (tasks.OPEN.fullmatch(original) and "." in original and not direct(part))):
            part = original
        parts.append(part)
    if not all(parts) or len(parts) > 5 or any(
            p in STOP or re.search(r"\band\s+(?:click|move|open|scroll|switch|launch)\b", p, re.I)
            for p in parts):
        raise ValueError("ambiguous_or_blocked")
    return parts


MARK_LABELS = frozenset({
    "这里", "这儿", "这个", "这个区域", "刚才圈起来的地方", "刚才圈的地方",
    "here", "there", "this", "thisone", "thisspot", "thisarea", "thisbutton",
})


def pointer_intent(text):
    """The router, model prompt and final click gate share the same grammar."""
    match = re.fullmatch(r"(?:请)?(?:帮我)?(点击|点一下|点开|点|(?:把鼠标)?移动?到|指向)(.+)", text)
    if match:
        return ("click" if match[1].startswith("点") else "move"), match[2]
    match = re.fullmatch(r"((?:left[- ]|single[- ])?click(?: on)?|"
                         r"move(?: (?:the |my )?(?:mouse|pointer|cursor))?(?: to| over)?|"
                         r"point (?:at|to)|hover over) (.+)", text)
    if match:
        return ("click" if "click" in match[1] else "move"), clean(match[2])
    return None, ""


def references_pointer(text):
    """Distinguish a spoken location from a passive dwell during speech.

    Only the existing exact labels below authorize direct mark actions. A
    wider spatial description can supply context, never a click by itself.
    """
    text = phrase(text.casefold())
    verb, label = pointer_intent(text)
    if verb and (label in MARK_LABELS or re.fullmatch(
            r"(?:这|那)(?:个|块|一块|片)?(?:按钮|图标|链接|位置|地方|区域|里|儿)|"
            r"(?:this|that)(?:icon|link|button|area|spot|one|location)?", label)):
        return True
    if tasks.TYPE.fullmatch(text) or tasks.SEARCH_WEB.fullmatch(text):
        return False
    return bool(re.search(
        r"这里|这儿|那里|那儿|(?:鼠标(?:指针)?|光标|指针)(?:现在|当前|正?在|刚才)?"
        r"(?:所?指|所在|悬?停|旁|附近|下|位置|处|这里|那里)|"
        r"我(?:正?在|刚才|现在)?所?指[着向的]|"
        r"\b(?:here|over there|where (?:(?:i am|i'm) pointing|(?:my|the) (?:mouse|cursor|pointer) is)|"
        r"(?:under|near|beside|at) (?:the |my )?(?:mouse|pointer|cursor))\b", text))


def personal_label(text):
    """A named destination in the current page, such as 'show my messages'."""
    text = phrase(text.casefold())
    match = re.fullmatch(
        r"(?:(?:请)?(?:帮我|给我|我想要?|我要)?(?:看看|看一下|看下|查看一下|查看|进入|打开)我的"
        r"|(?:show(?: me)?|view|check|open|take me to|let me see) my )(.{1,64})", text)
    if not match:
        return None
    label = clean(match[1])
    if (re.fullmatch(r"[\w-]{1,48}", label) and not tasks.SENSITIVE.search(label)
            and not tasks.COMPOUND.search(match[1]) and not BLOCK.search(label)):
        return label


def needs_visual_context(text):
    """Choose the observed model path only. This never authorizes an input."""
    return bool(pointer_intent(text)[0] or personal_label(text) or references_pointer(text)
                or re.search(r"点开|点击|点一下|鼠标|光标|当前页|当前窗口|"
                             r"\b(?:click|hover|cursor|on this page|in this window)\b", text, re.I))


def browser_label(text, *, scoped=False):
    """A literal named link or button, never a sentence or a positional hint."""
    if label := personal_label(text):
        return label
    action, label = pointer_intent(text)
    if action != "click":
        return None
    if text.isascii():
        match = re.fullmatch(r"(?:(?:left[- ]|single[- ])?click)(?: on)? (?:the )?"
                             r"(.+?)(?: (?:link|button|tab))?", text)
        if not match:
            return None
        label = match[1]
        if label in {"blue", "red", "green", "purple", "orange", "black", "yellow", "white",
                     "first", "second", "third", "last", "left", "right", "top", "bottom",
                     "upper", "lower", "this", "that", "it", "there", "here"}:
            return None
    else:
        label = re.sub(r"(?:这个)?(?:链接|按钮|标签页)$", "", label)
    if (scoped and re.fullmatch(r"[一-鿿]{2,16}", label) and desktop_actions.safe_label(label)
            and not re.search(r"这个|那个|这里|那里|第|上面|下面|左边|右边|刚才|然后|切换|打开|输入|点击|搜索", label)):
        return label
    if re.fullmatch(r"(?:[a-z][. ]+){1,11}[a-z]", label):
        label = clean(label.replace(".", ""))
    # A dotted browser label is a control name, not permission to load a URL.
    host = label.replace(r"\.", ".")
    if len(host) <= 253 and tasks.HOST.fullmatch(host):
        return host
    if re.fullmatch(r"[a-z][a-z0-9-]{1,39}(?: *\([a-z -]{2,30}\))?", label):
        return label_key(label)
    if (re.fullmatch(r"[a-z][a-z0-9-]*(?: [a-z][a-z0-9-]*){1,3}", label)
            and not re.search(r"\b(?:first|second|last|next|previous|upper|lower|left|right|blue|red|"
                              r"green|top|bottom|this|that|my|a|an|the|of|in|to|on|and|then)\b", label)):
        return label_key(label)


def targets(items):
    if not isinstance(items, list) or len(items) > 40:
        raise ValueError("invalid_candidates")
    result = []
    for item in items:
        if not isinstance(item, dict) or set(item) - {"anchor"} != {"label", "x", "y"}:
            raise ValueError("invalid_candidates")
        label = item["label"]
        if not isinstance(label, str) or not 1 <= len(label) <= 64:
            raise ValueError("invalid_candidates")
        point = validate("move", {"x": item["x"], "y": item["y"]})
        if clean(label) and not BLOCK.search(clean(label)):
            if "anchor" in item:
                anchor = item["anchor"]
                if (not isinstance(anchor, tuple) or len(anchor) != 2 or
                        not all(type(v) is int and 0 <= v < 1000 for v in anchor)):
                    raise ValueError("invalid_candidates")
                result.append(AnchoredTarget(clean(label), **point.args, anchor=anchor))
            else:
                result.append(Target(clean(label), **point.args))
    return tuple(result)


def native_request(text, device, window):
    """Resolve the action before treating a location phrase as a pixel target."""
    if not hasattr(device, "desktop_snapshot"):
        return None
    intent = desktop_actions.window_intent(text, getattr(getattr(device, "apps", None), "catalog", None))
    if intent:
        return intent
    pointer, label = pointer_intent(text)
    if (pointer == "click" and not device.is_web_window(window)
            and desktop_actions.protected_control(label)):
        raise ValueError("unsafe_target")
    element = desktop_actions.element_intent(text)
    if (not element and not device.is_web_window(window)
            and (entry := tasks.TYPE.fullmatch(text)) and desktop_actions.number_label(entry[1])):
        raise ValueError("number_missing")
    if element and not device.is_web_window(window) and not direct(text):
        if element.operation == "set_value":
            tasks.literal(element.value)
        return element


def route(text, mark, turn_id, candidates, *, catalog=None):
    """Match complete commands, never substrings or a bare label."""
    if text in STOP:
        return "local", Proposal("stop", {})
    if tasks.EXPLICIT.match(text):
        return "model", None
    shortcut = direct(text)
    if shortcut:
        return "local", Proposal(*shortcut)
    if PLAY.fullmatch(text):
        return "model", None
    if action := tasks.shortcut(text):
        return "local", Proposal(*action)
    text = re.sub(r"^(?:请)?(?:帮我)?(?:把)?(?:这个)?(?:页面|网页|屏幕)?(?=往|向|上滚|下滚|滚动|滚到|滑动)", "", text)
    if text in NAV:
        return "local", Proposal("navigate", {"key": NAV[text]})
    if text in {"scroll", "scroll the page", "scroll a bit", "滚动", "滚动一下", "滑动", "滚一下", "滚动页面"}:
        return "local", Proposal("scroll", {"direction": "down", "steps": 3})
    english = re.fullmatch(r"scroll(?: (?:the |this )?page)? (up|down)(?: (?:the )?page)?"
                           r"(?: (?:a (?:little|bit)|a little bit|(?:by )?([a-z]+|\d+)"
                           r"(?: (?:steps?|notches?|lines?|times?|clicks?))?))?", text)
    if english:
        number = english[2] or "one"
        count = int(number) if number.isdecimal() else NUMBERS.get(number)
        if count is not None:
            if not 1 <= count <= 20:
                raise ValueError("invalid_arguments")
            return "local", Proposal("scroll", {"direction": english[1], "steps": count})
    scroll = re.fullmatch(r"(?:往|向)?(上|下)(?:滚动|滚|滑动|滑)(?:一下|一点儿?|一些|一点点|"
                          r"(一|两|二|三|四|五|六|七|八|九|十|二十|[0-9]{1,2})(?:格|下|次))?", text)
    if scroll:
        n = scroll[2] or "一"
        numerals = dict(一=1, 两=2, 二=2, 三=3, 四=4, 五=5, 六=6, 七=7, 八=8, 九=9, 十=10, 二十=20)
        count = int(n) if n.isdecimal() else numerals[n]
        return "local", Proposal("scroll", {"direction": "up" if scroll[1] == "上" else "down",
                                           "steps": count})
    try:
        app = from_command(text)
    except ValueError:
        pass
    else:
        if app in KNOWN_NAMES or (catalog and catalog.contains(app)):
            return "local", Proposal("open_application", {"name": app})
        if app in BROWSER_NAMES:
            return "local", Proposal("open_application", {"name": "browser"})

    if spec := switching.request(text):
        return "local", Proposal("switch_target", spec)

    name, label = pointer_intent(text)
    if name:
        if label in MARK_LABELS:
            if not mark or ("圈" in label and mark.kind != "circle"):
                raise ValueError("unknown_mark")
            tool = "click_mark" if name == "click" else "move_to_mark"
            return "local", Proposal(tool, {"mark_id": turn_id})
        hits = [t for t in candidates if t.label == label]
        if len(hits) > 1:
            raise AmbiguousTarget(hits)
        if hits:
            return "precomputed", Proposal(name, {"x": hits[0].x, "y": hits[0].y})
    return "model", None


def same_patch(original, current, args):
    """A stable scene can still contain a changed, tiny control."""
    w, h = original.pixels.size
    if current.pixels.size != (w, h) or original.window != current.window:
        return False
    x, y = int(args["x"] * w / 1000), int(args["y"] * h / 1000)
    box = (x-18, y-18, x+18, y+18)
    return not changed(original.pixels.crop(box), current.pixels.crop(box), 24, 25)
