"""Translate user intent into request-scoped Windows capabilities. No native imports."""
from dataclasses import dataclass
import re
import unicodedata

from . import tasks
from .apps import BROWSER_NAMES, KNOWN_NAMES, normalize
from .switching import Window
from .tool_registry import WINDOW_OPS


@dataclass(frozen=True)
class Intent:
    operation: str
    query: str = ""
    value: str = ""

    @property
    def window(self):
        return self.operation in WINDOW_OPS


@dataclass(frozen=True)
class Target:
    window: Window
    label: str
    capabilities: tuple[str, ...]
    role: str = "window"
    identity: tuple = ()
    state: str = ""
    menu: tuple = ()  # Focused menu identity and geometry, kept local for revalidation.


@dataclass(frozen=True)
class Snapshot:
    """Only summary() crosses the model boundary. Target objects stay in the scheduler."""
    intent: Intent
    source: int
    serial: int
    targets: tuple[Target, ...]
    context: tuple = ()  # local semantic state, never part of summary()

    def options(self):
        prefix = "w" if self.intent.window else "e"
        for i, t in enumerate(self.targets):
            yield f"{prefix}{self.serial}_{i}", t

    def summary(self):
        return [dict(id=token, role=t.role, label=t.label, active=t.window.hwnd == self.source,
                     capabilities=t.capabilities, state=t.state) for token, t in self.options()]

    def arguments(self, token, op):
        if self.intent.window:
            return "window_control", dict(window_id=token, operation=op)
        args = dict(element_id=token)
        if op == "set_value":
            args["text"] = self.intent.value
        return op, args

    def local(self):
        if not self.targets:
            raise ValueError("window_missing" if self.intent.window else "label_not_found")
        if self.intent.operation in ("inspect", "match"):
            return None
        # A description is a selection problem even if only one window is visible.
        if self.intent.window and descriptive(self.intent.query):
            return None
        if len(self.targets) != 1:
            raise ValueError("ambiguous_window" if self.intent.window else "ambiguous_target")
        token, target = next(self.options())
        if self.intent.operation == "invoke_element" and target.capabilities:
            return self.arguments(token, target.capabilities[0])
        if self.intent.operation not in target.capabilities:
            raise ValueError("unsupported_control")
        return self.arguments(token, self.intent.operation)

    def bind(self, name, args):
        token = args.get("window_id" if self.intent.window else "element_id")
        target = dict(self.options()).get(token)
        if not target:
            raise ValueError("target_changed")
        op = args.get("operation") if self.intent.window else name
        if (op not in target.capabilities or (name, args) != self.arguments(token, op)
                or (self.intent.operation not in (op, "inspect", "match") and not (
                    self.intent.operation == "invoke_element" and op == target.capabilities[0]))
                or (self.intent.operation in ("inspect", "match") and op in ("set_value", "toggle_element"))):
            raise ValueError("action_mismatch")
        if sum((t.label, t.role) == (target.label, target.role) for t in self.targets) != 1:
            raise ValueError("ambiguous_window" if self.intent.window else "ambiguous_target")
        return target


OPS = {"关闭": "close", "关掉": "close", "关上": "close", "退出": "close",
       "最小化": "minimize", "最大化": "maximize", "还原": "restore", "恢复": "restore"}
_OP = "|".join(OPS)
_CURRENT = {"当前", "这个", "窗口", "当前窗口", "这个窗口", "当前应用", "当前程序", "前台窗口", "window",
            "这个软件", "这个应用", "这个程序", "当前软件", "活动窗口",
            "currentwindow", "activewindow", "thiswindow", "thecurrentwindow", "thisapp"}
_EXCLUDE = re.compile(r"标签页|选项卡|网页|页面|弹窗|对话框|所有|全部|一起|多个|并且|同时|"
                      r"然后|如果|怎么|如何|为什么|能否|是否|在哪|不要|不能|别|不想|先不|"
                      r"\b(?:tabs?|popup|dialog|all|both|if|what|how|why|don't|not|never|and)\b", re.I)
_RISK = re.compile(
    r"关闭|退出|关掉|不保存|不储存|放弃|丢弃|覆盖|删除|卸载|清空|确定|确认|同意|允许|"
    r"保存|安装|运行|执行|重启|关机|登录|注销|付款|购买|提交|授权|发送|密码|转账|"
    r"\b(?:close|exit|quit|discard|don't save|delete|remove|clear all|yes|ok|confirm|accept|"
    r"allow|save|install|run|execute|shutdown|restart|sign in|log in|pay|buy|submit|send|authorize)\b", re.I)


def protected_control(label):
    return bool(_RISK.search(label) or tasks.SENSITIVE.search(label))


def safe_label(label):
    return bool(label and len(label) <= 80 and label.isprintable()
                and not protected_control(label)
                and not re.search(r"[/\\@]|https?:|[0-9]{7}", label, re.I))


def descriptive(query):
    return bool(re.search(r"用来|用作|刚才|那个|能.{1,14}的|用.{1,14}的|写.{1,12}的|"
                          r"usedfor|wherei|theone|appfor", query, re.I))


def window_intent(text, catalog=None):
    """Match complete requests, never infer an app from a coordinate or a negative sentence."""
    raw = unicodedata.normalize("NFKC", tasks.EXPLICIT.sub("", text)).casefold().strip(" 。.,!！")
    if _EXCLUDE.search(raw) or tasks.SENSITIVE.search(raw) or re.search(r"[;?？]", raw):
        return None
    s = re.sub(r"^(?:(?:请|麻烦)(?:你)?)?(?:帮我|给我|我想要?|我要)?", "", normalize(raw))
    s = re.sub(r"(?:一下|一下吧|吧|呀|啊)$", "", s)
    if s in ("最小化", "最大化"):
        return Intent(OPS[s])
    if re.fullmatch(r"(?:把|将).+关(?:了)?", s):
        s = re.sub(r"关(?:了)?$", "关掉", s)
    target = op = ""
    corner = re.fullmatch(
        rf"(?:点击|点一下|点开|点|按下|按)?(?:在)?(.*?)的?[,，]?(?:窗口的?)?右上角[,，]?的?"
        rf"(?:点击|点一下|点|按下)?(?:那个)?({_OP}|[x×✕✖叉]|叉号|叉叉|小叉|小叉叉)(?:按钮|键|图标)?", s)
    if corner:
        target, op = corner[1], OPS.get(corner[2], "close")
    elif m := re.fullmatch(rf"(?:点击|点一下|点|按下)(?:({_OP})(?:一下)?(.+?)|"
                           rf"(.+?)的?({_OP})(?:按钮|键|图标)?)", s):
        # A request to click Close alone might refer to a tab, dialog or document.
        # Only promote a fully named application to a window operation.
        op = OPS[m[1] or m[4]]
        target = re.sub(r"的?窗口$", "", m[2] or m[3])
        if (target not in KNOWN_NAMES and target not in BROWSER_NAMES
                and not (catalog and catalog.contains(target))):
            return None
    elif m := re.fullmatch(rf"(?:把|将|让)?(.+?)的?(?:给我|给)?({_OP})(?:掉)?", s):
        target, op = m[1], OPS[m[2]]
        if target.startswith(("点击", "点", "按", "输入", "搜索", "打开")):
            return None
    elif m := re.fullmatch(rf"({_OP})(?:一下)?(.+)", s):
        op, target = OPS[m[1]], m[2]
    elif m := re.fullmatch(r"(?:把|将)?(.+?)(?:移动到|移到|放到|移至|放在|靠)(?:屏幕)?(左|右)(?:半边|边|侧|半屏)?", s):
        target, op = m[1], "left" if m[2] == "左" else "right"
    elif m := re.fullmatch(r"(?:please )?(close|minimi[sz]e|maximi[sz]e|restore) (?:the )?(.+)", raw):
        op, target = m[1].replace("ise", "ize"), m[2]
    elif m := re.fullmatch(r"(?:click|press) (?:the )?(?:top[ -]right )?(?:x|close)(?: button)? "
                           r"(?:in|of|on) (?:the )?(?:top[ -]right(?: corner)? of )?(.+)", raw):
        op, target = "close", m[1]
    elif m := re.fullmatch(r"(?:move|snap) (?:the )?(.+?) to (?:the )?(left|right)(?: side)?", raw):
        target, op = m[1], m[2]
    else:
        return None
    target = normalize(target).strip("，,")
    target = re.sub(r"^(?:刚(?:才)?打开的|现在的|正在使用的)", "", target)
    if target in _CURRENT or (corner and not target):
        return Intent(op)
    target = re.sub(r"(?:的?窗口|window)$", "", target)
    if (not target or len(target) > 64 or not re.fullmatch(r"[\w().+一-龥-]+", target)
            or re.search(r"窗口|点击|按钮|启动|打开|搜索|输入|文件|文档|不|并|选择|菜单|设置|开关|"
                         r"关掉|关闭|右上角|最小化|最大化|关机|保存", target)):
        return None
    return Intent(op, target)


def window_sequence(text):
    """Split only independently explicit operations, never infer a bulk close."""
    parts = re.split(r"[,，、]?(?:和|以及|还有|并且)|\s+and\s+", text, flags=re.I)
    if 2 <= len(parts) <= 5 and all(window_intent(p) and window_intent(p).query for p in parts):
        return [p.strip() for p in parts]


_VERBS = {"点击": "invoke_element", "点一下": "invoke_element", "点": "invoke_element",
          "选择": "select_element", "选中": "select_element", "展开": "expand_element",
          "收起": "collapse_element", "折叠": "collapse_element", "切换开关": "toggle_element",
          "click": "invoke_element", "select": "select_element", "expand": "expand_element",
          "collapse": "collapse_element", "toggle": "toggle_element"}


_NUMBER_LABEL = (r"(?:[\u4e00-\u9fff]{1,10}(?:号码|编号|号)|"
                 r"[a-z]+(?: [a-z]+){0,2} (?:id|number))")
_DIGIT_MAP = str.maketrans("零〇一幺二两三四五六七八九", "0011223456789")


_FIELD_PROMPT = re.compile(r"^(?:请(?:您)?输入|请填写|(?:please )?(?:enter|type) (?:the )?)", re.I)


def field_key(label):
    """Compare a field name with a placeholder, without using substring matches."""
    return normalize(_FIELD_PROMPT.sub("", label.strip()).rstrip("：:"))


def number_label(label):
    return bool(re.fullmatch(_NUMBER_LABEL, _FIELD_PROMPT.sub("", label.strip()).rstrip("：:"), re.I))


def spoken_digits(value):
    """Translate a validated sequence of individual digits without int conversion."""
    return value.translate(_DIGIT_MAP)


def number_entry(text):
    """Parse one complete dictated identifier. Preserve leading zeros and never submit it."""
    raw = unicodedata.normalize("NFKC", text).strip(" 。.!！")
    if not raw or tasks.SENSITIVE.search(raw) or _EXCLUDE.search(raw):
        return None
    raw = re.sub(r"^(?:please\s+|请(?:帮我|给我)?|帮我|给我)", "", raw, flags=re.I).strip()
    raw = re.sub(r"(?<=[一-鿿])\s+(?=[一-鿿])", "", raw)
    digit = r"[0-9零〇一幺二两三四五六七八九]"
    digits = rf"({digit}(?:[ -]?{digit}){{0,23}})"
    sep = r"\s*(?:是|为|[:，,])?\s*"
    for expr in (rf"(?:输入|填入|填写)\s*({_NUMBER_LABEL})(?:输入框)?{sep}{digits}",
                 rf"(?:在|往|向)({_NUMBER_LABEL})(?:输入框|文本框|字段|框)?(?:中|里面|里)?(?:输入|填入|填写){sep}{digits}",
                 rf"(?:enter|type|fill in) (?:the )?({_NUMBER_LABEL}){sep}{digits}"):
        if match := re.fullmatch(expr, raw, re.I):
            if safe_label(match[1]) and not re.search(r"再|然后|接着|并|点击|不|别|或者", match[1]):
                return Intent("set_value", match[1], spoken_digits(re.sub("[ -]", "", match[2])))
    if match := re.fullmatch(rf"(?:输入|填入|type |enter )\s*{digits}", raw, re.I):
        # An unqualified number requires a focused, named number field in UIA.
        return Intent("set_value", "", spoken_digits(re.sub("[ -]", "", match[1])))


def element_intent(text):
    text = tasks.EXPLICIT.sub("", text).strip(" 。.!！")
    if tasks.SENSITIVE.search(text) or _EXCLUDE.search(text):
        return None
    if entry := number_entry(text):
        return entry
    text = re.sub(r"^please\s+|^请(?:帮我|给我)?|^(?:帮我|给我)", "", text, flags=re.I)
    edit = re.fullmatch(r"(?:在|往|向)(.+?)(?:输入框|文本框|字段)(?:中|里)?输入\s*(.+)|"
                        r"type (.+?) into (?:the )?(.+?) (?:field|box)", text, re.I)
    if edit:
        label, value = (edit[1], edit[2]) if edit[1] else (edit[4], edit[3])
        if safe_label(label) and not tasks.COMPOUND.search(value):
            return Intent("set_value", label.strip(), value.strip())
        return None
    match = re.fullmatch(r"(点击|点一下|点|选择|选中|展开|收起|折叠|切换开关|"
                         r"(?:click|select|expand|collapse|toggle)\s+)(?:on |the )?(.+)", text, re.I)
    if match:
        label = re.sub(r"(?:按钮|菜单项?|选项| button| menu(?: item)?)$", "", match[2], flags=re.I).strip()
        if (safe_label(label) and not tasks.COMPOUND.search(label)
                and label not in ("这里", "这儿", "这个", "这个区域", "刚才圈起来的地方",
                                  "刚才圈的地方", "here", "there", "this", "thisone", "thisspot", "thisarea")):
            return Intent(_VERBS[match[1].strip().casefold()], label)
    return None


def outcome_request(text):
    """Prefer a requested application state over treating it as a website or window title."""
    goal = tasks.EXPLICIT.sub("", text).strip(" 。.!！")
    if (not goal or tasks.SENSITIVE.search(goal) or tasks.TYPE.fullmatch(goal)
            or tasks.SEARCH_WEB.fullmatch(goal) or tasks.search.targeted(goal)
            or re.search(r"如何|怎么|为什么|不要|别|禁止|请问|假如|如果|[?？]", goal)):
        return False
    return bool(re.fullmatch(
        r"(?:(?:(?:请|麻烦)?(?:帮我|给我|我想要?|我要|我希望)(?:在当前应用里?)?)"
        r"|(?:请|麻烦)?(?:切换到|切到|切换成|改为|改成|换成|换到|用|使用|进入|显示|查看|看看|打开|启用|调成|设为|变成))"
        r"[^,，。;；]{0,40}(?:模式|视图|面板|工具栏|侧边栏|选项卡设置|偏好设置|历史记录|界面|布局|主题)"
        r"(?:吧|一下)?|(?:show|view|use|switch to|change to|enable) (?:the )?.{0,55}"
        r"(?:mode|panel|view|history|settings|sidebar|layout|theme)", goal, re.I))


def inspect_goal(goal, query):
    """A read-only lookup can serve a goal without a click verb. Action guards still apply."""
    text = tasks.EXPLICIT.sub("", goal).strip()
    if (not text or re.search(r"怎么|如何|为什么|在哪[里儿]?|告诉我|解释|举例|假如|如果|不要|别|"
                              r"^(?:how|why|what|where|explain|tell me)\b", text, re.I)
            or tasks.SENSITIVE.search(text) or window_intent(text)
            or (query and not safe_label(query))):
        raise ValueError("action_mismatch")
    return Intent("inspect", query)
