"""Parse explicit desktop commands before the model or application-name fallback."""
import re
import unicodedata
from pathlib import Path


DIRECTIONS = {"左": "left", "右": "right", "上": "up", "下": "down"}
KEYS = {"enter": "enter", "return": "enter", "回车": "enter", "回车键": "enter",
        "tab": "tab", "tab键": "tab", "制表键": "tab", "空格": "space", "空格键": "space",
        "space": "space", "spacebar": "space", "shift+tab": "shift+tab",
        "select all": "ctrl+a", "全选": "ctrl+a", "copy": "ctrl+c", "复制": "ctrl+c",
        "copy selection": "ctrl+c", "复制选中内容": "ctrl+c", "paste": "ctrl+v", "粘贴": "ctrl+v",
        "save": "ctrl+s", "保存": "ctrl+s", "保存文档": "ctrl+s", "save document": "ctrl+s"}
HISTORY_KEYS = {"back": "alt+left", "forward": "alt+right"}
BROWSER_KEYS = {"ctrl+l", *HISTORY_KEYS.values()}
KEY_NAMES = set(KEYS.values()) | set(DIRECTIONS.values()) | BROWSER_KEYS | {"ctrl+f"}
NUM = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
       "十": 10, "once": 1, "twice": 2, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
ORDINAL = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth")


def simplified(value):
    return "".join(c for c in unicodedata.normalize("NFKC", value).casefold() if c.isalnum())


def _history_step(text):
    text = re.sub(r"^(?:我想要?|我要|麻烦|请)?(?:你)?(?:帮我|给我)?(?:再)?", "", text.strip())
    text = re.sub(r"(?:吧|呀|啊|一下吧)$", "", text)
    zh = (r"(?:(?:在|让)?浏览器(?:里|中|的)?)?(?:点击|点一下|点|按一下|按下|按)?"
          r"(?:浏览器的?)?(?:往|向)?")
    suffix = r"(?:一下|一次|一步|一个?(?:页|页面|网页|界面)|按钮|键)?"
    if (re.fullmatch(zh + r"(?:后退|回退|退回|返回|回去)" + suffix, text)
            or re.fullmatch(zh + r"(?:返回到?|退回到?|回退到?|回到|回|后退到|切回到?)"
                            r"(?:上(?:一|个|一个)?(?:页|网页|页面|界面|步)|(?:之前|刚才)的?(?:页面|网页|那一?页))", text)
            or re.fullmatch(r"(?:(?:go|navigate) )?(?:browser )?back(?: one page| to (?:the )?previous page)?"
                            r"(?: in (?:the )?browser)?|alt(?:\s*\+\s*| )left", text)):
        return "back"
    if (re.fullmatch(zh + r"前进" + suffix, text)
            or re.fullmatch(zh + r"前进到下一(?:页|个页面|个网页)", text)
            or re.fullmatch(r"(?:(?:go|navigate) )?(?:browser )?forward(?: one page)?"
                            r"(?: in (?:the )?browser)?|alt(?:\s*\+\s*| )right", text)):
        return "forward"


def history_direction(text):
    """A single request can contain a repeated word or clause after a speech pause."""
    text = re.sub(r"^(后退|前进|返回)\1{1,2}$", r"\1", text)
    parts = re.split(r"[,，。！？!?]+", text)
    if len(parts) == 1:
        return _history_step(text)
    if len(parts) <= 3:
        first = _history_step(parts[0])
        if first and all(_history_step(p) == first for p in parts[1:]):
            return first


def keyboard(text):
    text = re.sub(r"^(?:请)?(?:帮我|给我)?(?:再)?(?:用键盘)?", "", text)
    key = re.sub(r"^(?:(?:press|hit|tap)(?: the)? |按(?:下|一下)?(?:键盘(?:上)?的?)?)", "", text)
    key = re.sub(r"^(?:control|ctrl|控制键)(?:\s*(?:\+|plus|加)\s*| )", "ctrl+", key)
    key = re.sub(r"(?<=shift)(?:\s*(?:\+|plus|加)\s*| )", "+", key)
    key = re.sub(r"^(ctrl|shift)(?=tab|[acsvfl]$)", r"\1+", key)
    key = re.sub(r" key$", "", key)
    if direction := history_direction(key):
        return "browser_history", {"direction": direction}
    if key in ("ctrl+tab", "ctrl+shift+tab"):
        return "switch_tab", {"target": "next" if key == "ctrl+tab" else "previous"}
    match = re.fullmatch(r"(?:arrow ?)?(left|right|up|down)(?: ?arrow)?"
                         r"(?: key)?(?: (once|twice|\d+|one|two|three|four|five)(?: times)?)?", key)
    if not match:
        match = re.fullmatch(r"(?:朝|向|往)?([左右上下])(?:方向键|箭头键?|键|方向|移动?)?"
                             r"(?:([一两二三四五六七八九十]|\d+)(?:次|下|步))?", key)
    if match:
        direction = DIRECTIONS.get(match[1], match[1])
        count = match[2] or "1"
        return "press_key", {"key": direction, "count": int(count) if count.isdecimal() else NUM[count]}
    if key in KEYS or key in KEY_NAMES:
        return "press_key", {"key": KEYS.get(key, key)}


def tab_request(text):
    text = re.sub(r"^(?:请)?(?:帮我|给我|我想|我要)?(?:把浏览器)?", "", text)
    prefix = r"(?:(?:switch|go|change|move|jump)(?: over| back)? to (?:the )?|(?:open|select) (?:the )?)?"
    zh = r"(?:(?:切换?|切回|跳转|转|换)(?:到|至)?|打开|选择)?(?:浏览器的?)?"
    suffix = r"(?:个|张)?(?:浏览器)?(?:标签页?|选项卡|tab)"
    if text in ("切换标签页", "切换一下标签页", "switch tabs", "switch tab"):
        return "next"
    m = (re.fullmatch(prefix+r"(next|previous|last|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|\d+(?:st|nd|rd|th)?)(?: browser)? tab", text)
         or re.fullmatch(prefix+r"tab (?:number )?(\d+|one|two|three|four|five)", text)
         or re.fullmatch(zh+r"(下|上|后|前|最后|最末|第[一二三四五六七八九十]|第\d+)(?:一|1)?"+suffix, text))
    if m:
        word = m[1].removeprefix("第")
        if word in ("next", "下", "后"):
            return "next"
        if word in ("previous", "上", "前"):
            return "previous"
        if word in ("last", "最后", "最末"):
            return "last"
        if word in ORDINAL:
            return str(ORDINAL.index(word)+1)
        return str(NUM.get(word, re.sub(r"(st|nd|rd|th)$", "", word)))
    m = (re.fullmatch(prefix+r"(.{1,80}?) (?:browser )?tab", text)
         or re.fullmatch(r"(?:switch|go) to (?:the )?tab (?:named |called |for )?(.{1,80})", text)
         or re.fullmatch(zh+r"(.{1,80}?)的?"+suffix, text))
    if m and simplified(m[1]):
        return "title:"+simplified(m[1])


def document_request(text):
    from .dictation import request
    if request(text):
        return None
    zh = r"(?:请)?(?:帮我|给我)?(?:打开|调出|切换到)"
    en = r"(?:open|show|switch to) (?:(?:the|my|a) )?"
    m = (re.fullmatch(zh+r"(?:(刚才|刚刚|最新|上次|最近|当前|这个|这份|选中)(生成|保存|选择|创建)?的?)?(?:word)?(?:文档|文件|笔记)", text)
         or re.fullmatch(en+r"(?:(last|latest|most recent|current|this|selected|saved|generated) )?(?:word )?(?:document|file|note)", text))
    if m:
        modifier = m[2] if m.lastindex == 2 else None
        # An explicit picker selection cannot be satisfied by an unrelated
        # export. Retain the distinction even when no file is selected.
        if modifier == "选择" or m[1] in ("选中", "selected"):
            reference = "selected"
        elif m[1] in ("当前", "current"):
            reference = "current"
        elif m[1] in ("这个", "这份", "this"):
            reference = "this"
        else:
            reference = ""
        if reference:
            return {"query": "", "latest": False, "prefer_latest": False, "reference": reference}
        recent = (modifier in ("生成", "创建", "保存") or
                  m[1] in ("latest", "most recent", "generated", "saved", "最新", "最近"))
        return {"query": "", "latest": True, "prefer_latest": recent}
    m = (re.fullmatch(zh+r"(?:word)?(?:文档|文件)(?:叫做|叫|名为)?(.{1,100})", text)
         or re.fullmatch(zh+r"(.{1,100}?)(?:这个|的)?(?:word文档|文档|文件|\.docx)", text)
         or re.fullmatch(en+r"(?:word )?(?:document|file)(?: named| called)? (.{1,100})", text)
         or re.fullmatch(en+r"(.{1,100}?)(?:\.docx| (?:word )?(?:document|file))", text))
    if m:
        name = m[1].removesuffix(".docx").strip(" \"'“”")
        if not simplified(name) or re.search(r'[\\/:*?"<>|]|\.\.', name):
            raise ValueError("invalid_document")
        return {"query": simplified(name), "latest": False, "prefer_latest": False}


def direct(text):
    key = keyboard(text)
    if key:
        return key
    tab = tab_request(text)
    if tab:
        return "switch_tab", {"target": tab}
    doc = document_request(text)
    if doc:
        return "open_document", doc


def resolve_document(args, selected, notes, folders):
    """Resolve names only among local .docx entries. A spoken string is never a path."""
    root = Path(notes)
    selected = Path(selected) if selected else None

    def valid(path):
        return (path.suffix.lower() == ".docx" and not path.name.startswith("~$")
                and not path.is_symlink() and path.is_file())

    def entries(directory):
        try:
            return [p for p in directory.iterdir() if valid(p)]
        except OSError:
            return []

    query = args["query"]
    if selected and not args["prefer_latest"] and (not query or simplified(selected.stem) == query):
        if not valid(selected):
            raise ValueError("document_missing")
        return selected.resolve()
    if not query:
        if not args["latest"]:
            raise ValueError("choose_document")
        recent = [p for p in entries(root) if re.fullmatch(r"Note-\d{8}-\d{6}-[a-f0-9]{6}", p.stem)]
        if not recent:
            raise ValueError("choose_document")
        return max(recent, key=lambda p: p.stat().st_mtime_ns).resolve()
    dirs = {root, *map(Path, folders)}
    if selected:
        dirs.add(selected.parent)
    matches = {path.resolve() for d in dirs for path in entries(d) if simplified(path.stem) == query}
    if not matches:
        raise ValueError("document_missing")
    if len(matches) != 1:
        raise ValueError("ambiguous_document")
    return matches.pop()


def tab_index(names, selected, target):
    if not names or selected not in range(len(names)):
        raise ValueError("tab_unavailable")
    if target in ("next", "previous"):
        if len(names) == 1:
            raise ValueError("only_tab")
        return (selected + (1 if target == "next" else -1)) % len(names)
    if target == "last":
        return len(names)-1
    if target.isdecimal() and 1 <= int(target) <= len(names):
        return int(target)-1
    if target.startswith("title:") and target[6:]:
        query = target[6:]
        labels = list(map(simplified, names))
        hits = [i for i, label in enumerate(labels) if query == label]
        hits = hits or [i for i, label in enumerate(labels) if query in label]
        if len(hits) > 1:
            raise ValueError("ambiguous_tab")
        if hits:
            return hits[0]
    raise ValueError("tab_missing")
