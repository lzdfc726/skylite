"""Keep a spoken Word destination and its literal body in one request."""
from dataclasses import dataclass
import re
import unicodedata

from . import tasks


@dataclass(frozen=True)
class Write:
    source: str
    text: str


_ZH = re.compile(
    r"(?:请|麻烦)?(?:帮我|给我|替我)?(?P<verb>打开|新建|创建|在|往|向)"
    r"(?:一个|一份)?(?P<which>当前|选中|选择|这个|这份|空白|新|最新|最近)?(?:的)?"
    r"(?:(?:word|wps)(?:文档|文件)?|文档)(?:里面|里|中)?"
    r"[,，。.;；]?(?:并且|然后再|然后|接着|之后再|再|并)?[,，。;；]?"
    r"(?:在(?:里面|里边|其中|文档中|文档里))?", re.I)
_EN = re.compile(
    r"(?:please )?(?P<verb>open|create|start|in) (?:a |the |my )?"
    r"(?:(?P<which>new|blank|selected|current|latest) )?"
    r"(?:(?:word|wps)(?: document)?|document)"
    r"(?:[,.;]? (?:and then|then|and))?[,.;]?", re.I)
_VERB = re.compile(r"输\s*入|写\s*入|键\s*入|(?:type|enter|insert)\b", re.I)
_MORE = re.compile(r"然后|接着|之后再|(?:并且?|再)(?:打开|输入|写入|保存|点击|复制|关闭)|"
                   r"改成|改为|算了|不对|不是|或者|[，,。;；]\s*(?:打开|点击|保存|退出|关闭|输入)|"
                   r"\b(?:then|instead|actually|and (?:save|open|type|close|click))\b", re.I)
_QUOTES = {"“": "”", "‘": "’", '"': '"', "'": "'", "「": "」"}


def _source(prefix):
    head = prefix.strip(" \t，,。.!！")
    match = _ZH.fullmatch("".join(head.split())) or _EN.fullmatch(" ".join(head.split()))
    if not match:
        return None
    verb, which = match["verb"].casefold(), (match["which"] or "").casefold()
    if which in ("最新", "最近", "latest"):
        return "latest"
    if which in ("空白", "新", "new", "blank") or verb in ("新建", "创建", "create", "start"):
        return "new"
    if which or verb in ("在", "往", "向", "in"):
        return "selected"
    return "auto"


def destination(text):
    """A bare destination can be a short lane's unfinished transcription."""
    return _source(text) if len(text) <= 100 else None


def request(text, *, strict=False):
    if len(text) > 400:
        return None
    for verb in _VERB.finditer(text):
        source = _source(text[:verb.start()])
        if not source:
            continue
        body = text[verb.end():].lstrip(" \t:：,，").rstrip()
        literal = body.rstrip(" 。.！!")
        quoted = literal[:1] in _QUOTES
        if quoted and len(literal) >= 2 and literal.endswith(_QUOTES[literal[0]]):
            body = literal[1:-1]
        elif quoted or _MORE.search(body):
            if strict:
                raise ValueError("ambiguous_or_blocked")
            return None
        else:
            # Only a complete unquoted sequence of digits is numeric. Never
            # fold punctuation, spaces or case in arbitrary dictated strings.
            from .desktop_actions import spoken_digits
            digits = spoken_digits(unicodedata.normalize("NFKC", literal))
            if re.fullmatch(r"[0-9](?:[ 、,]*[0-9])+", digits) or re.fullmatch("[0-9]", literal):
                body = re.sub("[ 、,]", "", digits)
        if not literal or not body.strip() or not body.isprintable() or len(body) > 160 or tasks.SENSITIVE.search(text):
            if strict:
                raise ValueError("incomplete" if not literal or not body.strip() else "ambiguous_or_blocked")
            return None
        return Write(source, body)
    return None
