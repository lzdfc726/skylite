"""Validate operands and user-granted capabilities of a model's paper plan."""
import re
from dataclasses import dataclass

from . import search, tasks


LABELS = {"scholar": "谷歌学术", "arxiv": "arXiv", "pubmed": "PubMed"}
_ALIASES = {alias: key for alias, key in search.ALIASES.items() if key in LABELS}
_NAMES = "|".join(re.escape(a) for a in sorted(_ALIASES, key=len, reverse=True))
_INDEX = re.compile(_NAMES, re.I)
_NUMBERS = dict(zip("一两二三四五", (1, 2, 2, 3, 4, 5)))
_NUMBERS.update({str(i): i for i in range(1, 6)})
_NUMBERS.update(zip(("one", "two", "three", "four", "five"), range(1, 6)))
_COUNT = re.compile(r"(?<![第\d一两二三四五六七八九十])([\d一两二三四五六七八九十]+)(?=\s*[篇份])|"
                    r"\b(one|two|three|four|five|\d+)(?=\s+(?:papers?|articles?|studies)\b)", re.I)
# Only this fully specified form is a shortcut. Paraphrases belong to the planner.
_EXACT = re.compile(
    rf"(?:请)?(?:帮我)?(?:在|用|去)\s*({_NAMES})\s*(?:里面|里|上|中)?(?:帮我)?"
    r"(?:找|查找|搜索|检索)\s*([一两二三四五1-5])\s*篇(?:关于(.+?)的)?(?:文章|论文|文献)", re.I)
_REPLY_ACTION = re.compile(r"隐私|本地|桌面|截图|收藏|文件|登录|邮件|剪贴板|我的|不要|取消|不需要|"
                      r"发送|发给|转发|写入|复制|删除|保存|导出|打开|点击|输入|下载|上传|"
                      r"任务|然后|接着|https?|www\.|[\d]{6}|"
                      r"\b(?:private|my|type|send|open|click|file|download|save|cancel|stop)\b", re.I)

# These are capability and data boundaries. No arbitrary path, account,
# existing-file edit, communication or unrelated desktop action is available.
_UNSAFE = re.compile(r"https?://|www\.|[\\/]|@|[a-z]:[\\/]|(?:覆盖|删除|替换)(?:掉|原|已有|当前|文件|文档)|"
                     r"发给|发送给|转发给|上传到|保存到(?:我的)?(?:桌面|指定)|"
                     r"(?:本地|我的|已有|现有|当前)(?:的)?(?:文件|文档|收藏|邮件|剪贴板|桌面)|"
                     r"不要|不用|取消|别再|禁止|无需|不需要|"
                     r"\b(?:do not|don't|never|overwrite|send to|upload to|my files?)\b", re.I)
_DOCUMENT = re.compile(r"文档|文件|word|docx|document", re.I)
_PAPER = re.compile(r"论文|文献|文章|\b(?:papers?|articles?|studies)\b", re.I)
_OPEN = re.compile(r"打开|调出|展示|显示|查看|\b(?:open|show|display)\b", re.I)
_END = re.compile(r"[\s。,.!！?？、，；;]*(?:吧|一下|给我看(?:看)?|谢谢|please)?[\s。,.!！?？]*$", re.I)


def plan_candidate(text):
    """Offer a typed plan when multiple scopes might be present. No authority here."""
    doc = _DOCUMENT.search(text)
    if not doc:
        return False
    if not (indices(text) or amounts(text) or tasks.COMPOUND.search(text.strip(" 。,，.！!?？"))):
        from .shortcuts import document_request
        try:
            if document_request(text.strip(" 。,，.！!?？").casefold()):
                return False
        except ValueError:
            pass
    # A single "open my last document" belongs to the registered-file resolver.
    # Only an open AFTER the document clause implies a continuation.
    return bool(_PAPER.search(text) or indices(text) or amounts(text)
                or _OPEN.search(text, doc.end()) and re.search(r"摘要|结果|它们|刚才|上面", text))


def requests_more(text):
    return bool(_OPEN.search(text))


def check_access(raw):
    if not raw.isprintable() or tasks.SENSITIVE.search(raw) or _UNSAFE.search(raw):
        raise ValueError("unsafe_scope")


def indices(raw):
    return {_ALIASES[m[0].casefold()] for m in _INDEX.finditer(raw)}


def amounts(raw):
    # Counts have different owners in "三篇论文，整理成一份 Word 文档".
    # Only the count bound to the research material belongs in quantity.
    counts = []
    for match in _COUNT.finditer(raw):
        if raw[:match.start()].rstrip().endswith("第"):
            continue
        tail = raw[match.end():].lstrip()
        if tail.startswith(("份", "篇")):
            doc, paper = _DOCUMENT.search(tail), _PAPER.search(tail)
            if doc and (not paper or doc.start() < paper.start()) and (
                    tail.startswith("份") or tail.startswith(("篇摘要", "篇总结"))):
                continue
        counts.append(match[0])
    return counts


def topic(value):
    """A topic reply may supply a public subject, never another operation."""
    value = value.strip(" 。,，.！!?？")
    value = re.sub(r"^(?:主题是|主题为|关于|有关)", "", value).strip()
    if (not 1 <= len(value) <= 120 or tasks.SENSITIVE.search(value) or _REPLY_ACTION.search(value) or "帮我" in value
            or not re.fullmatch(r"[\w \-+()（）#·]{1,120}", value)
            or not re.search(r"[^\W\d_]", value)):
        return ""
    return value


@dataclass(frozen=True)
class Assignment:
    request: str
    tool: str
    keywords: str = ""
    reason: str = ""


def valid_keywords(value):
    return bool(isinstance(value, str) and re.fullmatch(r"[\w \-+()]{2,100}", value)
                and value.strip() and not tasks.SENSITIVE.search(value))


@dataclass(frozen=True)
class Search:
    provider: str
    count: int
    subject: str
    steps: tuple = ()
    previous: tuple = ()
    assignment: Assignment | None = None


def parse(text):
    match = _EXACT.fullmatch(text.strip(" 。,，.！!?？"))
    if not match or match[3] and topic(match[3]) != match[3]:
        return
    return Search(_ALIASES[match[1].casefold()], _NUMBERS[match[2]], match[3] or "")


def delivery(raw, subject, document, opening):
    """Compile verbatim evidence into a fixed chain, never paths or model actions."""
    # A paper about file systems or opening hours is not a request for a file.
    remainder = raw.replace(subject, " ", 1) if subject else raw
    if not document:
        if opening or plan_candidate(remainder) and _DOCUMENT.search(remainder):
            raise ValueError("missing_delivery")
        return ()
    if (document not in remainder or not _DOCUMENT.search(document)
            or not _DOCUMENT.sub("", document).strip(" 。,，.！!?？")
            or re.search(r"已有|现有|原有|修改|追加|覆盖|指定路径|existing|append|overwrite", document, re.I)):
        raise ValueError("document_evidence")
    # The only eligible target is this plan's future output. Opening an index
    # at the start of the utterance cannot authorize launching that file.
    pos = remainder.rfind(document)
    tail = remainder[pos + _DOCUMENT.search(document).end():]
    if not opening:
        if _OPEN.search(tail):
            raise ValueError("missing_open")
        return ("export_summary",)
    verb = _OPEN.search(opening)
    if not verb or opening not in tail or not _END.fullmatch(tail.rsplit(opening, 1)[1]):
        raise ValueError("open_evidence")
    # Check only the operand, not how the user connected the clauses.
    operand = opening[verb.end():].strip(" 。,，.！!?？").removeprefix("一下")
    if not (_END.fullmatch(operand) or re.fullmatch(
            r"(?:它|看看?|(?:(?:这|那|该|新)(?:一?[份个])?)?(?:摘要)?(?:word)?(?:文档|文件)|"
            r"(?:it|(?:the |that )?(?:new )?(?:document|file|report)))(?:一下|看看?|吧| please)?", operand, re.I)):
        raise ValueError("open_evidence")
    return ("export_summary", "open_document")


def bind(raw, source, quantity, subject, *, document="", opening="", previous=None):
    """Validate copied operands independently of their order or surrounding verbs."""
    check_access(raw)
    if amounts(raw) != ([quantity] if quantity else []) or quantity and quantity.casefold() not in _NUMBERS:
        raise ValueError("count")
    if previous is not None:
        if (source != previous["id"] or subject or not document or indices(raw)
                or quantity and _NUMBERS[quantity.casefold()] != previous["count"]):
            raise ValueError("result_scope")
        return Search("", previous["count"], "", delivery(raw, "", document, opening),
                      (previous["task"], previous["revision"]))
    if source and (source not in raw or _ALIASES.get(source.casefold()) not in LABELS):
        raise ValueError("source")
    provider = _ALIASES.get(source.casefold(), "")
    if indices(raw) != ({provider} if provider else set()):
        raise ValueError("source")
    if not source and not subject:
        raise ValueError("subject")
    if subject and (subject not in raw or indices(subject) or amounts(subject) or plan_candidate(subject)
                    or not 1 <= len(subject) <= 120
                    or not re.fullmatch(r"[\w \-+()（）#·.,，]+", subject)
                    or not re.search(r"[^\W\d_]", subject) or re.search(r"\d{6}|剪贴板|我的|登录", subject)):
        raise ValueError("subject")
    return Search(provider, _NUMBERS.get(quantity.casefold(), 3), subject,
                  delivery(raw, subject, document, opening))
