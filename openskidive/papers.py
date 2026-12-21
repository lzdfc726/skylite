"""Intent and selection rules for public proceedings. Only navigate by real document links."""
import asyncio
from dataclasses import dataclass
from datetime import date
from pathlib import Path
import re
import unicodedata
from urllib.parse import parse_qs, urlsplit

from . import drafts, notes, reading, dictation, workflow
from .metrics import clock


VENUES = {"acl": "aclweb.org/ACL", "cvpr": "thecvf.com/CVPR", "iclr": "ICLR.cc",
          "icml": "ICML.cc", "neurips": "NeurIPS.cc", "colm": "colmweb.org/COLM",
          "aaai": "AAAI.org", "tmlr": "TMLR", "accv": "afcv.org/ACCV"}
CHALLENGE_WAIT = 30


def _terms(text):
    """Gemini may omit spaces at Chinese/English boundaries, e.g. 把Abstract复制."""
    text = unicodedata.normalize("NFKC", text).casefold()
    if re.search("[一-鿿]", text):
        text = re.sub(r"(?a:\babstract\b)", "摘要", text)
    return text


def copies_abstract(text):
    text = _terms(text)
    return bool(re.search(r"复制|保存|写入|放到|拷贝|粘贴|贴到|(?a:\b(?:save|copy|write|put|append|paste)\b)", text)
                and re.search(r"摘要|(?a:\babstract\b)", text)
                and re.search(r"文档|(?a:\b(?:word|wps|document|docx)\b)", text))


@dataclass(frozen=True)
class Request:
    venue: str = ""
    year: str = ""
    paper: bool = False
    copy: bool = False
    explain: bool = False
    chinese: bool = False
    current: bool = False
    any_acl: bool = False
    report: bool = False
    openreview: bool = False


# Only hold complete, ordered clauses. An unrelated command must never inherit
# a document write or turn a pending analysis into a standalone Save shortcut.
_ACL_CLAUSES = (
    ("site", re.compile(r"(?:请)?(?:帮我|给我)?(?:打开|进入|访问|在|去)(?:网站)?openreview(?:网站|上面?|里)?")),
    ("paper", re.compile(r"(?:帮我|给我)?(?:随便|随机)?(?:找到?|点开|打开|选[择取]?|点击)"
                         r"(?:其中的?)?(?:第?[一1]篇)?(?:20\d\d年?)?acl(?:20\d\d年?)?(?:的)?(?:第?[一1]篇)?论文")),
    ("copy", re.compile(r"(?:把|将)?(?:这篇论文的?|它的?)?(?:复制|拷贝)?(?:论文的?)?摘要"
                        r"(?:复制|拷贝|写入|放)?(?:到|进|至)(?:word文档|word|文档)(?:里面?|中)?")),
    ("analysis", re.compile(r"(?:在(?:论文)?摘要(?:下面?|下方|之后|后面?))?(?:用)?(?:中文)?"
                            r"(?:写|写上|写出|撰写|加上)(?:一段)?(?:中文)?(?:研究)?贡献(?:分析|总结)?")),
    ("bold", re.compile(r"(?:把|将)?(?:其中的?|里面的?)?(?:创新点|创新之处)(?:加粗|设为粗体)")),
    ("saved", re.compile(r"保存(?:这个|该)?(?:word)?(?:文档)?")),
)


def openreview_stage(text):
    if "open" not in text.casefold():
        return None
    rest = re.sub(r"[\s.,。!！、]", "", _terms(text))
    for stage, pattern in _ACL_CLAUSES:
        rest = re.sub(r"^(?:然后再?|接着|之后|再|最后|并且|并)", "", rest)
        match = pattern.match(rest)
        if not match:
            return None
        rest = rest[match.end():]
        if not rest:
            return stage


def openreview_task(text):
    report = openreview_report(text)
    if report:
        return report
    stage = openreview_stage(text)
    if stage not in ("paper", "copy"):
        return None
    compact = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).casefold())
    years = re.findall(r"20\d\d", compact)
    if (len(years) > 1 or not re.search(r"一篇|1篇|随便|随机", compact)
            or (stage == "copy" and not re.search(r"复制|拷贝|写入|放到", compact))):
        raise ValueError("ambiguous_target")
    return Request("acl", years[0] if years else "", paper=True, copy=stage == "copy",
                   chinese=True, openreview=True)


def openreview_report(text):
    """Recognize a complete, explicitly requested ACL report from any starting window."""
    normalized = _terms(text).strip()
    if "摘要" not in normalized:
        return None
    compact = re.sub(r"[\s.。]", "", normalized)
    if not (re.match(r"^(?:请)?(?:帮我|给我)?(?:打开|进入|访问|在|去)(?:网站)?openreview", compact)
            and "acl" in compact and "论文" in compact and "摘要" in compact
            and re.search(r"word|文档", compact) and re.search(r"复制|拷贝|写入|放到", compact)
            and re.search(r"贡献|创新点", compact) and re.search(r"加粗|粗体", compact)
            and re.search(r"写|分析|总结", compact)):
        return None
    if (re.search(r"不(?:要|用|许|必|能|可)?(?:保存|写|复制|加粗)|仅预览|覆盖|发给|上传|英文", compact)
            or not re.search(r"一篇|1篇|随便|随机", compact)):
        raise ValueError("ambiguous_or_blocked")
    parsed = parse(re.sub(r"最后(?=\s*保存)", "然后", normalized))
    if not parsed or parsed.venue != "acl" or not parsed.copy:
        raise ValueError("ambiguous_target")
    return Request("acl", parsed.year, paper=True, copy=True, chinese=True, report=True)


def challenge(page):
    return (key(page.url)[1] == "/challenge" or
            "verifying your browser" in page.title.casefold())


def parse(text):
    text = _terms(text).strip(" .。!！?？")
    compact = re.sub(r"[\s.,，。]", "", text)
    chinese = bool(re.search("[一-鿿]", text))
    venue = next((name for name in VENUES if re.search(
        "(?<![a-z])" + r"[.\s]*".join(name) + "(?![a-z])", text)), "")
    year = re.search(r"20\d{2}", compact)
    paper = bool(re.search(r"论文|\b(?:paper|article)\b", text))
    copy = copies_abstract(text)
    explain = bool(re.search(r"总结|解释|告诉我|做了什么|讲了什么|概括|summari[zs]e|explain|tell me|what (?:does|did)", text))
    select = bool(re.match(r"(?:(?:please|can you|could you|would you)[, ]+)*(?:open|select|click|choose|pick|find|go to)\b|"
                           r"^(?:请)?(?:帮我|给我|替我)?(?:在(?:这个)?页面上?)?(?:随便|随机)?(?:点|打开|找|选择|选|进入)", text))
    if not (venue or paper or copy):
        return None
    if (re.search(r"第二|第三|最后|另外|第[二三四五六七八九十2-9]|\b(second|third|last|another)\b", text)
            or len(re.findall(r"20\d{2}", compact)) > 1):
        raise ValueError("ambiguous_target")
    if select and paper and not re.search(
            r"第一篇|第1篇|一篇|1篇|随便|随机|\b(first|1st|any|random|an?|one)\b", compact if chinese else text):
        raise ValueError("ambiguous_target")
    if select and (paper or venue):
        any_acl = bool(venue == "acl" and paper and not year and "openreview" not in compact
                       and re.search(r"随便|随机|\b(any|random)\b", text)
                       and not re.search(r"本页|页面|当前|this page", text))
        return Request(venue, year[0] if year else "", paper, copy, explain, chinese, any_acl=any_acl)
    if copy or (paper and explain):
        return Request(venue, year[0] if year else "", True, copy, explain, chinese, True)


def key(url):
    p = urlsplit(url)
    return p.netloc, p.path, parse_qs(p.query).get("id", [""])[0]


def is_paper(url):
    host, path, ident = key(url)
    if host == "openreview.net":
        return path == "/forum" and bool(re.fullmatch(r"[\w-]{5,80}", ident))
    return host == "aclanthology.org" and bool(re.fullmatch(r"/20\d\d\.[\w-]+\.[1-9]\d*/", path))


def first(page, req):
    host, path, ident = key(page.url)
    if (req.report or req.openreview) and (
            host != "openreview.net" or not reading.allowed(page.url)
            or urlsplit(page.url).fragment not in ("", "tab-main-conference", "tab-accept-main")):
        return None
    if is_paper(page.url):
        return None
    if host == "openreview.net":
        if path not in ("/group", "/search", "/venue"):
            return None
        if req.venue:
            root = VENUES[req.venue]
            if not (ident == root or ident.startswith(root+"/")):
                return None
            if req.year and req.year not in ident.split("/"):
                return None
            if req.venue == "acl" and not re.fullmatch(r"aclweb.org/ACL/20\d\d/Conference", ident):
                return None
    for link in page.links:
        if (not reading.allowed(link.url) or not is_paper(link.url)
                or len(link.name) < 6 or key(link.url)[0] != host):
            continue
        if re.search(r"^(?:pdf|download|view (?:pdf|paper)|forum|reviews?|comments?|open pdf)\b", link.name, re.I):
            continue
        if host == "aclanthology.org":
            slug = key(link.url)[1][1:]
            if req.venue and not slug.startswith(slug[:5]+req.venue+"-"):
                continue
            if req.year and not slug.startswith(req.year+"."):
                continue
        return link


def venue_link(page, req):
    if not req.venue or key(page.url)[0] != "openreview.net":
        return None
    root = VENUES[req.venue]
    links = {key(v.url)[2]: v for v in reversed(page.links)
             if key(v.url)[:2] == ("openreview.net", "/group") and not v.name.lower().startswith("back arrow")}
    here = key(page.url)[2]
    year = req.year
    if not year and req.paper:
        years = [v[len(root)+1:len(root)+5] for v in (*links, here)
                 if re.fullmatch(re.escape(root)+r"/20\d\d(?:/Conference)?", v)
                 and int(v[len(root)+1:len(root)+5]) <= date.today().year]
        year = max(years, default="")
    candidates = [root+"/"+year+"/Conference", root+"/"+year] if year else []
    if not here.startswith(root+"/") and here != root:
        candidates.append(root)
    return next((links[k] for k in candidates if k != here and k in links), None)


def extract(page):
    if not is_paper(page.url):
        raise ValueError("paper_missing")
    title = re.sub(r"\s+(?:\| OpenReview|- ACL Anthology)$", "", page.title).strip()
    body = page.body.replace("\ufffc", "\n").replace("\r", "\n")
    found = re.search(r"(?im)^[ \t]*abstract(?:\s*:\s*|[ \t]*\n+)", body)
    if not found or not title:
        raise ValueError("abstract_missing")
    raw = re.split(r"(?im)^\s*(?:Anthology ID|Volume|Venue|Publication|Month|Year|Address|Publisher|"
                   r"Keywords|Supplementary Material|Submission Number|Code Of Ethics|Paper Type|"
                   r"Response To (?:The )?(?:Meta[ -]?Review|Reviewers?)|Copyright PDF|Author Response|"
                   r"Primary Area|TL;DR|License|Reproducibility|BibTeX|PDF|Authors?|Add|"
                   r"Official Review|Comments?|Paper Decision|Filter by|Sort by|Discussion|"
                   r"Readers|Signatures|Responsible NLP Checklist)\s*(?::|$)", body[found.end():])[0]
    abstract = re.sub(r"(?<=\d) +× *(?=[.,;:])", "×", " ".join(raw.split()))
    if not 60 <= len(abstract) <= 12000:
        raise ValueError("abstract_missing")
    return title, abstract


class Task:
    def __init__(self, ctrl, turn, request):
        self.ctrl, self.turn, self.req = ctrl, turn, request
        self.device = ctrl.device
        self.emit = getattr(ctrl.args, "speech_event", lambda *args: None)

    def valid(self):
        return (self.ctrl.accepting and self.turn is self.ctrl.current and not self.ctrl.done.is_set()
                and self.ctrl.ready.is_set() and clock() < self.ctrl.deadline(self.turn)
                and self.device.focus() == self.turn.window and not self.device.quit())

    async def guard(self):
        await self.ctrl.ready.wait()
        if not self.valid():
            raise ValueError("lost_focus" if self.device.focus() != self.turn.window else "interrupted")

    async def load(self, expected=None, *, body=False):
        start = clock()
        while True:
            await self.guard()
            try:
                page = await asyncio.to_thread(reading.read, self.turn.window, links=not body,
                                               body=True, first_only=self.req.paper)
                if challenge(page):
                    problem = "browser_challenge"
                    if 1 < clock()-start < 1.65:
                        self.emit("action", "Waiting for OpenReview browser verification")
                elif expected and key(page.url) != key(expected):
                    problem = "target_changed"
                elif (not page.title or "loading" in page.title.casefold() or
                      re.search(r"(?im)^\s*loading[. ]*\s*$", page.body)):
                    problem = "page_loading"
                elif body and "abstract" not in page.body.casefold():
                    problem = "abstract_missing"
                else:
                    await self.guard()
                    return page
            except ValueError as exc:
                if str(exc) != "page_loading":
                    raise
                problem = str(exc)
            if clock()-start > 14:
                raise ValueError(problem)
            await asyncio.sleep(.35)

    async def catalog(self):
        from .reading import ACL_COLLECTION
        self.emit("action", "Opening ACL Anthology  ·  ACL 2025 long papers")
        await self.guard()
        self.device.open_acl_collection()
        self.turn.dispatch = self.turn.dispatch or clock()
        self.turn.steps += 1
        start = clock()
        while clock()-start < 15:
            await asyncio.sleep(.2)
            await self.ctrl.ready.wait()
            hwnd = self.device.focus()
            if not hwnd or not self.device.is_browser(hwnd):
                raise ValueError("lost_focus")
            try:
                page = await asyncio.to_thread(reading.read, hwnd, links=False)
            except ValueError as exc:
                if str(exc) != "page_loading":
                    raise
                continue
            if page.url == ACL_COLLECTION and self.device.focus() == hwnd:
                self.turn.window = hwnd
                return await self.load(ACL_COLLECTION)
            if hwnd != self.turn.window:
                raise ValueError("lost_focus")
        raise ValueError("page_loading")

    async def openreview_list(self):
        """Only open fixed ACL conference URLs. Rebind focus only after checking the exact venue."""
        if (self.device.is_browser(self.turn.window)
                and getattr(self.device, "research_page", lambda _: False)(self.turn.window)):
            try:
                page = await asyncio.to_thread(reading.read, self.turn.window)
            except ValueError as exc:
                if str(exc) not in ("unsupported_page", "page_loading"):
                    raise
            else:
                if first(page, self.req):
                    return page
        year = date.today().year
        years = [self.req.year] if self.req.year else [str(year), str(year-1)]
        for year in years:
            await self.guard()
            self.emit("action", f"Opening OpenReview  ·  ACL {year} Conference")
            url = reading.open_acl(year)
            self.turn.steps += 1
            self.turn.dispatch = self.turn.dispatch or clock()
            deadline = clock() + 12
            matched = False
            challenge_window = None
            while clock() < deadline:
                await asyncio.sleep(.2)
                await self.ctrl.ready.wait()
                hwnd = self.device.focus()
                if self.device.quit() or self.turn is not self.ctrl.current or self.ctrl.done.is_set():
                    raise ValueError("interrupted")
                if matched and hwnd != self.turn.window:
                    raise ValueError("lost_focus")
                if challenge_window and hwnd != challenge_window:
                    raise ValueError("lost_focus")
                if not hwnd or not self.device.is_browser(hwnd):
                    if hwnd != self.turn.window:
                        raise ValueError("lost_focus")
                    continue
                try:
                    page = await asyncio.to_thread(reading.read, hwnd, body=True)
                except ValueError as exc:
                    if not matched and str(exc) in ("unsupported_page", "page_loading"):
                        continue
                    raise
                if challenge(page):
                    if not challenge_window:
                        challenge_window = hwnd
                        deadline = clock() + CHALLENGE_WAIT
                        self.emit("action", "Complete OpenReview verification in this tab to continue")
                    continue
                if key(page.url) != key(url):
                    if matched:
                        raise ValueError("target_changed")
                    continue
                if challenge_window:
                    deadline = clock() + 10
                    challenge_window = None
                self.turn.window = hwnd
                await self.guard()
                matched = True
                if first(page, self.req):
                    return page
            if challenge_window:
                raise ValueError("browser_challenge")
            if not matched:
                raise ValueError("page_unverified")
        raise ValueError("acl_unavailable")

    async def report(self):
        if not self.device.enabled:
            goal = ("ACL abstract → Chinese analysis → Word" if self.req.report else
                    "ACL abstract → Word" if self.req.copy else "ACL paper")
            self.emit("action", "Preview  ·  OpenReview → " + goal)
            return "preview"
        if not self.ctrl.args.allow_click:
            raise ValueError("click_disabled")
        source = self.ctrl.document if self.req.copy else None

        def revision():
            if source is not None:
                try:
                    info = Path(source).stat()
                except FileNotFoundError:
                    raise ValueError("document_missing") from None
                return info.st_ino, info.st_size, info.st_mtime_ns

        before = revision()
        page = await self.openreview_list()
        link = first(page, self.req)
        if not link:
            raise ValueError("paper_missing")
        await self.follow(page, link)
        if not self.req.copy:
            article = await self.load(link.url)
            self.emit("action", "Opened  ·  " + article.title)
            return "verified"
        self.emit("action", "Reading the ACL abstract")
        article = await self.load(link.url, body=True)
        title, abstract = extract(article)
        url = "https://openreview.net/forum?id=" + key(article.url)[2]
        text = None
        if self.req.report:
            self.emit("action", "Writing Chinese analysis and highlighting innovations")
            try:
                async with asyncio.timeout(30):
                    text = await self.ctrl.brain.contribution(title, abstract)
                runs = notes.contribution_runs(text)
            except Exception:
                raise ValueError("analysis_failed") from None
        await self.guard()
        if source != self.ctrl.document or revision() != before:
            raise ValueError("document_changed")
        data = await asyncio.to_thread(notes.create, title, url, abstract, source=source, contribution=text)
        if extract(await self.load(article.url, body=True)) != (title, abstract):
            raise ValueError("target_changed")
        if source != self.ctrl.document or revision() != before:
            raise ValueError("document_changed")
        status = await self.write(data)
        if self.req.report:
            self.emit("answer", "".join(value for value, _ in runs))
        return status

    async def follow(self, page, link):
        self.emit("action", "Opening  ·  "+link.name)
        await self.guard()
        point = await asyncio.to_thread(reading.follow, self.turn.window, page, link, self.valid, reveal=True)
        await self.guard()
        if point and getattr(self.device, "feedback", None) and self.device.win.under(*point) == self.turn.window:
            from .motion import Cue
            origin = self.device.win.cursor()
            self.device.feedback(Cue("click", False, origin, point, .18 if self.device.animate else 0,
                                     clock(), "Open paper" if is_paper(link.url) else "Open venue"))
        await asyncio.sleep(.24)
        await self.guard()
        await asyncio.to_thread(reading.follow, self.turn.window, page, link, self.valid)
        self.turn.steps += 1
        self.turn.dispatch = self.turn.dispatch or clock()
        await asyncio.sleep(.25)

    async def create_document(self):
        req = self.req
        source = self.ctrl.document if req.in_document else None
        if req.needs_source and source is None:
            raise ValueError("choose_document")
        if not self.device.enabled:
            self.emit("action", "Preview  ·  Add to a Word copy" if source else "Preview  ·  Create a Word file")
            return "preview"
        before = drafts.revision(source)
        if req.weekly:
            self.emit("action", "Creating a weekly report template locally")
            plan = drafts.WEEKLY
        else:
            self.emit("action", "Preparing a Word document")
            try:
                async with asyncio.timeout(18):
                    generate = getattr(self.ctrl, "voice_draft", self.ctrl.brain.draft)
                    plan = drafts.validate(await generate(req.instruction))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.ctrl.log.write("draft_error", dict(turn=self.turn.token, error=type(exc).__name__))
                raise ValueError("draft_failed") from None
        await self.guard()
        data = await asyncio.to_thread(drafts.render, plan, source)
        await self.guard()
        if source and (source != self.ctrl.document or drafts.revision(source) != before):
            raise ValueError("document_changed")
        title = getattr(self.turn, "voice_window_title", None)
        if title and self.device.win.title(self.turn.window) != title:
            raise ValueError("target_changed")
        return await self.write(data)

    async def dictate(self):
        from .shortcuts import resolve_document
        selected = self.ctrl.document
        source = None if self.req.source == "new" else selected
        if self.req.source == "selected" and not selected:
            raise ValueError("choose_document")
        if self.req.source == "latest":
            source = await asyncio.to_thread(
                resolve_document, dict(query="", latest=True, prefer_latest=True), selected,
                getattr(self.ctrl.args, "notes_dir", "runs/notes"), ())
        if not self.device.enabled:
            self.emit("action", "Preview  ·  Append to a Word copy" if source else
                      "Preview  ·  Write a new Word document")
            return "preview"
        self.emit("action", "Adding text to a Word copy" if source else "Writing a new Word document")
        revision = drafts.revision(source)
        data = await asyncio.to_thread(notes.append_text, source, self.req.text)
        await self.guard()
        if self.ctrl.document != selected or drafts.revision(source) != revision:
            raise ValueError("document_changed")
        title = getattr(self.turn, "voice_window_title", None)
        if title and self.device.win.title(self.turn.window) != title:
            raise ValueError("target_changed")
        return await self.write(data)

    async def write(self, data):
        await self.guard()
        self.emit("action", "Saving and checking Word document")
        path = notes.save(data, getattr(self.ctrl.args, "notes_dir", "runs/notes"))
        self.ctrl.document = path
        self.turn.dispatch = self.turn.dispatch or clock()
        self.turn.steps += 1
        if flow := getattr(self.ctrl, "flow", None):
            flow.saved(self.turn, self.turn.steps - self.ctrl.steps_before)
        self.emit("document", str(path))
        draft = isinstance(self.req, (drafts.Draft, dictation.Write, workflow.Report))
        if not draft and (not isinstance(self.req, Request) or not self.req.copy):
            return "verified"
        # A failed viewer launch must never cause a second write.
        if not self.valid():
            return "copy_saved"
        label = "Document" if draft else "Abstract"
        self.emit("action", label + " saved  ·  Opening " + path.name)
        try:
            status = await self.device.open_document(self.turn, path, self.valid)
        except (OSError, ValueError):
            status = "open_failed"
        self.ctrl.log.write("draft_document" if draft else "paper_document",
                            dict(turn=self.turn.token, saved=True, opened=status == "document_ready"))
        if status != "document_ready":
            self.emit("action", "Saved  ·  Use Open document to view " + path.name)
            return "copy_saved"
        self.turn.window = self.device.focus()
        self.emit("opened_document", str(path))
        self.emit("action", label + " saved and opened  ·  " + path.name)
        return "verified"

    async def run(self):
        req = self.req
        await self.guard()
        if isinstance(req, workflow.Report):
            if not self.device.enabled:
                return "preview"
            data = await asyncio.to_thread(req.render)
            return await self.write(data)
        if isinstance(req, dictation.Write):
            return await self.dictate()
        if isinstance(req, drafts.Draft):
            return await self.create_document()
        if isinstance(req, Request) and (req.report or req.openreview):
            return await self.report()
        if isinstance(req, notes.Edit):
            self.emit("action", "Checking the selected Word document")
            data = await asyncio.to_thread(notes.replace, self.ctrl.document, req)
            if not self.device.enabled:
                return "preview"
            await self.write(data)
            return "verified"
        if not self.device.is_browser(self.turn.window):
            raise ValueError("unsupported_page")
        if not self.ctrl.args.allow_click and not req.current:
            raise ValueError("click_disabled")
        self.emit("action", "Reading the current page")
        page = await self.load(body=req.current)
        if not req.current:
            if req.any_acl and not first(page, req) and key(page.url)[0] == "openreview.net":
                if not self.device.enabled:
                    self.emit("action", "Preview  ·  ACL Anthology long papers")
                    return "preview"
                page = await self.catalog()
            for _ in range(4):
                paper = first(page, req) if req.paper else None
                link = paper or venue_link(page, req)
                if not link:
                    raise ValueError("paper_missing" if req.paper else "label_not_found")
                if not self.device.enabled:
                    self.emit("action", "Preview  ·  "+link.name)
                    return "preview"
                await self.follow(page, link)
                page = await self.load(link.url, body=bool(paper and (req.copy or req.explain)))
                if paper or (not req.paper and (not req.year or key(page.url)[2].endswith("/Conference"))):
                    self.emit("action", "Opened  ·  "+page.title)
                    break
            else:
                raise ValueError("paper_missing")
        if not self.device.enabled:
            return "preview"
        if req.copy or req.explain:
            self.emit("action", "Reading the abstract")
            title, abstract = extract(page)
            summary = ""
            if req.explain:
                self.emit("action", "Summarizing the abstract")
                try:
                    async with asyncio.timeout(18):
                        summary = await self.ctrl.brain.summarize(title, abstract, req.chinese)
                except Exception:
                    if not req.copy:
                        raise ValueError("model_error") from None
                await self.guard()
                if summary:
                    self.emit("answer", summary)
            if req.copy:
                url = page.url.split("&referrer=")[0].split("#")[0]
                data = await asyncio.to_thread(notes.create, title, url, abstract, summary, self.ctrl.document)
                await self.guard()
                if extract(await self.load(page.url, body=True)) != (title, abstract):
                    raise ValueError("target_changed")
                status = await self.write(data)
                if status != "verified":
                    return status
            if req.explain and not summary:
                return "summary_failed"
        return "verified"
