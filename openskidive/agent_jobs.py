"""Per-session read-only background tasks. No reference to a desktop executor or input queue."""
import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from datetime import date
import re

from . import academic, delegation, paper_context, recovery, relay, workflow
from .agent_browser import Library, material
from .metrics import clock
from .recovery import Output
from .tasks import SENSITIVE


END = {"complete", "cancelled", "blocked", "preview"}
DIGITS = dict(zip("一二三四五六七八九", range(1, 10)), 两=2)
MESSAGES = {
    "task_cancel": "已按指令取消任务", "panel_cancel": "已从面板取消任务",
    "voice_stop": "收到停止指令", "app_closed": "程序已关闭", "session_closed": "后台服务已退出",
    **relay.ERRORS, "no_results": "没有取得公开搜索结果", "browser_unavailable": "无法启动独立浏览器",
    "missing_evidence": "未找到足够的可核实摘要", "missing_citation": "汇总缺少来源编号",
    "invalid_contract": "模型回复未通过校验", "timeout": "等待模型或来源超时",
    "declined": "模型未批准任务", "unavailable": "服务暂时不可用",
    "limit": "已达到并发任务上限", "invalid_source": "来源不符合检索范围",
    "source_changed": "原任务已修改、取消或未完成，请确认来源后再试",
    "source_missing": "没有找到对应的任务结果，请指定任务编号",
    "count_mismatch": "去重后的论文数量与要求不符，请确认篇数或任务编号",
    "invalid_selection": "筛选结果未通过来源和数量核对",
    "topic_missing": "请说明要查找的论文主题",
    "source_verification": "来源要求人工验证。仅在独立窗口完成验证并回到原搜索结果后继续。",
    "source_limited": "来源限制了请求频率，请稍后重试。",
    "source_denied": "来源拒绝访问，未尝试绕过访问限制。",
    "source_unavailable": "学术平台暂时无法访问。",
    "source_format": "未能核实结果列表，未将其他网页当成论文。",
    "source_too_large": "来源页面过大，已停止读取。",
    "access_expired": "等待继续超时，已保留已读结果。",
    "result_declined": "无法确认要处理的结果或操作，请说明任务编号和用途",
    "ambiguous_source": "有多个任务，请指定任务编号",
    "export_failed": "未能创建 Word 文件，原任务仍可查看",
    "export_disabled": "本次会话不允许导出 Word 文档",
    "missing_proposal": "Gemini 没有返回工具调用", "unexpected_proposal": "工具调用不符合任务范围",
}
STAGES = dict(routing="Gemini 正在选择工具", resolving="GPT 正在核对上轮结果和操作",
              verification="需验证", verifying="等验证", retry="待重试",
              waiting="正在等待原任务", searching="正在检索", working="正在并行处理",
              exporting="正在生成 Word 文档", collecting="正在合并论文并去重", selecting="正在筛选论文",
              summarizing="正在汇总并检查引用", complete="已完成", cancelled="已取消",
              blocked="未完成", preview="后台已关闭，仅预览")


def number(value):
    return int(value) if value.isascii() and value.isdecimal() else DIGITS.get(value, 0)


def error_message(exc):
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, ValueError) and str(exc) in MESSAGES:
        return str(exc)
    return "unavailable"


@dataclass(frozen=True)
class Spec:
    goal: str
    count: int
    topic: str = ""
    items: tuple = ()
    since: int = 0
    platform: str = ""
    steps: tuple = ()
    previous: tuple = ()
    assignment: academic.Assignment | None = None
    venue: str = ""
    year: int = 0

    def __post_init__(self):
        if self.topic:
            venue, year = workflow.publication_filters(self.goal)
            object.__setattr__(self, "venue", self.venue or venue)
            object.__setattr__(self, "year", self.year or int(year or 0))

    def matches(self, article):
        # A venue mentioned in the abstract may just be a cited paper.
        if article.year < self.since or self.year and article.year != self.year:
            return False
        return not self.venue or bool(re.search(
            r"(?<![A-Za-z])" + re.escape(self.venue) + r"(?![A-Za-z])", article.venue, re.I))


def parse(text, *, default_count=3, intent=None):
    """Only self-contained text and explicit public bibliographic searches can detach."""
    raw = text.strip(" 。！!，,")
    if (not raw.isprintable() or not 1 <= len(raw) <= 400 or SENSITIVE.search(raw)
            or re.search(r"别找|不要|不用|取消|算了|禁止|不要执行|never |do not ", raw, re.I)):
        return None
    if query := academic.parse(raw):
        return Spec(raw, query.count, topic=query.subject, platform=query.provider)
    if academic.indices(raw):
        return None  # The semantic planner binds this constraint instead of discarding it.
    if academic.plan_candidate(raw):
        return None  # A local research shortcut cannot consume an output request.
    brief = intent.research if intent is not None else workflow.discovery(raw)
    if brief and brief.delivery == "text" and (brief.count or default_count):
        return Spec(raw, brief.count or default_count, brief.query)
    m = re.fullmatch(r"(?:请)?(?:帮我)?(?:在)?(?:后台|并行|同时|分别)(?:帮我)?(?:分别)?(?:分析|研究|思考|比较|对比)[，, ：:]*(.+)", raw)
    if not m or re.search(r"本地|桌面|当前|窗口|文件|截图|发送|登录|打开|点击|删除|保存|https?://", raw):
        return None
    parts = tuple(dict.fromkeys(t.strip() for t in re.split(
        r"[;；]|以及|、|(?:，|,)(?:再)?(?:分析|研究)|和(?=.+(?:的优缺点|方案|策略)$)", m[1]) if t.strip()))
    if 1 <= len(parts) <= 5 and all(len(t) >= 2 for t in parts):
        return Spec(raw, len(parts), items=parts)


_PREVIOUS = r"(?:刚刚?|刚才|上面|之前|先前|前面|上次|上一轮)(?:你|我们)?(?:查到|查完|找到|找完|检索到|搜索到|给出|生成|整理|写|返回)?的?"
_MATERIAL = (r"(?:这|那)?(?:[一二两三四五几1-5]篇|些|份|一份|个)?(?:搜索结果|检索结果|研究结果|"
             r"论文|文章|文献|资料|材料|文档|结果|内容|分析|回答|报告|笔记|摘要|总结)(?:的?内容)?|它们?|这些|上文")
_FORMAT = r"(?:一(?:份|篇|段|个)|[0-9一二两三四五六七八九十百千]+字(?:以内|左右)?)?(?:简短的?|精简的?)?(?:中文|英文)?(?:摘要|总结|小结|概述|提纲|要点|对比表|表格)"
_TRANSFORM = (r"(?:写|改写|改|整理|归纳|总结|生成|汇总|概括|浓缩|提炼|做)(?:一下|一份)?(?:成|为|成一份|个|出)?" + _FORMAT
              + r"|(?:总结|归纳|概括|精简|汇总|提炼|比较|对比|分析)(?:一下|下)?(?:它们的|其|的)?(?:主要)?(?:内容|要点|方法|差异|异同|结论|贡献|结果)?")
_PAPERS = r"(?:(?:这|那|前面)?(?:[一二两三四五几1-5]篇|些)(?:文章|论文|文献|章)?|文章|论文|文献|结果|它们)"
_EXPORT = re.compile(
    rf"(?:把|将)?(?P<prior>{_PREVIOUS})?(?P<papers>{_PAPERS})?(?:的?(?:中文)?(?:摘要|总结|小结|概述))?"
    r"(?:写成|整理成|汇总成|导出为|导出成|生成|做成|保存成|保存为|放到|放入|放进|写入|存入)"
    r"(?:一[个份篇]|新建一[个份])?(?:新的?)?(?P<word>word)?(?:中文)?(?P<summary>摘要|总结)?"
    r"(?:文档|文件|报告)?(?:里面?|中)?(?:吧|好吗)?", re.I)


def refinement(raw, target, local_document):
    """Bind only a read-only transformation of session data. No arbitrary text or file names."""
    if not raw or len(raw) > 400 or SENSITIVE.search(raw):
        return None
    phrase = re.sub(r"^(?:请|麻烦)?(?:再|继续|然后|接着)?(?:帮我|替我|给我)?(?:再|继续)?", "", raw)
    if not target and (m := re.match(r"^(?:把|将)?任务([1-9][0-9]{0,3}|[一二三四五六七八九])号?的?", phrase)):
        target, phrase = number(m[1]), phrase[m.end():]
    export = _EXPORT.fullmatch(phrase)
    if (export and (export["word"] or re.search(r"文档|文件|报告", phrase))
            and (not re.search("放到|放入|放进|写入|存入", phrase)
                 or (export["word"] and (not local_document or "新" in phrase)))
            and (target or export["papers"] or "摘要" in phrase)
            and (target or export["prior"] or not local_document
                 or re.search(r"论文|文章|文献|[一二两三四五1-5]篇", phrase))):
        return "export_summary", target, {}
    if not local_document or target:
        if re.fullmatch(r"(?:把|将)?(?:这份)?文档(?:写|整理|总结|归纳)成(?:一[份篇个段])?(?:中文)?摘要(?:吧)?", phrase):
            return "export_summary", target, {}
    source = rf"(?P<prior>{_PREVIOUS})?(?P<material>{_MATERIAL})"
    match = (re.fullmatch(rf"(?:把|将|对)?{source}(?:给我)?(?:再)?(?:分别)?(?:{_TRANSFORM})", phrase)
             or re.fullmatch(rf"(?:分别)?(?:{_TRANSFORM}){source}", phrase))
    if match:
        # A document selected in Studio or active in Word/WPS wins over an
        # implicit reference. Explicit references to previous work still work.
        if local_document and not (target or match["prior"] or match["material"] in ("它们", "上文")):
            return None
    elif not re.fullmatch(rf"(?:分别)?(?:{_TRANSFORM})", phrase) or (local_document and not target):
        return None
    return "refine_result", target, {}


def control(text, *, local_document=False):
    raw = re.sub(r"[ ，,。！？!?]", "", text)
    if en := re.fullmatch(r"(?:please)?(?:cancel|stop)(?:all(?:background)?tasks|(?:background)?task([1-9]\d{0,3}))", raw, re.I):
        return "cancel_task", int(en[1]) if en[1] else "all", {}
    m = re.fullmatch(r"(?:请)?(?:帮我)?(取消|停止|终止)(全部|所有)?(?:后台)?任务([0-9]{1,4}|[一二三四五六七八九])?", raw)
    if m:
        if m[2] and m[3]:
            return None
        return "cancel_task", ("all" if m[2] else number(m[3] or "")), {}
    prefix = re.match(r"^(?:(?:后台)?任务([0-9]{1,4}|[一二三四五六七八九])号?)", raw)
    target = number(prefix[1]) if prefix else 0
    if prefix:
        raw = raw[prefix.end():]
    if re.fullmatch(r"(?:现在|查看|查询|看看)?(?:后台)?(?:任务)?(?:进度(?:如何|怎么样|到哪了)?|找到几篇了|找了几篇了|"
                    r"完成了吗|做到哪了|到哪一步了|还剩几篇|怎么样了)", raw):
        return "get_progress", target, {}
    m = re.fullmatch(r"(?:请)?(?:再加|再找|增加|追加|多找|再来)([1-5一两二三四五])篇(?:论文)?", raw)
    if m:
        return "update_task", target, dict(add=number(m[1]))
    m = re.fullmatch(r"(?:只要|只看|只找|限定|限制在)?(?:最近|近)([1-9一两二三四五六七八九])年(?:的|内的|以内的)?(?:论文)?", raw)
    if m:
        return "update_task", target, dict(years=number(m[1]))
    m = re.fullmatch(r"(?:改成|改为|只要|只找)([1-5一两二三四五])篇(?:论文)?", raw)
    if m:
        return "update_task", target, dict(count=number(m[1]))
    return refinement(raw, target, local_document)


# The semantic path can only operate on session material. Never turn a local
# file, a web instruction or a quoted command into permission to create a file.
_EXTERNAL = re.compile(
    r"不要|不用|别|禁止|取消|停止|并非|不是|无需|不想|不需要|发给|发送|发到|邮件|转发|上传|分享|删除|覆盖|"
    r"粘贴|追加|插入|打开|点击|输入|命名|路径|桌面|本地|选中|现有|已有|原来|当前|剪贴板|光标|窗口|我的|刚才说错|"
    r"网页|页面|网站|这篇|那篇|第[一二三四五1-5]篇|浏览器|搜索|搜一下|查找|openreview|anthology|"
    r"https?[:：]|[\\/]|\.docx?|[“”「」]|don't|do not|send|overwrite|upload|paste|current", re.I)
_REFERENCE = re.compile(r"任务([0-9]{1,4}|[一二三四五六七八九])(?![0-9])")
_RESULT = re.compile(r"摘要|小结|总结|回答|结果|上文|它|这份|那份|这些|这段|刚才|上一|之前|上面|前面|刚刚|上述")
_FILE = re.compile(r"word|文档|报告|文件", re.I)


def document_goal(text):
    """Keep delegated document operations with the existing desktop manager."""
    from .model_router import complex_text
    return bool(_FILE.search(text) and complex_text(text))


def session_command(text, *, local_document=False, research_page=False):
    """Fast commands first. A weak reference gives a model a bounded choice,
    never a file name or a desktop capability."""
    raw = re.sub(r"\s+", "", text)
    if not raw or len(raw) > 400 or SENSITIVE.search(text):
        return None
    cmd = control(text, local_document=local_document)
    material = re.sub(r"(?:搜索|查找|检索|查|找)(?:到|出来|完)?的", "检索到的", raw)
    material = re.sub(r"(刚才|刚刚|上次|刚|前面|之前)(?:搜索|查找|检索|查|找)(?:到|完)(?!的)", r"\1检索到的", material)
    if text.isprintable() and not _EXTERNAL.search(material):
        collection = paper_context.parse(material, local_document=local_document, research_page=research_page,
                                         single=bool(cmd))
        if collection:
            return "paper_collection", 0, collection
    if cmd and cmd[0] not in ("refine_result", "export_summary"):
        return cmd
    references = _REFERENCE.findall(raw)
    if len(references) > 1 or ("任务" in raw and not references):
        return None
    target = number(references[0]) if references else 0
    if references and not target:
        return None
    prior = target or re.search(_PREVIOUS + r"|上文|它们|上述", raw)
    if research_page and not prior and not re.search(r"[二三四五2-5]篇", raw):
        return None
    if cmd:
        return cmd
    if (not text.isprintable() or _EXTERNAL.search(raw)
            or not (target or _RESULT.search(raw)) or local_document and not prior):
        return None
    if _FILE.search(raw):
        # A previous document can itself be the material for a text revision.
        if re.search(r"word|文件|报告", raw, re.I) or re.search(r"(?:成|为|到|进|入).{0,6}文档", raw):
            if (local_document and "新" not in raw
                    or not re.search(r"导出|保存|写|放|装|存|做成|制成|生成|整理成|打包|搬到|转成|排成|复制|拷贝|(?:弄|要|来|给我)一?[份个].*word", raw, re.I)):
                return None
            return "resolve_result", target, {"operation": "export_summary"}
    # A strong textual reference also permits unfamiliar reformulations. The
    # only tool here is read-only and the provider may decline.
    if ((prior and re.search(r"摘要|结果|总结|回答|上文|论文|这段|结论", raw))
            or re.search(r"改|缩|简|提炼|总结|润色|翻译|重写|概括|扩写|整理|对比|归纳|列出|展开|短一|长一|重新|换个|写|讲|解释|比较", raw)):
        return "resolve_result", target, {"operation": "refine_result"}


def result_source(jobs, target, papers):
    """Bind before any await. Explicit IDs never fall back to another task."""
    def compatible(j):
        if j.stage in END and (j.stage != "complete" or not j.answer or len(j.notes) != j.spec.count):
            return False
        if not papers:
            return True
        if j.notes:
            return all(n.url for n in j.notes)
        return bool(j.spec.topic or j.source)

    if target:
        job = jobs.get(target)
        return job if job and compatible(job) else None
    candidates = [j for j in reversed(jobs.values()) if compatible(j) and not j.export]
    ready = max((j for j in candidates if j.stage == "complete"), default=None,
                key=lambda j: (j.completed_at, j.id))
    pending = [j for j in candidates if j.stage not in END]
    # A chained "summarize, then save" can arrive before retrieval finishes.
    # Only the newest leaf of a pending dependency chain is a separate choice.
    parents = {j.source for j in pending}
    leaves = [j for j in pending if (j.id, j.rev) not in parents]
    if ready:
        related = {(ready.id, ready.rev)}
        for j in reversed(pending):
            if j.source in related:
                related.add((j.id, j.rev))
        leaves = [j for j in leaves if (j.id, j.rev) in related]
        if not leaves:
            return ready
    if len(leaves) > 1:
        raise ValueError("ambiguous_source")
    return leaves[0] if leaves else None


@dataclass
class Job:
    id: int
    spec: Spec
    rev: int = 1
    stage: str = "routing"
    keywords: str = ""
    tool: str = ""
    decision: delegation.Decision | None = None
    fallbacks: int = 0
    notes: list = field(default_factory=list)
    workers: dict = field(default_factory=dict)
    answer: str = ""
    error: str = ""
    runner: object = None
    started: float = field(default_factory=clock)
    completed_at: float = 0
    source: tuple = ()
    export: bool = False
    document: str = ""
    output: Output | None = field(default=None, repr=False)
    opening: str = ""
    parents: tuple = ()
    collection: paper_context.Request | None = None
    detail: str = ""
    evicted: int | None = None
    finished: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    prompt: int = 0
    proceed: asyncio.Event | None = field(default=None, repr=False)

    def label(self):
        if self.stage == "complete" and "open_document" in self.spec.steps:
            return {"opening": "已保存，正在打开", "opened": "已保存并打开",
                    "deferred": "已保存，待手动打开", "preview": "已保存，预览模式",
                    "failed": "已保存，打开未确认"}.get(self.opening, "已保存，等待打开")
        return "正在逐项处理" if self.stage == "working" and self.tool != "parallel_tasks" else STAGES[self.stage]

    def context(self):
        """Only opaque source metadata crosses the intent-planning boundary."""
        paper = bool(self.notes and all(n.url for n in self.notes))
        return dict(source_id=self.id, source_revision=self.rev,
                    result_type="document" if self.export else "summary" if self.source else "research" if paper else "analysis",
                    material=material(self.notes) if paper else "notes")

    def snapshot(self):
        return dict(id=self.id, revision=self.rev, goal=self.spec.goal, stage=self.stage,
                    prompt=self.prompt if self.proceed and self.stage not in END else 0,
                    platform=academic.LABELS.get(self.spec.platform, ""),
                    status=self.label(), delivery=self.spec.steps, opening=self.opening,
                    completed=len(self.notes), total=self.spec.count,
                    workers=dict(self.workers), answer=self.answer, error=self.detail or MESSAGES.get(self.error, ""),
                    parents=self.parents, evicted=self.evicted,
                    provider=self.decision.provider if self.decision else "",
                    route="fallback" if self.fallbacks else self.decision.route if self.decision else "",
                    tool=self.tool, parent=self.source[0] if self.source else None, document=self.document,
                    parent_revision=self.source[1] if self.source else None,
                    sources=[(n.title, n.url, n.quote) for n in self.notes],
                    elapsed=round(clock()-self.started, 1))


class Agents:
    def __init__(self, dispatcher, gpt, emit, log, *, enabled, live=None, library=Library, save_report=None):
        self.dispatcher, self.gpt, self.emit, self.log = dispatcher, gpt, emit, log
        self.enabled, self.library = enabled, library
        self.live = live
        self.save_report = save_report
        self.jobs = OrderedDict()
        self.outputs = OrderedDict()
        self.last_read = None
        self.pending = set()
        self.slots = asyncio.Semaphore(3)
        self.closed = False
        self.can_resume = False
        self.serial = self.next_id = self.cancel_epoch = 0

    def _spawn(self, coro):
        task = asyncio.create_task(coro)
        self.pending.add(task)
        task.add_done_callback(self.pending.discard)
        return task

    def _publish(self, job):
        if job.stage == "complete":
            job.completed_at = clock()
        if job.stage in END:
            job.finished.set()
        if job.stage in ("blocked", "cancelled"):
            result = recovery.ExecutionResult(job.tool or "background_task", job.error, 0,
                                              dispatched=job.error == "export_failed")
            recovery.report(self.log, result, stage="background", route="verify" if result.executed else "stop",
                            request=job.id, source=job.source, task=job.id, reason="job_ended")
        self.emit("agent_task", job.snapshot())
        self.log.write("agent_state", dict(task=job.id, revision=job.rev, stage=job.stage,
                       platform=job.spec.platform,
                       output_id=job.output.key if job.output and job.stage == "complete" else None,
                       sources=job.parents,
                       source_id=job.source[0] if job.source else None,
                       source_revision=job.source[1] if job.source else None,
                       completed=len(job.notes), total=job.spec.count, reason=job.error,
                       elapsed_ms=round((clock()-job.started)*1000)))

    def _current(self, job, rev):
        return not self.closed and job.rev == rev and job.stage not in END

    def documents(self):
        """Completed exports in this session, newest first. Never scan a directory."""
        if self.closed:
            return ()
        return tuple(out for out in reversed(self.outputs.values())
                     if (job := self.jobs.get(out.job)) and job.stage == "complete"
                     and job.rev == out.revision and job.output is out)

    def resume(self, task_id, rev, prompt):
        job = self.jobs.get(task_id)
        if (job and self._current(job, rev) and job.proceed and job.prompt == prompt
                and job.stage in ("verification", "verifying", "retry") and not job.proceed.is_set()):
            job.proceed.set()
            return True
        return False

    async def _assist(self, job, rev, stage, reason):
        if not self._current(job, rev):
            raise asyncio.CancelledError
        job.stage, job.error = stage, reason
        job.prompt += 1
        event = job.proceed = asyncio.Event()
        self._publish(job)
        try:
            await asyncio.wait_for(event.wait(), 90)
        except TimeoutError:
            raise ValueError("access_expired") from None
        finally:
            if job.proceed is event:
                job.proceed = None
        if not self._current(job, rev):
            raise asyncio.CancelledError
        job.stage, job.error = ("working" if job.workers else "searching"), ""
        self._publish(job)

    def _serial(self, job, provider):
        self.serial += 1
        serial = f"p3-{self.serial}"
        self.log.write("agent_request", dict(task=job.id, revision=job.rev, stage=job.stage,
                                             provider=provider, request=serial))
        return serial

    def _reject(self, action, reason, message="", *, source=()):
        recovery.report(self.log, recovery.ExecutionResult(action, reason, 0), stage="binding",
                        route="no_candidate" if reason == "source_missing" else "stop", source=source)
        self.emit("agent_notice", message or MESSAGES[reason])

    def paper_context(self, text):
        """Only offer an unambiguous, complete in-session result, never local file data."""
        if self.closed or not self.enabled or SENSITIVE.search(text):
            return None
        refs = _REFERENCE.findall(text)
        if len(refs) > 1 or ("任务" in text and not refs):
            return None
        try:
            job = result_source(self.jobs, number(refs[0]) if refs else 0, True)
        except ValueError:
            return None
        if job and job.stage == "complete" and self._valid_parents(job) and all(n.url for n in job.notes):
            return dict(id=f"papers-{job.id}-{job.rev}", task=job.id, revision=job.rev, count=len(job.notes))

    def review_context(self, text):
        """Offer a read-only continuation to the existing unknown-intent planner.
        No positive keyword match is required. File operations have separate gates."""
        if (self.closed or not self.enabled or not text.isprintable() or not 1 <= len(text) <= 400
                or SENSITIVE.search(text) or _EXTERNAL.search(text) or _FILE.search(text) or "任务" in text):
            return None
        try:
            job = result_source(self.jobs, 0, False)
        except ValueError:
            return None
        if job and job.stage == "complete":
            return job.context()

    def revise(self, text, binding):
        context = self.review_context(text)
        if not context or (context["source_id"], context["source_revision"]) != (binding.source_id, binding.revision):
            self._reject("refine_result", "source_changed")
            return
        source = self.jobs[binding.source_id]
        return self.submit(Spec(text, source.spec.count, assignment=binding.assignment), source=source)

    def submit(self, spec, *, source=None, export=False, resolve="", failure=None,
               collection=None, parents=()):
        if self.closed:
            return
        if spec.steps:
            if (spec.steps not in (("export_summary",), ("export_summary", "open_document"))
                    or source or collection or not (spec.topic or spec.previous)):
                self._reject("paper_plan", "invalid_contract")
                return
            if spec.previous:
                context = self.paper_context(spec.goal)
                if (not context or (context["task"], context["revision"]) != spec.previous
                        or context["count"] != spec.count):
                    self._reject("paper_plan", "source_changed")
                    return
                source = self.jobs[spec.previous[0]]
        if spec.platform and not spec.topic:
            self._reject("public_papers", "topic_missing")
            return
        active = [j for j in self.jobs.values() if j.stage not in END]
        # A dependency waiting for all three active searches consumes no worker.
        if len(active) >= 3 and not (collection and len(active) == 3
                                     and all(j.spec.topic and j.id in {p.id for p in parents} for j in active)):
            self._reject("background_task", "limit")
            return
        pinned = {p.id for p in parents}
        if source:
            pinned.add(source.id)
            pinned.update(i for i, _ in source.parents)
        for pending in active:
            pinned.update(i for i, _ in pending.parents)
            if pending.source:
                pinned.add(pending.source[0])
        evict = None
        if len(self.jobs) >= 24:
            evict = next((k for k, j in self.jobs.items() if j.stage in END and k not in pinned), None)
            if evict is None:
                self._reject("background_task", "limit")
                return
        self.next_id += 1
        job = Job(self.next_id, spec, evicted=evict)
        if collection:
            job.parents = tuple((p.id, p.rev) for p in parents)
            job.collection = collection
            job.export = collection.export
            job.stage = "waiting" if any(p.stage not in END for p in parents) else "collecting"
        if source:
            job.source = (source.id, source.rev)
            job.parents = source.parents
            job.export = export
            if export:
                job.tool, job.stage = "export_summary", "exporting"
            if source.stage not in END:
                job.stage = "waiting"
        self.jobs[job.id] = job
        if evict is not None:
            del self.jobs[evict]
            self.outputs.pop(evict, None)
        self._publish(job)
        job.runner = self._spawn(self._collect(job, job.rev, parents, failure) if collection else
                                 self._dispatch(job, job.rev, source, resolve, failure))
        return job.id

    def _valid_parents(self, job):
        return all((p := self.jobs.get(i)) and p.rev == rev and p.stage == "complete"
                   for i, rev in job.parents)

    async def _collect(self, job, rev, parents, failure):
        """Only verified session evidence can enter a collection, never the active desktop."""
        try:
            if not self.enabled:
                job.stage = "preview"
                self._publish(job)
                return
            for parent, (_, version) in zip(parents, job.parents):
                if parent.rev != version:
                    raise ValueError("source_changed")
                if parent.stage not in END:
                    await parent.finished.wait()
                if not self._current(job, rev):
                    return
                if parent.rev != version or parent.stage != "complete":
                    raise ValueError("source_changed")
            if not self._valid_parents(job):
                raise ValueError("source_changed")
            if job.stage != "collecting":
                job.stage = "collecting"
                self._publish(job)
            papers, combined, groups = paper_context.collect(parents)
            request = job.collection
            job.notes = list(papers)
            self.log.write("paper_collection", dict(task=job.id, sources=job.parents,
                           requested=request.count, available=len(papers), selected=request.pick,
                           duplicates=sum(len(p.notes) for p in parents)-len(papers), export=job.export))
            if (request.count and len(papers) != request.count) or request.pick > len(papers):
                job.detail = f"要求 {request.count or request.pick} 篇，去重后有 {len(papers)} 篇，请核对篇数或指定任务。"
                raise ValueError("count_mismatch")
            job.spec = replace(job.spec, count=len(papers))
            if request.synthesize or request.pick or request.review:
                operation = "refine_result" if request.synthesize or request.pick or not job.export else "export_summary"
                await self._continue_result(job, rev, None, operation,
                                            failure, combined=combined, groups=groups)
            else:
                await self._finish_collection(job, rev, combined, groups)
        except Exception as exc:
            if self._current(job, rev):
                job.stage, job.error = "blocked", error_message(exc)
                self._publish(job)

    async def _finish_collection(self, job, rev, combined, groups):
        request = job.collection
        if request.synthesize or request.pick:
            job.stage = "selecting" if request.pick else "summarizing"
            self._publish(job)
            async with self.slots:
                if not self._current(job, rev) or not self._valid_parents(job):
                    raise ValueError("source_changed")
                if request.pick:
                    indices = await job.decision.perform(self, job, "select_papers", job.spec.goal,
                                                         tuple(job.notes), request.pick)
                    if not self._current(job, rev) or not self._valid_parents(job):
                        raise ValueError("source_changed")
                    job.notes = [job.notes[i-1] for i in indices]
                    job.spec = replace(job.spec, count=len(job.notes))
                    groups = [(i, [indices.index(n)+1 for n in values if n in indices]) for i, values in groups]
                    job.stage = "summarizing"
                    self._publish(job)
                grouping = "；".join(f"任务{i}对应论文编号 {list(v)}" for i, v in groups if v)
                instruction = job.spec.goal + "\n分组（仅使用以下已选论文）：" + grouping
                combined = await job.decision.perform(self, job, "summarize", instruction, tuple(job.notes))
        if not self._current(job, rev) or not self._valid_parents(job):
            raise ValueError("source_changed")
        if job.export:
            job.tool = "export_summary"
            await self._export(job, rev, None, combined)
        else:
            if request.table:
                combined += "\n\n编号\t论文\t年份\t摘要\n" + "\n".join(
                    f"[{i}]\t{n.title}\t{n.year or '—'}\t{n.note}" for i, n in enumerate(job.notes, 1))
            job.answer, job.stage = combined, "complete"
            self._publish(job)

    async def _continue_result(self, job, rev, source, resolve, failure, *, combined="", groups=()):
        """One bound source set, one validated tool, at most one text-only GPT repair."""
        def valid():
            return (self._current(job, rev) and self._valid_parents(job) and
                    (bool(job.collection) or (source.stage == "complete"
                     and job.source == (source.id, source.rev) and self.jobs.get(source.id) is source)))

        payload = dict(utterance=job.spec.goal, task_id=job.id, count=job.spec.count,
                       scope="resolve_result" if resolve else "previous_result",
                       **(source.context() if source else dict(sources=list(map(list, job.parents)),
                                                              material=material(job.notes), result_type="collection")))
        allowed = (resolve or "refine_result",)
        if resolve:
            if not failure and (not job.collection or job.collection.review):
                failure = recovery.ExecutionResult("resolve_result", "context_unresolved", 0, stage="resolution")
                recovery.report(self.log, failure, stage="resolution", route="context",
                                request=job.id, source=job.source, candidates=len(job.parents) or 1, task=job.id)
            if failure:
                payload["failure"] = failure.feedback()
        if not self.enabled:
            job.stage = "preview"
            self._publish(job)
            return
        job.stage = "routing"
        self._publish(job)
        operations = ()
        if job.collection and job.collection.pick:
            operations = ("select_papers", "summarize")
            payload["select_count"] = job.collection.pick
        elif (job.collection and job.collection.synthesize) or (not job.collection and allowed == ("refine_result",)):
            operations = ("summarize",)
        payload["delivery"] = list(job.spec.steps) or (["export_summary"] if job.export else [])

        def propose(decision, _):
            job.decision, job.tool = decision, decision.tool
            return dict(task_id=job.id, status="declined" if decision.tool == "decline" else "pending_validation")

        try:
            await delegation.choose(self, job, payload, allowed, valid, propose, operations=operations, result=True)
            if not valid():
                raise ValueError("source_changed")
            if not job.decision or job.tool == "decline":
                raise ValueError("result_declined")
            if job.collection:
                await self._finish_collection(job, rev, combined, groups)
            elif job.tool == "export_summary":
                job.export = True
                await self._export(job, rev, source)
            else:
                await self._run(job, rev, previous_answer=source.answer)
        except Exception as exc:
            if self._current(job, rev):
                job.stage, job.error = "blocked", error_message(exc)
                self._publish(job)

    async def _dispatch(self, job, rev, source=None, resolve="", failure=None):
        spec = job.spec
        if spec.steps:
            # The semantic plan binds delivery. It cannot pick a worker.
            if not self.enabled or not self.save_report:
                job.stage = "preview" if not self.enabled else "blocked"
                job.error = "" if not self.enabled else "export_disabled"
                self._publish(job)
                return
        if source:
            if source.stage not in END and source.rev == job.source[1]:
                await source.finished.wait()
            if not self._current(job, rev):
                return
            if (not self._valid_parents(job) or source.stage != "complete" or job.source != (source.id, source.rev)
                    or len(source.notes) != spec.count or self.jobs.get(source.id) is not source):
                job.stage, job.error = "blocked", "source_changed"
                self._publish(job)
                return
            job.notes = list(source.notes)
            if job.export:
                await self._export(job, rev, source)
            else:
                await self._continue_result(job, rev, source, resolve, failure)
            return
        # Always present the full goal. The trusted operands and delivery
        # constraints are separate from the model's choice of worker.
        payload = dict(utterance=spec.goal, task_id=job.id, count=spec.count, delivery=list(spec.steps),
                       scope="public_papers" if spec.topic else "text_only")
        if spec.topic:
            payload["topic"] = spec.topic
            if spec.platform:
                payload["platform"] = spec.platform
            if rev > 1:
                payload.update(bound_keywords=job.keywords, since=spec.since, retained=len(job.notes))
        else:
            payload["items"] = spec.items
        operations = ("read" if spec.topic else "analyze", "summarize")
        allowed = ("parallel_tasks", "delegate_task") if spec.count > 1 else ("delegate_task",)

        def valid():
            return self._current(job, rev) and job.stage == "routing" and job.decision is None

        def commit(decision, words):
            job.decision, job.tool = decision, decision.tool
            if job.tool == "decline":
                job.stage, job.error = "blocked", "declined"
            elif not self.enabled:
                job.stage = "preview"
            else:
                if rev == 1:
                    job.keywords = spec.topic if spec.platform else words
                    for term in (spec.venue, str(spec.year) if spec.year else ""):
                        if term and term.casefold() not in job.keywords.casefold():
                            job.keywords += " " + term
                job.stage = "searching" if spec.topic else "working"
                job.runner = self._spawn(self._run(job, rev))
            self._publish(job)
            return dict(task_id=job.id, revision=rev, status=job.stage)

        try:
            await delegation.choose(self, job, payload, allowed, valid, commit, operations=operations)
        except Exception as exc:
            if self._current(job, rev) and job.stage == "routing":
                job.stage, job.error = "blocked", error_message(exc)
                self._publish(job)

    async def _export(self, job, rev, source, combined=""):
        """Only the local app can commit a new file, never a model tool call."""
        from .notes import paper_summary
        job.stage = "exporting"
        self._publish(job)
        try:
            if not self.enabled or self.save_report is None:
                raise ValueError("export_disabled")
            answer = source.answer if source else combined
            opts = {"table": True} if job.collection and job.collection.table else {}
            data = await asyncio.to_thread(paper_summary, answer, tuple(job.notes), **opts)
            if not self._current(job, rev):
                return
            if (job.spec.previous and (not (parent := self.jobs.get(job.spec.previous[0]))
                    or parent.rev != job.spec.previous[1] or parent.stage != "complete")):
                raise ValueError("source_changed")
            if (not self._valid_parents(job) or source and (source.rev != job.source[1]
                    or source.stage != "complete" or self.jobs.get(source.id) is not source)):
                raise ValueError("source_changed")
            # No await between the revision check and the exclusive new-file write.
            from pathlib import Path
            path = Path(self.save_report(data))
            job.output = Output(job.id, job.rev, source.id if source else 0, path, Output.stamp(path),
                                tuple(i for i, _ in job.parents))
            job.document = str(path)
            self.outputs[job.id] = job.output
            job.answer, job.stage = answer, "complete"
        except Exception as exc:
            if not self._current(job, rev):
                return
            job.stage = "blocked"
            job.error = error_message(exc)
            if job.error == "unavailable":
                job.error = "export_failed"
        self._publish(job)

    def interrupt_controls(self):
        # Revoke uncommitted control proposals without cancelling submitted jobs.
        self.cancel_epoch += 1

    def cancel(self, target, reason="task_cancel"):
        if target == "all":
            # Also invalidate a pending update to an already completed job.
            self.cancel_epoch += 1
        for job in list(self.jobs.values()):
            if (job.id == target or target == "all") and job.stage not in END:
                job.rev += 1
                job.stage = "cancelled"
                job.error = reason
                job.runner.cancel()
                job.workers.clear()
                self._publish(job)

    def command(self, cmd, text, *, failure=None):
        name, target, changes = cmd
        if self.closed:
            return
        if target == "all":
            self.cancel("all", "voice_stop")
            return
        if name == "paper_collection":
            return self._collection_request(changes, text, failure)
        if name in ("refine_result", "export_summary", "resolve_result"):
            resolve = changes.get("operation", "")
            papers = (resolve or name) == "export_summary" or bool(re.search("论文|文献|篇", text))
            try:
                job = result_source(self.jobs, target, papers)
            except ValueError:
                self._reject(name, "ambiguous_source")
                return
            if not job:
                self._reject(name, "source_missing")
                return
            requested = paper_context.requested_count(text)
            if requested and requested != job.spec.count:
                if (not target and job.spec.count < requested and papers and job.spec.topic and not resolve
                        and len([j for j in self.jobs.values() if j.spec.topic]) > 1):
                    operation = resolve or name
                    return self._collection_request(paper_context.Request(
                        count=requested, export=operation == "export_summary",
                        synthesize=operation == "refine_result", review=bool(resolve)), text, failure)
                self._reject(name, "count_mismatch", f"任务 {job.id} 有 {job.spec.count} 项，请确认篇数或任务编号",
                             source=(job.id, job.rev))
                return
            return self.submit(Spec(text, job.spec.count), source=job, export=name=="export_summary",
                               resolve=resolve, failure=failure)
        active = [j for j in self.jobs.values() if j.stage not in END]
        if not target and len(active) > 1:
            self._reject(name, "ambiguous_source")
            return
        job = self.jobs.get(target) if target else (active[-1] if active else next(reversed(self.jobs.values()), None))
        if not job:
            self._reject(name, "source_missing", "没有对应的后台任务")
            return
        if name == "update_task" and not target and job.source:
            # "再加一篇" after a summary still refers to the research job.
            while job.source:
                source = self.jobs.get(job.source[0])
                if not source or source.rev != job.source[1]:
                    self._reject(name, "source_changed")
                    return
                job = source
        if name == "cancel_task" and "停止" in text:
            # Explicit stop is local, even during a network outage.
            self.cancel(job.id)
            return
        self._spawn(self._control(job, job.rev, name, changes, text, self.cancel_epoch))

    def _collection_request(self, request, text, failure):
        try:
            parents = paper_context.bind(self.jobs, request)
        except ValueError as exc:
            self._reject("paper_collection", str(exc))
            return
        return self.submit(Spec(text, request.count or sum(j.spec.count for j in parents)),
                           collection=request, parents=parents, failure=failure)

    async def _control(self, job, rev, name, changes, text, epoch):
        def valid():
            return (not self.closed and epoch == self.cancel_epoch and rev == job.rev
                    and self.jobs.get(job.id) is job)

        def commit(decision, _):
            tool = decision.tool
            if tool == "decline":
                self._reject(name, "declined")
                return dict(status="declined")
            if tool == "get_progress":
                self.emit("agent_notice", f"任务 {job.id}  {job.label()}  {len(job.notes)}/{job.spec.count}")
            elif tool == "cancel_task":
                self.cancel(job.id)
            elif tool == "update_task":
                spec = job.spec
                count = changes.get("count", spec.count + changes.get("add", 0))
                if (not spec.topic or not 1 <= count <= 5 or not self.enabled
                        or not job.keywords or job.stage in ("cancelled", "routing")):
                    self._reject(name, "unsupported_update", "仅可调整已启动的论文任务，篇数为 1 至 5")
                    return dict(status="unsupported")
                if job.stage in END and sum(j.stage not in END for j in self.jobs.values()) >= 3:
                    self._reject(name, "limit")
                    return dict(status="busy")
                since = date.today().year - changes["years"] + 1 if "years" in changes else spec.since
                job.runner.cancel()
                job.finished.set()
                job.finished = asyncio.Event()
                job.rev += 1
                # Count changes are not a second permission to write or open.
                job.spec = replace(spec, count=count, since=since, steps=(), assignment=None)
                job.output, job.document, job.opening = None, "", ""
                self.outputs.pop(job.id, None)
                job.proceed = None
                job.notes = [n for n in job.notes if n.year >= since][:count]
                job.answer = job.error = ""
                job.workers.clear()
                job.tool, job.decision = "", None
                job.fallbacks = 0
                job.stage, job.started = "routing", clock()
                self._publish(job)
                job.runner = self._spawn(self._dispatch(job, job.rev))
            return dict(status=job.stage, task_id=job.id, completed=len(job.notes), total=job.spec.count)

        try:
            payload = dict(scope="task_control", task_id=job.id, utterance=text, change=changes, status=job.stage)
            await delegation.choose(self, job, payload, (name,), valid, commit)
        except Exception as exc:
            if not self.closed and epoch == self.cancel_epoch and job.rev == rev:
                self._reject(name, error_message(exc))

    async def _run(self, job, rev, *, previous_answer=""):
        spec = job.spec
        decision = job.decision
        goal = spec.goal if rev == 1 else (f"{spec.goal}\n最新有效篇数为 {spec.count}，覆盖原篇数。"
                                         + (f"只纳入 {spec.since} 年及以后的文献。" if spec.since else ""))
        try:
            async with asyncio.timeout(165):
                if (not self._current(job, rev) or not decision or decision.revision != rev
                        or "summarize" not in decision.operations):
                    raise ValueError("unexpected_proposal")
                if spec.topic and len(job.notes) < spec.count:
                    async with self.library() as lib:
                        if self.can_resume and isinstance(lib, Library):
                            lib.assist = lambda stage, reason: self._assist(job, rev, stage, reason)
                        urls = await lib.search(job.keywords, spec.count + 3,
                                                **({"platform": spec.platform} if spec.platform else {}))
                        known = {note.url for note in job.notes}
                        todo = list(dict.fromkeys(url for url in urls if url not in known))
                        await self._batch(job, rev, goal, todo, lib)
                elif not spec.topic and not job.source:
                    await self._batch(job, rev, goal, list(spec.items), None)
                if not self._current(job, rev):
                    return
                if len(job.notes) != spec.count:
                    raise ValueError("missing_evidence")
                job.stage = "summarizing"
                self._publish(job)
                context = dict(followup=True, previous_answer=previous_answer) if job.source else {}
                async with self.slots:
                    answer = await decision.perform(self, job, "summarize", goal, tuple(job.notes), **context)
                if self._current(job, rev):
                    if job.source:
                        source = self.jobs.get(job.source[0])
                        if not source or source.rev != job.source[1] or not self._valid_parents(job):
                            raise ValueError("source_changed")
                    if spec.steps:
                        job.answer = answer
                        await self._export(job, rev, None, combined=answer)
                        return
                    job.answer, job.stage = answer, "complete"
                    self._publish(job)
        except Exception as exc:
            if self._current(job, rev):
                job.stage, job.error = "blocked", error_message(exc)
                self._publish(job)

    async def _batch(self, job, rev, goal, queue, lib):
        decision = job.decision
        limit = 3 if decision.tool == "parallel_tasks" else 1
        label_model = "Gemini" if decision.provider == "gemini" else "GPT"
        job.stage = "working"
        attempts = 0
        seen = set()
        access = []
        resumed = False
        for n in job.notes:
            seen.update((n.url, n.title.casefold()))
        async def worker(label, item):
            def progress(state):
                if not self._current(job, rev):
                    raise asyncio.CancelledError
                job.workers[label] = state
                self._publish(job)
            progress("排队")
            async with self.slots:
                if lib:
                    progress("读取检索片段" if job.spec.platform == "scholar" else "读取摘要")
                    try:
                        article = await lib.read(item)
                    except Exception as exc:
                        reason = error_message(exc)
                        if reason in ("source_limited", "source_unavailable", "source_denied", "source_verification"):
                            access.append((item, reason))
                            progress(MESSAGES[reason])
                            return None
                        progress("页面不可读")
                        return None
                    if not job.spec.matches(article):
                        progress("会议或年份未核实")
                        return None
                    if article.url in seen or article.title.casefold() in seen:
                        progress("重复来源")
                        return None
                    seen.update((article.url, article.title.casefold()))
                    progress(label_model + (" 核对片段" if job.spec.platform == "scholar" else " 核对摘要"))
                    try:
                        evidence = await decision.perform(self, job, "read", goal, article)
                        verdict = "supported" if evidence else "irrelevant"
                    except ValueError as exc:
                        if str(exc) != "missing_evidence":
                            raise
                        evidence = None
                        verdict = "unverified_quote"
                    self.log.write("agent_evidence", dict(task=job.id, revision=rev,
                                   decision=decision.request, status=verdict))
                else:
                    progress(label_model + " 分析")
                    evidence = await decision.perform(self, job, "analyze", item)
                if not self._current(job, rev):
                    return
                if not evidence:
                    progress("未通过核实")
                elif lib and any(old.quote == evidence.quote for old in job.notes):
                    progress("重复来源")
                else:
                    job.notes.append(evidence)
                    if not lib:
                        job.notes.sort(key=lambda n: job.spec.items.index(n.title))
                    progress("已核实" if lib else "已完成")

        while queue and self._current(job, rev) and len(job.notes) < job.spec.count:
            width = min(limit, job.spec.count-len(job.notes), len(queue), job.spec.count+4-attempts)
            if width <= 0:
                break
            labels = [str(i+1) for i in range(attempts, attempts+width)]
            attempts += width
            tasks = [asyncio.create_task(worker(k, queue.pop(0))) for k in labels]
            try:
                await asyncio.gather(*tasks)
            finally:
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
            if access and self._current(job, rev) and len(job.notes) < job.spec.count:
                # Do not let a rate limit turn into repeated reads or a bogus
                # missing-evidence error. Retain the successful peer results.
                item, reason = access[0]
                if resumed or not job.spec.platform or not isinstance(lib, Library):
                    raise ValueError(reason)
                await lib.resume_read(item, reason)
                resumed = True
                queue[:0] = [url for url, _ in access]
                attempts -= len(access)
                access.clear()

    async def close(self):
        self.closed = True
        self.outputs.clear()
        self.cancel("all", "session_closed")
        for task in tuple(self.pending):
            if not task.cancelling():
                task.cancel()
        await asyncio.gather(*tuple(self.pending), return_exceptions=True)
        # Already completed tasks may still have queued done callbacks.
        self.pending.clear()
        self.gpt.close()
