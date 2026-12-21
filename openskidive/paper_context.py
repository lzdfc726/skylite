"""Bind references to paper sets in this session. No desktop or file operations."""
from dataclasses import dataclass
import re
import unicodedata

from .agent_browser import canonical


@dataclass(frozen=True)
class Request:
    count: int = 0
    tasks: tuple = ()
    groups: tuple = ()
    recent: int = 0
    all_papers: bool = False
    export: bool = False
    table: bool = False
    synthesize: bool = False
    pick: int = 0
    review: bool = False


_NUM = r"(?:[0-9]{1,4}|[零一二两三四五六七八九十百]{1,6})"
_COUNT = re.compile(rf"({_NUM})篇(?!综述|摘要|报告|总结|文档|小结)")
_TASK = re.compile(rf"任务({_NUM})号?")
_GROUP = re.compile(rf"第({_NUM})组")
_RECENT = re.compile(rf"(?<![第零一二两三四五六七八九十百0-9])({_NUM})(?:个任务|组|批|次检索|次搜索)")
_PICK = re.compile(rf"(?:挑|选|筛选|筛|推荐)(?:选)?出?(?:最(?:相关|重要|合适|有价值)的?)?({_NUM})篇")
_ALL = re.compile(r"所有|全部|各组|每组|各个任务|每个任务|(?:研究|检索|搜索)结果(?:都|一起)?(?:合并|整合)")
_PAPER = re.compile(r"论文|文章|文献|研究结果|检索结果|检索到的|摘要|综述|篇(?:中|里|的|整|汇|合|写|做|导)")
_FILE = re.compile(r"word|文档|文件|报告", re.I)
_NEW = re.compile(r"(?:整理|汇总|总结|合并|整合|归纳|编写|汇编|做|写|制|生成|导出|保存|转|打包|编排|弄)"
                  r"(?:在一起|到一起|一下)?(?:成|为|出|到(?=一个|一份|新))?(?:新建)?(?:一[份个篇])?(?:新的?)?"
                  r"(?:word)?(?:中文|英文)?(?:摘要|总结|综述|汇编|对比|表格|论文)*"
                  r"(?:word|文档|文件|报告)(?:文档|文件|表格)?(?:吧|好吗)?$", re.I)
_UNSAFE = re.compile(r"发往|转给|寄给|传给|共享|替换|删除|拷贝|复制|移动|另存|追加|原文档|"
                     r"找|查|检索(?!结果|到的)|"
                     r"新搜|重新搜|不要|不能|不必|勿|不准|拒绝|"
                     r"修改|编辑|撤销|算了|不想|不需要|并非|别|禁止|邮件|转发|打印|下载|网盘|"
                     r"写入|放入|放到|存入|写到|存到|粘到|粘进|\.|@|:|：|[\"'<>]|[a-z]:", re.I)
_ANALYZE = re.compile(r"对比|比较|分析|综述|综合|差异|异同|筛选|挑出|选出|最相关|推荐|总结|归纳|提炼")
_TRANSFORM = re.compile(r"合并|汇总|归纳|整理|整合|汇编|对比|比较|分析|综述|总结|表格|提炼|挑|选|推荐|筛|生成|写成|做成|导出|保存成|打包")
_INDIRECT = re.compile(r"(?:需要|想要|给我|来|弄)(?:成)?一(?:份|个)(?:新的?)?(?:word|文档|报告)(?:文档|文件)?(?:吧|好吗)?$", re.I)
_DIGITS = {c: i for i, c in enumerate("零一二三四五六七八九")}
_DIGITS["两"] = 2


def number(text):
    if text.isascii():
        return int(text)
    if text in _DIGITS:
        return _DIGITS[text]
    m = re.fullmatch(r"(?:([一二两三四五六七八九])百零?)?(?:([一二两三四五六七八九]?)十)?([一二两三四五六七八九])?", text)
    if not m:
        return 0
    return (100*_DIGITS.get(m[1], 0) + (10*_DIGITS.get(m[2], 1) if m[2] is not None else 0)
            + _DIGITS.get(m[3], 0))


def requested_count(text):
    match = _COUNT.search(re.sub(r"\s+", "", text))
    return number(match[1]) if match else 0


def parse(raw, *, local_document=False, research_page=False, single=False):
    """Recognize a bounded set operation. An existing file or search is never a set."""
    raw = raw.strip("。！!？?，,")
    new_file = _NEW.search(raw) or _INDIRECT.search(raw)
    if _UNSAFE.search(raw) or not (_TRANSFORM.search(raw) or new_file):
        return
    # Normalize compact lists without treating a count of tasks as an ID.
    raw = re.sub(rf"(任务{_NUM})((?:[、和及,，]{_NUM})+)(?=的|中|里|$)", lambda m:
                 m[1]+re.sub(r"([、和及,，])", r"\1任务", m[2]), raw)
    tasks = tuple(map(number, _TASK.findall(raw)))
    groups = tuple(map(number, _GROUP.findall(raw)))
    recent = _RECENT.search(raw)
    all_papers = bool(_ALL.search(raw))
    pick = _PICK.search(raw)
    counts = _COUNT.findall(raw[:pick.start()] if pick else raw)
    if not (_PAPER.search(raw) or len(tasks) > 1 or len(groups) > 1 or recent
            or all_papers and "任务" in raw and "结果" in raw):
        return
    if ("任务" in raw and not (tasks or recent or all_papers)
            or not (tasks or groups or recent or all_papers or counts)):
        return
    if (len(counts) > 1 or (tasks and groups) or (recent and (tasks or groups))
            or len(_RECENT.findall(raw)) > 1 or not all((*tasks, *groups))
            or any(not number(v) for v in counts)
            or (recent and not number(recent[1])) or (pick and not number(pick[1]))):
        return
    count = number(counts[0]) if counts else 0
    # Preserve the single-result resolver for its existing commands.
    if not (all_papers or groups or recent or len(tasks) > 1 or pick or (count and not single)):
        return
    if (local_document or research_page) and not (tasks or groups or recent or count > 1
                                                  or re.search("刚才|上面|之前|检索结果|前面", raw)):
        return
    if not (tasks or groups or recent) and not re.search("论文|文献|文章|检索结果|研究结果|篇|任务的?结果", raw):
        return
    export = bool(_FILE.search(raw))
    if export and (not new_file or re.search(r"文档|文件|报告|word", raw[:new_file.start()], re.I)):
        return
    return Request(count=count, tasks=tasks, groups=groups, recent=number(recent[1]) if recent else 0,
                   all_papers=all_papers, export=export, table=bool(re.search("表格|对比表|列表", raw)),
                   synthesize=bool(_ANALYZE.search(raw)), pick=number(pick[1]) if pick else 0,
                   review=bool(_INDIRECT.search(raw)) or not bool(_TRANSFORM.search(raw)))


def bind(jobs, request):
    """Resolve before scheduling. Never fill gaps by taking a subset of a task."""
    roots = [j for j in jobs.values() if j.spec.topic and not j.source and not j.export]
    if request.tasks:
        by_id = {j.id: j for j in roots}
        if len(set(request.tasks)) != len(request.tasks) or any(t not in by_id for t in request.tasks):
            raise ValueError("source_missing")
        selected = [by_id[t] for t in request.tasks]
    elif request.groups:
        if len(set(request.groups)) != len(request.groups) or any(g > len(roots) for g in request.groups):
            raise ValueError("source_missing")
        selected = [roots[g-1] for g in request.groups]
    elif request.recent:
        if len(roots) < request.recent:
            raise ValueError("source_missing")
        selected = roots[-request.recent:]
    elif request.count and not request.all_papers:
        selected, n = [], 0
        for job in reversed(roots):
            selected.append(job)
            n += job.spec.count
            if n >= request.count:
                break
        selected.reverse()
    else:
        selected = roots
    if not selected:
        raise ValueError("source_missing")
    if any(j.stage in ("cancelled", "blocked", "preview") for j in selected):
        raise ValueError("source_changed")
    return tuple(selected)


def collect(jobs):
    """Reindex all local citations, grouping by original task in stable order."""
    papers, urls, titles, sections, groups = [], {}, {}, [], []
    for job in jobs:
        if job.stage != "complete" or len(job.notes) != job.spec.count or not job.answer:
            raise ValueError("source_changed")
        indices = {}
        for i, item in enumerate(job.notes, 1):
            url = canonical(item.url)
            title = " ".join(unicodedata.normalize("NFKC", item.title).casefold().split())
            if not title or not item.quote.strip() or not item.note.strip():
                raise ValueError("missing_evidence")
            index = urls.get(url) or titles.get(title)
            if not index:
                papers.append(item)
                index = len(papers)
            urls[url] = titles[title] = index
            indices[str(i)] = index
        groups.append((job.id, tuple(indices.values())))
        cites = re.compile(r"\[(\d+)\]")
        if set(cites.findall(job.answer)) == set(indices):
            body = cites.sub(lambda m: f"[{indices[m[1]]}]", job.answer)
        else:
            # Drop an unverified narrative; retain only the individual evidence.
            body = "\n".join(f"[{n}] {papers[n-1].note}" for n in dict.fromkeys(indices.values()))
        sections.append(f"任务 {job.id}\n{body}")
    return tuple(papers), "\n\n".join(sections), tuple(groups)
