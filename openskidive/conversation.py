"""Read-only conversation decisions. No desktop, command parsing or file access."""
from dataclasses import dataclass
import re

from .agent_browser import SCHOLAR, canonical

RESPONSES = ("answer", "read_result", "analyze_result")


ROLE = """You supervise a conversation. First determine the user's desired outcome.
A question seeking information is a complete goal. It does not require a desktop action.
For a question you can answer without tools, use kind=answer, target="", done_when=answer,
outcome=the user's full utterance. This kind requires one additional field named text.
Write your actual answer in text in the user's language. Do not echo the question in text.
Your capabilities are conversation, looking up session results, delegated analysis, public
research and supported user-requested desktop operations, subject to execution permissions.
Never invent retrieved results, URLs,
file paths, execution receipts or the contents of a screen. When context is missing,
say what is missing or clarify. Never classify a question as task merely because it
mentions an application, a past action, a document, or a website.
Use desktop actions ONLY for requested changes or interaction with the actual UI.
A question about prior work is different from a request to repeat that work.
Do not answer a request for an action by claiming you performed it."""

READ = """The session catalog contains completed work, newest first. It is independent of
the foreground application. Choose based on the FINAL answer the user needs:
1. analyze_result for any inference, computation, comparison, explanation, ranking,
   or synthesis over stored data. A field lookup only returns raw values and CANNOT
   answer a derived question such as a difference or ratio. This explicitly delegates to a
   read-only GPT analyst. Omit field. Do not start a search or propose a desktop operation.
2. read_result only when directly returning a stored field fully answers the request.
For BOTH choices target=the exact catalog id, outcome=the whole utterance, done_when=answer.
- item: one-based row number as a decimal string, or empty for the whole result.
  Ordinals select existing items, not the number of items to search for.
- field (read_result only): copy a field from the catalog to return its actual value locally. To return
  that field for all rows, omit item. Use url for the actual source address.
  When only the item changes, keep the same field as last_read. Omitting field inherits
  that selection. For a different goal, choose the correct kind again.
Respect explicit task numbers, document bindings and the previous selection. Resolve
ellipsis using the last read when appropriate. For an unqualified reference prefer
the latest relevant result. Never invent missing fields or switch to desktop interaction.
A user explicitly asking to operate the desktop still needs an action plan."""


@dataclass(frozen=True)
class Answer:
    text: str
    task: int = 0
    revision: int = 0
    item: int = 0
    field: str = ""


@dataclass(frozen=True)
class Read:
    task: int
    revision: int
    item: int
    field: str
    analyze: bool = False


@dataclass(frozen=True)
class Entry:
    task: int
    revision: int
    count: int
    kind: str
    fields: tuple
    columns: tuple
    document: bool
    last: tuple = ()

    @property
    def key(self):
        return f"r{self.task}v{self.revision}"

    def describe(self):
        # Only metadata goes into a routing call. No title, link, path, draft or excerpt.
        return dict(id=self.key, task=self.task, type=self.kind, fields=self.fields,
                    items=self.count, item_fields=self.columns, selected_document=self.document,
                    **({"last_read": dict(item=self.last[0], field=self.last[1])} if self.last else {}))


def current(agents, job):
    if (agents.closed or not agents.enabled or not job or job.stage != "complete"
            or not agents._valid_parents(job) or len(job.notes) != job.spec.count or not job.answer):
        return False
    if job.source:
        parent = agents.jobs.get(job.source[0])
        if not parent or parent.rev != job.source[1] or parent.stage != "complete":
            return False
    return True


def catalog(agents, document):
    entries = []
    last = getattr(agents, "last_read", None)
    for job in sorted(agents.jobs.values(), key=lambda j: (j.completed_at, j.id), reverse=True):
        if not current(agents, job):
            continue
        columns = tuple(k for k in ("title", "url", "year", "quote", "note")
                        if any(getattr(row, k, None) for row in job.notes))
        fields = ("summary", "count") + (("filename",) if job.output else ())
        entries.append(Entry(job.id, job.rev, len(job.notes), job.context()["result_type"],
                             fields, columns, bool(job.output and job.output.path == document),
                             (last.item, last.field) if last and (last.task,last.revision)==(job.id,job.rev) else ()))
    return tuple(entries)


def plain(text):
    # Model text is displayed only. Addresses must come from registered evidence.
    return bool(text.strip()) and not re.search(r"https?://|www\.|file:|[a-z]:[\\/]", text, re.I)


def bind(entries, target, item, field, *, analyze=False):
    entry = next((e for e in entries if e.key == target), None)
    if not entry:
        raise ValueError("answer_source")
    if item and (not re.fullmatch(r"[1-9][0-9]{0,3}", item) or int(item) > entry.count):
        raise ValueError("answer_item")
    if analyze:
        return Read(entry.task, entry.revision, int(item or 0), "", analyze=True)
    # This is cursor state on a versioned result. No language or keyword
    # matching participates in deciding what the user meant.
    if not field and entry.last and item and entry.last[1] in entry.columns:
        field = entry.last[1]
    if not field or (field not in entry.columns and (item or field not in entry.fields)):
        raise ValueError("answer_field")
    return Read(entry.task, entry.revision, int(item or 0), field)


def project(job, request):
    """Only material from a validated result can supply a literal answer."""
    field = request.field
    if field == "count":
        return str(len(job.notes))
    if field == "summary":
        return job.answer
    if field == "filename":
        return job.output.checked().name
    lines = []
    for i, row in enumerate(job.notes, 1):
        if request.item and i != request.item:
            continue
        value = getattr(row, field, None)
        if field == "url" and value:
            canonical(value)
            if value.startswith(SCHOLAR):
                value = "谷歌学术题名检索链接（未核实原文地址）\n" + value
        lines.append(f"[{i}] {value or '该项没有已核实的记录'}")
    return "\n".join(lines)


async def consult(agents, request, question, *, serial):
    job = agents.jobs.get(request.task)

    def valid():
        return (agents.jobs.get(request.task) is job and current(agents, job)
                and job.rev == request.revision)

    if not valid():
        return Answer("这份结果已更新或失效，无法核对原来的内容。")
    try:
        if request.field:
            text = project(job, request)
        elif request.analyze:
            from .delegation import Decision
            # Synthesis has no action tools, no paths and no access to the desktop.
            rows = [dict(index=i, title=row.title, year=row.year, excerpt=row.quote, note=row.note)
                    for i, row in enumerate(job.notes, 1) if not request.item or i == request.item]
            async with agents.slots:
                if not valid():
                    return Answer("这份结果已更新，请按新版重新提问。")
                decision = Decision(job.id, job.rev, f"plan-{serial}", "analyze_result", ("answer",))
                decision.record(agents)
                text = await decision.perform(agents, job, "answer", question, rows,
                                              "" if request.item else job.answer)
        else:
            raise ValueError("answer_field")
    except (ValueError, OSError, TimeoutError):
        return Answer("暂时无法从这份结果核实答案，原结果仍保留在右栏。")
    if not valid():
        return Answer("回答期间结果已更新，请按新版重新提问。")
    return Answer(text, job.id, job.rev, request.item, request.field)
