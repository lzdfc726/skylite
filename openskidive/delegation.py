"""The only policy for choosing and invoking Phase 3 background workers."""
from dataclasses import dataclass

from websockets.exceptions import ConnectionClosed

from . import recovery
from .model_router import review_reason


RECOVERABLE = (ValueError, TimeoutError, ConnectionError, ConnectionClosed)
CONTENT_ERRORS = {"missing_evidence", "missing_citation", "invalid_selection"}
WORKERS = {
    "live_task": ("gemini", {"read", "analyze", "select_papers", "summarize"}),
    "delegate_task": ("gpt", {"read", "analyze", "select_papers", "summarize"}),
    "parallel_tasks": ("gpt", {"read", "analyze", "summarize"}),
    "refine_result": ("gpt", {"select_papers", "summarize"}),
    "analyze_result": ("gpt", {"answer"}),
}


@dataclass(frozen=True)
class Decision:
    task: int
    revision: int
    request: str
    tool: str
    operations: tuple
    reason: str = ""

    def __post_init__(self):
        if self.operations and (self.tool not in WORKERS or not set(self.operations) <= WORKERS[self.tool][1]):
            raise ValueError("unexpected_proposal")

    @property
    def provider(self):
        if not self.operations:
            return ""
        return WORKERS[self.tool][0]

    @property
    def route(self):
        if self.reason:
            return "review"
        return "delegated" if self.provider == "gpt" else "direct"

    def record(self, agents):
        agents.log.write("agent_decision", dict(task=self.task, revision=self.revision, request=self.request,
                         tool=self.tool, operations=self.operations, provider=self.provider,
                         route=self.route, reason=self.reason))

    async def perform(self, agents, job, operation, *args, **kwargs):
        """A grant is scoped to one task revision and the declared operations only."""
        def verify():
            if (not agents.enabled or agents.closed or agents.jobs.get(self.task) is not job
                    or job.rev != self.revision or not agents._valid_parents(job)):
                raise ValueError("source_changed")
            if job.source:
                parent = agents.jobs.get(job.source[0])
                if not parent or parent.rev != job.source[1] or parent.stage != "complete":
                    raise ValueError("source_changed")
            if operation not in self.operations:
                raise ValueError("unexpected_proposal")
            if operation == "answer":
                if job.stage != "complete" or self.tool != "analyze_result":
                    raise ValueError("source_changed")
            elif job.decision is not self or not agents._current(job, self.revision):
                raise ValueError("source_changed")

        async def invoke(provider, reason="", inputs=args):
            verify()
            if reason:
                job.fallbacks += 1
                agents._publish(job)
            serial = agents._serial(job, provider)
            agents.log.write("agent_operation", dict(task=self.task, revision=self.revision,
                             decision=self.request, request=serial, operation=operation,
                             provider=provider, route="fallback" if reason else self.route,
                             reason=reason or self.reason))
            worker = agents.live if provider == "gemini" else agents.gpt
            result = await getattr(worker, operation)(serial, *inputs, **kwargs)
            verify()
            return result

        try:
            return await invoke(self.provider)
        except RECOVERABLE as exc:
            reason = review_reason(exc)
            if isinstance(exc, ValueError) and str(exc) in CONTENT_ERRORS:
                reason = str(exc)
            if (self.provider == "gpt" and operation == "summarize" and job.collection
                    and reason in ("missing_citation", "invalid_contract")):
                # This is a formatting repair within the same delegated step.
                # It does not create another decision or authorize a new action.
                verify()
                failed = recovery.ExecutionResult("refine_result", reason, 0, category="planning")
                recovery.report(agents.log, failed, stage="synthesis", route="gpt", task=job.id,
                                reason="invalid_summary", candidates=len(job.notes))
                instruction = args[0] + f"\n上次回复校验失败。请以规定 JSON 格式返回，逐一引用 [1] 到 [{len(job.notes)}]。"
                return await invoke("gpt", reason, (instruction, *args[1:]))
            if self.provider != "gemini" or not reason:
                raise
        # A failed read-only operation can be reviewed once. Never rerun the
        # search, change the scope or repeat delivery. An irrelevant hit is a
        # valid negative result and never reaches this branch.
        return await invoke("gpt", reason)


async def choose(agents, job, payload, allowed, valid, commit, *, operations=(), result=False):
    """Ask Live first. Commit at most one validated answer, including on lost ACK."""
    rev = job.rev
    payload = dict(payload, revision=rev, operations=list(operations))
    tools = (*allowed, "live_task") if operations else allowed
    offered = (*tools, "request_planning") if result else tools
    # A bound plan can name the worker in the same tool call. Never ask a
    # second classifier to reinterpret a confirmed document or navigation step.
    assignment = job.spec.assignment if operations and rev == 1 else None
    request = assignment.request if assignment else agents._serial(job, "gemini")
    committed = False
    requested = False

    def accept(name, words, *, reason=""):
        nonlocal committed, requested
        if committed or not valid():
            return dict(status="superseded")
        if not reason and requested:
            raise ValueError("unexpected_proposal")
        if not reason and name == "request_planning" and result:
            requested = True
            return dict(task_id=job.id, status="pending_validation")
        permitted = allowed if reason and not assignment else tools
        if name not in (*permitted, "decline"):
            raise ValueError("unexpected_proposal")
        committed = True
        decision = Decision(job.id, rev, request, name, () if name == "decline" else operations, reason)
        decision.record(agents)
        return commit(decision, words)

    if assignment:
        if result and allowed == ("refine_result",):
            tools = ("delegate_task", "live_task")
        accept(assignment.tool, assignment.keywords, reason=assignment.reason)
        return
    try:
        await agents.dispatcher.choose(request, payload, offered, accept)
        if not committed and valid():
            raise ValueError("request_planning" if requested else "missing_proposal")
        return
    except RECOVERABLE as exc:
        if committed:
            return
        reason = review_reason(exc)
        if not reason or not agents.enabled:
            raise
    if not valid():
        return
    failed = recovery.ExecutionResult("resolve_result" if result else "dispatch", reason, 0,
                                      category="planning", stage="gemini")
    recovery.report(agents.log, failed, stage="gemini", route="gpt", request=job.id, task=job.id,
                    source=job.source, candidates=len(job.parents) or 1, reason="review_needed")
    if result:
        job.stage = "resolving"
        agents._publish(job)
    async with agents.slots:
        if not valid():
            return
        previous, request = request, agents._serial(job, "gpt")
        agents.log.write("agent_review", dict(task=job.id, revision=rev, decision=previous,
                         request=request, reason=reason, scope=payload["scope"]))
        if result:
            name = await agents.gpt.resolve_result(request, dict(payload, dispatch=failed.feedback()), allowed)
            name, words = ("decline" if name == "stop" else name), ""
        else:
            name, words = await agents.gpt.choose(request, dict(payload, failure=failed.feedback()), allowed)
        accept(name, words, reason=reason)
