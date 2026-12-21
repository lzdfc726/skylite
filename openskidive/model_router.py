"""Choose a proposal provider, never an executor. Local actions bypass this module."""
import asyncio
from copy import copy
from dataclasses import replace
import re

from websockets.exceptions import ConnectionClosed

from .metrics import clock
from .live_decision import Jobs
from .providers import Vision
from .objectives import VERSION
from . import conversation, objectives, relay, workflow
from .tasks import EXPLICIT, SENSITIVE, grounded


# Inspect only the current spoken goal. Screen text and prior goals cannot select a provider.
_CONTENT = re.compile(
    r"总结|概括|归纳|提炼|分析|对比|比较|评估|整理成|汇总|归类|生成|撰写|写一|"
    r"起草|润色|改写|优化.{0,6}(?:文章|文档|段落)|翻译|创新点|研究贡献|解释.{0,8}(?:论|文|方法)|"
    r"规划|制定|梳理|做成|列成|制作|分别.{1,24}(?:找|查|搜|读)|"
    r"\b(?:summari[sz]e|summary|analy[sz]e|compare|contrast|evaluate|synthesi[sz]e|"
    r"rewrite|polish|translate|draft|compose|write|plan|research|contributions?)\b", re.I)
_STEPS = re.compile(r"然后|接着|之后再|并且|(?:再|并)(?:把|将|用|从|打开|查找|搜索|提取|选择|筛选)|\b(?:and then|then|after that)\b", re.I)
_LABEL = re.compile(r"^(?:(?:请)?(?:帮我)?(?:点击|点一下|移动到|切换到)|"
                    r"(?:please )?(?:click|move to|switch to)\b)", re.I)
_PLAN_FALLBACK = {"timeout", "connection", "invalid_contract", "session_expired",
                  "missing_proposal", "unexpected_proposal"}


def review_reason(exc):
    """Only for clean failures before any side effect. Never retry a refusal."""
    if isinstance(exc, objectives.InvalidContract):
        if exc.check in ("declined", "research_unsafe_scope", "empty_or_protected", "read_only_scope"):
            return ""
        return "invalid_contract"
    if isinstance(exc, ValueError) and str(exc) in (
            "request_planning", "invalid_proposal", "invalid_arguments", "wrong_request",
            "invalid_intent", "action_mismatch", "ungrounded_candidate"):
        return str(exc)
    reason = failure_reason(exc)
    return reason if reason in _PLAN_FALLBACK else ""


def complex_goal(req):
    # A resolved selector is a grounding operation, even within a larger plan.
    if req.desktop or req.choices or req.app_choices or req.fallback in ("verify_only", "ambiguous_target"):
        return False
    if getattr(req, "web_goal", ""):
        return True
    return complex_text(req.goal)


def complex_text(text):
    goal = EXPLICIT.sub("", text).strip()
    if _STEPS.search(goal):
        return True
    return bool(not _LABEL.match(goal) and _CONTENT.search(goal))


class UnboundAction(ValueError):
    """A proposal rejected before dispatch. Never include the untrusted arguments in logs."""
    def __init__(self, action):
        super().__init__("ungrounded_candidate")
        self.action = action


def failure_reason(exc):
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, (ConnectionError, ConnectionClosed)):
        return "connection"
    if isinstance(exc, ValueError) and str(exc) in (
            "session_expired", "unexpected_proposal", "invalid_intent", "missing_proposal",
            "ungrounded_candidate", "invalid_contract", "stale_request", *relay.ERRORS):
        return str(exc)
    return None


class DecisionRouter:
    """One foreground ticket. Only one candidate can return to the scheduler."""

    def __init__(self, client, args, log, retry_allowed):
        self.log, self.retry_allowed = log, retry_allowed
        self.mode = args.decision
        self.fast_research = getattr(args, "fast_research", False)
        self.primary = "gemini" if self.mode == "auto" else self.mode
        self.budget = min(4., args.timeout * .5)
        self.backends = {}
        self.jobs = Jobs()
        self.hedge_delay = .8

        def backend(name):
            options = copy(args)
            options.decision = name
            vision = Vision(client, options)
            vision.pool.log = log
            return vision

        self.backends[self.primary] = backend(self.primary)
        if self.mode == "auto":
            try:
                self.backends["gpt"] = backend("gpt")
            except ValueError:
                log.write("model_unavailable", dict(provider="gpt", reason="relay_config"))
                print("Auto mode will use Gemini only. Check the GPT relay configuration.")
            else:
                self.backends["gemini"].can_delegate = True

    @property
    def hybrid(self):
        return self.mode == "auto" and "gpt" in self.backends

    @property
    def can_manage(self):
        return "gpt" in self.backends

    def wants_manager(self, req):
        return self.hybrid and complex_goal(req)

    def needs_intake(self, work):
        return self.hybrid and not (work.reviewed or work.receipts or work.issue)

    def prewarm(self):
        if self.primary == "gemini":
            self.backends["gemini"].prewarm()

    def prewarm_game(self):
        # The game page is still loading. Open the exact foreground schema,
        # without sending pixels or requesting a move.
        if self.primary == "gemini":
            actor = self.backends["gemini"]
            actor.pool.prewarm(("propose", ("arrow", "stop"), actor.can_delegate))

    async def close(self):
        await self.jobs.stop()
        for backend in self.backends.values():
            await backend.close()

    async def _invoke(self, provider, stage, reason, *args, req=None, timeout=None):
        meta = dict(provider=provider, stage=stage, reason=reason, protocol=VERSION,
                    request=req.serial if req is not None else None, turn=getattr(req, "turn", None))
        self.log.write("model_route", meta)
        start = clock()
        status = "error"
        try:
            call = getattr(self.backends[provider], stage)(*args)
            if provider == "gemini" and timeout is not None:
                # The SDK may await a WebSocket close even during cancellation.
                # Expire the ownership of the result, independently of that close.
                worker = self.jobs.start(call)
                try:
                    done, _ = await asyncio.wait({worker}, timeout=timeout)
                    if not done:
                        raise TimeoutError
                    result = worker.result()
                finally:
                    if not worker.done():
                        worker.cancel()
            else:
                async with asyncio.timeout(timeout):
                    result = await call
            if stage == "plan_goal":
                if (provider == "gemini" and reason == "semantic" and self.hybrid
                        and getattr(self, "explicit_delegation", False)
                        and result == dict(request_id=str(req.serial), kind="request_planning",
                                           target="", outcome="", done_when="none")):
                    status = "delegated"
                    return workflow.HANDOFF
                try:
                    objectives.bind_plan(req, result)
                except objectives.InvalidContract as exc:
                    if (getattr(self, "explicit_delegation", False) and isinstance(result, dict)
                            and result.get("kind") in ("ignore", "clarify")):
                        raise objectives.InvalidContract("declined") from None
                    if (getattr(req, "conversation", False) and isinstance(result, dict)
                            and result.get("request_id") == str(req.serial)
                            and result.get("kind") in conversation.RESPONSES):
                        raise objectives.InvalidAnswer(exc.check) from None
                    raise
                except ValueError as exc:
                    # The binder can reject an ungrounded app, site or control
                    # before an executor exists. This is a bad proposal, not a
                    # failed desktop action. Never forward provider-supplied text.
                    if str(exc) not in ("invalid_site", "action_mismatch", "invalid_arguments",
                                        "invalid_intent", "invalid_proposal"):
                        raise
                    raise objectives.InvalidContract("unbound_operand") from None
            if reason == "candidate_review":
                from .tool_registry import check_proposal, repair_scope
                if getattr(result, "name", "") not in repair_scope(req):
                    raise UnboundAction(req.failure.action)
                try:
                    check_proposal(result.name, result.args)
                    if result.name == req.failure.action:
                        grounded(req, result.name, result.args)
                except (TypeError, ValueError):
                    raise UnboundAction(req.failure.action) from None
            # A fast answer cannot win the race with a fabricated search or target.
            if (reason in ("interactive", "hedge_slow", "fallback_planning") and req.general and not (
                    req.fallback or req.desktop or req.choices or req.app_choices or req.web_goal)
                    and getattr(result, "name", "") in ("web_search", "open_application", "open_site", "type_text")):
                try:
                    grounded(req, result.name, result.args)
                except ValueError as exc:
                    if str(exc) != "action_mismatch":
                        raise
                    raise UnboundAction(result.name) from None
            status = "delegated" if getattr(result, "name", None) == "request_planning" else "returned"
            return result
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        except Exception as exc:
            status = failure_reason(exc) or "error"
            if isinstance(exc, objectives.InvalidContract):
                meta = dict(meta, check=exc.check)
            raise
        finally:
            self.log.write("model_result", dict(meta, status=status, elapsed_ms=round((clock()-start)*1000)))

    async def prepare(self, req):
        return await self._invoke(self.primary, "prepare", "background", req, req=req)

    async def speculate(self, req, *, draft=False):
        """Text in, validated data out. No tool, screenshot or executor is available."""
        from . import drafts

        async def candidate(provider):
            try:
                if draft:
                    value = await self._invoke(provider, "draft", "speech_preview", req.goal,
                                               req=req, timeout=16.)
                    drafts.validate(value)
                else:
                    value = await self._invoke(provider, "plan_goal", "speech_preview", req,
                                               req=req, timeout=self.budget)
                return value
            except Exception:
                # The ordinary route can still run after final transcription.
                return None

        if not draft:
            result = await candidate(self.primary)
            if (result is None and self.hybrid and not getattr(self, "explicit_delegation", False)
                    and not SENSITIVE.search(req.goal)):
                result = await candidate("gpt")
            return result
        providers = (self.primary,) if getattr(self, "explicit_delegation", False) else self.backends
        jobs = [asyncio.create_task(candidate(name)) for name in providers]
        try:
            for future in asyncio.as_completed(jobs):
                result = await future
                if result is not None:
                    return result
        finally:
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)

    async def plan(self, req):
        # A planner can never dispatch input. Keep pinned modes and explicit
        # search plans on their existing provider.
        if not self.hybrid or req.fallback != "unknown" or SENSITIVE.search(req.goal):
            return await self._invoke(self.primary, "plan_goal", "semantic", req, req=req)
        # A valid Live reply (including ignore or clarify) owns the decision.
        # Never let a speculative backup win before Live has had its budget.
        try:
            result = await self._invoke("gemini", "plan_goal", "semantic", req, req=req, timeout=self.budget)
            if result is not workflow.HANDOFF:
                return result
            issue = "delegated"
        except (ValueError, TimeoutError, ConnectionError, ConnectionClosed) as exc:
            if not review_reason(exc):
                raise
            issue = getattr(exc, "check", None) or review_reason(exc)
            if isinstance(exc, objectives.InvalidAnswer):
                req = replace(req, answer_only=True)
        if getattr(req, "research_enabled", False):
            req = replace(req, previous_issue=issue)
        if not self.retry_allowed(req):
            raise ValueError("stale_request")
        return await self._invoke("gpt", "plan_goal", "semantic_backup", req, req=req)

    async def verify_objective(self, req):
        # No fallback and no tool calls. Do not send the actor's proposed answer.
        provider = self.primary
        return await self._invoke(provider, "verify_goal", "evidence", req, req=req)

    async def _intake(self, req):
        """One text-only Live turn. Return either a locally bound search or a handoff."""
        work = req.work
        review = replace(req, query=work.query)
        try:
            result = await self._invoke("gemini", "plan_goal", "task_intake", review,
                                        req=review, timeout=self.budget)
        except (ValueError, TimeoutError, ConnectionError, ConnectionClosed) as exc:
            if failure_reason(exc) not in _PLAN_FALLBACK:
                raise
            # No proposed input survived. Recheck ownership in the scheduler
            # before GPT receives a fresh observation of the original goal.
            return workflow.HANDOFF
        if result["kind"] in ("ignore", "clarify"):
            return workflow.Reply(work, "stop", {})
        if work.count and result["kind"] in ("search", "lookup"):
            return workflow.bind(req, dict(request_id=str(req.serial), plan=list(work.plan),
                                 advance=False, name="web_search", args={"query": work.query}), False)
        if result["kind"] != "task":
            raise ValueError("invalid_contract")
        return workflow.HANDOFF

    async def decide(self, req, mark):
        if getattr(req, "work", None) and not (req.desktop or req.choices or req.app_choices or req.fallback):
            if self.needs_intake(req.work):
                return await self._intake(req)
            work = req.work
            if (self.fast_research and self.hybrid and work.count and work.done
                    and not work.opened and not work.synthesizing and not work.issue):
                actions = work.actions(req, True)
                if "web_search" in actions and work.receipts == work.checkpoint:
                    # Only replay the exact search already authorized for this source list.
                    return workflow.bind(req, dict(request_id=str(req.serial), plan=list(work.plan),
                                         advance=False, name="web_search", args={"query": work.query}), False)
                if "scroll" in actions and work.receipts - work.checkpoint <= 3:
                    try:
                        return await self._invoke("gemini", "navigate_results", "research_navigation",
                                                  req, req=req, timeout=min(2., self.budget))
                    except (TimeoutError, ConnectionError, ConnectionClosed, ValueError) as exc:
                        if isinstance(exc, ValueError) and str(exc) not in (
                                "missing_proposal", "invalid_proposal", "unexpected_proposal", "session_expired"):
                            raise
                        if not self.retry_allowed(req):
                            raise ValueError("stale_request") from exc
            return await self._invoke("gpt", "decide", "task_manager", req, mark, req=req)
        if not self.hybrid:
            reason = "manual" if self.mode != "auto" else "gemini_only"
            return await self._invoke(self.primary, "decide", reason, req, mark, req=req)

        # No escalation for a read-only outcome check, or an ambiguous/unsafe target.
        locked = req.fallback in ("verify_only", "ambiguous_target") or SENSITIVE.search(req.goal)
        # A scoped, read-only browser task already has a plan. Its actor
        # only needs to read and select a visible link, not re-plan the task.
        if not locked and req.web_goal:
            return await self._invoke("gemini", "decide", "grounded_web", req, mark, req=req)
        if locked:
            return await self._invoke("gemini", "decide", "guarded", req, mark, req=req)

        return await self._interactive(req, mark)

    async def _interactive(self, req, mark):
        start = clock()
        hedge = (not req.general and self.hedge_delay < self.budget and not req.fallback and not req.desktop
                 and not req.choices and not req.app_choices)
        # A cold Live connection can consume almost the entire initial budget.
        # Keep it eligible while the relay is working, within the outer deadline.
        first = self.jobs.start(self._invoke("gemini", "decide", "interactive", req, mark,
                                             req=req, timeout=self.budget * (1.5 if hedge else 1)))
        second = None

        def selected(provider, value):
            self.log.write("model_selected", dict(request=req.serial, provider=provider,
                           hedged=hedged, elapsed_ms=round((clock()-start)*1000)))
            return value

        hedged = False
        try:
            # Do not speculate on a restricted lookup, rejection or verification.
            if hedge:
                await asyncio.wait({first}, timeout=self.hedge_delay)
                if not first.done() and self.retry_allowed(req):
                    hedged = True
                    second = self.jobs.start(self._invoke("gpt", "decide", "hedge_slow", req, mark, req=req))
                    await asyncio.wait({first, second}, return_when=asyncio.FIRST_COMPLETED)
                    if not first.done():
                        # An unavailable or malformed hedge cannot veto a healthy primary.
                        if not second.cancelled() and second.exception() is None:
                            return selected("gpt", second.result())

            await asyncio.wait({first})
            try:
                answer = first.result()
            except (ValueError, TimeoutError, ConnectionError, ConnectionClosed) as exc:
                reason = failure_reason(exc)
                if not reason or reason == "stale_request" or reason in relay.ERRORS:
                    raise
            else:
                if answer.name != "request_planning":
                    return selected("gemini", answer)
                if req.general and not (req.fallback or req.desktop or req.choices or req.app_choices):
                    return selected("gemini", workflow.HANDOFF)
                reason = "planning"
            if second is None:
                # Revalidate ownership before sending a frame to another provider.
                if not self.retry_allowed(req):
                    raise ValueError("stale_request")
                second = self.jobs.start(self._invoke("gpt", "decide", "fallback_" + reason,
                                                       req, mark, req=req))
            # Exactly one relay request even if Gemini expires after a hedge started.
            await asyncio.wait({second})
            return selected("gpt", second.result())
        finally:
            for task in (first, second):
                if task is not None and not task.done():
                    task.cancel()

    async def _content(self, stage, *args):
        provider = "gpt" if self.hybrid else self.primary
        return await self._invoke(provider, stage, "content", *args)

    async def draft(self, instruction):
        return await self._content("draft", instruction)

    async def summarize(self, title, abstract, chinese):
        return await self._content("summarize", title, abstract, chinese)

    async def contribution(self, title, abstract):
        return await self._content("contribution", title, abstract)
