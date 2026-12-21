"""Opt-in Voice Studio router. Background workers have no scheduler or desktop."""
import asyncio
from dataclasses import replace

from websockets.exceptions import ConnectionClosed

from . import notes, recovery, tasks, workflow
from .agent_jobs import Agents
from .agent_tools import GPT, LiveContent, LiveDispatch
from .model_router import DecisionRouter, UnboundAction, review_reason
from .routing import same_patch
from .tool_registry import check_proposal, repair_scope


class Phase3Router(DecisionRouter):
    explicit_delegation = True

    def __init__(self, client, args, log, ctrl, *, session=None):
        super().__init__(client, args, log, ctrl.retry_allowed)
        self.delegation_view = ctrl.delegation_view
        self.dispatcher = LiveDispatch(client, args.model, log)
        self.owns_agents = session is None
        self.agents = session.agents if session else None
        if self.agents is not None:
            self.dispatcher = self.agents.dispatcher
        elif self.hybrid:
            # Desktop input is exclusively a scheduler permission. A read-only
            # task never gets a reference to the keyboard, mouse or screenshot.
            directory = getattr(args, "paper_exports", None)
            backend = self.backends["gpt"]
            if session:
                # The background relay never uses the foreground vision pool.
                from .providers import Vision
                backend = Vision(client, backend.args)
            self.agents = Agents(self.dispatcher, GPT(backend, log),
                                 ctrl.emit, log, enabled=getattr(args, "background_tasks", True),
                                 live=LiveContent(self.backends["gemini"], log),
                                 save_report=(lambda data: notes.save(data, directory)) if directory else None)
            if session:
                session.agents = self.agents
            if ready := getattr(args, "agent_ready", None):
                self.agents.can_resume = True
                ready(self.agents)
        else:
            ctrl.emit("agent_notice", "未配置 GPT，后台任务不可用")

    async def close(self):
        try:
            if self.agents and self.owns_agents:
                await self.agents.close()
        finally:
            await super().close()

    def needs_intake(self, work):
        # A receipt or a prior issue is not a delegation from Gemini.
        return self.hybrid and not work.reviewed

    # Use DecisionRouter.plan for the text-only semantic path. Gemini has first
    # refusal. Only recoverable failures use a second checked, text-only plan.

    async def _intake(self, req):
        # No screenshots or generated commands at intake. _handoff checks the
        # active turn, scene and scope before scheduling any foreground work.
        serial = f"desktop-{req.serial}"
        try:
            async with asyncio.timeout(self.budget):
                decision = await self.dispatcher.choose(
                    serial, dict(scope="desktop", utterance=req.work.goal), ("delegate_task",),
                    lambda name, _: dict(task_id=serial, status="declined" if name == "decline" else "pending_validation"))
        except (ValueError, TimeoutError, ConnectionError, ConnectionClosed) as exc:
            if not review_reason(exc) or tasks.SENSITIVE.search(req.work.goal) or not self.retry_allowed(req):
                raise
            self.log.write("plan_review", dict(request=req.serial, stage="desktop", reason=review_reason(exc)))
            return workflow.HANDOFF
        if decision != "delegate_task":
            return workflow.Reply(req.work, "stop", {})
        return workflow.HANDOFF

    async def recover(self, req, mark):
        """One Gemini attempt then at most one GPT plan for a clean failed step."""
        stage = "recover_target" if req.outputs else "decide"
        args = (req,) if req.outputs else (req, mark)

        async def attempt(provider):
            answer = await self._invoke(provider, stage, "execution_recovery", *args, req=req,
                                        timeout=self.budget if provider == "gemini" else None)
            if not req.outputs and getattr(answer, "name", None) != "request_planning":
                if not hasattr(answer, "name") or not isinstance(getattr(answer, "args", None), dict):
                    raise ValueError("invalid_contract")
                check_proposal(answer.name, answer.args)
                scope = repair_scope(req)
                if scope and answer.name not in scope:
                    raise ValueError("unexpected_proposal")
                if answer.name == req.failure.action and answer.args == req.failure.arguments:
                    raise ValueError("ungrounded_candidate")
            return answer

        if not self.retry_allowed(req):
            raise ValueError("stale_request")
        try:
            answer = await attempt("gemini")
        except (ValueError, TimeoutError, ConnectionError, ConnectionClosed) as exc:
            if not review_reason(exc):
                raise
        else:
            if answer != "delegate" and getattr(answer, "name", "") != "request_planning":
                return answer
        if not self.hybrid or not self.retry_allowed(req):
            raise ValueError("stale_request" if self.hybrid else "missing_proposal")
        return await attempt("gpt")

    async def _interactive(self, req, mark):
        try:
            answer = await self._invoke("gemini", "decide", "interactive", req, mark, req=req,
                                        timeout=self.budget if self.hybrid and not (
                                            req.fallback or req.desktop or req.choices or req.app_choices
                                            or req.key_scope or req.pointer or mark) else None)
        except UnboundAction as exc:
            # No executor receipt exists at this point. Let the independent
            # planner try once, with the original operation and no new authority.
            failed = recovery.ExecutionResult(exc.action, "ungrounded_candidate", req.frame.window,
                                              category="arguments", stage="proposal")
            allowed = (self.hybrid and req.general and not (req.fallback or req.work or req.web_goal
                       or req.failure or req.desktop or req.choices or req.app_choices or req.pointer
                       or mark or req.key_scope or tasks.SENSITIVE.search(req.utterance or req.goal))
                       and self.retry_allowed(req))
            recovery.report(self.log, failed, stage="proposal", turn=req.turn, request=req.serial,
                            route="gpt" if allowed else "stop",
                            reason="unbound_arguments" if allowed else "not_current_or_guarded")
            if not allowed:
                raise
            view = replace(req, fallback=failed.error, failure=failed)
            repair = await self._invoke("gpt", "decide", "candidate_review", view, mark, req=view)
            if not self.retry_allowed(req):
                raise ValueError("stale_request")
            return repair
        except (ValueError, TimeoutError, ConnectionError, ConnectionClosed) as exc:
            # No executable proposal survived. Preserve the same actor scope,
            # and never turn a malformed single action into an arbitrary task.
            if (not self.hybrid or not review_reason(exc) or req.fallback or req.work
                    or req.desktop or req.choices or req.app_choices or req.web_goal or req.key_scope
                    or mark or req.pointer or tasks.SENSITIVE.search(req.utterance or req.goal)):
                raise
            self.log.write("plan_review", dict(request=req.serial, stage="interactive", reason=review_reason(exc)))
        else:
            if answer.name != "request_planning":
                return answer
            if req.general and not (req.fallback or req.desktop or req.choices or req.app_choices):
                return workflow.HANDOFF
        view = self.delegation_view(req)
        answer = await self._invoke("gpt", "decide", "fallback_planning", view, mark, req=view)
        if view is not req and answer.name in ("click", "move"):
            check_proposal(answer.name, answer.args)
            if not same_patch(req.frame, view.frame, answer.args):
                raise ValueError("target_changed")
        return answer

    async def _content(self, stage, *args):
        # Text-only helpers have no execution authority. No speculative backup.
        from . import drafts
        try:
            answer = await self._invoke("gemini", stage, "content", *args,
                                        timeout=12 if self.hybrid else None)
            return drafts.validate(answer) if stage == "draft" else answer
        except (ValueError, TimeoutError, ConnectionError, ConnectionClosed) as exc:
            reason = review_reason(exc)
            if isinstance(exc, ValueError) and str(exc) in ("invalid_draft", "model_error"):
                reason = "invalid_contract"
            if not self.hybrid or not reason or (stage == "draft" and tasks.SENSITIVE.search(args[0])):
                raise
        self.log.write("plan_review", dict(stage=stage, reason=reason))
        answer = await self._invoke("gpt", stage, "content_review", *args)
        return drafts.validate(answer) if stage == "draft" else answer
