"""Policy at the boundary between transcription, semantics and execution.

The router only selects an owner. It cannot reach the microphone, a model or the
desktop. The semantic side returns a bound plan, never another local candidate.
"""
from dataclasses import dataclass, replace
import re
from typing import Literal

from . import academic, dictation, tasks, workflow
from .intent_plan import Plan, Step
from .intent import resolve
from .routing import needs_visual_context
from .search import targeted
from .shortcuts import direct
from .switching import request as switch_request


@dataclass(frozen=True)
class Decision:
    owner: Literal["session", "background", "semantic", "foreground", "stop"]
    reason: str
    value: object = None


def research_page(speech):
    return speech.on_web and bool(re.search("openreview|acl anthology", speech.window_title or "", re.I))


def choose(text, status, speech, *, selected=False, has_results=False):
    """Select a complete local capability, a text review, or foreground grounding."""
    from .agent_jobs import parse, session_command
    if dictation.request(text):
        return Decision("foreground", "bound_input")
    scoped = academic.indices(text)
    local = selected or speech.window_title is not None and not speech.on_web
    command = None if scoped else session_command(text, local_document=local, research_page=research_page(speech))
    if command and not has_results and command[0] != "paper_collection":
        command = None
    if command and command[0] == "cancel_task":
        return Decision("session", "explicit_cancel", command)
    if speech.on_board:
        return Decision("foreground", "board")
    if status not in ("unknown", "command") or tasks.SENSITIVE.search(text):
        return Decision("stop", "protected")
    if command and command[0] in ("get_progress", "update_task"):
        return Decision("session", "task_control", command)

    # A weak reference to "them" cannot consume a new search. Only a
    # completely bound follow-up can bypass interpretation.
    if academic.plan_candidate(text) and (not command or command[0] == "resolve_result"
                                          or academic.requests_more(text)):
        return Decision("semantic", "multiple_scopes")
    if command and command[0] != "resolve_result":
        return Decision("session", "bound_result", command)
    intent = speech.resolve(text) if hasattr(speech, "resolve") else resolve(text)
    spec = parse(text, default_count=3 if status == "command" else 0, intent=intent)
    if spec:
        return Decision("background", "bound_request", spec)
    if command and command[0] == "resolve_result" and command[2]["operation"] == "refine_result":
        # A weak reference does not decide the user's desired outcome. The
        # planner may answer, read the result, revise it or ask for clarification.
        return Decision("semantic", "unbound_result")
    if command:
        return Decision("session", "review_result", command)
    counts = academic.amounts(text)
    if scoped or counts:
        # A pointer, explicit site navigation or site search is already scoped.
        try:
            bound = direct(text) or switch_request(text) or needs_visual_context(text)
            if not counts and (tasks.destination(text) or targeted(text)):
                bound = bound or tasks.shortcut(text)
        except ValueError:
            return Decision("stop", "invalid_operand")
        if not bound:
            return Decision("semantic", "unresolved_constraints")
    return Decision("foreground", "desktop_resolution")


def bound_desktop(parts, text, *, has_results):
    """Only keep a compound on the action path if every part has a binding.

    Action-like prefixes, complexity and the foreground application alone
    do not establish that the speaker wants to operate the desktop.
    """
    from .agent_jobs import document_goal
    from .desktop_actions import window_intent, element_intent
    from .papers import copies_abstract, openreview_stage
    from .routing import PLAY, route
    if tasks.EXPLICIT.match(text):
        return True
    if not has_results and (workflow.needs_manager(text) or document_goal(text)):
        return True
    for part in parts:
        if (needs_visual_context(part) or PLAY.fullmatch(part) or window_intent(part)
                or element_intent(part) or openreview_stage(part) or copies_abstract(part)):
            continue
        if route(part, None, "", ())[0] == "model":
            return False
    return True


def scope(req, speech, brain, *, selected=False, document=None):
    """Freeze available material and possible operations before calling either model."""
    text = req.goal
    agents = getattr(brain, "agents", None)
    intent = speech.resolve(text)
    req = replace(req, resolved=intent)
    query, prefix = intent.inquiry
    brief = intent.research
    if brief and (brief.count or agents) and getattr(brain, "can_manage", False):
        query, prefix = brief.query, ()
    # Reading registered data is separate from edit/export permissions. The
    # selected application is just context. It never removes session memory.
    dialogue = bool(getattr(brain, "explicit_delegation", False)
                    and not speech.trace.get("read_only_review"))
    entries = ()
    if dialogue and agents and agents.jobs and not (query or prefix):
        from .conversation import catalog
        entries = catalog(agents, document)
    req = replace(req, query=query, prefix=prefix, conversation=dialogue, catalog=entries)
    if not agents or speech.on_board:
        return req
    read_only = bool(speech.trace.get("read_only_review"))
    named = academic.indices(text)
    mixed = academic.plan_candidate(text)
    if not (read_only or named or mixed or academic.amounts(text) and not brief or not (query or prefix or brief)):
        # When a public query was bound earlier the model can still distinguish
        # a list from a detail. No later re-parsing of the utterance is needed.
        return replace(req, public_query=bool(brief and not prefix and query == brief.query))
    prior = context = None
    if agents.jobs and not named and not read_only:
        if not selected or mixed:
            prior = agents.paper_context(text)
        if (not (query or prefix or brief or selected) and (speech.window_title is None or speech.on_web)
                and not research_page(speech)):
            context = agents.review_context(text)
    return replace(req, research_enabled=True, query="", prefix=(), previous_papers=prior,
                   result_context=context, read_only_review=read_only)


@dataclass(frozen=True)
class Foreground:
    commands: Plan | tuple
    research: workflow.Brief | None = None
    search: tuple = ()


def foreground(intent, planned, *, managed, can_plan, unified):
    """Lower an authorized desktop instruction. Never classify a bound plan again."""
    if planned is not None:
        if planned.research and unified and planned.research.delivery != "text":
            raise ValueError("unsupported_delivery")
        return Foreground(planned, research=planned.research)
    parsed = intent.parsed
    # Public research in Auto belongs to choose / plan_goal. Legacy foreground
    # research remains available to the original scheduler outside Auto.
    if not unified:
        brief = intent.research
        if brief and brief.delivery != "text" and (not managed or brief.delivery != "docx"):
            raise ValueError("unsupported_delivery")
        if brief and not brief.count and not intent.inquiry[0]:
            return Foreground(Plan((Step("web_search", "搜索" + brief.query),)))
        if brief and brief.count and managed:
            return Foreground(Plan((Step("execute_goal", intent.text),)), research=brief)
    if can_plan and intent.explicit_search and intent.inquiry[0]:
        return Foreground(parsed, search=intent.inquiry)
    return Foreground(parsed)
