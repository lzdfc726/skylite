"""One immutable interpretation per exact utterance. Never cache across turns."""
from dataclasses import dataclass, field
from functools import cached_property
import unicodedata

from . import calculation, dictation, drafts, tasks, workflow
from .intent_plan import Plan, inquiry


@dataclass(frozen=True)
class Intent:
    text: str = field(repr=False)

    @cached_property
    def raw(self):
        return " ".join(unicodedata.normalize("NFKC", self.text).replace("’", "'").split())

    @cached_property
    def write(self):
        # Keep literal spaces and case. Validate only after the common input guards.
        return dictation.request(tasks.EXPLICIT.sub("", self.text), strict=True)

    @cached_property
    def draft(self):
        return drafts.request(self.text)

    @cached_property
    def calculation(self):
        return calculation.parse(tasks.EXPLICIT.sub("", self.raw))

    @cached_property
    def parsed(self):
        from .routing import _parse
        result = _parse(self)
        return result if isinstance(result, Plan) else tuple(result)

    @cached_property
    def research(self):
        return workflow.discovery(self.text)

    @cached_property
    def inquiry(self):
        query, prefix = inquiry(self.text)
        if query:
            # A bound follow-up already declares the stopping point. Do not
            # send the whole action chain to the search-only planner.
            try:
                parsed = self.parsed
            except ValueError:
                return "", ()
            if isinstance(parsed, Plan) and not parsed.web_goal and parsed.steps[-1].action == "click":
                return "", ()
        return query, prefix

    @cached_property
    def explicit_search(self):
        return bool(tasks.SEARCH_WEB.fullmatch(self.text.strip(" 。,，.！!")))

    @cached_property
    def document(self):
        from . import papers
        return self.write or self.draft or papers.openreview_task(self.text)


def resolve(text, current=None):
    return current if current is not None and current.text == text else Intent(text)
