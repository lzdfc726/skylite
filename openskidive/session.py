"""Window-scoped observations kept only for this running voice session."""
from collections import deque
from dataclasses import dataclass

from . import search
from .metrics import clock
from .session_timeline import SessionTimeline
from .session_flow import SessionFlow


@dataclass(frozen=True)
class Environment:
    window: int
    browser: bool = False
    address: str = ""
    application: str = ""
    focused_role: str = ""

    def summary(self):
        domain = search.host(self.address)
        return dict(browser=self.browser, application=self.application, domain=domain, focused_role=self.focused_role,
                    search_provider=search.provider_for(domain))


class AgentSession:
    def __init__(self, mode="active", log=None):
        self.timeline = SessionTimeline()
        self.flow = SessionFlow(mode, log)
        self.objective = None
        self.history = deque(maxlen=6)
        self.page = None
        self.last_desktop = None

    def record_desktop(self, turn, operation, status):
        self.page = None
        self.last_desktop = dict(turn=turn, operation=operation, result=status)

    def verified_page(self, turn, window, url):
        self.page = (turn, window, search.host(url), clock())

    def search_plan(self, req, query, observed):
        if observed.window != req.frame.window:
            raise ValueError("lost_focus")
        previous, same_task = "", False
        if self.page:
            turn, window, domain, at = self.page
            # A reused browser window is not a continuation of an earlier request.
            if turn == req.turn and window == observed.window and clock() - at < 90:
                previous, same_task = domain, True
        plan = search.plan(req.goal, query, observed.address, previous, same_task=same_task)
        if plan.source == "default" and observed.focused_role == "searchbox" and search.host(observed.address):
            return search.Plan("site", "focused_searchbox", observed.address)
        return plan
