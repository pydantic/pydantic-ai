"""Track each run's open `ask_user` questions and `/permissions` approvals."""

from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic_ai import AgentRunResult, RunContext
from pydantic_ai.capabilities import AbstractCapability, WrapRunHandler, on_event
from pydantic_ai.messages import DeferredToolRequestsEvent, DeferredToolResultsEvent
from pydantic_ai_harness.ask_user import AskUserAnsweredEvent, AskUserRequestedEvent
from pydantic_ai_harness.permissions import permission_requests


@dataclass
class RunWaits:
    """Open `ask_user` questions and `/permissions` approvals, grouped by run ID."""

    on_change: Callable[[], None]
    approvals: dict[str | None, set[str]] = field(default_factory=dict[str | None, set[str]])
    questions: dict[str | None, set[str]] = field(default_factory=dict[str | None, set[str]])

    @property
    def has_approvals(self) -> bool:
        return any(self.approvals.values())

    @property
    def has_questions(self) -> bool:
        return any(self.questions.values())

    @property
    def waiting(self) -> bool:
        return self.has_approvals or self.has_questions

    def held(self, run_id: str | None, event: DeferredToolRequestsEvent) -> None:
        if held := permission_requests(event.requests):
            self.approvals.setdefault(run_id, set()).update(request.call.tool_call_id for request in held)
            self.on_change()

    def decided(self, run_id: str | None, event: DeferredToolResultsEvent) -> None:
        if held := self.approvals.get(run_id):
            held.difference_update(event.results.approvals)
            self.on_change()

    def asked(self, run_id: str | None, event: AskUserRequestedEvent) -> None:
        self.questions.setdefault(run_id, set()).add(event.request.id)
        self.on_change()

    def answered(self, run_id: str | None, event: AskUserAnsweredEvent) -> None:
        if event.request_id in (asked := self.questions.get(run_id, set())):
            asked.discard(event.request_id)
            self.on_change()

    def end_run(self, run_id: str | None) -> None:
        """Drop waits left open by a cancelled or failed run."""
        questions = self.questions.pop(run_id, None)
        if self.approvals.pop(run_id, None) or questions:
            self.on_change()

    def clear(self) -> None:
        self.approvals.clear()
        self.questions.clear()


@dataclass
class RunWaitsCapability(AbstractCapability[None]):
    """Observe a run's open questions and `/permissions` approvals in `waits`."""

    waits: RunWaits

    async def wrap_run(self, ctx: RunContext[None], *, handler: WrapRunHandler) -> AgentRunResult[object]:
        try:
            return await handler()
        finally:
            self.waits.end_run(ctx.run_id)

    @on_event(DeferredToolRequestsEvent)
    async def _held(self, ctx: RunContext[None], event: DeferredToolRequestsEvent) -> None:
        self.waits.held(ctx.run_id, event)

    @on_event(DeferredToolResultsEvent)
    async def _decided(self, ctx: RunContext[None], event: DeferredToolResultsEvent) -> None:
        self.waits.decided(ctx.run_id, event)

    @on_event(AskUserRequestedEvent)
    async def _asked(self, ctx: RunContext[None], event: AskUserRequestedEvent) -> None:
        self.waits.asked(ctx.run_id, event)

    @on_event(AskUserAnsweredEvent)
    async def _answered(self, ctx: RunContext[None], event: AskUserAnsweredEvent) -> None:
        self.waits.answered(ctx.run_id, event)
