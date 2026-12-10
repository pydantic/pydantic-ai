"""Report open ask_user questions and tool approvals through the live-session contract."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, WrapRunHandler, on_event
from pydantic_ai.messages import DeferredToolRequestsEvent, DeferredToolResultsEvent
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import AgentDepsT
from pydantic_ai_harness.ask_user import AskUserAnsweredEvent, AskUserRequestedEvent
from pydantic_ai_pax.plugins import LiveSession

_WaitKey = tuple[Literal['question', 'approval'], str]


@dataclass
class QuestionStatus(AbstractCapability[AgentDepsT]):
    """End each user wait on answer or run teardown, including cancelled runs."""

    session: LiveSession
    waits: dict[str | None, dict[_WaitKey, Callable[[], None]]] = field(
        default_factory=dict[str | None, dict[_WaitKey, Callable[[], None]]], init=False, repr=False
    )

    async def wrap_run(self, ctx: RunContext[AgentDepsT], *, handler: WrapRunHandler) -> AgentRunResult[object]:
        try:
            return await handler()
        finally:
            for finished in self.waits.pop(ctx.run_id, {}).values():
                finished()

    def _end(self, run_id: str | None, key: _WaitKey) -> None:
        if (finished := self.waits.get(run_id, {}).pop(key, None)) is not None:
            finished()

    @on_event(AskUserRequestedEvent)
    async def _asked(self, ctx: RunContext[AgentDepsT], event: AskUserRequestedEvent) -> None:
        self.waits.setdefault(ctx.run_id, {})[('question', event.request.id)] = self.session.wait_for_user(
            'an ask_user question'
        )

    @on_event(AskUserAnsweredEvent)
    async def _answered(self, ctx: RunContext[AgentDepsT], event: AskUserAnsweredEvent) -> None:
        self._end(ctx.run_id, ('question', event.request_id))

    @on_event(DeferredToolRequestsEvent)
    async def _held(self, ctx: RunContext[AgentDepsT], event: DeferredToolRequestsEvent) -> None:
        for call in event.requests.approvals:
            self.waits.setdefault(ctx.run_id, {})[('approval', call.tool_call_id)] = self.session.wait_for_user(
                'a tool approval'
            )

    @on_event(DeferredToolResultsEvent)
    async def _decided(self, ctx: RunContext[AgentDepsT], event: DeferredToolResultsEvent) -> None:
        for call_id in event.results.approvals:
            self._end(ctx.run_id, ('approval', call_id))
