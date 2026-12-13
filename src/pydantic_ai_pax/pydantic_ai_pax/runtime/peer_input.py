"""Messages another local process sends a live session, delivered as peer data with no user authority."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Self
from uuid import uuid4

from pydantic_ai import AgentRunResult
from pydantic_ai.capabilities import AbstractCapability, WrapRunHandler, on_event
from pydantic_ai.messages import EnqueuedMessagesEvent, ModelResponse, ModelSource
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness.peers import MAX_MESSAGE_BYTES, MAX_PENDING, PeerMessage, PeerMessagePart, PeerSender

NO_MESSAGES = 'This session takes no messages from other processes.'


def peer_message(text: str, *, sender: str, recipient: str) -> PeerMessagePart:
    """`text` from the local process calling itself `sender`, framed as that peer's words, never the user's."""
    if not text.strip():
        raise ValueError('A message needs text.')
    if len(text.encode()) > MAX_MESSAGE_BYTES:
        raise ValueError(f'A message is at most {MAX_MESSAGE_BYTES} UTF-8 bytes.')
    message = PeerMessage(
        id=uuid4().hex,
        sender=PeerSender(id=f'local:{sender}', handle=sender),
        recipient=recipient,
        text=text,
        sent_at=datetime.now(UTC),
    )
    return PeerMessagePart(
        content=text, source=ModelSource(f'local process `{sender}`'), sender=sender, id=message.id, message=message
    )


@dataclass
class PeerInput(AbstractCapability[AgentDepsT]):
    """Enqueue a session's waiting peer messages into its runs, before and after each model request.

    Messages waiting when a run starts enter its first request; later ones enter when the run would end, or at the
    next request when steered. Messages a run never delivered wait for the next, which `wake` starts.
    """

    wake: Callable[[], object] = lambda: None
    pending: deque[tuple[PeerMessagePart, bool]] = field(default_factory=deque[tuple[PeerMessagePart, bool]])
    _started: bool = field(default=False, repr=False)
    _delivering: dict[str, tuple[PeerMessagePart, bool]] = field(
        default_factory=dict[str, tuple[PeerMessagePart, bool]], repr=False
    )

    @classmethod
    def get_serialization_name(cls) -> str | None:
        """Not spec-serializable: it holds the session's live queue."""
        return None

    def put(self, part: PeerMessagePart, *, steer: bool) -> None:
        """Hold `part` for the session's run; a steered one enters at its next request rather than at its end."""
        if len(self.pending) >= MAX_PENDING:
            raise ValueError(f'This session already holds {MAX_PENDING} unread messages.')
        self.pending.append((part, steer))

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> Self:
        return replace(self, _started=False, _delivering={})

    async def wrap_run(self, ctx: RunContext[AgentDepsT], *, handler: WrapRunHandler) -> AgentRunResult[object]:
        try:
            result = await handler()
        finally:
            self.pending.extendleft(reversed(self._delivering.values()))
            self._delivering.clear()
        # An interrupted or failed run leaves them for your next turn instead of starting one.
        if self.pending:
            self.wake()
        return result

    async def before_model_request(
        self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self._take(ctx)
        return request_context

    async def after_model_request(
        self, ctx: RunContext[AgentDepsT], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        self._take(ctx)
        return response

    def _take(self, ctx: RunContext[AgentDepsT]) -> None:
        while self.pending:
            item = self.pending.popleft()
            enqueue_id = ctx.enqueue(item[0], priority='asap' if item[1] or not self._started else 'when_idle')
            assert enqueue_id is not None
            self._delivering[enqueue_id] = item
        self._started = True

    @on_event(EnqueuedMessagesEvent)
    async def _delivered(self, ctx: RunContext[AgentDepsT], event: EnqueuedMessagesEvent) -> None:
        self._delivering.pop(event.enqueue_id, None)
