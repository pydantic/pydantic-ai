"""Deliver a host's pending reactions and replies, and tell the model how to read them."""

from __future__ import annotations

import warnings
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import KW_ONLY, dataclass
from typing import TYPE_CHECKING

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelRequest
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness._combine import one_per_id
from pydantic_ai_harness.annotations._delivery import Annotation, build_annotation_parts
from pydantic_ai_harness.annotations._part import QuotePart

if TYPE_CHECKING:
    from pydantic_ai.durable_exec import DurabilityEngineSpec
    from pydantic_ai.models import ModelRequestContext

_INSTRUCTIONS = (
    'The user can react or reply to a span of your messages. A reaction is light feedback on the quoted text: '
    'weigh it, and do not answer each one. A reaction is never approval for an action that needs approval.'
)


@dataclass
class Annotations(AbstractCapability[AgentDepsT]):
    """Let a user react or reply to spans of the agent's messages.

    Before each model request, the annotations `pending` returns join that request: the running turn's next one while
    the agent works, else the next run's first. The host keeps them until its saved history holds a
    [`QuotePart`][pydantic_ai_harness.annotations.QuotePart] with their `id`.
    """

    pending: Callable[[RunContext[AgentDepsT]], Awaitable[Sequence[Annotation]]] | None = None
    """Reads the annotations waiting to be delivered, from the host's store.

    Without it, deliver them yourself with
    [`build_annotation_parts`][pydantic_ai_harness.annotations.build_annotation_parts].
    """

    _: KW_ONLY
    id: str | None = 'annotations'

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Two stores under one id must agree: keeping one would leave the other's annotations undelivered."""
        return one_per_id(capabilities, remedy='Read both stores in one `pending`')

    def get_instructions(self) -> str:
        return _INSTRUCTIONS

    def durable_unsupported_reason(self, spec: DurabilityEngineSpec) -> str | None:
        """Refuse every durable engine when reading a store: the read isn't recorded, so a replay could diverge."""
        if self.pending is None:
            return None
        return 'reads of `pending` are not recorded, so a replay could deliver different annotations'

    async def before_model_request(
        self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if self.pending is None:
            return request_context
        # The history is the record of what was delivered: a host that crashed before saving it still holds the
        # annotation, and one that saved it but didn't drop its record can't deliver it twice.
        delivered = {
            part.id
            for message in ctx.messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, QuotePart)
        }
        for annotation in await self.pending(ctx):
            if annotation.id in delivered:
                continue
            try:
                parts = build_annotation_parts([annotation], history=ctx.messages, mid_turn=ctx.run_step > 1)
            except UserError as e:
                # Raising would fail every later run of the conversation while the host keeps the annotation.
                warnings.warn(f'Annotation not delivered. {e}', UserWarning, stacklevel=2)
            else:
                ctx.enqueue(*parts)
                delivered.add(annotation.id)
        return request_context
