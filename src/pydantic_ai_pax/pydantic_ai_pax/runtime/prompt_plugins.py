"""Which plugins a conversation's prompt was built with, saved in its messages so resumes, forks and rewinds share it."""

from collections.abc import Sequence
from dataclasses import dataclass

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import AgentDepsT

PROMPT_PLUGINS = 'pax_prompt_plugins'
"""Message metadata key: the names of the plugins bound outside a deferred group."""


@dataclass
class PromptPlugins(AbstractCapability[AgentDepsT]):
    """Saves `names` on each request."""

    names: list[str]

    async def before_model_request(
        self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        request = ctx.messages[-1]
        request.metadata = {**(request.metadata or {}), PROMPT_PLUGINS: self.names}
        return request_context


def prompt_plugins(messages: Sequence[ModelMessage]) -> list[str] | None:
    """The plugins the latest request was sent with; `None` when none was saved, as before Pax 1.0.1."""
    return next(
        (
            message.metadata[PROMPT_PLUGINS]
            for message in reversed(messages)
            if message.metadata and PROMPT_PLUGINS in message.metadata
        ),
        None,
    )
