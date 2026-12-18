"""Answer or retry a response the output token limit cut off before it had usable output."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import pydantic_core

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import RetryModelRequest
from pydantic_ai.messages import ModelResponse, ModelResponsePart, TextPart, ToolCallPart
from pydantic_ai.settings import ModelSettings, ToolOrOutput
from pydantic_ai.tools import AgentDepsT, RunContext

if TYPE_CHECKING:
    from pydantic_ai.models import ModelRequestContext

DEFAULT_OUTPUT_CUTOFF_FALLBACK = 'The response reached the output token limit before producing a usable answer.'
"""What `OutputCutoffRecovery` answers when its retries didn't help, unless `fallback_text` is set."""


@dataclass
class OutputCutoffRecovery(AbstractCapability[AgentDepsT]):
    """Recover a response the output token limit cut off before it had usable output.

    Core returns a response with `finish_reason='length'` as the run's output when it has text or a
    complete tool call, and raises `OutputTokenLimitExceeded` — or `IncompleteToolCall` for a tool call
    whose arguments were cut off — when it has neither: an empty, blank or thinking-only response, or a
    tool call with truncated arguments. Re-prompting with the same `max_tokens` would cut off again.

    This capability gives such a request step up to `retries` further attempts, each with function tools
    disallowed and, when `max_tokens` is set, twice the output room. When the retries are used up it
    substitutes `fallback_text` as the response's text, keeping `finish_reason='length'` and the usage,
    so the run ends with an answer instead of an error. With `fallback_text=None` the error propagates.

    A response that already has usable output is left alone, and so is a streamed one: its consumer may
    already have seen it. The fallback is plain text, so it applies only when the request allows text
    output; a structured-output run should use the retries with `fallback_text=None`.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai_harness import OutputCutoffRecovery

    agent = Agent('anthropic:claude-opus-5-5', capabilities=[OutputCutoffRecovery()])
    ```
    """

    retries: int = 1
    """How many times a request step tries again after an unusable cut-off response."""

    fallback_text: str | None = DEFAULT_OUTPUT_CUTOFF_FALLBACK
    """The answer substituted when the retries are used up; `None` lets the error propagate."""

    async def prepare_model_request(
        self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        """Give an attempt after a cut-off one more output room and no function tools."""
        rejected_responses = request_context._rejected_usage_responses  # pyright: ignore[reportPrivateUsage]
        if not any(map(_is_unusable_cutoff, rejected_responses)):
            return request_context
        settings = ModelSettings(**(request_context.model_settings or {}))
        if (max_tokens := settings.get('max_tokens')) is not None:
            settings['max_tokens'] = max_tokens * 2
        if request_context.model_request_parameters.output_tools:
            settings['tool_choice'] = ToolOrOutput(function_tools=[])
        else:
            settings['tool_choice'] = 'none'
        return replace(request_context, model_settings=settings)

    async def after_model_request(
        self, ctx: RunContext[AgentDepsT], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        """Retry an unusable cut-off response, or answer it with the fallback."""
        if request_context.streaming or not _is_unusable_cutoff(response):
            return response
        # The same private ledger `SpendLimits` reads; this package pins core's exact version. A response
        # rejected with `RetryModelRequest` isn't in the message history, so the attempts are counted here.
        rejected_responses = request_context._rejected_usage_responses  # pyright: ignore[reportPrivateUsage]
        rejected = sum(map(_is_unusable_cutoff, rejected_responses))
        if rejected < self.retries:
            raise RetryModelRequest()
        if self.fallback_text is None or not request_context.model_request_parameters.allow_text_output:
            return response
        return replace(response, parts=[TextPart(self.fallback_text)])


def _is_unusable_cutoff(response: ModelResponse) -> bool:
    """Whether the output token limit cut `response` off with nothing core can use.

    Core returns a cut-off response that has text or a complete tool call, and raises
    `OutputTokenLimitExceeded` — `IncompleteToolCall` for truncated tool arguments — otherwise.
    """
    if response.finish_reason != 'length':
        return False
    return not any(map(_is_usable_part, response.parts))


def _is_usable_part(part: ModelResponsePart) -> bool:
    if isinstance(part, TextPart):
        return bool(part.content.strip())
    if isinstance(part, ToolCallPart):
        args = part.args
        if args is None or isinstance(args, dict):
            return True
        try:
            pydantic_core.from_json(args)
        except ValueError:
            return False
        return True
    return False
