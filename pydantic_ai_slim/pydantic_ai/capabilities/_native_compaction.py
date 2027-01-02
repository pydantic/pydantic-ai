"""Compacting with the compaction API of the model serving a request, shared by `NativeCompaction` and `OpenAICompaction`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic_ai._request_settings import sent_request_settings
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
)
from pydantic_ai.models import (
    Model,
    ModelRequestContext,
    ModelRequestParameters,
    _leading_standing_system_prompt,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.profiles import CompactionInstructionsMode
from pydantic_ai.tools import RunContext

from .compaction import CompactionRequest, CompactionResult


async def compact_with_model(
    ctx: RunContext[Any],
    request: CompactionRequest,
    instructions_mode: CompactionInstructionsMode | None,
    *,
    focus_as_system_prompt: bool,
    drop_unsendable_focus: bool = False,
) -> CompactionResult | None:
    """Compact `request` with its model's `compact_messages`, keeping the turn being answered.

    `instructions_mode` is how the model's compaction takes instructions, which decides whether a focus is sent. A
    focus it can't send leaves the request to the next capability, or, with `drop_unsendable_focus`, is dropped.
    Shared with `OpenAICompaction`, whose stateless mode compacts on any `OpenAIResponsesModel` whatever its profile
    says.
    """
    instructions: str | None = None
    if request.focus is not None and (focus := request.focus.strip()):
        if instructions_mode == 'replaces_prompt' or (instructions_mode == 'system_prompt' and focus_as_system_prompt):
            instructions = focus
        elif not drop_unsendable_focus:
            return None

    kept_from = _turn_start(request.messages)
    if kept_from == 0:
        # Nothing before the turn being answered, so nothing to compact.
        return None
    # Compacted from the conversation's own request, so the provider can read its prompt cache (on OpenAI, by default
    # only for `gpt-6.1-sol` and its dated snapshots on `api.openai.com`).
    conversation = request.conversation_request
    model = conversation.model
    compact_context = ModelRequestContext(
        model=model,
        # The history is stored as the run keeps it; the model is sent it as `prepare_messages` renders it, like the
        # conversation's own request, or an adapter rejects the instruction state it records.
        messages=_rendered_before(model, request.messages, kept_from, conversation.parameters),
        model_settings=await sent_request_settings(model, conversation.settings, ctx),
        model_request_parameters=conversation.parameters,
    )
    response = await model.compact_messages(compact_context, instructions=instructions)
    part = next((part for part in response.parts if isinstance(part, CompactionPart)), None)
    if part is None:
        raise UnexpectedModelBehavior(f'{model.model_name!r} returned no compaction part from `compact_messages`.')
    # The provider's compaction stands for the conversation, not the application's system prompt: that keeps opening
    # the history, so it's still sent as the system prompt after the compaction, and found again for the next one.
    standing = _leading_standing_system_prompt(request.messages[:kept_from])
    opening: list[ModelMessage] = [ModelRequest(parts=list(standing))] if standing else []
    return CompactionResult(
        messages=[*opening, response, *request.messages[kept_from:]],
        part=part,
        handler='native',
        usage=response.usage,
        kept_from=len(opening) + 1,
    )


def _rendered_before(
    model: Model, messages: Sequence[ModelMessage], kept_from: int, parameters: ModelRequestParameters
) -> list[ModelMessage]:
    """`messages[:kept_from]` as `prepare_messages` renders them within the whole history.

    When the turn being answered starts with the response whose tool calls it answers, that response answers the last
    request before it. Rendered without the turn, that request would count as unanswered, so a request-scoped system
    prompt in it would be sent at its end, where the conversation's own request leaves it out. (A trailing response
    alone doesn't answer it either: rendering takes it for a suspended response that continues the request.) So the
    whole history is rendered, and cut again at that response.

    Rendering the turn can add responses after it, such as a tool exchange it synthesizes, so the cut is found by count:
    the history before the turn renders to as many responses on its own as within the whole history, since what
    rendering adds or drops there doesn't depend on what follows it.
    """
    before = model.prepare_messages(list(messages[:kept_from]), parameters)
    if not isinstance(messages[kept_from], ModelResponse):
        return before
    responses = sum(isinstance(message, ModelResponse) for message in before)
    rendered = model.prepare_messages(list(messages), parameters)
    turn_start = [index for index, message in enumerate(rendered) if isinstance(message, ModelResponse)][responses]
    return rendered[:turn_start]


def _turn_start(messages: Sequence[ModelMessage]) -> int:
    """Where the turn being answered starts: its request, or the response whose tool calls it answers.

    Kept as it was, since a tool result can't be sent without its call.
    """
    start = len(messages) - 1
    if start > 0 and isinstance(previous := messages[start - 1], ModelResponse) and previous.tool_calls:
        start -= 1
    return start
