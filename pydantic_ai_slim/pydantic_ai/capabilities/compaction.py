"""The types the [`compact_history`][pydantic_ai.capabilities.AbstractCapability.compact_history] capability hook takes and returns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic_ai.messages import CompactionPart, CompactionReason, ModelMessage
from pydantic_ai.usage import RequestUsage

if TYPE_CHECKING:
    from pydantic_ai.models import Model, ModelRequestParameters
    from pydantic_ai.settings import ModelSettings

    from .abstract import AbstractCapability

__all__ = ('CompactionModelRequest', 'CompactionRequest', 'CompactionResult')


@dataclass(frozen=True, kw_only=True)
class CompactionModelRequest:
    """The request the conversation would send the model, for a handler that compacts with it.

    Core builds it, for each attempt, from the request as the
    [`prepare_model_request`][pydantic_ai.capabilities.AbstractCapability.prepare_model_request] hooks left it.
    """

    model: Model
    """The model that will serve the request the compacted history is sent with.

    Under [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] this is the candidate the attempt is for,
    not the step's model in [`RunContext.model`][pydantic_ai.tools.RunContext.model]. Under durable execution
    it's the model durability wrapped, so a request made through it runs as a durable model operation, like
    [`compact_messages`][pydantic_ai.models.Model.compact_messages].
    """

    settings: ModelSettings | None
    """The settings the conversation's request will be sent with."""

    parameters: ModelRequestParameters
    """The tools, output schema and other parameters the conversation's request will be sent with."""


@dataclass(kw_only=True)
class CompactionRequest:
    """What a [`compact_history`][pydantic_ai.capabilities.AbstractCapability.compact_history] hook is asked to compact, and for which model."""

    reason: CompactionReason
    """Why compaction was requested.

    The reason passed to [`RunContext.request_compaction`][pydantic_ai.tools.RunContext.request_compaction], or
    `'context_overflow'` when the model rejected the attempt for exceeding its context window.
    """

    messages: list[ModelMessage]
    """The run's history, ending with the request being answered, as this request shows it.

    The model request hooks' substitutions for this request are applied, like a file described for a model that can't
    read it, and what they only add for this request, like a reminder, or leave out of it is left out: see
    [request-only changes and compaction](../capabilities/custom.md#request-only-changes-and-compaction). The history
    gets the persistent originals of the messages you keep, and the request sent after the compaction gets this
    request's additions again. A [request-scoped][pydantic_ai.messages.SystemPromptPart.scope] prompt is here with its
    `scope`: keep it out of a summary as standing content, since it only applies to its own request.
    """

    conversation_request: CompactionModelRequest
    """The model, settings and parameters the conversation's own request will be sent with. Core builds it.

    An expert input, for a handler that compacts *with the conversation's own request*: the serving model's native
    compaction, or a summary sent with the same settings and tools so it reads the provider's prompt cache. A
    handler with a summarizer model of its own ignores it and uses its own settings. Its
    [`model`][pydantic_ai.capabilities.CompactionModelRequest.model] is the model the compacted history is for.
    """

    focus: str | None = None
    """What the compaction should keep, if the request said, like the argument to a `/compact` command."""

    capabilities: tuple[AbstractCapability[Any], ...] | None = None
    """The capabilities the request is for, as `capability=` on [`RunContext.request_compaction`][pydantic_ai.tools.RunContext.request_compaction] named them, or `None` when any capability may compact.

    Core only runs the `compact_history` hooks of these capabilities, or of the wrappers that hold them, and of the
    others only when [`fallback`][pydantic_ai.capabilities.CompactionRequest.fallback] is set. Several when requests
    for different capabilities were merged, in the order they were requested.
    """

    fallback: bool = False
    """Whether the other capabilities may compact once [`capabilities`][pydantic_ai.capabilities.CompactionRequest.capabilities] declined."""

    # Both lists are private to Pydantic AI and the Harness. They're init fields so that a copy made with
    # `dataclasses.replace`, such as the one `TieredCompaction` gives its next tier, shares them. A request built without
    # them, such as by a subclass with its own `__init__`, is read with `getattr`.
    _billed_unused: list[tuple[RequestUsage, RequestUsage]] = field(
        default_factory=list[tuple[RequestUsage, RequestUsage]], repr=False, compare=False
    )
    """Each billed model call of a handler whose response isn't used, already counted in the run's usage.

    A handler's usage object and the usage to charge for it. Core records the latter on the model request's context, for
    `SpendLimits` to accrue.
    """
    _record_notes: list[tuple[RequestUsage, RequestUsage]] = field(
        default_factory=list[tuple[RequestUsage, RequestUsage]], repr=False, compare=False
    )
    """The usage object of each compaction record a handler returned, with a copy of it as returned.

    `TieredCompaction` moves one to `_billed_unused` when a later tier raises, so the record isn't used.
    """


@dataclass(kw_only=True)
class CompactionResult:
    """The history a [`compact_history`][pydantic_ai.capabilities.AbstractCapability.compact_history] hook compacted."""

    messages: list[ModelMessage]
    """The history that replaces [`CompactionRequest.messages`][pydantic_ai.capabilities.CompactionRequest.messages].

    It has to contain `part` and end with the request being answered, and it can keep any other messages, like
    the most recent turns or, for OpenAI, the user messages the provider kept next to its compaction item. When
    `part` is in a `ModelRequest`, the standing system prompt the given history opens with, its leading
    `SystemPromptPart`s, has to stay first, ahead of `part`, so it's still sent as the system prompt.
    """

    part: CompactionPart
    """The part in `messages` that marks where the compacted history starts.

    A provider's compaction part goes in the [`ModelResponse`][pydantic_ai.messages.ModelResponse] it arrived
    in, and a summary you wrote in a [`ModelRequest`][pydantic_ai.messages.ModelRequest], without `provider_name`.
    It needs a summary in `content`, or a provider's encrypted content, so the history it replaces isn't lost.
    """

    handler: str
    """A stable identifier for what compacted, like `'openai'` or `'summarizing'`.

    It's reported on [`CompactionRecord.handler`][pydantic_ai.messages.CompactionRecord.handler], on the run result
    and in the [`CompactionEndEvent`][pydantic_ai.messages.CompactionEndEvent]'s record. Pick an identifier that is
    safe to persist and branch on, never a Python class name.
    """

    usage: RequestUsage = field(default_factory=RequestUsage)
    """What the compaction cost, for compaction that made model requests.

    It's counted in the run's usage, and checked against its usage limits. Without a `cost`, it's priced as a
    request to [`CompactionModelRequest.model`][pydantic_ai.capabilities.CompactionModelRequest.model].
    """

    kept_from: int | None = None
    """The index in `messages` where the messages kept as they were start.

    The messages from this index on have to be the last messages of
    [`CompactionRequest.messages`][pydantic_ai.capabilities.CompactionRequest.messages], unchanged; everything
    before it, `part` included, stands in for the rest of that history. A store that keeps the full conversation
    uses it to tell which of the original messages were summarized; see
    [`CompactionRecord`][pydantic_ai.messages.CompactionRecord].

    Set it to where your handler's kept tail starts: after the summary when you keep the latest turns as they
    were, or at the request being answered, the last message, when you keep nothing else. When it's `None`, core
    uses the longest tail after the message holding `part` that matches the end of the history it was given.
    """

    metadata: dict[str, Any] | None = None
    """Additional data about the compaction, reported on [`CompactionRecord.metadata`][pydantic_ai.messages.CompactionRecord.metadata].

    For example what a later request needs to know about the compaction, like the provider-side state it relies on.
    It's serialized with the run result, so keep it to JSON-compatible values.
    """


def _take_back_record(request: CompactionRequest, result: CompactionResult | None) -> None:  # pyright: ignore[reportUnusedFunction]
    """Note as used again the record `result` returns, if it was noted as unused.

    A capability can keep a result that a later `TieredCompaction` tier discarded and return it after all.
    """
    unused: list[tuple[RequestUsage, RequestUsage]] = getattr(request, '_billed_unused', [])
    for index, (usage, charge) in enumerate(unused):
        if result is not None and usage is result.usage:
            # A pending note means this result is another call's, answered with the same cached response.
            if not any(noted is usage for noted, _ in request._record_notes):  # pyright: ignore[reportPrivateUsage]
                del unused[index]
                request._record_notes.append((usage, charge))  # pyright: ignore[reportPrivateUsage]
            return
