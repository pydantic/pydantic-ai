"""Internal helpers for the `RunContext.enqueue` / `AgentRun.enqueue` APIs.

These types live here (rather than in `messages.py`) because they're internal runtime
state for the pending message queue, not part of the wire-serializable message history.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Collection, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import TYPE_CHECKING, Annotated, Any, Literal, SupportsIndex, TypeAlias, TypeGuard, TypeVar, cast

from pydantic import Discriminator, Field

from ._appended_messages import append_to_history
from ._capability_parts import demote_operator_lookalike_state, operator_voice_lookalike
from ._capability_state import CapabilityStateWrite, StateCopies
from ._framing import resembles_frame
from ._utils import fill_run_metadata, is_str_dict, stable_capability_id
from ._uuid import uuid7
from .exceptions import ModelRetry, UserError
from .messages import (
    _TOOL_KINDS,  # pyright: ignore[reportPrivateUsage]
    Authority,
    BinaryContent,
    CapabilityEvent,
    CapabilityLoadDeltaPart,
    CapabilityPart,
    CapabilitySource,
    CompactionPart,
    CustomEvent,
    DataCapabilityPart,
    EnqueuedMessagesEvent,
    InstructionBaselinePart,
    InstructionDeltaPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    ModelSettingsDeltaPart,
    OperatorSource,
    OperatorText,
    PendingMessagePlacement,
    RetryFeedbackPart,
    RetryPromptPart,  # pyright: ignore[reportDeprecated]  # TODO(v3): remove RetryPromptPart
    SpeechPart,
    StatePart,
    SystemPromptPart,
    TextContent,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    ToolSearchReturnPart,
    UserPromptPart,
    _CapabilityContentPart,  # pyright: ignore[reportPrivateUsage]
    _CapabilityInstructionPart,  # pyright: ignore[reportPrivateUsage]
    _is_unsourced,  # pyright: ignore[reportPrivateUsage]
    _lower_authority,  # pyright: ignore[reportPrivateUsage]
    _retry_feedback_text,  # pyright: ignore[reportPrivateUsage]
    _translate_legacy_retry_part,  # pyright: ignore[reportPrivateUsage]
)

if TYPE_CHECKING:
    from ._run_context import RunContext
    from .messages import UserContent
    from .models import ModelRequestContext
    from .tools import ToolDefinition


PendingMessagePriority: TypeAlias = Literal['asap', 'when_idle']
"""When to deliver a pending message.

- `'asap'`: Delivered at the earliest opportunity — either prepended to the next
    [`ModelRequest`][pydantic_ai.messages.ModelRequest], or, if the agent would
    otherwise terminate before another request, used to redirect the run into one
    more request.
- `'when_idle'`: Delivered only when the agent would otherwise terminate, after
    any `'asap'` messages. Doesn't interrupt in-flight work.
"""

QueueChangeMethod: TypeAlias = Literal['dequeue', 'set_enqueue_priority']
"""The methods that change a queued message, named in their errors."""


EnqueueContent: TypeAlias = 'UserContent | ModelRequestPart | ModelMessage'
"""A single item accepted by [`RunContext.enqueue`][pydantic_ai.tools.RunContext.enqueue]
and [`AgentRun.enqueue`][pydantic_ai.run.AgentRun.enqueue].

`enqueue` is variadic, so each item is one positional argument:

- [`UserContent`][pydantic_ai.messages.UserContent] (a `str` or a piece of multi-modal content
    like an [`ImageUrl`][pydantic_ai.messages.ImageUrl]): adjacent user content is gathered into a
    single [`UserPromptPart`][pydantic_ai.messages.UserPromptPart], so `enqueue('caption', image)`
    forms one user turn. To pass an existing list, spread it: `enqueue(*items)`.
- [`ModelRequestPart`][pydantic_ai.messages.ModelRequestPart] (e.g. a
    [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart]): included verbatim.
- [`ModelMessage`][pydantic_ai.messages.ModelMessage] (a complete
    [`ModelRequest`][pydantic_ai.messages.ModelRequest] or
    [`ModelResponse`][pydantic_ai.messages.ModelResponse]): emitted as its own message.

Consecutive part-style items (user content and `ModelRequestPart`s) are coalesced into a single
`ModelRequest`; complete `ModelMessage`s stay separate. This lets one `enqueue` call inject an
interleaved exchange (e.g. a synthetic tool call + result — a `ModelResponse` followed by a
`ModelRequest`). The assembled sequence must end in a `ModelRequest` so the agent has something to
respond to.
"""


def _build_enqueue_messages(
    items: Sequence[EnqueueContent], *, stated: Callable[[], bool] = lambda: False
) -> list[ModelMessage]:
    """Assemble enqueue items into a list of [`ModelMessage`][pydantic_ai.messages.ModelMessage]s.

    Adjacent [`UserContent`][pydantic_ai.messages.UserContent] items are gathered into one
    [`UserPromptPart`][pydantic_ai.messages.UserPromptPart], and part-style items (user content and
    [`ModelRequestPart`][pydantic_ai.messages.ModelRequestPart]s) are coalesced into a single
    [`ModelRequest`][pydantic_ai.messages.ModelRequest]; complete `ModelMessage`s are emitted as-is.
    Order is preserved, so a `ModelResponse` followed by part-style items produces the response then
    a request built from those parts.
    """
    messages: list[ModelMessage] = []
    parts: list[ModelRequestPart] = []
    content: list[UserContent] = []

    def flush_content() -> None:
        if content:
            # Collapse a lone string to `str` content, matching `Agent.run('...')`; anything else
            # (multiple items, or a single non-string like an image) becomes a content list.
            single = content[0] if len(content) == 1 and isinstance(content[0], str) else list(content)
            parts.append(UserPromptPart(content=single))
            content.clear()

    def flush_request() -> None:
        flush_content()
        if parts:
            messages.append(ModelRequest(parts=list(parts)))
            parts.clear()

    for item in items:
        if isinstance(item, (ModelRequest, ModelResponse)):
            flush_request()
            messages.append(item)
        elif isinstance(
            item,
            (
                SystemPromptPart,
                UserPromptPart,
                ToolReturnPart,
                RetryPromptPart,  # pyright: ignore[reportDeprecated]  # TODO(v3): remove RetryPromptPart
                RetryFeedbackPart,
                ToolSearchReturnPart,
                ToolAvailabilityDeltaPart,
                CapabilityLoadDeltaPart,
                ModelSettingsDeltaPart,
                InstructionDeltaPart,
                InstructionBaselinePart,
                SpeechPart,
                CompactionPart,
                CapabilityPart,
            ),
        ):
            flush_content()
            parts.append(item)
        else:
            content.append(item)
    flush_request()
    _check_operator_voice(messages, stated=stated)
    return messages


def _check_operator_voice(messages: Sequence[ModelMessage], *, stated: Callable[[], bool]) -> None:
    """Raise if a [`CapabilityPart`][pydantic_ai.messages.CapabilityPart] would say something that looks like a framework frame in the application's voice.

    A `StatePart` a capability enqueues (`stated`) is checked once it's stamped with the capability's authority instead,
    and stated as data with no authority, as one its `get_state()` returns is.
    """
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if isinstance(part, CapabilityPart) and operator_voice_lookalike(part):
                if isinstance(part, StatePart) and stated():
                    continue
                raise UserError(
                    f"Capability part {part.kind!r} speaks in the application's voice, but its content contains "
                    'something that looks like a framework frame (such as a `<system` tag), which is usually data '
                    'interpolated into it. Put that data in a `DataCapabilityPart` kind.'
                )


def stamp_capability_parts(
    messages: Sequence[ModelMessage], capability_id: str, ceiling: Authority
) -> list[ModelMessage]:
    """`messages` with every [`CapabilityPart`][pydantic_ai.messages.CapabilityPart] attributed to the capability that enqueued it.

    A part with no `capability_id` yet gets `capability_id`, and a part whose source has more authority than the
    capability's `ceiling` gets a [`CapabilitySource`][pydantic_ai.messages.CapabilitySource] with that authority
    instead, so the history says who wrote it and with how much authority.

    Prompt parts that would speak with more authority than `ceiling` become capability parts at it: a
    `SystemPromptPart` below `'operator'`, and a `UserPromptPart` below `'user'`. Enqueued content never gains
    authority on its way to the model.

    A `ModelResponse`, or a request with `instructions`, from a capability below `'operator'` raises `UserError`.
    Requests and parts are copied, never changed in place: a capability can enqueue a request it took from the run's
    history, which must stay as it was.
    """
    return [
        _request_within_ceiling(message, capability_id, ceiling)
        if isinstance(message, ModelRequest)
        else _response_within_ceiling(message, capability_id, ceiling)
        for message in messages
    ]


def _request_within_ceiling(message: ModelRequest, capability_id: str, ceiling: Authority) -> ModelRequest:
    """A copy of `message` with each part as a capability at `ceiling` may send it, and attributed to the capability."""
    if ceiling != 'operator' and message.instructions is not None:
        raise UserError(
            f'Capability {capability_id!r} has {ceiling!r} authority, so it cannot enqueue a `ModelRequest` with '
            "`instructions`, which the model reads in the application's voice. Send what it says as a "
            '`CapabilityPart` instead.'
        )
    return replace(
        message,
        parts=[
            _stamped(part, capability_id, ceiling) if isinstance(part, CapabilityPart) else part
            for part in (within_ceiling(part, capability_id, ceiling) for part in message.parts)
        ],
    )


def _response_within_ceiling(message: ModelResponse, capability_id: str, ceiling: Authority) -> ModelResponse:
    """`message`, which only a capability with operator authority can enqueue: the model reads it as its own turn."""
    if ceiling != 'operator':
        raise UserError(
            f'Capability {capability_id!r} has {ceiling!r} authority, so it cannot enqueue a `ModelResponse`, which '
            "the model reads as its own turn. Only a capability with operator authority can write the model's turns."
        )
    return message


def within_ceiling(part: ModelRequestPart, capability_id: str, ceiling: Authority) -> ModelRequestPart:
    """`part` as a capability below operator authority may send it, or `UserError` if it can't send it at all.

    An allowlist, so a part type added later is refused until it's decided how it reads below the application's voice: a
    capability part is lowered when it's stamped, a system prompt becomes an instruction at `ceiling`, user text at
    `'none'` becomes data, retry feedback becomes the capability's own text (user text at `'user'`, data at `'none'`),
    and a plain tool return is tool output whatever its sender (as are the fields of a typed one a hook received that
    its kind declares no shape for, which `hold_added_messages` lets through). Anything else is refused, such as the
    framework's records of the run's own state, which the model reads in the application's voice, a summary standing in
    for earlier history, a typed tool return the framework acts on, a plain one with metadata that is read back and
    acted on (see `register_acted_on_metadata`), and speech below `'user'`. Which call such a return answers isn't known
    here, so an entry registered for some calls' returns counts on any return.
    """
    if ceiling == 'operator':
        return part
    source = CapabilitySource(capability_id, authority=ceiling)
    match part:
        case RetryFeedbackPart():
            # Feedback says the application's validation failed, which only the application can say: below it, it's
            # the capability's own text, the user's at `'user'` and data at `'none'`.
            text = _retry_feedback_text(part)
            if ceiling == 'none':
                return _CapabilityContentPart(content=text, source=source, timestamp=part.timestamp)
            return UserPromptPart(content=text, timestamp=part.timestamp)
        # TODO(v3): remove RetryPromptPart
        case RetryPromptPart(tool_name=None):  # pyright: ignore[reportDeprecated]
            return within_ceiling(_translate_legacy_retry_part(part), capability_id, ceiling)
        # A legacy retry bound to a tool call is that call's result: tool output.
        case CapabilityPart() | RetryPromptPart():  # pyright: ignore[reportDeprecated]
            return part
        case SystemPromptPart():
            return _CapabilityInstructionPart(
                content=OperatorText(part.content),
                source=source,
                scope=part.scope,
                metadata=part.metadata,
                timestamp=part.timestamp,
            )
        case UserPromptPart():
            if ceiling == 'none':
                return _CapabilityContentPart(content=part.content, source=source, timestamp=part.timestamp)
            return part
        case SpeechPart() if ceiling == 'user':
            return part
        case ToolReturnPart() if (
            type(part) is ToolReturnPart and not _is_legacy_discovery(part) and not _acted_on_metadata(part, None)
        ):
            return part
        case _:
            raise UserError(
                f'Capability {capability_id!r} has {ceiling!r} authority, so it cannot enqueue '
                f'`{type(part).__name__}`, which only a capability with operator authority can send.'
            )


def _stamped(
    part: CapabilityPart, capability_id: str, ceiling: Authority, inside: Collection[str] = ()
) -> CapabilityPart:
    """A copy of `part` attributed to the capability `capability_id`, with its source lowered to `ceiling`.

    A `StatePart` built without a source takes the capability's, at `ceiling`. Below `'operator'`, the part is the
    capability's whatever `capability_id` it was built with: code that reads the id, such as the withdrawal of a
    capability's state when it's unloaded or removed, can't be told the part is another capability's. So is a
    `CapabilitySource` naming another capability, which the notes and frames name as the author: it names this one,
    keeping its authority, which is already no more than `ceiling`. Not refused, so a capability with less authority
    can't fail the run with it. An id in `inside`, the run ids of the capabilities this one holds, is kept: a part one
    of them added in a hook of its own is stamped as its own there, and holding it again for the capability around it
    leaves it the author's. At `'operator'`, an explicit `capability_id` is kept, as the application may attribute a
    part deliberately.
    """
    source = part.source
    if isinstance(part, StatePart) and _is_unsourced(part):
        source = OperatorSource() if ceiling == 'operator' else CapabilitySource(capability_id, authority=ceiling)
    elif _lower_authority(source.authority, ceiling) != source.authority:
        source = CapabilitySource(capability_id, authority=ceiling)
    elif (
        ceiling != 'operator'
        and isinstance(source, CapabilitySource)
        and source.capability_id != capability_id
        and source.capability_id not in inside
    ):
        source = CapabilitySource(capability_id, authority=source.authority)
    keeps_id = ceiling == 'operator' or part.capability_id in inside
    attributed = (part.capability_id or capability_id) if keeps_id else capability_id
    stamped = replace(part, capability_id=attributed, source=source)
    # Checked once the part has the authority it's sent at: a `StatePart` without a source only gets it here.
    return demote_operator_lookalike_state(stamped, capability_id) if isinstance(stamped, StatePart) else stamped


def hand_built_capability_speech(messages: Sequence[ModelMessage]) -> str | None:
    """What in `messages` a capability built by hand that a [`CapabilityPart`][pydantic_ai.messages.CapabilityPart] should say, or `None`.

    That's a bare `SystemPromptPart`, or user-channel text with something that looks like a framework frame (a
    `<system` or `<pyai:context` tag).
    """
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if isinstance(part, SystemPromptPart):
                return 'a bare `SystemPromptPart`'
            if isinstance(part, UserPromptPart) and any(
                resembles_frame(item if isinstance(item, str) else item.content)
                for item in ([part.content] if isinstance(part.content, str) else part.content)
                if isinstance(item, str | TextContent)
            ):
                return 'user text containing what looks like a framework frame (such as a `<system` tag)'
    return None


@dataclass
class PendingMessage:
    """One or more [`ModelMessage`][pydantic_ai.messages.ModelMessage]s queued for injection into the agent conversation.

    Enqueued via [`RunContext.enqueue`][pydantic_ai.tools.RunContext.enqueue] or
    [`AgentRun.enqueue`][pydantic_ai.run.AgentRun.enqueue] and automatically drained
    at the appropriate time during the agent run by the internal `PendingMessageDrainCapability`.
    """

    messages: list[ModelMessage]
    """The message(s) to inject, in order. Always ends in a
    [`ModelRequest`][pydantic_ai.messages.ModelRequest]."""

    priority: PendingMessagePriority = 'asap'
    """When to deliver these messages:

    - `'asap'`: at the earliest opportunity (next model request, or redirect if the agent
        would otherwise terminate).
    - `'when_idle'`: only when the agent would otherwise terminate, after `'asap'` messages.
    """

    enqueue_id: str = field(default_factory=lambda: str(uuid7()))
    """Unique identifier for this enqueue call, surfaced on the
    [`EnqueuedMessagesEvent`][pydantic_ai.messages.EnqueuedMessagesEvent] emitted when the messages
    are delivered, and returned by [`enqueue`][pydantic_ai.tools.RunContext.enqueue]."""

    placement: PendingMessagePlacement = 'append'
    """Where these messages land in the request they're delivered into:

    - `'append'`: after what the history already holds.
    - `'before_prompt'`: right before the user prompt in the request being sent, when it holds one.
    """

    _tool_call: tuple[str, int] | None = field(default=None, repr=False, compare=False)
    """The `tool_call_id` and run step of the tool call whose result this content goes next to, if any.

    Set by `from_content` for parts enqueued with `priority='asap'` during a tool call (from the tool or a
    capability hook wrapping it). Only `asap` delivery reads it, so content demoted to `when_idle` is
    delivered as its own request, and goes next to the result again if promoted back before the request
    carrying that result is sent. The step matters because a model may reuse a `tool_call_id` later, and
    content an earlier call enqueues late (say, from a task it started) mustn't go next to the later return.
    """

    @classmethod
    def from_content(
        cls,
        *content: EnqueueContent,
        priority: PendingMessagePriority = 'asap',
        placement: PendingMessagePlacement = 'append',
        enqueue_id: str | None = None,
        _tool_call: tuple[str, int] | None = None,
        _stated: Callable[[], bool] = lambda: False,
    ) -> PendingMessage | None:
        """Build a `PendingMessage` from `enqueue` arguments, or `None` when there's nothing to send.

        Returns `None` for an empty call (enqueueing nothing is a no-op rather than an error).
        `_tool_call` is the `tool_call_id` and run step of the tool call being executed, if any. It's kept
        only for content made of parts, which can go next to that call's result. `_stated` says a capability is
        enqueueing it, so a `StatePart` without a `source` takes the capability's when it's stamped. It's only called
        for a `StatePart` that needs it, as finding the caller reads fields a durable unit's context may not carry.

        Raises:
            UserError: If the assembled messages don't end in a
                [`ModelRequest`][pydantic_ai.messages.ModelRequest] — e.g. a lone `ModelResponse` —
                since the agent needs a request to respond to, if `enqueue_id` is an empty string, or if
                content placed `'before_prompt'` is anything but data capability parts.
        """
        if enqueue_id is not None and not enqueue_id:
            raise UserError('`enqueue_id` must be a non-empty string.')
        messages = _build_enqueue_messages(content, stated=_stated)
        if not messages:
            return None
        if not isinstance(messages[-1], ModelRequest):
            raise UserError(
                'Enqueued content must end with a `ModelRequest` (or user content / `ModelRequestPart` '
                'items that form one), so the agent has a request to respond to.'
            )
        _check_state_keys(messages, stated=_stated)
        complete_messages = any(isinstance(item, ModelRequest | ModelResponse) for item in content)
        if placement == 'before_prompt':
            _check_before_prompt(messages, complete_messages=complete_messages)
        if priority != 'asap' or complete_messages:
            _tool_call = None
        if enqueue_id is not None:
            return cls(
                messages=messages,
                priority=priority,
                enqueue_id=enqueue_id,
                placement=placement,
                _tool_call=_tool_call,
            )
        return cls(messages=messages, priority=priority, placement=placement, _tool_call=_tool_call)


def _check_state_keys(messages: Sequence[ModelMessage], *, stated: Callable[[], bool]) -> None:
    """Raise if `messages` has a `StatePart` without a `key`, or without a `source` when no capability enqueues it.

    Only a `get_state()` value can leave out the key, and only a capability's part the source, which it then takes.
    """
    state_parts = (
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, StatePart)
    )
    for part in state_parts:
        if not part.key:
            raise UserError(
                f'The enqueued `{type(part).__name__}` has no `key`: only a value returned from `get_state()` '
                'can leave it out, as it takes the key it is returned under.'
            )
        if _is_unsourced(part) and not stated():
            raise UserError(
                f'The enqueued `{type(part).__name__}` for {part.key!r} has no `source`, and no capability is '
                'enqueueing it to take the authority of: pass `source=`, such as `UserSource()` for a value '
                'the user controls or `ToolResultSource(tool_name=...)` for one a tool reported.'
            )


def _check_before_prompt(messages: Sequence[ModelMessage], *, complete_messages: bool) -> None:
    """Raise unless `messages` is content that can go before the user's prompt: data capability parts and state.

    Instructions and system prompts are left out: on a model with sealed system blocks, a request's own system
    prompts are sent after the user's words on purpose (`_system_prompts_after_user_words`), so they stay with
    `'append'`. So is plain user content, which ahead of the user's own prompt would read as the user speaking.
    """
    if complete_messages:
        raise UserError(
            "`placement='before_prompt'` puts the content inside the request being sent, so enqueue "
            '`DataCapabilityPart`s or `StatePart`s, not a complete `ModelRequest` or `ModelResponse`.'
        )
    for message in messages:
        assert isinstance(message, ModelRequest)  # Parts and user content always build one request.
        for part in message.parts:
            # A statement of state is data the model reads, so it can go before the prompt too.
            if not isinstance(part, DataCapabilityPart | StatePart):
                raise UserError(
                    "`placement='before_prompt'` is for data the model reads before the user's question: a "
                    f'`DataCapabilityPart` kind or a `StatePart`, not `{type(part).__name__}`. Instructions, system '
                    'prompts and '
                    "user content keep the default `placement='append'`."
                )


CapabilityLoadRecord: TypeAlias = CapabilityLoadDeltaPart | ToolAvailabilityDeltaPart
"""A part recording a capability load from code: the load itself, or the reveal of the capability's tools."""


@dataclass(frozen=True)
class _IncomingCollector:
    """Registered `Inbox` collector callbacks for a single run."""

    collect: Callable[[RunContext[Any], bool], Any]
    close_if_empty: Callable[[RunContext[Any]], int]
    close_if_empty_async: Callable[[RunContext[Any]], Any] | None
    on_pause: Callable[[RunContext[Any]], Any]
    reopen_async: Callable[[RunContext[Any]], Any] | None


class PendingMessageQueue(list[PendingMessage]):
    """A run's pending messages with thread-safe append and drain operations."""

    def __init__(
        self,
        messages: Iterable[PendingMessage] = (),
        capability_loads: Iterable[CapabilityLoadRecord] = (),
        held_at_start: Iterable[ModelRequestPart] | None = None,
        seen_enqueue_ids: Iterable[str] = (),
    ) -> None:
        super().__init__(messages)
        # Kept apart from the list items: a capability load rides along with the next model request
        # but must never make the run continue, and code that checks whether messages are pending
        # (e.g. to decide whether the run will continue) must not see it.
        self._capability_loads: list[CapabilityLoadRecord] = list(capability_loads)
        # The tool definitions the model was last given for each queued unload's capability, as its `prepare_tools`
        # left them, until the unload records what that hook changed in them. Not pickled: an unload without them
        # resolves them again.
        self._unload_tool_defs: list[tuple[CapabilityLoadDeltaPart, list[ToolDefinition]]] = []
        self._closed = False
        self._lock = threading.RLock()
        self._on_append: list[Callable[[], None]] = []
        self._seen_enqueue_ids: set[str] = {pending.enqueue_id for pending in self} | set(seen_enqueue_ids)
        self._incoming_collectors: list[_IncomingCollector] = []
        # The request content was last put into, as `(request it replaced first, current copy)`, and the last part
        # put next to each call's return and before the prompt in it, so a later delivery in the same step puts its
        # content after those.
        self._spliced_request: tuple[ModelRequest, ModelRequest] | None = None
        self._last_delivered_for_call: dict[str, ModelRequestPart] = {}
        self._last_delivered_before_prompt: ModelRequestPart | None = None
        # The `(run step, call position)` of content a durable run queued for a tool call, by `enqueue_id`.
        self._call_order: dict[str, tuple[int, int]] = {}
        self._delivered_requests: list[ModelRequest] = []
        # The parts of the unanswered requests the run's history ended in when it started, which no copy of an
        # enqueued message has matched yet (`skip_already_held`). `None` until the first drain reads them. Pickled with
        # the queue, so a run resumed at a step boundary doesn't match a copy again that one matched before it.
        self._held_at_start: list[ModelRequestPart] | None = None if held_at_start is None else list(held_at_start)

    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[
        type[PendingMessageQueue],
        tuple[list[PendingMessage], list[CapabilityLoadRecord], list[ModelRequestPart] | None, set[str]],
    ]:
        return (
            PendingMessageQueue,
            (list(self), list(self._capability_loads), self._held_at_start, set(self._seen_enqueue_ids)),
        )

    def append(self, pending: PendingMessage) -> None:
        with self._lock:
            if self._closed:
                raise UserError('`enqueue` is not available because the agent run has ended.')
            if pending.enqueue_id in self._seen_enqueue_ids:
                return
            self._seen_enqueue_ids.add(pending.enqueue_id)
            super().append(pending)
            listeners = list(self._on_append)
        for listener in listeners:
            listener()

    @property
    def is_closed(self) -> bool:
        with self._lock:
            return self._closed

    def register_incoming_collector(
        self,
        collect: Callable[[RunContext[Any], bool], Any],
        *,
        on_close_if_empty: Callable[[RunContext[Any]], int] = lambda _ctx: 0,
        on_close_if_empty_async: Callable[[RunContext[Any]], Any] | None = None,
        on_pause: Callable[[RunContext[Any]], Any] = lambda _ctx: None,
        on_reopen_async: Callable[[RunContext[Any]], Any] | None = None,
    ) -> Callable[[], None]:
        """Register an inbox collector and return a callback that unregisters it."""
        entry = _IncomingCollector(
            collect=collect,
            close_if_empty=on_close_if_empty,
            close_if_empty_async=on_close_if_empty_async,
            on_pause=on_pause,
            reopen_async=on_reopen_async,
        )
        with self._lock:
            self._incoming_collectors.append(entry)

        def unregister() -> None:
            with self._lock, suppress(ValueError):
                self._incoming_collectors.remove(entry)

        return unregister

    async def collect_incoming(self, ctx: RunContext[Any], *, at_end: bool) -> int:
        """Run registered inbox collectors in registration order, returning raw messages read."""
        with self._lock:
            collectors = [entry.collect for entry in self._incoming_collectors]
        total = 0
        for collect in collectors:
            total += int(await collect(ctx, at_end))
        return total

    async def drain_incoming_on_pause(self, ctx: RunContext[Any]) -> None:
        """Drain buffered native inbox messages before pausing or ending a stream so accepted items aren't lost."""
        with self._lock:
            handlers = [entry.on_pause for entry in self._incoming_collectors]
        for on_pause in handlers:
            maybe_coro = on_pause(ctx)
            if maybe_coro is not None:
                await maybe_coro

    def close_incoming_if_empty(self, ctx: RunContext[Any]) -> int:
        """Synchronously close empty native receivers, or drain and return count if late messages arrived."""
        with self._lock:
            closers = [entry.close_if_empty for entry in self._incoming_collectors]
        drained = 0
        for on_close in closers:
            drained += on_close(ctx)
        return drained

    async def close_incoming_if_empty_async(self, ctx: RunContext[Any]) -> int:
        """Asynchronously close empty native receivers that require engine I/O, returning any late arrivals."""
        with self._lock:
            closers = [
                entry.close_if_empty_async
                for entry in self._incoming_collectors
                if entry.close_if_empty_async is not None
            ]
        drained = 0
        for on_close_async in closers:
            drained += int(await on_close_async(ctx))
        return drained

    async def reopen_incoming_async(self, ctx: RunContext[Any]) -> None:
        """Reopen async native receivers if a concurrent local enqueue redirected the run after async close."""
        with self._lock:
            reopeners = [entry.reopen_async for entry in self._incoming_collectors if entry.reopen_async is not None]
        for on_reopen in reopeners:
            await on_reopen(ctx)

    @contextmanager
    def watch_append(self, callback: Callable[[], None]) -> Generator[None]:
        """Call `callback` whenever a message is appended while this context is open."""
        with self._lock:
            self._on_append.append(callback)
        try:
            yield
        finally:
            with self._lock:
                self._on_append.remove(callback)

    def append_in_call_order(self, pending: PendingMessage, call_order: tuple[int, int]) -> None:
        """Queue content a durable run queued for a tool call, in call order among the step's other calls' content.

        The content is what the call's durable unit carried, or what was enqueued for the call from the run's own
        context, such as by an `after_tool_execute` hook. Parallel tool calls' units complete in an order a replay
        doesn't reproduce, so the content goes before the first content already queued for a later call of the same
        step, which `call_order` (the run step and the call's position in its model response) identifies, and so
        before anything queued after that content. Content for the same call keeps the order it was queued in, which
        doesn't depend on timing: the unit's carried content, then what a hook enqueued once the unit completed.
        Other queued content keeps its place.
        """
        with self._lock:
            if self._closed:
                raise UserError('`enqueue` is not available because the agent run has ended.')
            if pending.enqueue_id in self._seen_enqueue_ids:
                existing_order = self._call_order.get(pending.enqueue_id)
                if (
                    existing_order is not None
                    and existing_order[0] == call_order[0]
                    and existing_order[1] > call_order[1]
                    and remove_pending(self, pending.enqueue_id)
                ):
                    # Parallel tool calls in the same step may finish in a different order on replay:
                    # let the earlier call in deterministic tool-call order win the duplicate `enqueue_id`.
                    pass
                else:
                    return
            self._seen_enqueue_ids.add(pending.enqueue_id)
            index = next(
                (
                    index
                    for index, queued in enumerate(self)
                    if (earlier := self._call_order.get(queued.enqueue_id)) is not None
                    and earlier[0] == call_order[0]
                    and earlier[1] > call_order[1]
                ),
                len(self),
            )
            super().insert(index, pending)
            self._call_order[pending.enqueue_id] = call_order

    def pop_priority(
        self, priority: PendingMessagePriority, enqueue_ids: Collection[str] | None = None
    ) -> list[PendingMessage]:
        """Remove and return the queued messages with `priority`, only those in `enqueue_ids` when it's given."""
        with self._lock:
            if enqueue_ids is None:
                return self._pop_priority(priority)
            selected = [
                pending for pending in self if pending.priority == priority and pending.enqueue_id in enqueue_ids
            ]
            # Each `enqueue_id` is unique, so a set lookup keeps this linear however much was queued.
            selected_ids = {pending.enqueue_id for pending in selected}
            self[:] = [pending for pending in self if pending.enqueue_id not in selected_ids]
            return selected

    def dequeue(self, enqueue_id: str) -> bool:
        """Remove the queued message `enqueue_id`, or return `False` if it isn't queued (any more).

        A closed queue can hold messages a run left early didn't deliver; they're out of reach too.
        Dequeuing leaves `enqueue_id` marked as seen for the remainder of the run so a retried
        delivery with the same ID does not re-insert a message that was deliberately removed.
        """
        with self._lock:
            return not self._closed and remove_pending(self, enqueue_id)

    def set_enqueue_priority(self, enqueue_id: str, priority: PendingMessagePriority) -> bool:
        """Give the queued message `enqueue_id` a new priority, keeping its place, or return `False` if it isn't queued."""
        with self._lock:
            return not self._closed and set_pending_priority(self, enqueue_id, priority)

    def append_capability_load(self, capability_id: str, records: Sequence[CapabilityLoadRecord]) -> bool:
        """Queue the records of a load of `capability_id`, delivered together with the next model request.

        Returns `False`, queueing nothing, if a load of `capability_id` is already queued. The check and the append
        happen under one lock, so parallel tool calls in worker threads can't both queue the same load.
        """
        with self._lock:
            if self._closed:
                raise UserError('`ctx.load_capability()` is not available because the agent run has ended.')
            if any(
                isinstance(record, CapabilityLoadDeltaPart) and capability_id in record.loaded
                for record in self._capability_loads
            ):
                return False
            self._capability_loads.extend(records)
            return True

    def append_capability_unload(
        self, capability_id: str, *, loaded: bool, reloadable: bool, tool_defs: Sequence[ToolDefinition] = ()
    ) -> bool:
        """Queue an unload of `capability_id`, delivered together with the next model request.

        It's recorded as a `CapabilityLoadDeltaPart` with `reloadable`, followed by a `ToolAvailabilityDeltaPart`
        removing the capability's tools, if it has any. `tool_defs` are the definitions the model was last
        given for those tools, from which the record's `_prepared_tools` is made before it reaches history (see
        `take_unload_tool_defs`). `loaded` is whether history already loads it. A capability it doesn't load can only
        have a load queued, which the unload cancels: the queued records are dropped, so the load never reaches
        history. Returns `False`, queueing nothing, if there's nothing to unload: it isn't loaded and has no load
        queued, or its unload is already queued. An unload already queued is made non-reloadable by one with
        `reloadable=False`, so the stricter policy holds whichever call came first.
        """
        with self._lock:
            if self._closed:
                raise UserError('`ctx.unload_capability()` is not available because the agent run has ended.')
            if (index := self._queued_record(capability_id, unload=True)) is not None:
                queued = self._capability_loads[index]
                assert isinstance(queued, CapabilityLoadDeltaPart)
                if not reloadable:
                    queued.reloadable = False
                return False
            if (index := self._queued_record(capability_id, unload=False)) is not None:
                # The load's reveal follows it, if it has one.
                reveal = self._capability_loads[index + 1 : index + 2]
                del self._capability_loads[
                    index : index + 1 + sum(isinstance(r, ToolAvailabilityDeltaPart) for r in reveal)
                ]
                return True
            if not loaded:
                return False
            record = CapabilityLoadDeltaPart(unloaded=[capability_id], reloadable=reloadable)
            self._capability_loads.append(record)
            if tool_defs:
                self._unload_tool_defs.append((record, list(tool_defs)))
                self._capability_loads.append(
                    ToolAvailabilityDeltaPart(tools_removed=sorted(tool_def.name for tool_def in tool_defs))
                )
            return True

    def take_unload_tool_defs(self, record: CapabilityLoadDeltaPart) -> list[ToolDefinition] | None:
        """The tool definitions `append_capability_unload` was given for the unload `record`, once, if it was given any."""
        with self._lock:
            index = next((i for i, (queued, _) in enumerate(self._unload_tool_defs) if queued is record), None)
            return None if index is None else self._unload_tool_defs.pop(index)[1]

    def queued_capability_unloads(self) -> list[CapabilityLoadDeltaPart]:
        """The unloads queued, without taking them off the queue."""
        with self._lock:
            return [
                record
                for record in self._capability_loads
                if isinstance(record, CapabilityLoadDeltaPart) and record.unloaded
            ]

    def cancel_capability_unload(self, capability_id: str) -> bool:
        """Drop the queued unload of `capability_id`, so a load of it that follows leaves it loaded, or return `False` if none is queued."""
        with self._lock:
            if (index := self._queued_record(capability_id, unload=True)) is None:
                return False
            # The removal of its tools follows it, if it has one.
            record = self._capability_loads[index]
            self._unload_tool_defs = [entry for entry in self._unload_tool_defs if entry[0] is not record]
            following = self._capability_loads[index + 1 : index + 2]
            del self._capability_loads[
                index : index + 1 + sum(isinstance(r, ToolAvailabilityDeltaPart) for r in following)
            ]
            return True

    def _queued_record(self, capability_id: str, *, unload: bool) -> int | None:
        """The index of the queued record that unloads (or else loads) `capability_id`. The caller holds the lock."""
        return next(
            (
                index
                for index, record in enumerate(self._capability_loads)
                if isinstance(record, CapabilityLoadDeltaPart)
                and capability_id in (record.unloaded if unload else record.loaded)
            ),
            None,
        )

    def pop_capability_loads(self) -> list[CapabilityLoadRecord]:
        with self._lock:
            loads, self._capability_loads = self._capability_loads, []
            return loads

    def pop_capability_unloads(self) -> list[CapabilityLoadRecord]:
        """Pop the queued unloads, each with the removal of its tools that follows it, leaving the loads queued."""
        with self._lock:
            unloads: list[CapabilityLoadRecord] = []
            loads: list[CapabilityLoadRecord] = []
            target = loads
            for record in self._capability_loads:
                if isinstance(record, CapabilityLoadDeltaPart):
                    target = unloads if record.unloaded else loads
                target.append(record)
            self._capability_loads = loads
            return unloads

    def drain_at_end(
        self,
        *,
        close_if_empty: bool = True,
        on_empty: Callable[[], int] | None = None,
    ) -> tuple[list[PendingMessage], list[PendingMessage]]:
        """Drain both priorities, or atomically close a queue with nothing that continues the run.

        Queued capability loads stay queued for the request the drained messages continue the run with,
        or, as a load alone never continues it, for the caller to record the unloads among them as the run ends.
        Pass `close_if_empty=False` when the caller will re-check an external incoming source before closing.
        When `on_empty` is supplied and the queue is empty, it runs under the queue lock before closing; if it
        returns a positive count (e.g. a native incoming transport drained late messages), the queue stays open
        and any newly enqueued items are drained immediately.
        """
        with self._lock:
            asap = self._pop_priority('asap')
            when_idle = self._pop_priority('when_idle')
            if not asap and not when_idle and close_if_empty:
                if on_empty is not None and on_empty() > 0:
                    asap = self._pop_priority('asap')
                    when_idle = self._pop_priority('when_idle')
                if not asap and not when_idle:
                    self._closed = True
            return asap, when_idle

    def drain_at_pause(self) -> list[PendingMessage] | None:
        """Close the queue for a deferred-tool pause and drain it, or leave its messages queued if one can't be recorded.

        When the run resumes, a recorded `ModelResponse` would read as the paused response, and an interrupted
        `ModelRequest` as the run stopping partway, which closes out the paused calls.
        """
        with self._lock:
            self._closed = True
            if any(
                isinstance(message, ModelResponse) or message.state != 'complete'
                for pending in self
                for message in pending.messages
            ):
                return None
            return [*self._pop_priority('asap'), *self._pop_priority('when_idle')]

    def close(self) -> None:
        with self._lock:
            self._closed = True

    def request_in_history(self, request: ModelRequest) -> ModelRequest:
        """The copy in history of `request`, if enqueued content was put into it, else `request` itself."""
        if self._spliced_request is not None and self._spliced_request[0] is request:
            return self._spliced_request[1]
        return request

    def release_when_idle(self) -> None:
        """Deliver the queued `'when_idle'` content with the next request, as the run would otherwise have ended.

        Used when a validated output is refused because content was pending (see `end_strategy`): that content then
        reaches the model before it gives its output again, whatever its priority. Content keeps its queue order.
        """
        with self._lock:
            for pending in self:
                pending.priority = 'asap'

    def note_delivered(self, messages: Sequence[ModelMessage]) -> None:
        """Remember the requests in `messages`, delivered as messages of their own, which `take_delivered` returns."""
        with self._lock:
            self._delivered_requests.extend(message for message in messages if isinstance(message, ModelRequest))

    def take_delivered(self) -> list[ModelRequest]:
        """The requests delivered as messages of their own since the last call, which this forgets."""
        with self._lock:
            delivered, self._delivered_requests = self._delivered_requests, []
        return delivered

    def _pop_priority(self, priority: PendingMessagePriority) -> list[PendingMessage]:
        selected = [pending for pending in self if pending.priority == priority]
        self[:] = [pending for pending in self if pending.priority != priority]
        return selected


def remove_pending(messages: list[PendingMessage], enqueue_id: str) -> bool:
    """Remove the message `enqueue_id` from `messages`, returning whether it was there. The caller handles locking."""
    for index, pending in enumerate(messages):
        if pending.enqueue_id == enqueue_id:
            del messages[index]
            return True
    return False


def set_pending_priority(messages: list[PendingMessage], enqueue_id: str, priority: PendingMessagePriority) -> bool:
    """Give the message `enqueue_id` in `messages` a new priority, returning whether it was there. The caller handles locking."""
    for pending in messages:
        if pending.enqueue_id == enqueue_id:
            pending.priority = priority
            return True
    return False


@dataclass
class UnitSideEffects:
    """What code inside a durable unit enqueued and emitted, carried in the unit's recorded result.

    A durable unit's recorded result is replayed on recovery (DBOS), cache hit (Prefect), or across the
    activity boundary (Temporal) without re-running its code. So messages can't reach the run while the unit
    runs: they're recorded here, and the container queues them when it gets the result, on the first run and on
    every replay alike. Events are recorded too, and the container emits them when it gets the result, except
    those of a body that ran in the container's process, which delivered them live (see `execution_id`).
    """

    enqueued: list[PendingMessage] = field(default_factory=list[PendingMessage])
    """Messages from `ctx.enqueue()`, in the order they were enqueued."""

    emitted: list[Annotated[CustomEvent | CapabilityEvent, Discriminator('event_kind')]] = field(
        default_factory=list[CustomEvent | CapabilityEvent]
    )
    """Events from `ctx.emit()`, in the order they were emitted."""

    capability_state: Annotated[dict[str, CapabilityStateWrite], Field(exclude_if=lambda writes: not writes)] = field(
        default_factory=dict[str, CapabilityStateWrite]
    )
    """What the unit changed of `tool_access='copy'` [`CapabilityState`][pydantic_ai.capabilities.CapabilityState], by
    state key. The container writes each change back unless the run's value changed since the unit started."""

    events_attributed: Annotated[bool, Field(exclude_if=lambda attributed: attributed)] = True
    """Whether `emit` checked each event against its emitter and stamped its capability inside the unit.

    A unit whose context was rebuilt outside the run can't, so the container does it when it emits them.
    """

    execution_id: str = field(default_factory=lambda: str(uuid7()), compare=False)
    """The execution of the unit's body that recorded these.

    A body that runs in the container's own process delivers its events live, as outside durable execution, and
    the container skips emitting them again for the execution it saw run (see `unit_bodies_run_here`). A replayed
    result names an execution that didn't run here, so its events are emitted from the recording.
    """

    def __bool__(self) -> bool:
        return bool(self.enqueued or self.emitted or self.capability_state)


RecordedSideEffects: TypeAlias = Annotated[UnitSideEffects | None, Field(exclude_if=lambda effects: effects is None)]
"""What a durable unit's body enqueued and emitted, as a field of its recorded result.

Left out of the payload when there are none, so such results journal as they did before the field existed,
and payloads recorded before it existed load as having none.
"""


@dataclass
class _UnitRecording:
    effects: UnitSideEffects
    open: bool = True
    state_copies: StateCopies | None = None


_UNIT_RECORDING: ContextVar[_UnitRecording | None] = ContextVar('pydantic_ai.unit_recording', default=None)


@contextmanager
def recording_unit_side_effects() -> Generator[UnitSideEffects]:
    """Record what the durable unit body running inside this scope enqueues and emits, for its recorded result.

    The recording closes when the body returns. A task the body started without awaiting it keeps a copy of
    this scope, but what it enqueues or emits later can't reach a result that's already recorded, so it's
    refused as in a unit that doesn't carry side effects rather than silently dropped.

    When the body returns, what it changed of `tool_access='copy'` capability state is recorded too. Each execution
    of the body, such as an engine's retry, starts from the snapshot the unit was dispatched with.
    """
    recording = _UnitRecording(UnitSideEffects())
    # Restored with `set` rather than `reset`: a Temporal workflow torn down while the body is suspended, such as
    # a cancelled tool-call child workflow, closes the body's coroutine (`GeneratorExit`) in a different `Context`,
    # where `ContextVar.reset` raises `ValueError: ... created in a different Context`.
    previous = _UNIT_RECORDING.get()
    _UNIT_RECORDING.set(recording)
    try:
        yield recording.effects
        if (copies := recording.state_copies) is not None:
            recording.effects.capability_state = {
                key: CapabilityStateWrite(base=copy.base, value=value) for key, copy, value in copies.changes()
            }
    finally:
        recording.open = False
        _UNIT_RECORDING.set(previous)


def unit_state_copies(snapshot: Callable[[], Mapping[str, Any]]) -> StateCopies | None:
    """The copies of capability state the durable unit body running now works on, made from `snapshot` on first use.

    `None` outside a unit whose result carries its side effects, where a change would be lost.
    """
    recording = _UNIT_RECORDING.get()
    if recording is None or not recording.open:
        return None
    if recording.state_copies is None:
        recording.state_copies = StateCopies(snapshot())
    return recording.state_copies


def recorded_unit_side_effects() -> UnitSideEffects | None:
    """The side effects the durable unit running now records in its result, or `None` outside such a unit."""
    recording = _UNIT_RECORDING.get()
    return recording.effects if recording is not None and recording.open else None


_UNIT_BODIES_RUN_HERE: ContextVar[set[str] | None] = ContextVar('pydantic_ai.unit_bodies_run_here', default=None)


@contextmanager
def unit_bodies_run_here() -> Generator[set[str]]:
    """Collect, around a call to a durable unit, the executions of its body that ran in this process and context.

    Only a body the engine runs where it can see this scope, such as a DBOS step or a Prefect task, adds itself;
    a replayed result, a cache hit, or a body that runs on another worker, like a Temporal activity, doesn't.
    """
    run_here: set[str] = set()
    token = _UNIT_BODIES_RUN_HERE.set(run_here)
    try:
        yield run_here
    finally:
        _UNIT_BODIES_RUN_HERE.reset(token)


def delivers_unit_events_live() -> bool:
    """Whether the durable unit body running now runs where its container waits, so it delivers its events live.

    When it does, the body's execution is marked as run here, so the container doesn't emit its recorded events
    again. Otherwise the events are only recorded, and the container emits them when it gets the result.
    """
    effects = recorded_unit_side_effects()
    run_here = _UNIT_BODIES_RUN_HERE.get()
    if effects is None or run_here is None:
        return False
    run_here.add(effects.execution_id)
    return True


class EnqueueGuard(list[PendingMessage]):
    """Replaces `ctx.pending_messages` inside a durable unit, where the run's queue can't be reached.

    A durable unit's recorded output is replayed on recovery (DBOS), cache hit (Prefect), or
    across the activity boundary (Temporal) without re-running the code. A unit whose result
    carries its side effects records an enqueued message in its
    [`UnitSideEffects`][pydantic_ai._enqueue.UnitSideEffects], so the container queues it on
    every replay. In any other unit the message would be silently dropped, so enqueueing raises
    an explanatory `UserError` instead. `RunContext.dequeue` and `RunContext.set_enqueue_priority`
    raise `change_error`, since the change would be lost on replay, and `RunContext.in_flight` raises
    `in_flight_error`.
    """

    def __init__(self, unit_noun: str, container_noun: str):
        """`unit_noun` is the engine's durable unit (`'activity'`/`'step'`/`'task'`) and `container_noun` its durable container (`'workflow'`/`'flow'`), so every engine raises the same explanation in its own vocabulary."""
        super().__init__()
        self._unit_noun = unit_noun
        self._container_noun = container_noun

    def append(self, pending: PendingMessage) -> None:
        if (effects := recorded_unit_side_effects()) is None:
            raise self._error('`ctx.enqueue()`', 'the enqueued messages would be dropped', 'Enqueue messages')
        if any(queued.enqueue_id == pending.enqueue_id for queued in effects.enqueued):
            return
        effects.enqueued.append(pending)

    def change_error(self, method: QueueChangeMethod) -> UserError:
        """The error for `ctx.<method>()`, a change to a queued message, inside the durable unit."""
        return self._error(
            f'`ctx.{method}()`', 'the change to the queued message would be lost', 'Change queued messages'
        )

    def in_flight_error(self) -> UserError:
        """The error for `ctx.in_flight` inside the durable unit."""
        # No advice to move it to workflow-level code: some engines, like AWS Lambda, refuse it there too.
        return self._error('`ctx.in_flight`', 'work it started or registered would be lost')

    def _error(self, usage: str, consequence: str, advice: str | None = None) -> UserError:
        message = (
            f'{usage} is not supported inside a durable {self._unit_noun}: the durable runtime replays '
            f"the {self._unit_noun}'s recorded result without re-running your code, so {consequence}."
        )
        if advice is not None:
            message += f' {advice} from {self._container_noun}-level code instead.'
        return UserError(message)


def stamped_messages(
    pending: PendingMessage,
    *,
    fallback_run_id: str | None,
    fallback_conversation_id: str | None,
) -> list[ModelMessage]:
    """Stamp a pending message's messages' `timestamp` / `run_id` / `conversation_id` where unset.

    Each [`PendingMessage`][pydantic_ai._enqueue.PendingMessage] carries one or more built
    [`ModelMessage`][pydantic_ai.messages.ModelMessage]s (assembled at enqueue time by
    [`PendingMessage.from_content`][pydantic_ai._enqueue.PendingMessage.from_content]); this only
    fills in framework-tracked metadata that the producer left unset, so producer-supplied values
    are preserved.
    """
    messages: list[ModelMessage] = []
    for message in pending.messages:
        fill_run_metadata(message, run_id=fallback_run_id, conversation_id=fallback_conversation_id)
        messages.append(message)
    return messages


def run_queue(ctx: RunContext[Any]) -> PendingMessageQueue:
    """The run's pending-message queue.

    Graph runs always carry the thread-safe queue. Other `RunContext` producers (durable-exec guards,
    synthetic contexts) never reach the code that drains it.
    """
    queue = ctx.pending_messages
    assert isinstance(queue, PendingMessageQueue)
    return queue


def _splice_anchor(target: ModelRequest, tool_call_id: str, queue: PendingMessageQueue) -> ModelRequestPart:
    """The part in `target` that content for `tool_call_id` goes right after."""
    delivered = queue._last_delivered_for_call.get(tool_call_id)  # pyright: ignore[reportPrivateUsage]
    if delivered is not None and any(part is delivered for part in target.parts):
        return delivered
    return next(part for part in target.parts if isinstance(part, ToolReturnPart) and part.tool_call_id == tool_call_id)


def _before_prompt_index(target: ModelRequest, original: ModelRequest, queue: PendingMessageQueue) -> int | None:
    """The index in `target` that content placed before the prompt goes at, or `None` when `target` holds no prompt.

    The prompt is the first [`UserPromptPart`][pydantic_ai.messages.UserPromptPart] the request held before this
    step's deliveries into it (`original`), so user text a tool enqueued next to its result never counts as one.
    Content goes right after what an earlier delivery in this step put before the prompt, so deliveries keep their
    order, as long as something still follows it, or else right before the prompt.
    """
    delivered = queue._last_delivered_before_prompt  # pyright: ignore[reportPrivateUsage]
    for index, part in enumerate(target.parts):
        if part is delivered and index + 1 < len(target.parts):
            return index + 1
    prompt = next((part for part in original.parts if isinstance(part, UserPromptPart)), None)
    return next((index for index, part in enumerate(target.parts) if part is prompt), None)


def resumes_suspended_response(request_context: ModelRequestContext) -> bool:
    """Whether the request re-sends a history ending in a suspended response, to resume it.

    `'asap'` content can't be delivered into such a request: there's nowhere to put it, so it waits for the next one.
    """
    messages = request_context.messages
    return bool(messages) and isinstance(last := messages[-1], ModelResponse) and last.state == 'suspended'


@dataclass
class _HookEnqueues:
    """What `recording_hook_enqueues` collects: the queue, the `enqueue_id`s recorded on it, and whether it stopped."""

    queue: list[PendingMessage]
    ids: set[str]
    closed: bool = False
    """Set once what was recorded has been screened, so what the hooks queue after that waits for the next request."""


_HOOK_ENQUEUES: ContextVar[_HookEnqueues | None] = ContextVar('pydantic_ai.hook_enqueues', default=None)


@contextmanager
def recording_hook_enqueues(queue: PendingMessageQueue) -> Generator[set[str]]:
    """Collect the `enqueue_id`s of what code running inside queues on `queue` through a `RunContext`.

    That's `RunContext.enqueue`, and the container queueing what a durable unit (such as a durable hook) enqueued.

    Around the request hooks of a run with a capability that screens what enters the request, so content they enqueue
    themselves is delivered into the request they prepare, while content enqueued from outside in the meantime (with
    `AgentRun.enqueue`, or by a task started earlier) waits for the next request, whose hooks see it. Without such a
    capability, everything queued by then is delivered with the request being prepared. `queue` is compared by
    identity, so a run nested in a hook keeps its own.

    A task a hook starts while the hooks run (including with `ctx.in_flight.start`) copies this context, so what it
    queues before the hooks finish also counts as the hooks' own and joins this request.
    """
    enqueue_ids: set[str] = set()
    # Restored with `set` rather than `reset`, as in `recording_unit_side_effects`.
    previous = _HOOK_ENQUEUES.get()
    _HOOK_ENQUEUES.set(_HookEnqueues(queue, enqueue_ids))
    try:
        yield enqueue_ids
    finally:
        _HOOK_ENQUEUES.set(previous)


def record_hook_enqueue(queue: list[PendingMessage], enqueue_id: str) -> None:
    """Note that a `RunContext` is about to queue `enqueue_id` on `queue`; see `recording_hook_enqueues`."""
    recording = _HOOK_ENQUEUES.get()
    if recording is not None and recording.queue is queue and not recording.closed:
        recording.ids.add(enqueue_id)


def deliver_before_screening(ctx: RunContext[Any], request_context: ModelRequestContext) -> ModelRequestContext:
    """Deliver what this request's hooks queued so far into it, for a capability to screen it.

    What the hooks queue after this, such as from a hook that runs after the screening one, is no longer recorded as
    theirs: it waits for the next request, which screens it, rather than joining this one unscreened.
    """
    recording = _HOOK_ENQUEUES.get()
    if recording is None or recording.queue is not run_queue(ctx):
        return request_context
    recording.closed = True
    # A request resuming a suspended response has nowhere to put them, so they wait for the next one.
    resumes = resumes_suspended_response(request_context)
    return request_context if resumes else deliver_asap_messages(ctx, request_context, enqueue_ids=recording.ids)


def deliver_asap_messages(
    ctx: RunContext[Any], request_context: ModelRequestContext, *, enqueue_ids: Collection[str] | None = None
) -> ModelRequestContext:
    """Deliver the queued `'asap'` messages into the request being prepared, only those in `enqueue_ids` when it's given.

    Content placed `'before_prompt'` goes into the request being sent, which ends the history, right before its
    [`UserPromptPart`][pydantic_ai.messages.UserPromptPart], when it holds one. Content tied to a tool call (see
    `PendingMessage._tool_call`) goes into that request when it carries that call's
    [`ToolReturnPart`][pydantic_ai.messages.ToolReturnPart], right after it. Several deliveries to the same place keep
    their enqueue order, whatever other content arrives in between. Everything else is appended as its own
    messages, and so is tool-call content drained after it, so that content never lands ahead of what was enqueued
    first. Either way it lands in both `request_context.messages` (so the model sees it this step) and `ctx.messages`
    (so it persists in the agent's message history). The request the content went into is replaced by a copy, which
    `PendingMessageQueue.request_in_history` finds.

    One [`EnqueuedMessagesEvent`][pydantic_ai.messages.EnqueuedMessagesEvent] is emitted per drained
    [`enqueue`][pydantic_ai.tools.RunContext.enqueue] call, in the order the content lands in history,
    describing it exactly as delivered. A UI adapter streams them in that order and its client loads them
    back in that order, so the client's history renders like the server's.
    """
    queue = run_queue(ctx)
    drained = skip_already_held(ctx, queue.pop_priority('asap', enqueue_ids))
    if not drained:
        return request_context

    target = _delivery_target(ctx, request_context, queue)
    answered_calls: set[str] = set()
    prompt_index: int | None = None
    if target is not None:
        answered_calls = {part.tool_call_id for part in target[0].parts if isinstance(part, ToolReturnPart)}
        prompt_index = _before_prompt_index(*target, queue)

    before_prompt, spliced, appended = _split_drained(ctx, drained, answered_calls, prompt_index)

    events: list[EnqueuedMessagesEvent] = []
    if before_prompt or spliced:
        assert target is not None
        events = _deliver_into_request(ctx, request_context, *target, prompt_index, before_prompt, spliced)
    for enqueue_id, messages in appended:
        request_context.messages = [*request_context.messages, *messages]
        append_to_history(ctx, *messages)
        # Their state is judged with the request being sent, though it's on its own request (`record_enqueued_state`).
        queue.note_delivered(messages)
        events.append(EnqueuedMessagesEvent(enqueue_id=enqueue_id, messages=tuple(messages)))
    for event in events:
        ctx._emit_event(event)  # pyright: ignore[reportPrivateUsage]
    return request_context


_VOLATILE_PART_FIELDS = frozenset({'timestamp', 'record_id'})
"""Fields a part gets afresh each time it's built, which an owner enqueueing an item again doesn't reproduce."""


def skip_already_held(ctx: RunContext[Any], drained: list[PendingMessage]) -> list[PendingMessage]:
    """The drained messages to deliver: those the history the run started from doesn't already hold.

    A run that fails after taking queued content into its request, but before its
    [`EnqueuedMessagesEvent`][pydantic_ai.messages.EnqueuedMessagesEvent] reached listeners, leaves the content in
    the request a host may save, while the content's owner still holds it undelivered and enqueues it again for the
    next run. That run starts from history ending in the failed request, which no model response follows. So a
    message of capability parts that all match parts of the requests after the last response in that history is
    already delivered: it isn't delivered again, and its event is emitted with `already_in_history=True`, so its
    owner settles it like a delivered one. Parts match when everything but their `timestamp` and `record_id` is equal.

    Only [`CapabilityPart`][pydantic_ai.messages.CapabilityPart]s, the typed items a capability settles on that
    event: other content, such as a prompt, is delivered as before, as a resumed request's own prompt can be repeated
    on purpose. Only the history the run started from counts, and each held part matches one message only, so the
    same content enqueued twice in one run is delivered twice. A host that retries from history without the failed
    request has no copy, so the content is delivered then.
    """
    if not drained:
        return drained
    held = _held_at_start(ctx)
    if not held:
        return drained
    kept: list[PendingMessage] = []
    for pending in drained:
        if _take_held(pending, held):
            ctx._emit_event(  # pyright: ignore[reportPrivateUsage]
                EnqueuedMessagesEvent(enqueue_id=pending.enqueue_id, messages=(), already_in_history=True)
            )
        else:
            kept.append(pending)
    return kept


def all_already_held(ctx: RunContext[Any], drained: Sequence[PendingMessage]) -> bool:
    """Whether `skip_already_held` would skip every one of `drained`, without skipping any or telling their owners."""
    held = list(_held_at_start(ctx))
    return bool(drained) and all(_take_held(pending, held) for pending in drained)


def _held_at_start(ctx: RunContext[Any]) -> list[ModelRequestPart]:
    """The held capability parts no enqueued copy has matched yet, read from the run's starting history once."""
    queue = run_queue(ctx)
    if queue._held_at_start is None:  # pyright: ignore[reportPrivateUsage]
        queue._held_at_start = _unanswered_capability_parts(ctx)  # pyright: ignore[reportPrivateUsage]
    return queue._held_at_start  # pyright: ignore[reportPrivateUsage]


def _unanswered_capability_parts(ctx: RunContext[Any]) -> list[ModelRequestPart]:
    """The capability parts of the requests after the last model response in the history the run was given.

    That history includes a request the run resumes by sending it again. An interrupted response, which a cancelled
    run records, isn't an answer: its owner didn't see the content it carried delivered, so it enqueues it again.
    """
    appended = ctx._appended_messages  # pyright: ignore[reportPrivateUsage]
    given = ctx.messages if appended.messages is None else appended.messages[: appended.new_message_index]
    parts: list[ModelRequestPart] = []
    for message in reversed(given):
        if isinstance(message, ModelResponse):
            if message.state == 'interrupted':
                continue
            break
        parts[:0] = [part for part in message.parts if isinstance(part, CapabilityPart)]
    return parts


def _take_held(pending: PendingMessage, held: list[ModelRequestPart]) -> bool:
    """Whether every part of `pending` matches a distinct part in `held`, removing the matched ones from it if so."""
    # A model response's parts are never capability parts, so content holding one never matches.
    parts = [part for message in pending.messages for part in message.parts]
    matched = _held_matches(parts, held)
    if not matched:
        return False
    for index in sorted(matched, reverse=True):
        del held[index]
    return True


def _held_matches(
    parts: Sequence[ModelRequestPart | ModelResponsePart], held: Sequence[ModelRequestPart]
) -> list[int] | None:
    """The index in `held` of a distinct match for each of `parts`, or `None` unless each is a matched capability part."""
    available = list(range(len(held)))
    matched: list[int] = []
    for part in parts:
        index = (
            next((i for i in available if _same_part(part, held[i])), None)
            if isinstance(part, CapabilityPart)
            else None
        )
        if index is None:
            return None
        available.remove(index)
        matched.append(index)
    return matched


def _same_part(part: ModelRequestPart, held: ModelRequestPart) -> bool:
    """Whether `part` is `held` built again: of the same type, and equal in every field but the volatile ones.

    A capability without an `id` of its own is told apart per instance, by an id with a random suffix, so the same
    capability enqueueing again from a new agent has another one: it counts as the same capability.
    """
    if type(part) is not type(held):
        return False
    return all(
        _stable_value(f.name, getattr(part, f.name)) == _stable_value(f.name, getattr(held, f.name))
        for f in fields(part)
        if f.name not in _VOLATILE_PART_FIELDS
    )


def _stable_value(name: str, value: Any) -> Any:
    """The value of a part's field `name`, with the per-instance suffix of the capability id it names left off.

    Only the part's `capability_id` and a `CapabilitySource`'s: other text, such as a prompt's, is compared as is.
    """
    if isinstance(value, CapabilitySource):
        return replace(value, capability_id=stable_capability_id(value.capability_id))
    if name == 'capability_id' and isinstance(value, str):
        return stable_capability_id(value)
    return value


def _split_drained(
    ctx: RunContext[Any], drained: list[PendingMessage], answered_calls: set[str], prompt_index: int | None
) -> tuple[
    list[tuple[str, ModelRequest]], dict[str, list[tuple[str, ModelRequest]]], list[tuple[str, list[ModelMessage]]]
]:
    """Split `drained` into content placed before the prompt, content spliced after its call's return, and the rest."""
    before_prompt: list[tuple[str, ModelRequest]] = []
    spliced: dict[str, list[tuple[str, ModelRequest]]] = {}
    appended: list[tuple[str, list[ModelMessage]]] = []
    for pending in drained:
        messages = stamped_messages(pending, fallback_run_id=ctx.run_id, fallback_conversation_id=ctx.conversation_id)
        tool_call = pending._tool_call  # pyright: ignore[reportPrivateUsage]
        # `from_content` only places content made of parts, which is one request, into another request.
        request = messages[0] if len(messages) == 1 and isinstance(messages[0], ModelRequest) else None
        if request is not None and pending.placement == 'before_prompt' and prompt_index is not None:
            before_prompt.append((pending.enqueue_id, request))
        elif (
            request is not None
            and tool_call is not None
            and tool_call[0] in answered_calls
            # The calls the target answers ran in the step before this one, so an older call reused the id.
            and tool_call[1] >= ctx.run_step - 1
            # Content that came after something added as its own message stays after it.
            and not appended
        ):
            spliced.setdefault(tool_call[0], []).append((pending.enqueue_id, request))
        else:
            appended.append((pending.enqueue_id, messages))
    return before_prompt, spliced, appended


def _delivery_target(
    ctx: RunContext[Any], request_context: ModelRequestContext, queue: PendingMessageQueue
) -> tuple[ModelRequest, ModelRequest] | None:
    """The request content can go into, and that request as it was before this step's first delivery into it.

    Only the request about to be sent, so content arriving later (say, from a task the tool started) never rewrites
    history the model has already seen. It's replaced rather than mutated, since instrumentation caches each
    message's serialized form, so it must be in both lists to be found again. `None` when the history doesn't end
    in that request.
    """
    target = ctx.messages[-1] if ctx.messages else None
    if not isinstance(target, ModelRequest) or not any(message is target for message in request_context.messages):
        return None
    previous = queue._spliced_request  # pyright: ignore[reportPrivateUsage]
    if previous is not None and previous[1] is target:
        return target, previous[0]
    # A new request: what earlier deliveries put into the previous one no longer anchors anything.
    queue._last_delivered_for_call.clear()  # pyright: ignore[reportPrivateUsage]
    queue._last_delivered_before_prompt = None  # pyright: ignore[reportPrivateUsage]
    return target, target


def _deliver_into_request(
    ctx: RunContext[Any],
    request_context: ModelRequestContext,
    target: ModelRequest,
    original: ModelRequest,
    prompt_index: int | None,
    before_prompt: list[tuple[str, ModelRequest]],
    spliced: dict[str, list[tuple[str, ModelRequest]]],
) -> list[EnqueuedMessagesEvent]:
    """Put content into `target`, the request being sent, replacing it with a copy in both message lists.

    `original` is the request as it was before this step's first delivery into it. Returns an event per delivery,
    in the order the content sits in the copy.
    """
    queue = run_queue(ctx)
    # Each call's content goes after its return, or after what an earlier delivery in this step put there.
    anchors = {id(_splice_anchor(target, call_id, queue)): call_id for call_id in spliced}
    events: list[EnqueuedMessagesEvent] = []
    parts: list[ModelRequestPart] = []
    for index, part in enumerate(target.parts):
        if index == prompt_index and before_prompt:
            queue._last_delivered_before_prompt = _put_deliveries(parts, events, before_prompt)  # pyright: ignore[reportPrivateUsage]
        parts.append(part)
        if (call_id := anchors.get(id(part))) is not None:
            queue._last_delivered_for_call[call_id] = _put_deliveries(parts, events, spliced.pop(call_id))  # pyright: ignore[reportPrivateUsage]
    replaced = replace(target, parts=parts)
    queue._spliced_request = (original, replaced)  # pyright: ignore[reportPrivateUsage]
    ctx.messages[-1] = replaced
    ctx._appended_messages.replace(target, replaced)  # pyright: ignore[reportPrivateUsage]
    request_context.messages = [replaced if message is target else message for message in request_context.messages]
    return events


def hold_feedback(error: ModelRetry, held: tuple[str, Authority]) -> None:
    """Mark retry feedback a capability below `'operator'` wrote, so it reaches the model with that authority.

    Only for one it raised or changed: one that hands on an inner capability's unchanged keeps that one's mark. A mark
    with less authority is kept too, such as a lowered child's inside a wrapper lowered less, which holds what passes
    through it: holding never raises a retry's authority.
    """
    marked = error._pydantic_ai_held_to  # pyright: ignore[reportPrivateUsage]
    if marked is not None and _lower_authority(marked[1], held[1]) != held[1]:
        return
    error._pydantic_ai_held_to = held  # pyright: ignore[reportPrivateUsage]


@dataclass
class MessagesSnapshot:
    """What the messages a hook received said before it ran, for `hold_added_messages`.

    Copies, not the messages themselves, which the hook can change.
    """

    # The messages and parts received, kept alive so their `id`s stay theirs.
    received: list[object]
    # By the `id` of each message and request part received, what it said, to tell one the hook edited in place.
    said: dict[int, object]
    # What each response and request part received said, by `_fingerprint`, to tell a new one from a copy.
    copies: dict[object, list[object]]
    # The `instructions` of the requests received.
    instructions: set[str | None]
    # By the `id` of each request received, what its request-scoped system prompts said: one belongs to its own request.
    request_scoped: dict[int, list[object]] = field(default_factory=dict[int, list[object]])
    # The typed tool returns received, by their type and `tool_call_id`, to find what one said when a hook rebuilt it.
    typed_returns: dict[tuple[type, str], list[ToolReturnPart[Any, Any]]] = field(
        default_factory=dict[tuple[type, str], list[ToolReturnPart[Any, Any]]]
    )
    # The tool calls of the responses received, by `tool_call_id`, to tell which call a tool return answers.
    calls: dict[str, ToolCallPart] = field(default_factory=dict[str, ToolCallPart])
    # By the `id` of each plain tool return received, the call it answered and a copy of the entries of its metadata
    # that are acted on, so an edit in place shows whether it changes the entries or moves them to another call.
    acted_on: dict[int, _ActedOn] = field(default_factory=dict[int, '_ActedOn'])
    # The same by `tool_call_id`, to find what one said when a hook rebuilt it.
    acted_on_by_call: dict[str, list[_ActedOn]] = field(default_factory=dict[str, list['_ActedOn']])


def snapshot_messages(messages: Sequence[ModelMessage]) -> MessagesSnapshot:
    """What `messages` say before a hook runs, for `hold_added_messages`."""
    snapshot = MessagesSnapshot(received=[], said={}, copies={}, instructions=set())
    snapshot.calls = {
        part.tool_call_id: part
        for message in messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart)
    }
    for message in messages:
        if isinstance(message, ModelResponse):
            _snapshot_item(snapshot, message, copy_said(message))
            continue
        snapshot.received.append(message)
        snapshot.said[id(message)] = _request_shape(message)
        snapshot.instructions.add(message.instructions)
        for part in message.parts:
            _snapshot_request_part(snapshot, message, part)
    return snapshot


def _snapshot_request_part(snapshot: MessagesSnapshot, request: ModelRequest, part: ModelRequestPart) -> None:
    """Record what request part `part` of `request` says before a hook runs."""
    if _is_legacy_discovery(part):
        # The framework reads which tools were discovered from its metadata, so an edit to that has to show too.
        _snapshot_item(snapshot, part, replace(copy_said(part), metadata=deepcopy(part.metadata)))
    else:
        # A plain tool return is tool output whoever edits it, and can hold any object. A typed one is copied: the
        # framework acts on it, so `within_ceiling` refuses an edited one.
        _snapshot_item(snapshot, part, part if type(part) is ToolReturnPart else _copy_typed(_meant(part)))
        if isinstance(part, ToolReturnPart):
            # Its metadata is shared, so the entries acted on, and only those, are copied to show an edit in place. A
            # typed return's are too: they're read wherever they are, whatever metadata shape its kind declares.
            acted_on = _acted_on_metadata(part, snapshot.calls)
            received = _ActedOn(part.tool_call_id, part.tool_name, deepcopy(acted_on) if acted_on else acted_on)
            snapshot.acted_on[id(part)] = received
            snapshot.acted_on_by_call.setdefault(part.tool_call_id, []).append(received)
    if _is_request_scoped(part):
        snapshot.request_scoped.setdefault(id(request), []).append(copy_said(part))


def _meant(part: ModelRequestPart) -> ModelRequestPart:
    """The part a legacy `RetryPromptPart` always meant, which a durable engine's codec loads it as; others as they are.

    Copying the deprecated part itself would warn.
    """
    # TODO(v3): remove along with `RetryPromptPart`.
    return _translate_legacy_retry_part(part) if isinstance(part, RetryPromptPart) else part  # pyright: ignore[reportDeprecated]


T = TypeVar('T')


def copy_said(item: T) -> T:
    """A deep copy of what `item` tells the model, sharing every `metadata` in it, which the model doesn't read.

    Application metadata can hold any object: one whose copy doesn't equal it would make an unchanged item look
    edited, and one that can't be copied would fail a hook that changed nothing.
    """
    memo: dict[int, Any] = {}
    _share_metadata(item, memo)
    return deepcopy(item, memo)


def _copy_typed(part: ModelRequestPart) -> ModelRequestPart:
    """`copy_said(part)`, with a copy of its `metadata` too if its tool kind declares a shape for it.

    The framework acts on that metadata, such as the `confirmed` a provider adapter sends an acknowledgement for, so an
    edit to it in place has to show against the copy.
    """
    said = copy_said(part)
    if isinstance(part, ToolReturnPart) and _declares_metadata(part):
        said = replace(said, metadata=deepcopy(part.metadata))
    return said


def _is_typed_return(value: object) -> TypeGuard[ToolReturnPart[Any, Any]]:
    """Whether `value` is a typed tool return: a subclass of `ToolReturnPart` a tool kind registered, not the plain class."""
    return type(value) is not ToolReturnPart and isinstance(value, ToolReturnPart)


def _declares_metadata(part: ToolReturnPart[Any, Any]) -> bool:
    kind = _TOOL_KINDS.get(part.tool_kind) if part.tool_kind is not None else None
    return kind is not None and kind.metadata is not None


def _share_metadata(value: object, memo: dict[int, Any]) -> None:
    if isinstance(value, list | tuple):
        for item in cast(Sequence[object], value):
            _share_metadata(item, memo)
    elif is_dataclass(value) and not isinstance(value, type):
        for f in fields(value):
            child = getattr(value, f.name, None)
            if f.name == 'metadata':
                memo[id(child)] = child
            else:
                _share_metadata(child, memo)


def says_the_same(a: object, b: object) -> bool:
    """Whether `a` and `b` tell the model the same, comparing every field but `metadata`, which the model doesn't read.

    A durable hook's return comes back through its engine rebuilt, with application metadata that needn't equal the
    original, such as a tuple that comes back a list, so a hook that changed nothing still compares the same.
    """
    if isinstance(a, BinaryContent) and isinstance(b, BinaryContent):
        # The codec narrows binary content to the class its media type implies, which tells the model nothing new.
        return all(says_the_same(getattr(a, f.name), getattr(b, f.name)) for f in fields(BinaryContent) if f.compare)
    if is_dataclass(a) and not isinstance(a, type):
        return type(a) is type(b) and all(
            says_the_same(getattr(a, f.name), getattr(b, f.name))
            for f in fields(a)
            if f.compare and f.name != 'metadata'
        )
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        first, second = cast(Sequence[object], a), cast(Sequence[object], b)
        return len(first) == len(second) and all(says_the_same(x, y) for x, y in zip(first, second))
    if isinstance(a, dict) and isinstance(b, dict):
        first_map, second_map = cast(dict[object, object], a), cast(dict[object, object], b)
        return first_map.keys() == second_map.keys() and all(
            says_the_same(value, second_map[key]) for key, value in first_map.items()
        )
    return _same_scalar(cast(object, a), b)


def _same_scalar(a: object, b: object) -> bool:
    """Whether `a` equals `b`, a boolean being only itself: `1 == True` in Python, but a tool that tells `true` from `1`.

    Two NaNs are the same: `float('nan') != float('nan')`, but a NaN and its copy tell the model the same.
    """
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def _snapshot_item(snapshot: MessagesSnapshot, item: ModelResponse | ModelRequestPart, said: object) -> None:
    snapshot.received.append(item)
    snapshot.said[id(item)] = said
    snapshot.copies.setdefault(_fingerprint(said), []).append(said)
    if _is_typed_return(said):
        snapshot.typed_returns.setdefault((type(said), said.tool_call_id), []).append(said)


def _fingerprint(item: object) -> object:
    """A key that items which `says_the_same` share, so a new item is only compared with received ones that match it.

    It holds everything `says_the_same` compares, so a bucket holds items that say the same, not only ones sharing a
    timestamp: many similar items don't make a lookup scan them all.
    """
    if is_dataclass(item) and not isinstance(item, type):
        # The codec narrows binary content to the class its media type implies, which `says_the_same` ignores.
        kind = BinaryContent if isinstance(item, BinaryContent) else type(item)
        return kind, tuple(
            _fingerprint(getattr(item, f.name)) for f in fields(item) if f.compare and f.name != 'metadata'
        )
    if isinstance(item, list | tuple):
        return tuple(_fingerprint(value) for value in cast(Sequence[object], item))
    if isinstance(item, dict):
        return frozenset((key, _fingerprint(value)) for key, value in cast(dict[object, object], item).items())
    return _fingerprint_scalar(item)


def _fingerprint_scalar(item: object) -> object:
    """`_fingerprint` of a value with no parts: itself, with a boolean only itself and all NaNs one, as `says_the_same`."""
    try:
        hash(item)
    except TypeError:
        return type(item)
    if isinstance(item, float) and math.isnan(item):
        # Each NaN hashes by its identity, but `says_the_same` treats any two as the same.
        return float, 'nan'
    return (bool, item) if isinstance(item, bool) else item


def hold_added_messages(
    messages: Sequence[ModelMessage],
    snapshot: MessagesSnapshot,
    capability_id: str,
    ceiling: Authority,
    *,
    allowed: Sequence[ModelRequestPart] = (),
    inside: Collection[str] = (),
) -> None:
    """Hold what a capability below operator authority added to `messages` in a hook to its ceiling, in place.

    A part or response counts as added when it's a new one equal to none the hook received, or one it received and
    changed in place, so a hook that copies the history or only removes from it adds nothing. Each added request part
    is held as `ctx.enqueue` holds it, and an added or changed `ModelResponse`, or `instructions` no request it
    received had, raises `UserError`. A typed tool return it received that only has new `content` or `metadata` its kind
    declares no shape for isn't held: that's tool output whoever writes it, as a plain `ToolReturnPart`'s is. Held in
    place, so the history the deprecated mirroring already appended them to is held too. `allowed` are parts the
    hook may add whatever their kind, by identity, such as a compaction's own `CompactionPart`. `inside` are the run ids
    of the capabilities it holds, whose own held hooks may have added parts already attributed to them.
    """
    added = _Added(snapshot)
    for message in messages:
        if added(message):
            # Only the message itself: a copy of one the hook received keeps that one's parts and instructions, which
            # it didn't add, and `_hold_added_parts` holds the parts it did add.
            if isinstance(message, ModelResponse):
                _response_within_ceiling(message, capability_id, ceiling)
            elif message.instructions not in snapshot.instructions:
                _request_within_ceiling(replace(message, parts=[]), capability_id, ceiling)
        if isinstance(message, ModelRequest):
            _hold_added_parts(message, added, capability_id, ceiling, allowed, inside)


def emptied_standing_statements(
    standing: Sequence[SystemPromptPart], snapshot: MessagesSnapshot
) -> list[SystemPromptPart]:
    """The new statements in `standing`, a compacted history's standing system prompt, that empty one the hook received.

    `standing` is the standing system prompt as core counts it, from `models._leading_standing_system_prompt`, so the
    copies this lets through are exactly the parts core's compaction check counts as standing.

    A compaction keeps every part of the standing system prompt, and a dynamic prompt appended to as it changes (one
    with a `context_id`) can have a later statement the compaction keeps or another opening statement: Pydantic AI
    Harness's strategies then put back a copy of the latest statement with no text, which sends nothing but keeps the
    prompt's function running. That copy is new, so it would be held as the capability's own instruction and leave
    the standing prompt short. It says nothing, and it only carries over what a statement the hook received said, its
    `context_id` and the function that refills it among them, so a capability at any authority may put it back.

    Only such a copy counts: one with empty `content`, in `standing`, that says the same as a received
    appended statement, compared before the hook ran, but for its `content`. New or changed text, a statement without
    a `context_id`, or one the hook emptied in place, which is the run's own, is held as anything else is.
    """
    received = [
        said
        for item in snapshot.received
        if isinstance(said := snapshot.said[id(item)], SystemPromptPart) and said.context_id is not None
    ]
    return [part for part in standing if _empties_one_of(part, received, snapshot)]


def _empties_one_of(part: SystemPromptPart, received: Sequence[SystemPromptPart], snapshot: MessagesSnapshot) -> bool:
    """Whether `part` is a new copy of one of the `received` statements, as the hook received it, with no text."""
    return (
        part.content == ''
        and id(part) not in snapshot.said
        and any(says_the_same(part, replace(said, content='')) for said in received)
    )


def _is_legacy_discovery(part: object) -> TypeGuard[ToolReturnPart[Any, Any]]:
    """Whether `part` is a plain tool return in the legacy shape the tool execution gate reads discovered tools from.

    That's a `search_tools` return whose `metadata` holds `discovered_tools`: unlike other tool output, the framework acts
    on it, so a capability below operator authority can neither add one nor change one it received.
    """
    from pydantic_ai.toolsets._tool_search import _SEARCH_TOOLS_NAME  # pyright: ignore[reportPrivateUsage]

    return (
        type(part) is ToolReturnPart
        and part.tool_name == _SEARCH_TOOLS_NAME
        and is_str_dict(part.metadata)
        and 'discovered_tools' in part.metadata
    )


_ACTED_ON_METADATA: dict[tuple[str, ...], Callable[[ToolCallPart], bool] | None] = {}
"""The entries `register_acted_on_metadata` registered, by their key path, each with the calls whose returns it counts on."""


def register_acted_on_metadata(*path: str, applies_to: Callable[[ToolCallPart], bool] | None = None) -> None:
    """Hold a plain tool return's `metadata` entry at `path` to a capability's ceiling, as it's read back from history.

    Other plain tool-return metadata is tool output whoever writes it. A model request hook of a capability below
    operator authority can't add, change or move this entry, and such a capability can't enqueue a return that has it.

    Args:
        path: The keys that lead to the entry, outermost first, such as `'__pydantic_ai__', 'permissions'`.
        applies_to: Whether the entry is read on the return of a given call, for one read only on some calls' returns.
            `None` for one read on every return.
    """
    _ACTED_ON_METADATA[path] = applies_to


@dataclass(frozen=True)
class _ActedOn:
    """What a plain tool return received by a hook said that's acted on: the call it answered and those entries."""

    tool_call_id: str
    tool_name: str
    entries: dict[tuple[str, ...], Any]


def _says_the_same_acted_on(new: _ActedOn, old: _ActedOn) -> bool:
    """Whether `new` holds no acted-on entry `old` didn't hold, on the same call: `True` is only `True`, as its readers have it.

    Removing an entry only lowers what the return claims, so it isn't a change. Without such entries, the call
    doesn't matter: the rest of the return is tool output.
    """
    if not new.entries:
        return True
    return (new.tool_call_id, new.tool_name) == (old.tool_call_id, old.tool_name) and all(
        path in old.entries and says_the_same(value, old.entries[path]) for path, value in new.entries.items()
    )


_MISSING = object()


def _entry(metadata: object, path: tuple[str, ...]) -> object:
    """The value at `path` in `metadata`, read through any mapping as its readers do, or `_MISSING`."""
    value = metadata
    for key in path:
        if not isinstance(value, Mapping) or key not in value:
            return _MISSING
        value = cast(Mapping[str, object], value)[key]
    return value


def _acted_on_metadata(
    part: ToolReturnPart[Any, Any], calls: Mapping[str, ToolCallPart] | None
) -> dict[tuple[str, ...], Any]:
    """The entries of a plain tool return's `metadata` that are read back and acted on, unlike other tool output.

    `calls` are the tool calls the return can answer, by `tool_call_id`, or `None` when they aren't known, which counts
    every registered entry.
    """
    found: dict[tuple[str, ...], Any] = {}
    for path, applies_to in _ACTED_ON_METADATA.items():
        value = _entry(part.metadata, path)
        if value is not _MISSING and _applies(applies_to, part, calls):
            found[path] = value
    return found


def _applies(
    applies_to: Callable[[ToolCallPart], bool] | None,
    part: ToolReturnPart[Any, Any],
    calls: Mapping[str, ToolCallPart] | None,
) -> bool:
    if applies_to is None or calls is None:
        return True
    call = calls.get(part.tool_call_id)
    return call is not None and applies_to(call)


def _is_request_scoped(part: object) -> bool:
    return isinstance(part, SystemPromptPart) and part.scope == 'request'


def _hold_added_parts(
    request: ModelRequest,
    added: _Added,
    capability_id: str,
    ceiling: Authority,
    allowed: Sequence[ModelRequestPart],
    inside: Collection[str],
) -> None:
    """Hold the parts a hook added to `request`, except `allowed`, giving it new `parts` only when one was held.

    The requests are usually the run's own history objects, so one the hook added nothing to keeps its list.
    """
    allowed_ids = {id(part) for part in allowed}
    parts = [
        held_part(part, capability_id, ceiling, inside)
        if id(part) not in allowed_ids and added(part, request) and not added.only_changed_plain_fields(part)
        else part
        for part in request.parts
    ]
    if any(new is not old for new, old in zip(parts, request.parts)):
        request.parts = parts


def _request_shape(message: ModelRequest) -> tuple[str | None, list[int]]:
    """A request's instructions and which parts it has, which an edit in place to the request itself changes."""
    return message.instructions, [id(part) for part in message.parts]


_NOT_RECEIVED = object()


class _Added:
    """Whether a message or part is one a hook added: a new one equal to none it received, or one it changed.

    A new request always counts, as what it can add itself is `instructions`, which `hold_added_messages` checks
    against those received; its parts are checked one by one.
    """

    def __init__(self, snapshot: MessagesSnapshot):
        self._snapshot = snapshot

    def __call__(self, item: ModelMessage | ModelRequestPart, request: ModelRequest | None = None) -> bool:
        said = self._snapshot.said.get(id(item), _NOT_RECEIVED)
        if isinstance(item, ModelRequest):
            return said is _NOT_RECEIVED or _request_shape(item) != said
        if not isinstance(item, ModelResponse):
            item = _meant(item)
        if said is _NOT_RECEIVED:
            if _is_request_scoped(item):
                # An answered request-scoped prompt is dropped from its own request, so a copy in another is a new one.
                copies = self._snapshot.request_scoped.get(id(request), ()) if request is not None else ()
            else:
                copies = self._snapshot.copies.get(_fingerprint(item), ())
            if not any(says_the_same(item, old) for old in copies):
                return True
            return self._changed_declared_metadata(item)
        return not says_the_same(item, said) or self._changed_declared_metadata(item)

    def _changed_declared_metadata(self, item: ModelMessage | ModelRequestPart) -> bool:
        """Whether `item` is a typed tool return the hook received whose `metadata`, which its kind declares, changed.

        `says_the_same` ignores metadata, which a durable engine rebuilds without it equaling the original; a shape the
        framework acts on is plain data, so it is compared here.
        """
        if isinstance(item, ToolReturnPart) and not _is_legacy_discovery(item):
            if self._changed_acted_on_metadata(item):
                return True
            if type(item) is ToolReturnPart:
                return False
        legacy = _is_legacy_discovery(item)
        if not legacy and (not _is_typed_return(item) or not _declares_metadata(item)):
            return False
        original = self._received_original(item)
        return original is not None and item.metadata != original.metadata

    def only_changed_plain_fields(self, part: ModelRequestPart) -> bool:
        """Whether `part` is a typed tool return the hook received that only changed fields its kind declares no shape for.

        Those are `content` if the kind declares no content shape and `metadata` if it declares no metadata shape: the
        framework doesn't act on them, so they're tool output whoever writes them, as a plain `ToolReturnPart`'s are. A
        hook that changed the type or any other field, or one the kind does declare a shape for, isn't covered.
        """
        if not isinstance(part, ToolReturnPart) or _is_legacy_discovery(part):
            return False
        # Metadata the framework acts on is held whatever shape the return's kind declares.
        if self._changed_acted_on_metadata(part):
            return False
        if type(part) is ToolReturnPart:
            # Tool output whoever writes it.
            return True
        kind = None if part.tool_kind is None else _TOOL_KINDS.get(part.tool_kind)
        original = self._received_original(part)
        if kind is None or original is None:
            return False
        if kind.metadata is not None and part.metadata != original.metadata:
            return False
        rebuilt = replace(part, content=original.content) if kind.content is None else part
        return says_the_same(rebuilt, original)

    def _changed_acted_on_metadata(self, part: ToolReturnPart[Any, Any]) -> bool:
        """Whether `part`, a plain tool return, has metadata the framework acts on that the return it was received as didn't.

        A new return is compared with those received for its call, and one for a call none answered with none.
        """
        acted_on = _ActedOn(part.tool_call_id, part.tool_name, _acted_on_metadata(part, self._snapshot.calls))
        received = self._snapshot.acted_on.get(id(part))
        if received is not None:
            return not _says_the_same_acted_on(acted_on, received)
        # A call no received return answered had none of these entries.
        received_for_call = self._snapshot.acted_on_by_call.get(part.tool_call_id) or [
            _ActedOn(part.tool_call_id, part.tool_name, {})
        ]
        return not any(_says_the_same_acted_on(acted_on, old) for old in received_for_call)

    def _received_original(self, part: ToolReturnPart[Any, Any]) -> ToolReturnPart[Any, Any] | None:
        """What `part`, a typed tool return, said when the hook received it: itself edited in place, or its rebuild."""
        said = self._snapshot.said.get(id(part), _NOT_RECEIVED)
        if _is_typed_return(said) or _is_legacy_discovery(said):
            return said
        olds = self._snapshot.typed_returns.get((type(part), part.tool_call_id))
        return olds[0] if olds else None


def held_part(
    part: ModelRequestPart, capability_id: str, ceiling: Authority, inside: Collection[str] = ()
) -> ModelRequestPart:
    """`part` as `ctx.enqueue` sends it for a capability at `ceiling`: within it, and attributed to the capability.

    `inside` are the run ids of the capabilities it holds, whose attribution of a part is kept (see `_stamped`).
    """
    held = within_ceiling(part, capability_id, ceiling)
    return _stamped(held, capability_id, ceiling, inside) if isinstance(held, CapabilityPart) else held


def _put_deliveries(
    parts: list[ModelRequestPart], events: list[EnqueuedMessagesEvent], deliveries: list[tuple[str, ModelRequest]]
) -> ModelRequestPart:
    """Add each delivery's parts to `parts` and its event to `events`, returning the last part added."""
    for enqueue_id, request in deliveries:
        parts.extend(request.parts)
        events.append(EnqueuedMessagesEvent(enqueue_id=enqueue_id, messages=(request,), parts=tuple(request.parts)))
    return parts[-1]
