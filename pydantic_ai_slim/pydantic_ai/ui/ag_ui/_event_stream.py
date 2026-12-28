"""AG-UI protocol adapter for Pydantic AI agents.

This module provides classes for integrating Pydantic AI agents with the AG-UI protocol,
enabling streaming event-based communication for interactive AI applications.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import AsyncGenerator, AsyncIterator, Iterable
from contextlib import aclosing
from dataclasses import KW_ONLY, dataclass, field
from decimal import Decimal
from typing import Any, Literal
from uuid import uuid4

from pydantic import ValidationError
from pydantic_core import to_json

from ..._mcp_apps import get_mcp_app_tool_result
from ..._utils import is_str_dict, now_utc
from ..._uuid import uuid7
from ...exceptions import ContentFilterError, RunCancelled
from ...messages import (
    CapabilityLoadDeltaEvent,
    CompactionPart,
    CustomEvent,
    EnqueuedMessagesEvent,
    FilePart,
    FunctionToolResultEvent,
    ModelResponseRejectedEvent,
    ModelSettingsDeltaEvent,
    NativeToolCallPart,
    NativeToolReturnPart,
    OutputToolResultEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolAvailabilityDeltaEvent,
    ToolCallPart,
    ToolCallPartDelta,
    ToolReturnPart,
)
from ...output import OutputDataT
from ...run import AgentRunResult
from ...tools import AgentDepsT, DeferredToolRequests
from .. import SSE_CONTENT_TYPE, NativeEvent, OnCancelFunc, OnCompleteFunc, UIEventStream
from .._adapter import (
    capability_load_delta_payload,
    compaction_payload,
    enqueued_messages_for_client,
    model_response_rejected_payload,
    model_settings_delta_payload,
    tool_availability_delta_payload,
)
from .._utils import MCP_APPS_UI_TYPE, mcp_app_ui_payload
from ._interrupt import (
    HAS_INTERRUPTS,
    RunFinishedInterruptOutcome,
    RunFinishedSuccessOutcome,
    approval_to_interrupt,
)
from ._lifecycle_1_0 import (
    HAS_LIFECYCLE_1_0,
    PROTOCOL_VERSION,
    RunFinishedCancelledOutcome,
    token_usage_from_messages,
)
from ._utils import (
    ACTIVITY_EVENTS_VERSION,
    BUILTIN_TOOL_CALL_ID_PREFIX,
    CAPABILITY_LOAD_DELTA_ACTIVITY_TYPE,
    COMPACTION_ACTIVITY_TYPE,
    DEFAULT_AG_UI_VERSION,
    ENQUEUED_MESSAGES_ACTIVITY_TYPE,
    INTERRUPTS_VERSION,
    LIFECYCLE_1_0_VERSION,
    MODEL_RESPONSE_REJECTED_EVENT_NAME,
    MODEL_SETTINGS_DELTA_ACTIVITY_TYPE,
    REASONING_VERSION,
    TOOL_AVAILABILITY_DELTA_ACTIVITY_TYPE,
    dump_tool_return_content,
    parse_ag_ui_version,
    tool_kind_encrypted_value,
)

try:
    from ag_ui.core import (
        BaseEvent,
        CustomEvent as AGUICustomEvent,
        EventType,
        RunAgentInput,
        RunErrorEvent,
        RunFinishedEvent,
        RunStartedEvent,
        StateDeltaEvent,
        StateSnapshotEvent,
        TextMessageContentEvent,
        TextMessageEndEvent,
        TextMessageStartEvent,
        ToolCallArgsEvent,
        ToolCallEndEvent,
        ToolCallResultEvent,
        ToolCallStartEvent,
    )
    from ag_ui.encoder import EventEncoder

except ImportError as e:  # pragma: no cover
    raise ImportError(
        'Please install the `ag-ui-protocol` package to use AG-UI integration, '
        'you can use the `ag-ui` optional group — `pip install "pydantic-ai-slim[ag-ui]"`'
    ) from e


__all__ = [
    'AGUIEventStream',
    'DEFAULT_AG_UI_VERSION',
    'RunAgentInput',
    'RunStartedEvent',
    'RunFinishedEvent',
]


class _GeneratedID(str):
    """An ID the stream minted for itself, as opposed to one the caller passed in.

    Warning that a caller's ID lost to `run_input` means telling those two apart, and comparing
    against the run input's ID can't: a generated ID differs from it too. Marking the generated one
    keeps `thread_id` and `run_id` typed `str` and valid from construction, where an unset sentinel
    would push a non-`str` into every event that emits them.
    """


def _generate_id() -> str:
    return _GeneratedID(uuid7())


@dataclass
class AGUIEventStream(UIEventStream[RunAgentInput, BaseEvent, AgentDepsT, OutputDataT]):
    """UI event stream transformer for the Agent-User Interaction (AG-UI) protocol."""

    ag_ui_version: str = DEFAULT_AG_UI_VERSION

    _: KW_ONLY

    thread_id: str = field(default_factory=_generate_id)
    """The AG-UI thread ID to report on `RUN_STARTED` and `RUN_FINISHED`.

    A [`run_input`][pydantic_ai.ui.UIEventStream.run_input] takes precedence: when one is given, its
    thread ID replaces whatever was passed here, with a `UserWarning`. Without a run input, set it to
    the ID the conversation already has in your own transport, or leave it to default to a new UUID —
    but note that the default is minted per stream, so a conversation that spans more than one run
    needs to pass its own.

    This identifies the conversation to the frontend. It is what
    [`AGUIAdapter`][pydantic_ai.ui.ag_ui.AGUIAdapter] maps onto the agent's `conversation_id` on the
    request path, so passing the conversation ID the agent run itself uses keeps the frontend and
    the agent's traces correlated.
    """

    run_id: str = field(default_factory=_generate_id)
    """The AG-UI run ID to report on `RUN_STARTED` and `RUN_FINISHED`.

    A [`run_input`][pydantic_ai.ui.UIEventStream.run_input] takes precedence: when one is given, its
    run ID replaces whatever was passed here, with a `UserWarning`. Without a run input, set it to
    the ID the run already has in your own transport, or leave it to default to a new UUID.

    This is the protocol's run ID, not the agent run ID that
    [`UIAdapter.run_stream()`][pydantic_ai.ui.UIAdapter.run_stream] takes as `run_id`; the two are
    never wired together.
    """

    manage_system_prompt: Literal['server', 'client'] = 'server'
    """Who owns the system prompt, as [`UIAdapter.manage_system_prompt`][pydantic_ai.ui.UIAdapter.manage_system_prompt].

    With `'server'`, `SystemPromptPart`s delivered by [`ctx.enqueue()`][pydantic_ai.tools.RunContext.enqueue]
    are left out of the enqueued messages sent to the frontend.
    """

    preserve_file_data: bool = False
    """Whether enqueued messages sent to the frontend keep `FilePart` and `UploadedFile` items, as [`AGUIAdapter.preserve_file_data`][pydantic_ai.ui.ag_ui.AGUIAdapter.preserve_file_data]."""

    include_usage: bool = False
    """Whether `RUN_FINISHED` reports token usage per provider and model, as [`AGUIAdapter.include_usage`][pydantic_ai.ui.ag_ui.AGUIAdapter.include_usage]."""

    _use_reasoning: bool = field(default=False, init=False)
    _emit_1_0_fields: bool = field(default=False, init=False)
    _emit_1_0_outcomes: bool = field(default=False, init=False)
    _reasoning_message_id: str | None = None
    _reasoning_started: bool = False
    _reasoning_text: bool = False
    _builtin_tool_call_ids: dict[str, str] = field(default_factory=dict[str, str])
    _started_message_id: str | None = None
    """The message ID a `TEXT_MESSAGE_START` has been emitted for.

    Compared against `message_id` rather than cleared per response: `before_response` mints a new ID,
    so a value left over from an earlier response can never read as started.
    """
    _error: bool = False
    _cancelled_run: bool = False

    def __post_init__(self) -> None:
        self._use_reasoning = parse_ag_ui_version(self.ag_ui_version) >= REASONING_VERSION
        # `protocolVersion` and `usage` are fields a pre-1.0 client passes through, so they ride on the
        # installed SDK. The `cancelled` outcome and `pendingToolCallIds` fail a pre-1.0 client's strict
        # outcome schema, so they also need the client to have declared 1.0 (see `ui/AGENTS.md`).
        self._emit_1_0_fields = HAS_LIFECYCLE_1_0 and parse_ag_ui_version(self.ag_ui_version) >= LIFECYCLE_1_0_VERSION
        self._emit_1_0_outcomes = self._emit_1_0_fields and self._run_input_declares_1_0()
        if (run_input := self.run_input) is not None:
            # A request's own identity wins: the frontend picked these and correlates the run by them,
            # so they're not something the server gets to substitute.
            if overridden := [
                name
                for name, value in (('thread_id', self.thread_id), ('run_id', self.run_id))
                if not isinstance(value, _GeneratedID)
            ]:
                names = ' and '.join(f'`{name}`' for name in overridden)
                warnings.warn(
                    f'{names} {"is" if len(overridden) == 1 else "are"} ignored when a `run_input` is given; '
                    'the run input carries the identity the frontend correlates the run by.',
                    UserWarning,
                    stacklevel=3,
                )
            self.thread_id = run_input.thread_id
            self.run_id = run_input.run_id

    def _run_input_declares_1_0(self) -> bool:
        """Whether the client declared AG-UI 1.0 or newer on `RunAgentInput.protocolVersion`.

        Only called on a 1.0 SDK. No declaration means a peer from before the protocol carried a version; one
        outside the `MAJOR.MINOR` grammar is read as newer, as the spec requires.
        """
        declared = self.run_input.protocol_version if self.run_input is not None else None
        if declared is None:
            return False
        # The spec's grammar is `MAJOR.MINOR`; `parse_ag_ui_version` is too lenient, as it tolerates suffixes.
        match = re.fullmatch(r'(\d+)\.(\d+)', declared)
        # `Decimal`, not `int`: `int` refuses a string of more than 4,300 digits.
        return match is None or tuple(map(Decimal, match.groups())) >= tuple(map(Decimal, LIFECYCLE_1_0_VERSION))

    @property
    def _event_encoder(self) -> EventEncoder:
        return EventEncoder(accept=self.accept or SSE_CONTENT_TYPE)

    @property
    def content_type(self) -> str:
        return self._event_encoder.get_content_type()

    def encode_event(self, event: BaseEvent) -> str:
        return self._event_encoder.encode(event)

    @staticmethod
    def _get_timestamp() -> int:
        return int(now_utc().timestamp() * 1_000)

    async def handle_event(self, event: NativeEvent) -> AsyncIterator[BaseEvent]:
        """Override to set timestamps on all AG-UI events."""
        async for agui_event in super().handle_event(event):
            if agui_event.timestamp is None:
                agui_event.timestamp = self._get_timestamp()
            yield agui_event

    async def before_stream(self) -> AsyncIterator[BaseEvent]:
        timestamp = self._get_timestamp()
        if self._emit_1_0_fields:
            # The producer declares its own version, not the input version.
            yield RunStartedEvent(
                thread_id=self.thread_id, run_id=self.run_id, timestamp=timestamp, protocol_version=PROTOCOL_VERSION
            )
        else:
            yield RunStartedEvent(thread_id=self.thread_id, run_id=self.run_id, timestamp=timestamp)

    async def before_response(self) -> AsyncIterator[BaseEvent]:
        # Prevent parts from a subsequent response being tied to parts from an earlier response.
        # See https://github.com/pydantic/pydantic-ai/issues/3316
        self.new_message_id()
        return
        yield  # Make this an async generator

    async def after_stream(self) -> AsyncIterator[BaseEvent]:
        if self._error:
            return

        outcome: RunFinishedCancelledOutcome | RunFinishedInterruptOutcome | RunFinishedSuccessOutcome | None = None
        if self._cancelled_run:
            # Sent only to clients that declared 1.0; older client schemas reject it (ag-ui#880).
            if self._emit_1_0_outcomes:
                outcome = RunFinishedCancelledOutcome()
        elif HAS_INTERRUPTS:
            outcome = self._build_outcome()
        usage = None
        # This run's own model calls, finished or cancelled; a stream with no agent run has none.
        run = self._result if self._result is not None else self.cancelled
        if self.include_usage and self._emit_1_0_fields and run is not None:
            usage = token_usage_from_messages(run.new_messages()) or None

        # Each SDK is given only the fields it defines, so an older one never serializes a key it doesn't know.
        timestamp = self._get_timestamp()
        if HAS_LIFECYCLE_1_0:
            yield RunFinishedEvent(
                thread_id=self.thread_id, run_id=self.run_id, timestamp=timestamp, outcome=outcome, usage=usage
            )
        elif HAS_INTERRUPTS:  # pragma: lax no cover
            # Only 0.1.19 to 0.1.22, which no CI lane installs.
            yield RunFinishedEvent(thread_id=self.thread_id, run_id=self.run_id, timestamp=timestamp, outcome=outcome)
        else:
            yield RunFinishedEvent(thread_id=self.thread_id, run_id=self.run_id, timestamp=timestamp)

    def _build_outcome(self) -> RunFinishedInterruptOutcome | RunFinishedSuccessOutcome | None:
        """Build the `RunFinishedEvent.outcome` from the final agent result.

        Returns `None` when the negotiated AG-UI version predates interrupts, so an old
        client doesn't receive a field it doesn't understand even if the server SDK
        does.
        """
        if parse_ag_ui_version(self.ag_ui_version) < INTERRUPTS_VERSION:
            # `outcome=None` only reaches an old client as a bare `RUN_FINISHED` because the SDK's
            # `EventEncoder` serializes with `exclude_none=True`; the field is valid on this SDK.
            return None
        output = self._result.output if self._result else None
        if isinstance(output, DeferredToolRequests):
            if output.approvals:
                return RunFinishedInterruptOutcome(
                    interrupts=[approval_to_interrupt(call, output) for call in output.approvals],
                )
            if output.calls and self._emit_1_0_outcomes:
                # Every call the run left for the client to execute has no `TOOL_CALL_RESULT` yet.
                return RunFinishedSuccessOutcome(pending_tool_call_ids=[call.tool_call_id for call in output.calls])
        return RunFinishedSuccessOutcome()

    def _closing_events(
        self, exc: Exception, cancelled: RunCancelled | None, on_cancel: OnCancelFunc[BaseEvent] | None
    ) -> AsyncGenerator[BaseEvent, None]:
        return self._mark_run_error(super()._closing_events(exc, cancelled, on_cancel))

    def _dispatch_on_complete(
        self, on_complete: OnCompleteFunc[BaseEvent] | None, result: AgentRunResult[Any]
    ) -> AsyncGenerator[BaseEvent, None]:
        return self._mark_run_error(super()._dispatch_on_complete(on_complete, result))

    async def _mark_run_error(self, events: AsyncGenerator[BaseEvent, None]) -> AsyncGenerator[BaseEvent, None]:
        """Forward `events`, marking the run errored when one is a `RUN_ERROR`, so no `RUN_FINISHED` follows it.

        `RUN_ERROR` is terminal whoever emits it, such as an `on_error` override that doesn't call `super()`, or an
        `on_complete` callback on a run that succeeded.
        """
        async with aclosing(events):
            async for event in events:
                if event.type == EventType.RUN_ERROR:
                    self._error = True
                yield event

    async def on_error(self, error: Exception) -> AsyncIterator[BaseEvent]:
        self._error = True
        if isinstance(error, ContentFilterError):
            # `str(error)` can hold the refused response and the provider's own wording, so `message` carries neither.
            message = 'The response was stopped by a content filter.'
        else:
            message = str(error)
        yield RunErrorEvent(message=message, timestamp=self._get_timestamp())

    async def on_cancelled(self, cancelled: RunCancelled) -> AsyncIterator[BaseEvent]:
        self._cancelled_run = True
        return
        yield

    async def handle_text_start(self, part: TextPart, follows_text: bool = False) -> AsyncIterator[BaseEvent]:
        if follows_text:
            message_id = self.message_id
        else:
            message_id = self.new_message_id()
            self._started_message_id = message_id
            # `role` became optional in 1.0 and the SDK omits it from the wire when unset; 0.x client
            # schemas require it.
            yield TextMessageStartEvent(message_id=message_id, role='assistant')

        if part.content:  # pragma: no branch
            yield TextMessageContentEvent(message_id=message_id, delta=part.content)

    async def handle_text_delta(self, delta: TextPartDelta) -> AsyncIterator[BaseEvent]:
        if delta.content_delta:  # pragma: no branch
            yield TextMessageContentEvent(message_id=self.message_id, delta=delta.content_delta)

    async def handle_text_end(self, part: TextPart, followed_by_text: bool = False) -> AsyncIterator[BaseEvent]:
        if not followed_by_text:
            yield TextMessageEndEvent(message_id=self.message_id)

    async def handle_thinking_start(
        self, part: ThinkingPart, follows_thinking: bool = False
    ) -> AsyncIterator[BaseEvent]:
        # The reasoning message sits between assistant messages, as `dump_messages` writes it, so tool calls
        # after it attach to a new assistant message rather than the one before it, which would move them
        # ahead of the reasoning in the history a client builds.
        if self._use_reasoning and not follows_thinking:
            self.new_message_id()
        self._reasoning_message_id = str(uuid4())
        self._reasoning_started = False

        if self._use_reasoning:
            from ._thinking_0_11 import handle_thinking_start as _impl
        else:
            from ._thinking_0_10 import handle_thinking_start as _impl
        async for event in _impl(self, part):
            yield event

    async def handle_thinking_delta(self, delta: ThinkingPartDelta) -> AsyncIterator[BaseEvent]:
        if not delta.content_delta:
            return

        assert self._reasoning_message_id is not None, (
            'handle_thinking_start must be called before handle_thinking_delta'
        )

        if self._use_reasoning:
            from ._thinking_0_11 import handle_thinking_delta as _impl
        else:
            from ._thinking_0_10 import handle_thinking_delta as _impl
        async for event in _impl(self, delta):
            yield event

    async def handle_thinking_end(
        self, part: ThinkingPart, followed_by_thinking: bool = False
    ) -> AsyncIterator[BaseEvent]:
        assert self._reasoning_message_id is not None, 'handle_thinking_start must be called before handle_thinking_end'

        if self._use_reasoning:
            from ._thinking_0_11 import handle_thinking_end as _impl
        else:
            from ._thinking_0_10 import handle_thinking_end as _impl
        async for event in _impl(self, part):
            yield event

    def handle_tool_call_start(self, part: ToolCallPart | NativeToolCallPart) -> AsyncIterator[BaseEvent]:
        return self._handle_tool_call_start(part)

    def handle_builtin_tool_call_start(self, part: NativeToolCallPart) -> AsyncIterator[BaseEvent]:
        tool_call_id = part.tool_call_id
        builtin_tool_call_id = '|'.join([BUILTIN_TOOL_CALL_ID_PREFIX, part.provider_name or '', tool_call_id])
        self._builtin_tool_call_ids[tool_call_id] = builtin_tool_call_id
        tool_call_id = builtin_tool_call_id

        return self._handle_tool_call_start(part, tool_call_id)

    async def _handle_tool_call_start(
        self, part: ToolCallPart | NativeToolCallPart, tool_call_id: str | None = None
    ) -> AsyncIterator[BaseEvent]:
        tool_call_id = tool_call_id or part.tool_call_id
        parent_message_id = self.message_id

        if self._started_message_id != parent_message_id:
            # `handle_text_start` is the only other site that starts a message, so a response with
            # no text before its first tool call would name a parent no event in the stream carries.
            # A client can still synthesize that message for itself, but its ID then matches nothing
            # the server emitted, so a conversation echoed back can't be told apart from new input.
            # The message carries no text, so it is closed straight away: the AG-UI client's event
            # verifier rejects `RUN_FINISHED` while a text message is still open.
            self._started_message_id = parent_message_id
            # `role` is explicit for the reason given in `handle_text_start`.
            yield TextMessageStartEvent(message_id=parent_message_id, role='assistant')
            yield TextMessageEndEvent(message_id=parent_message_id)

        yield ToolCallStartEvent(
            tool_call_id=tool_call_id, tool_call_name=part.tool_name, parent_message_id=parent_message_id
        )
        if self._use_reasoning and (encrypted_value := tool_kind_encrypted_value(part.tool_kind)):
            # Clients echo this back as `ToolCall.encrypted_value`, so `tool_kind` survives
            # streaming-built histories. The event is 0.1.11+, hence the gated import.
            from ag_ui.core import ReasoningEncryptedValueEvent

            yield ReasoningEncryptedValueEvent(
                subtype='tool-call', entity_id=tool_call_id, encrypted_value=encrypted_value
            )
        if part.args:
            # A `str` is emitted raw: the args this first event carries can be a partial JSON fragment
            # that only becomes valid once the following deltas are concatenated, and
            # `args_as_json_str()` would degrade it to the `INVALID_JSON` wrapper. `dict` args always
            # arrive complete, so the helper is still the right encoder for them.
            yield ToolCallArgsEvent(
                tool_call_id=tool_call_id,
                delta=part.args if isinstance(part.args, str) else part.args_as_json_str(),
            )

    async def handle_tool_call_delta(self, delta: ToolCallPartDelta) -> AsyncIterator[BaseEvent]:
        tool_call_id = delta.tool_call_id
        assert tool_call_id, '`ToolCallPartDelta.tool_call_id` must be set'
        if delta.args_delta is None:
            # ID-only update: nothing to append to the argument text, so no argument event is
            # emitted. Identity check, not truthiness: a genuine `'null'` fragment must pass through.
            return
        if tool_call_id in self._builtin_tool_call_ids:
            tool_call_id = self._builtin_tool_call_ids[tool_call_id]
        yield ToolCallArgsEvent(
            tool_call_id=tool_call_id,
            delta=delta.args_delta if isinstance(delta.args_delta, str) else to_json(delta.args_delta).decode(),
        )

    async def handle_tool_call_end(self, part: ToolCallPart) -> AsyncIterator[BaseEvent]:
        yield ToolCallEndEvent(tool_call_id=part.tool_call_id)

    async def handle_builtin_tool_call_end(self, part: NativeToolCallPart) -> AsyncIterator[BaseEvent]:
        builtin_id = self._builtin_tool_call_ids[part.tool_call_id]
        yield ToolCallEndEvent(tool_call_id=builtin_id)

    async def handle_builtin_tool_return(self, part: NativeToolReturnPart) -> AsyncIterator[BaseEvent]:
        if part.tool_call_id not in self._builtin_tool_call_ids:
            # The call was announced by an earlier run, so this stream never told the client about it and has no
            # tool call to attach the result to. The return still reaches model history.
            return
        tool_call_id = self._builtin_tool_call_ids[part.tool_call_id]
        # Use a one-off message ID instead of `self.new_message_id()` to avoid
        # mutating `self.message_id`, which is used as `parent_message_id` for
        # subsequent tool calls in the same response.
        message_id = str(uuid4())
        yield ToolCallResultEvent(
            message_id=message_id,
            type=EventType.TOOL_CALL_RESULT,
            role='tool',
            tool_call_id=tool_call_id,
            content=_tool_return_content(part),
        )
        async for event in self._handle_tool_return_outcome(part, message_id):
            yield event

    async def handle_function_tool_result(self, event: FunctionToolResultEvent) -> AsyncIterator[BaseEvent]:
        async for e in self._handle_tool_result(event.part):
            yield e

    async def handle_model_response_rejected(self, event: ModelResponseRejectedEvent) -> AsyncIterator[BaseEvent]:
        value = model_response_rejected_payload(event)
        # Names the assistant message that streamed the rejected response, when it streamed one: a response with no
        # text or tool calls announced none, and `message_id` may still name an earlier response's message. Every ID
        # the stream references has to have been announced, so it's left out rather than pointing at a message the
        # rejected response doesn't own. The next response gets a message of its own either way.
        if self._turn == 'response' and self._started_message_id == self.message_id:
            value = {'message_id': self.message_id, **value}
        yield AGUICustomEvent(name=MODEL_RESPONSE_REJECTED_EVENT_NAME, value=value)

    async def handle_capability_load_delta(self, event: CapabilityLoadDeltaEvent) -> AsyncIterator[BaseEvent]:
        if parse_ag_ui_version(self.ag_ui_version) < ACTIVITY_EVENTS_VERSION:
            return

        from ag_ui.core import ActivitySnapshotEvent

        yield ActivitySnapshotEvent(
            message_id=str(uuid4()),
            activity_type=CAPABILITY_LOAD_DELTA_ACTIVITY_TYPE,
            content=capability_load_delta_payload(event.part),
        )

    async def handle_model_settings_delta(self, event: ModelSettingsDeltaEvent) -> AsyncIterator[BaseEvent]:
        if parse_ag_ui_version(self.ag_ui_version) < ACTIVITY_EVENTS_VERSION:
            return

        from ag_ui.core import ActivitySnapshotEvent

        yield ActivitySnapshotEvent(
            message_id=str(uuid4()),
            activity_type=MODEL_SETTINGS_DELTA_ACTIVITY_TYPE,
            content=model_settings_delta_payload(event.part),
        )

    async def handle_tool_availability_delta(self, event: ToolAvailabilityDeltaEvent) -> AsyncIterator[BaseEvent]:
        if parse_ag_ui_version(self.ag_ui_version) < ACTIVITY_EVENTS_VERSION:
            return

        from ag_ui.core import ActivitySnapshotEvent

        part = event.part
        yield ActivitySnapshotEvent(
            message_id=str(uuid4()),
            activity_type=TOOL_AVAILABILITY_DELTA_ACTIVITY_TYPE,
            content=tool_availability_delta_payload(part),
        )

    async def handle_compaction(self, part: CompactionPart) -> AsyncIterator[BaseEvent]:
        # `dump_messages` always writes the compaction as its own message, so tool calls after it attach to a
        # new assistant message, even on versions that don't stream the activity.
        self.new_message_id()
        if parse_ag_ui_version(self.ag_ui_version) < ACTIVITY_EVENTS_VERSION:
            return

        from ag_ui.core import ActivitySnapshotEvent

        yield ActivitySnapshotEvent(
            message_id=str(uuid4()),
            activity_type=COMPACTION_ACTIVITY_TYPE,
            content=compaction_payload(part, canonical_system=self._canonical_system_for(part.provider_name)),
        )

    async def handle_file(self, part: FilePart) -> AsyncIterator[BaseEvent]:
        # AG-UI has no native file event, but with `preserve_file_data` `dump_messages` writes the file
        # as its own message, so tool calls after it attach to a new assistant message there too.
        if self.preserve_file_data:
            self.new_message_id()
        return
        yield  # Make this an async generator

    async def handle_enqueued_messages(self, event: EnqueuedMessagesEvent) -> AsyncIterator[BaseEvent]:
        if parse_ag_ui_version(self.ag_ui_version) < ACTIVITY_EVENTS_VERSION:
            return

        from ag_ui.core import ActivitySnapshotEvent

        # The adapter module imports this one to build its stream.
        from ._adapter import AGUIAdapter

        # An activity rather than chat messages: the client keeps it in its message list, but a UI only
        # renders activity types it registered a renderer for. `@ag-ui/client` doesn't send activities
        # back, so only a frontend that re-adds them restores the messages on the next run.
        enqueued = enqueued_messages_for_client(event.messages, manage_system_prompt=self.manage_system_prompt)
        if not enqueued:
            return
        messages = AGUIAdapter.dump_messages(
            enqueued,
            ag_ui_version=self.ag_ui_version,
            preserve_file_data=self.preserve_file_data,
            default_ui_visibility=self.default_ui_visibility,
        )
        yield ActivitySnapshotEvent(
            message_id=event.enqueue_id,
            activity_type=ENQUEUED_MESSAGES_ACTIVITY_TYPE,
            content={
                'messages': [message.model_dump(mode='json', by_alias=True, exclude_none=True) for message in messages]
            },
        )

    async def handle_output_tool_result(self, event: OutputToolResultEvent) -> AsyncIterator[BaseEvent]:
        async for e in self._handle_tool_result(event.part):
            yield e

    async def handle_custom_event(self, event: CustomEvent) -> AsyncIterator[BaseEvent]:
        # An `ag_ui.core.BaseEvent` payload is passed through verbatim, mirroring the tool-return metadata passthrough.
        payload = event.to_payload()
        if isinstance(payload, BaseEvent):
            yield payload
        else:
            # The value is always the bare payload, whether or not the event is tool-scoped: a
            # frontend written against one shape must not break when the same event class is later
            # emitted from inside a tool. An event that wants its attribution on the wire includes
            # it by overriding `to_payload`.
            yield AGUICustomEvent(name=event.name, value=payload)

    async def _handle_tool_result(self, result: ToolReturnPart) -> AsyncIterator[BaseEvent]:
        output = _tool_return_content(result)

        # Regular tool results arrive after `ToolCallEvent` moved the stream to the request turn.
        # The next model response starts with `PartStartEvent`, whose request-to-response transition
        # replaces this ID in `before_response()`. Native tool returns differ: another native call can
        # follow inside the same response, so that path must use a one-off ID without mutating this one.
        message_id = self.new_message_id()
        yield ToolCallResultEvent(
            message_id=message_id,
            type=EventType.TOOL_CALL_RESULT,
            role='tool',
            tool_call_id=result.tool_call_id,
            content=output,
        )

        # ToolCallResultEvent.content may hold user parts (e.g. text, images) that AG-UI does not currently have events for

        async for event in self._handle_tool_return_outcome(result, message_id):
            yield event

        if (
            parse_ag_ui_version(self.ag_ui_version) >= ACTIVITY_EVENTS_VERSION
            and (app := get_mcp_app_tool_result(result.metadata)) is not None
        ):
            from ag_ui.core import ActivitySnapshotEvent

            yield ActivitySnapshotEvent(
                message_id=str(uuid4()), activity_type=MCP_APPS_UI_TYPE, content=mcp_app_ui_payload(app)
            )

        # Check for AG-UI events returned by tool calls.
        possible_event = result.metadata or result.content
        from_metadata = bool(result.metadata)
        if (event := self._tool_result_event(possible_event, from_metadata)) is not None:
            yield event
        elif isinstance(possible_event, str | bytes):  # pragma: no branch
            # Avoid iterable check for strings and bytes.
            pass
        elif isinstance(possible_event, Iterable):  # pragma: no branch
            for item in possible_event:  # pyright: ignore[reportUnknownVariableType]
                if (event := self._tool_result_event(item, from_metadata)) is not None:  # pyright: ignore[reportUnknownArgumentType]
                    yield event

    def _tool_result_event(self, value: object, from_metadata: bool) -> BaseEvent | None:
        """Return the AG-UI event a tool attached to its result, or `None` if `value` isn't one.

        A JSON round trip, such as a durable engine journaling the tool result, turns a metadata event into
        a dict, so a metadata dict whose `type` names a state, custom or activity event is validated back
        into that event. Lifecycle and message events (`RUN_*`, `TEXT_MESSAGE_*`, `TOOL_CALL_*`,
        `MESSAGES_SNAPSHOT`, ...) are never rebuilt, as the stream itself writes the run and its messages.
        Tool content is model-facing output, so it is never rebuilt.
        """
        if isinstance(value, BaseEvent):
            return value
        if not (from_metadata and is_str_dict(value) and isinstance(event_type := value.get('type'), str)):
            return None
        event_classes: dict[str, type[BaseEvent]] = {
            EventType.STATE_SNAPSHOT.value: StateSnapshotEvent,
            EventType.STATE_DELTA.value: StateDeltaEvent,
            EventType.CUSTOM.value: AGUICustomEvent,
        }
        if parse_ag_ui_version(self.ag_ui_version) >= ACTIVITY_EVENTS_VERSION:
            from ag_ui.core import ActivityDeltaEvent, ActivitySnapshotEvent

            event_classes[EventType.ACTIVITY_SNAPSHOT.value] = ActivitySnapshotEvent
            event_classes[EventType.ACTIVITY_DELTA.value] = ActivityDeltaEvent
        if (event_class := event_classes.get(event_type)) is None:
            return None
        try:
            return event_class.model_validate(value)
        except ValidationError:
            return None

    async def _handle_tool_return_outcome(
        self, part: NativeToolReturnPart | ToolReturnPart, message_id: str
    ) -> AsyncIterator[BaseEvent]:
        # `ToolCallResultEvent` cannot express an outcome. This is the only standard event whose
        # reducer can attach continuity data to the resulting `ToolMessage`; it must follow the
        # result event because the reducer does not queue metadata for an entity that does not exist.
        # A non-success outcome carries the return's `tool_kind` with it, as `dump_messages` does; a
        # successful return needs no event, as loading falls back to the call's claim.
        tool_kind = part.tool_kind if part.outcome != 'success' else None
        retry = part.retry if isinstance(part, ToolReturnPart) else None
        if self._use_reasoning and (encrypted_value := tool_kind_encrypted_value(tool_kind, part.outcome, retry)):
            from ag_ui.core import ReasoningEncryptedValueEvent

            yield ReasoningEncryptedValueEvent(subtype='message', entity_id=message_id, encrypted_value=encrypted_value)


def _tool_return_content(part: NativeToolReturnPart | ToolReturnPart) -> str:
    """Serialize a tool return's full content for a `ToolCallResultEvent`.

    Uses the same serialization as history `dump_messages` (see
    [`dump_tool_return_content`][pydantic_ai.ui.ag_ui._utils.dump_tool_return_content]), so files a tool
    returns ride inline in the streamed `ToolCallResultEvent.content` and survive the round-trip: a frontend
    that echoes the content back on the next request gets `BinaryContent`/`ImageUrl`/... rehydrated on load,
    so the file can be sent to the model again rather than collapsing to a text placeholder.
    """
    return dump_tool_return_content(part.content)
