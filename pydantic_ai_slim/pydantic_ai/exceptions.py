from __future__ import annotations as _annotations

import copyreg
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeAlias, cast

import pydantic_core
from pydantic_core import core_schema

from ._warnings import (
    CostCalculationFailedWarning as CostCalculationFailedWarning,
    CostNotFoundWarning as CostNotFoundWarning,
    PydanticAIDeprecationWarning as PydanticAIDeprecationWarning,
    UsageExtractionFailedWarning as UsageExtractionFailedWarning,
    UsageLimitUnavailableWarning as UsageLimitUnavailableWarning,
)

if TYPE_CHECKING:
    from .conversation import Conversation
    from .messages import (
        Authority,
        ModelMessage,
        ModelRequestAttempt,
        ModelResponse,
        RetryFeedbackCause,
        RetryFeedbackPart,
        RetryPromptPart,  # pyright: ignore[reportDeprecated]  # TODO(v3): remove RetryPromptPart
        ToolRetryCause,
        ToolReturnPart,
    )
    from .models import KnownModelName, Model
    from .usage import RunUsage

__all__ = (
    'ModelRetry',
    'CallDeferred',
    'ApprovalRequired',
    'SkipModelRequest',
    'RetryModelRequest',
    'SkipToolValidation',
    'SkipToolExecution',
    'UserError',
    'UndrainedPendingMessagesError',
    'AgentRunError',
    'RunCancelled',
    'RunTimedOut',
    'SuspendedResponseExpired',
    'UnexpectedModelBehavior',
    'UsageLimitExceeded',
    'ConcurrencyLimitExceeded',
    'ModelAPIError',
    'ModelHTTPError',
    'ModelRateLimitError',
    'ModelQuotaExceededError',
    'ModelUnavailableError',
    'ModelOverloadedError',
    'ModelServerError',
    'ModelConnectionError',
    'TransportPhase',
    'ModelTimeoutError',
    'RequestTimeoutSetting',
    'ModelContextWindowExceededError',
    'ModelRequestRejectedError',
    'ModelAuthenticationError',
    'ModelNotFoundError',
    'ModelSchemaTooComplexError',
    'ModelFeature',
    'ModelFeatureUnsupportedError',
    'ModelRequestTimeout',
    'ModelEmptyResponseError',
    'ModelInvalidResponseError',
    'ContentFilterError',
    'ToolRetriesExceeded',
    'OutputRetriesExceeded',
    'OutputTokenLimitExceeded',
    'IncompleteToolCall',
    'MessageHistoryMutatedWarning',
    'UnsupportedSettingWarning',
    'DeprecatedModelWarning',
    'RequestLimitApproachingWarning',
    'PartialRubricWarning',
    'EnumDocstringsUnavailableWarning',
    'CostCalculationFailedWarning',
    'CostNotFoundWarning',
    'UsageExtractionFailedWarning',
    'UsageLimitUnavailableWarning',
    'PydanticAIDeprecationWarning',
    'FallbackExceptionGroup',
    'ToolFailed',
)


class ModelRetry(Exception):
    """Exception to raise to request a model retry.

    Can be raised from tool functions, output validators, and capability hooks
    (such as `after_model_request`, `after_tool_execute`, etc.) to send
    a retry prompt back to the model asking it to try again.

    For a terminal failure the model should see but not retry, raise
    [`ToolFailed`][pydantic_ai.exceptions.ToolFailed] instead.
    """

    message: str
    """The message to return to the model."""

    _pydantic_ai_held_to: tuple[str, Authority] | None = None
    """The capability below `'operator'` that wrote this in a model request or output hook, and its authority."""

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, self.__class__) and other.message == self.message

    def __hash__(self) -> int:
        return hash((self.__class__, self.message))

    @classmethod
    def __get_pydantic_core_schema__(cls, _: Any, __: Any) -> core_schema.CoreSchema:
        """Pydantic core schema to allow `ModelRetry` to be (de)serialized."""
        schema = core_schema.typed_dict_schema(
            {
                'message': core_schema.typed_dict_field(core_schema.str_schema()),
                'kind': core_schema.typed_dict_field(core_schema.literal_schema(['model-retry'])),
            }
        )
        return core_schema.no_info_after_validator_function(
            lambda dct: ModelRetry(dct['message']),
            schema,
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda x: {'message': x.message, 'kind': 'model-retry'},
                return_schema=schema,
            ),
        )


class ToolFailed(Exception):
    """Exception to raise to report a terminal tool failure to the model.

    Raise this when a tool call is done and has failed — a missing resource, an unsupported
    operation, a definitive upstream error — and you want the model to see the failure
    and adapt rather than try the same call again. Can be raised from tool functions, args
    validators, and tool validation/execution hooks.

    Like [`ModelRetry`][pydantic_ai.exceptions.ModelRetry], this produces a failed tool result the
    model sees; unlike `ModelRetry` it does not prepend retry/correction instructions and does not
    consume the tool's retry budget. Bound repeated failures with
    [`UsageLimits`][pydantic_ai.usage.UsageLimits] at the run level instead.
    """

    message: str
    """The failure message to return to the model."""

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, self.__class__) and other.message == self.message

    def __hash__(self) -> int:
        return hash((self.__class__, self.message))

    @classmethod
    def __get_pydantic_core_schema__(cls, _: Any, __: Any) -> core_schema.CoreSchema:
        """Pydantic core schema to allow `ToolFailed` to be (de)serialized."""
        serialized_schema = core_schema.typed_dict_schema(
            {
                'message': core_schema.typed_dict_field(core_schema.str_schema()),
                'kind': core_schema.typed_dict_field(core_schema.literal_schema(['tool-failed'])),
            }
        )
        deserialization_schema = core_schema.no_info_after_validator_function(
            lambda dct: cls(dct['message']),
            serialized_schema,
        )
        return core_schema.json_or_python_schema(
            json_schema=deserialization_schema,
            python_schema=core_schema.union_schema([core_schema.is_instance_schema(cls), deserialization_schema]),
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda x: {'message': x.message, 'kind': 'tool-failed'},
                return_schema=serialized_schema,
            ),
        )


class CallDeferred(Exception):
    """Exception to raise when a tool call should be deferred.

    See [tools docs](../deferred-tools.md#deferred-tools) for more information.

    Args:
        metadata: Optional dictionary of metadata to attach to the deferred tool call.
            This metadata will be available in `DeferredToolRequests.metadata` keyed by `tool_call_id`.
        kind: `'question'` when the call asks for content, such as an answer from the user, rather than
            standing for work done outside the agent. Read back with `DeferredToolRequests.kind()`.
    """

    def __init__(self, metadata: dict[str, Any] | None = None, *, kind: Literal['external', 'question'] = 'external'):
        self.metadata = metadata
        self.kind: Literal['external', 'question'] = kind
        super().__init__()

    def __reduce__(self) -> tuple[Any, ...]:
        # `kind` is keyword-only, so it is restored from the instance state.
        return self.__class__, (self.metadata,), {'kind': self.kind}


class ApprovalRequired(Exception):
    """Exception to raise when a tool call requires human-in-the-loop approval.

    See [tools docs](../deferred-tools.md#human-in-the-loop-tool-approval) for more information.

    Args:
        metadata: Optional dictionary of metadata to attach to the deferred tool call.
            This metadata will be available in `DeferredToolRequests.metadata` keyed by `tool_call_id`.
    """

    def __init__(self, metadata: dict[str, Any] | None = None):
        self.metadata = metadata
        super().__init__()

    def __reduce__(self) -> tuple[type, tuple[Any, ...]]:
        return self.__class__, (self.metadata,)


# Pickles refer to this stdlib function, so any release can load them. Typeshed doesn't declare it.
_newobj: Callable[..., BaseException] = getattr(copyreg, '__newobj__')


def _reduce_without_init(
    self: BaseException,
) -> tuple[Callable[..., BaseException], tuple[object, ...], object]:
    """Rebuild an exception without calling `__init__`, which needs the payload that `args` doesn't hold."""
    state = object.__getstate__(self)
    if isinstance(state, tuple):
        # With `__slots__`, the state is `(__dict__, slot values)`.
        attributes: dict[str, object] | None
        slots: dict[str, object]
        attributes, slots = state  # pyright: ignore[reportUnknownVariableType]
        state = {**(attributes or {}), **slots}
    return _newobj, (self.__class__, *self.args), state


class SkipModelRequest(Exception):
    """Exception to raise in before/wrap model request hooks to skip the model call.

    The provided response will be used instead of calling the model.

    Note: when raised in `before_model_request`, any message history modifications
    made by earlier capabilities in that hook will not be persisted to the agent's
    message history, since the request preparation is aborted.
    """

    response: ModelResponse

    def __init__(self, response: ModelResponse):
        self.response = response
        super().__init__()

    def __reduce__(self) -> str | tuple[Any, ...]:
        # A subclass with its own constructor is rebuilt by calling it, the `BaseException` default.
        if type(self).__init__ is not SkipModelRequest.__init__:
            return super().__reduce__()
        return _reduce_without_init(self)


class RetryModelRequest(Exception):
    """Exception to raise in model request hooks to attempt the request again.

    Raise from [`on_model_request_error`][pydantic_ai.capabilities.AbstractCapability.on_model_request_error]
    to retry after a failed attempt, from
    [`after_model_request`][pydantic_ai.capabilities.AbstractCapability.after_model_request] to reject
    a response the model did return, or from
    [`prepare_model_request`][pydantic_ai.capabilities.AbstractCapability.prepare_model_request] to send
    the attempt to another model before anything is sent. In each case the agent stays on the same
    request step: no retry prompt is added to the history, and the model never learns that an earlier
    attempt happened. That is what distinguishes it from [`ModelRetry`][pydantic_ai.exceptions.ModelRetry],
    which asks the model itself to try again. `before_model_request` and `wrap_model_request` run before
    any attempt, so raising it from them is a [`UserError`][pydantic_ai.exceptions.UserError].

    Pass `model` to attempt a different model, or omit it to attempt the same one again:

    ```python
    from pydantic_ai import ModelResponse, RetryModelRequest, RunContext
    from pydantic_ai.capabilities import AbstractCapability
    from pydantic_ai.exceptions import ModelOverloadedError
    from pydantic_ai.models import ModelRequestContext


    class RetryOnOverload(AbstractCapability[None]):
        async def on_model_request_error(
            self, ctx: RunContext[None], *, request_context: ModelRequestContext, error: Exception
        ) -> ModelResponse:
            if not isinstance(error, ModelOverloadedError):
                raise error
            if request_context.attempt == 1:
                raise RetryModelRequest()  # the same model again
            raise RetryModelRequest('anthropic:claude-fable-5-1')  # a different model
    ```

    Each attempt re-runs
    [`prepare_model_request`][pydantic_ai.capabilities.AbstractCapability.prepare_model_request] for
    the model that is about to serve it, so preparation a capability does there for that model is
    redone rather than inherited from the previous attempt, as are the model's own message preparation
    and token counting. An attempt at another model than the step's also resolves the instructions
    and model settings again, with that model as `ctx.model`.
    `before_model_request` and `wrap_model_request` are *not* re-run: they belong to the request as a
    whole, not to a single attempt.
    """

    model: Model | KnownModelName | str | None
    """The model to attempt next, or `None` to attempt the current one again."""

    def __init__(self, model: Model | KnownModelName | str | None = None):
        self.model = model
        super().__init__()


class SkipToolValidation(Exception):
    """Exception to raise in before/wrap tool validate hooks to skip validation.

    The provided args will be used as the validated arguments.
    """

    validated_args: dict[str, Any]

    def __init__(self, validated_args: dict[str, Any]):
        self.validated_args = validated_args
        super().__init__()

    def __reduce__(self) -> str | tuple[Any, ...]:
        # A subclass with its own constructor is rebuilt by calling it, the `BaseException` default.
        if type(self).__init__ is not SkipToolValidation.__init__:
            return super().__reduce__()
        return _reduce_without_init(self)


class SkipToolExecution(Exception):
    """Exception to raise in before/wrap tool execute hooks to skip execution.

    The provided result will be used as the tool result.
    """

    result: Any

    def __init__(self, result: Any):
        self.result = result
        super().__init__()

    def __reduce__(self) -> str | tuple[Any, ...]:
        # A subclass with its own constructor is rebuilt by calling it, the `BaseException` default.
        if type(self).__init__ is not SkipToolExecution.__init__:
            return super().__reduce__()
        return _reduce_without_init(self)


class UserError(RuntimeError):
    """Error caused by a usage mistake by the application developer — You!"""

    message: str
    """Description of the mistake."""

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


class _TokenCountingUnavailableError(UserError, NotImplementedError):  # pyright: ignore[reportUnusedClass]
    """Raised by a model's `count_tokens` when its provider serves no token counting.

    It is a `NotImplementedError`, as `Model.count_tokens` raises for a model that can't count, so a caller that
    falls back for such a model, like Pydantic AI Harness running a nested agent, falls back here too. A durable
    engine records it as a `UserError`.
    """


class UndrainedPendingMessagesError(UserError):
    """Error that used to be raised when an agent run ended with messages still queued via `enqueue`.

    A bare `async for node in agent_run` loop used to skip the node hooks, so `'when_idle'`
    messages and end-of-run redirects (which drain in `after_node_run`) were stranded. Bare
    iteration now advances through [`AgentRun.next()`][pydantic_ai.run.AgentRun.next] like every
    other way of driving a run, so pending messages always drain and this error is no longer
    raised. It is kept so existing `except` clauses keep working.
    """


class AgentRunError(RuntimeError):
    """Base class for errors occurring during an agent run."""

    message: str
    """The error message."""

    _pydantic_ai_conversation: Conversation | None = None

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)

    @property
    def conversation(self) -> Conversation | None:
        """The conversation of the run that raised this, with the messages it got to, so it can still be stored.

        It includes a partial response with `state='interrupted'`, and saving it to a
        [`ConversationStore`][pydantic_ai.conversation_store.ConversationStore] appends just what the run
        added. It's set once the error leaves the `run`, `iter` or `run_stream` call or `async with` block,
        so it's `None` when caught inside an `iter` or `run_stream` block, if the error didn't come out of
        an [`Agent`][pydantic_ai.agent.Agent] run, or if it came out of a realtime session. To get the
        conversation there, or for an exception raised by a tool's own code, use
        [`capture_run_conversation`][pydantic_ai.agent.capture_run_conversation].
        """
        return self._pydantic_ai_conversation

    def __str__(self) -> str:
        return self.message


_ATTACHED_ATTR_PREFIX = '_pydantic_ai_'
"""The prefix of the attributes Pydantic AI attaches to an exception it passes on."""

_RUN_CANCELLED_ATTR = '_pydantic_ai_run_cancelled'


class RunCancelled(AgentRunError):
    """Raised when the agent run was cancelled by the application itself.

    Raised by [`AgentRun.cancel()`][pydantic_ai.run.AgentRun.cancel] and
    [`RunContext.cancel()`][pydantic_ai.tools.RunContext.cancel], and as its subclass
    [`RunTimedOut`][pydantic_ai.exceptions.RunTimedOut] when a run's `timeout=` expires.
    This is a normal, catchable application-level outcome: the run stopped because your own code
    asked it to. External cancellation of the task running the agent (`asyncio.Task.cancel()`,
    a timeout scope, workflow cancellation under durable execution) is infrastructure-level and
    keeps propagating as `asyncio.CancelledError` instead — it is never translated into this
    exception, and when both race, the external cancellation wins.

    Everything the run completed before the cancellation took effect — including the partial
    response of an interrupted stream and the results of tool calls that finished — is preserved
    in [`all_messages()`][pydantic_ai.exceptions.RunCancelled.all_messages]: pass it as
    `message_history` to a new run (with a new user prompt or not) to resume the conversation; any
    tool calls that never produced a result are automatically closed out with synthesized
    `outcome='interrupted'` returns before the history is sent to a model.

    Cancellation is terminal: capability hooks (`wrap_run`, `wrap_node_run`, `on_run_error`) may
    observe it and clean up, but cannot recover a cancelled run into a successful result.
    """

    def __init__(
        self,
        message: str,
        *,
        messages: Sequence[ModelMessage] = (),
        new_message_index: int = 0,
        usage: RunUsage | None = None,
        metadata: dict[str, Any] | None = None,
        run_id: str | None = None,
        conversation_id: str | None = None,
    ):
        if usage is None:
            from .usage import RunUsage

            usage = RunUsage()
        self._messages = list(messages)
        self._new_message_index = new_message_index
        self._usage = usage
        self._metadata = metadata
        self._run_id = run_id
        self._conversation_id = conversation_id
        super().__init__(message)

    def __reduce__(self) -> tuple[type, tuple[str], dict[str, Any]]:
        return self.__class__, (self.message,), self.__dict__

    def _attach_to(self, exc: BaseException) -> None:
        setattr(exc, _RUN_CANCELLED_ATTR, self)

    @classmethod
    def from_cancellation(cls, exc: BaseException) -> RunCancelled | None:
        """Recover run state from a cancellation-related exception.

        External cancellation of a plain `agent.run()` keeps its standard asyncio semantics. Catch
        it with `except asyncio.CancelledError as exc`, then call
        `RunCancelled.from_cancellation(exc)` to access the partial run state attached by Pydantic
        AI. This also works with the `TimeoutError` raised by `asyncio.timeout()` or
        `asyncio.wait_for()`, whose exception chain contains the original `CancelledError`, and with
        the `KeyboardInterrupt` raised by pressing Ctrl-C during `agent.run_sync()` or
        `agent.run_stream_sync()`. An
        external `CancelledError` must keep propagating for timeouts and task groups to tear down
        correctly, so re-raise it after capturing the state rather than returning from the handler;
        only a first-party `RunCancelled` is yours to consume.

        Passing a `RunCancelled` directly returns the same instance, providing uniform handling for
        first-party and external cancellation paths.

        This method traverses `__context__` to find attached run state. Use
        `capture_run_messages()` as the fallback when only message history is needed.
        """
        pending = [exc]
        visited: set[int] = set()
        while pending:
            current = pending.pop()
            current_id = id(current)
            if current_id in visited:
                continue
            visited.add(current_id)

            if isinstance(current, cls):
                return current
            attached = getattr(current, _RUN_CANCELLED_ATTR, None)
            if isinstance(attached, cls):
                return attached

            if current.__cause__ is not None:
                pending.append(current.__cause__)
            if current.__context__ is not None:
                pending.append(current.__context__)
        return None

    def all_messages(self) -> list[ModelMessage]:
        """Return the complete resumable history of the cancelled run.

        This is a DETACHED snapshot of the run's message history at termination, ready to pass as
        `message_history` for a resumed run.

        Returns:
            List of messages.
        """
        return self._messages

    def all_messages_json(self) -> bytes:
        """Return all messages from [`all_messages`][pydantic_ai.exceptions.RunCancelled.all_messages] as JSON bytes.

        Returns:
            JSON bytes representing the messages.
        """
        from .messages import ModelMessagesTypeAdapter

        return ModelMessagesTypeAdapter.dump_json(self.all_messages())

    def new_messages(self) -> list[ModelMessage]:
        """Return the messages produced during the cancelled run.

        Messages provided via `message_history` and messages from older runs are excluded.

        Returns:
            List of new messages.
        """
        return self._messages[self._new_message_index :]

    def new_messages_json(self) -> bytes:
        """Return new messages from [`new_messages`][pydantic_ai.exceptions.RunCancelled.new_messages] as JSON bytes.

        Returns:
            JSON bytes representing the new messages.
        """
        from .messages import ModelMessagesTypeAdapter

        return ModelMessagesTypeAdapter.dump_json(self.new_messages())

    @property
    def response(self) -> ModelResponse:
        """Return the last response from the message history.

        Raises:
            ValueError: If the run was cancelled before receiving any model response.
        """
        from .messages import ModelResponse

        for message in reversed(self.all_messages()):
            if isinstance(message, ModelResponse):
                return message
        raise ValueError('No response found in the message history')

    @property
    def timestamp(self) -> datetime:
        """Return the timestamp of the last response.

        Raises:
            ValueError: If the run was cancelled before receiving any model response.
        """
        return self.response.timestamp

    @property
    def usage(self) -> RunUsage:
        """Return the usage of the cancelled run."""
        return self._usage

    @property
    def metadata(self) -> dict[str, Any] | None:
        """Metadata associated with this agent run, if configured."""
        return self._metadata

    @property
    def run_id(self) -> str | None:
        """The unique identifier for the agent run, or `None` if it was cancelled before starting."""
        return self._run_id

    @property
    def conversation_id(self) -> str | None:
        """The conversation identifier, or `None` if the run was cancelled before starting."""
        return self._conversation_id


class RunTimedOut(RunCancelled, TimeoutError):
    """Raised when an agent run doesn't finish before its deadline.

    The deadline comes from `timeout=` on the agent run methods, or is inherited from the run that
    started this one from inside a tool (see [`RunContext.deadline`][pydantic_ai.tools.RunContext.deadline]).
    The run is stopped exactly like [`RunCancelled`][pydantic_ai.exceptions.RunCancelled], whose
    subclass this is, so `except RunCancelled` sees every first-party stop and
    [`all_messages()`][pydantic_ai.exceptions.RunCancelled.all_messages] holds everything the run
    completed, ready to resume from. It is also a `TimeoutError`, like the error `asyncio.timeout()` raises.
    """


class SuspendedResponseExpired(AgentRunError):
    """Raised when resuming a suspended response whose server-side job is no longer available.

    Suspended/background jobs are only resumable within the provider's retention window (e.g. ~10
    minutes for OpenAI background mode). Resuming a persisted suspended response after that window
    raises this instead of an opaque provider HTTP error; start a new run from the preceding messages
    to retry from scratch.
    """


class UsageLimitExceeded(AgentRunError):
    """Error raised when a Model's usage exceeds the specified limits.

    The run's messages aren't attached to this error. To keep the work the run did before the limit
    and resume from it, wrap the run in [`capture_run_messages`][pydantic_ai.capture_run_messages]:
    see [Recovering a failed run's messages](../agent.md#recovering-a-failed-run).
    """

    _HINT = (
        'Consider raising the limit, or see the docs on usage limits '
        'for budget-aware patterns: https://pydantic.dev/docs/ai/core-concepts/agent/#usage-limits'
    )

    def __init__(self, message: str):
        # Idempotent so reconstruction via `UsageLimitExceeded(*args)` (e.g. unpickling) doesn't re-append the hint.
        if self._HINT not in message:
            message = f'{message.removesuffix(".")}. {self._HINT}'
        super().__init__(message)


class ConcurrencyLimitExceeded(AgentRunError):
    """Error raised when the concurrency queue depth exceeds max_queued."""


class UnexpectedModelBehavior(AgentRunError):
    """Error caused by unexpected Model behavior, e.g. an unexpected response code."""

    message: str
    """Description of the unexpected behavior."""
    body: str | None
    """The body of the response, if available."""

    def __init__(self, message: str, body: str | None = None):
        self.message = message
        if body is None:
            self.body: str | None = None
        else:
            try:
                self.body = json.dumps(json.loads(body), indent=2)
            except ValueError:
                self.body = body
        super().__init__(message)

    def __reduce__(self) -> tuple[Any, ...]:
        # Keeps the state Pydantic AI attaches on the error's way out, like the failed run's conversation.
        attached = {key: value for key, value in vars(self).items() if key.startswith(_ATTACHED_ATTR_PREFIX)}
        return self.__class__, (self.message, self.body), attached or None

    def __str__(self) -> str:
        if self.body:
            return f'{self.message}, body:\n{self.body}'
        else:
            return self.message


class ContentFilterError(UnexpectedModelBehavior):
    """Raised when a model provider triggers content filtering or refuses a request.

    During an agent run, the agent loop raises `ContentFilterError` when a response has `finish_reason='content_filter'`
    and no actionable output (no parts, empty text, or thinking-only). A `content_filter` response that still includes
    text is returned as output, unless [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] moves on from it or you
    add [`RaiseContentFilterError`][pydantic_ai.capabilities.RaiseContentFilterError].

    When raised by the agent loop or `RaiseContentFilterError`, `message` includes the finish or block reason and,
    when the provider sends one, its refusal text (`provider_details['refusal']`); `body` holds a one-element JSON
    list containing the serialized [`ModelResponse`][pydantic_ai.messages.ModelResponse] (loadable via
    [`ModelMessagesTypeAdapter`][pydantic_ai.messages.ModelMessagesTypeAdapter], including `provider_details` such as
    `refusal` and `refusal_category`). Image generation and decision models may also raise `ContentFilterError` with
    provider-specific `message` and `body`.

    Because the agent loop raises this only after the model request returns, fallback can't catch it as a normal
    exception. Instead, naming `ContentFilterError` in `fallback_on` makes fallback reject any `'content_filter'`
    response and try the next model; if every model refuses, the run raises
    [`FallbackExceptionGroup`][pydantic_ai.exceptions.FallbackExceptionGroup]. `ModelFallback` names it in its default
    `fallback_on`; [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] has to be given it. See
    [Falling back when a model refuses](../capabilities/model-fallback.md#refusals).
    """


class ToolRetriesExceeded(UnexpectedModelBehavior):
    """Raised when a tool call had to be retried more often than the tool's retry limit allows.

    The model kept calling a tool with arguments that failed validation, a tool that raised
    [`ModelRetry`][pydantic_ai.exceptions.ModelRetry], or a tool that doesn't exist, so the run ended
    without output. See [tool retries](../tools-advanced.md#tool-retries).
    """

    tool_name: str
    """The name of the tool whose retries ran out.

    When [`last_cause`][pydantic_ai.exceptions.ToolRetriesExceeded.last_cause] is `'unknown_tool'`, this is a name
    the model made up: it is text written by the model.
    """
    max_retries: int
    """The retry limit that was exceeded."""
    last_cause: ToolRetryCause
    """Why the last call had to be retried, as the `cause` of its [`RetryInfo`][pydantic_ai.messages.RetryInfo]:
    `'validation_error'`, `'model_retry'`, `'unknown_tool'` or `'unavailable_tool'`."""

    def __init__(self, message: str, tool_name: str, max_retries: int, last_cause: ToolRetryCause):
        self.tool_name = tool_name
        self.max_retries = max_retries
        self.last_cause = last_cause
        super().__init__(message)

    def __reduce__(self) -> tuple[Any, ...]:
        # The state attached to the error comes from the base class, so only the new fields are added.
        _, _, attached = super().__reduce__()
        return self.__class__, (self.message, self.tool_name, self.max_retries, self.last_cause), attached


class OutputRetriesExceeded(UnexpectedModelBehavior):
    """Raised when the model's output had to be retried more often than the output retry limit allows.

    The model responded, but never with output that passed validation: the output didn't match the
    [output type](../output.md), an output validator or output function raised
    [`ModelRetry`][pydantic_ai.exceptions.ModelRetry], or the response had no output at all.
    """

    tool_name: str | None
    """The name of the output tool whose retries ran out, or `None` when the output wasn't an output tool call.

    When [`last_cause`][pydantic_ai.exceptions.OutputRetriesExceeded.last_cause] is `'unknown_tool'`, this is a name
    the model made up: it is text written by the model.
    """
    max_retries: int
    """The retry limit that was exceeded: the output tool's own limit, or the agent's output retries otherwise."""
    last_cause: ToolRetryCause | RetryFeedbackCause
    """Why the last output had to be retried, as the `cause` of its [`RetryInfo`][pydantic_ai.messages.RetryInfo]:
    for example `'no_output'` when the response had no output, `'validation_error'` or `'model_retry'`."""

    def __init__(
        self, message: str, tool_name: str | None, max_retries: int, last_cause: ToolRetryCause | RetryFeedbackCause
    ):
        self.tool_name = tool_name
        self.max_retries = max_retries
        self.last_cause = last_cause
        super().__init__(message)

    def __reduce__(self) -> tuple[Any, ...]:
        # The state attached to the error comes from the base class, so only the new fields are added.
        _, _, attached = super().__reduce__()
        return self.__class__, (self.message, self.tool_name, self.max_retries, self.last_cause), attached


class ModelAPIError(AgentRunError):
    """Raised when a model provider API request fails.

    Adapters raise one of its category subclasses when the provider's error says what went wrong:
    [`ModelRateLimitError`][pydantic_ai.exceptions.ModelRateLimitError],
    [`ModelQuotaExceededError`][pydantic_ai.exceptions.ModelQuotaExceededError],
    [`ModelUnavailableError`][pydantic_ai.exceptions.ModelUnavailableError] (and its
    [`ModelOverloadedError`][pydantic_ai.exceptions.ModelOverloadedError]),
    [`ModelServerError`][pydantic_ai.exceptions.ModelServerError],
    [`ModelConnectionError`][pydantic_ai.exceptions.ModelConnectionError] (and its
    [`ModelTimeoutError`][pydantic_ai.exceptions.ModelTimeoutError]), or
    [`ModelRequestRejectedError`][pydantic_ai.exceptions.ModelRequestRejectedError] (and its
    [`ModelAuthenticationError`][pydantic_ai.exceptions.ModelAuthenticationError],
    [`ModelNotFoundError`][pydantic_ai.exceptions.ModelNotFoundError],
    [`ModelContextWindowExceededError`][pydantic_ai.exceptions.ModelContextWindowExceededError] and
    [`ModelSchemaTooComplexError`][pydantic_ai.exceptions.ModelSchemaTooComplexError]). When the error
    came with an HTTP status code, the raised exception is also a
    [`ModelHTTPError`][pydantic_ai.exceptions.ModelHTTPError]; see
    [`ModelHTTPError.for_category`][pydantic_ai.exceptions.ModelHTTPError.for_category].

    A request can be streamed without you asking for it, e.g. when the agent has an event stream handler, so an error
    the provider sends inside an already open stream is reported the same way as the same error before the stream
    opened: with the HTTP status the provider uses for it, where that is clear. Such errors have
    [`in_stream`][pydantic_ai.exceptions.ModelAPIError.in_stream] set.

    The provider SDK's own exception, if any, is available as `__cause__`.
    """

    model_name: str
    """The name of the model associated with the error."""

    body: object | None
    """The body of the provider's error response or error event, if available."""

    provider_error_code: str | None
    """The provider's machine-readable error code, if it sent one.

    For example `'rate_limit_exceeded'` or `'context_length_exceeded'` (OpenAI), `'ThrottlingException'` (Bedrock),
    `'RESOURCE_EXHAUSTED'` (Google, xAI), or `'3059'` (Mistral).
    """

    provider_error_type: str | None
    """The provider's error type, if it sent one separately from the code.

    For example `'overloaded_error'` or `'invalid_request_error'` (Anthropic, OpenAI).
    """

    in_stream: bool
    """Whether the provider reported the error inside a response stream that had already started successfully.

    Its [`status_code`][pydantic_ai.exceptions.ModelHTTPError.status_code], if any, is then the status the provider
    uses for the same error before a stream opens, rather than the stream's own, and its
    [`headers`][pydantic_ai.exceptions.ModelHTTPError.headers], if any, are the stream's.
    """

    retry_after: float | None
    """Seconds the provider asked you to wait before retrying, if it said.

    An HTTP error reads it from the `retry-after-ms` or `Retry-After` response header, or, for Google, from the
    `google.rpc.RetryInfo` in the error body when no such header carries it.
    """

    def __init__(
        self,
        model_name: str,
        message: str,
        *,
        body: object | None = None,
        provider_error_code: str | None = None,
        provider_error_type: str | None = None,
        retry_after: float | None = None,
        in_stream: bool = False,
    ):
        self.model_name = model_name
        self.body = body
        self.provider_error_code = provider_error_code
        self.provider_error_type = provider_error_type
        self.retry_after = retry_after
        self.in_stream = in_stream
        super().__init__(message)

    def __reduce__(self) -> tuple[Any, ...]:
        return self.__class__, (self.model_name, self.message), self.__getstate__()

    def __getstate__(self) -> dict[str, Any]:
        return {
            'body': self.body,
            'provider_error_code': self.provider_error_code,
            'provider_error_type': self.provider_error_type,
            'retry_after': self.retry_after,
            'in_stream': self.in_stream,
            # What Pydantic AI attached to the error on its way, like the attempts a `FallbackModel` made before it
            # or what a stream produced before it, so a durable engine that records the error by pickling it, like
            # DBOS, raises it on replay as it was raised.
            **{key: value for key, value in vars(self).items() if key.startswith(_ATTACHED_ATTR_PREFIX)},
        }


class ModelRateLimitError(ModelAPIError):
    """Raised when the provider refused the request because a rate limit was reached.

    For example an HTTP 429 with `rate_limit_exceeded`, Bedrock's `ThrottlingException`, or a gRPC
    `RESOURCE_EXHAUSTED`, whether it arrived as an HTTP status or inside a stream. Exhausted quota or billing that
    the provider says so explicitly is a [`ModelQuotaExceededError`][pydantic_ai.exceptions.ModelQuotaExceededError]
    instead, since waiting won't help.

    Check [`retry_after`][pydantic_ai.exceptions.ModelAPIError.retry_after] for how long the provider asked
    you to wait.
    """


class ModelQuotaExceededError(ModelAPIError):
    """Raised when the provider refused the request because the account's quota, credits, or billing is exhausted.

    Only raised when the provider says so explicitly, e.g. an HTTP 402, OpenAI's `insufficient_quota`,
    Anthropic's `billing_error` or a reached spend limit, Bedrock's `ServiceQuotaExceededException`, a Gemini API
    `RESOURCE_EXHAUSTED` that names a daily quota, or its `FAILED_PRECONDITION` asking to enable billing. Unlike a
    [`ModelRateLimitError`][pydantic_ai.exceptions.ModelRateLimitError], retrying after a wait won't help.
    """


class ModelUnavailableError(ModelAPIError):
    """Raised when the provider or model was temporarily unable to serve the request.

    For example an HTTP 503, Bedrock's `ServiceUnavailableException`, or a gRPC `UNAVAILABLE` sent by the provider,
    whether it arrived as an HTTP status or inside a stream. When the provider says the cause is load, it's the more
    specific [`ModelOverloadedError`][pydantic_ai.exceptions.ModelOverloadedError].
    """


class ModelOverloadedError(ModelUnavailableError):
    """Raised when the provider or model was temporarily unable to serve the request because it's overloaded.

    Only raised when the provider says so: an HTTP 529, Anthropic's `overloaded_error`, Hugging Face Text
    Generation Inference's `overloaded` error, or an unavailable error whose code or message says overloaded.
    A subclass of [`ModelUnavailableError`][pydantic_ai.exceptions.ModelUnavailableError].
    """


class ModelServerError(ModelAPIError):
    """Raised when the provider failed with a server error that isn't otherwise categorized.

    For example an HTTP 500, 502 or 504, or a gRPC `INTERNAL` or `DEADLINE_EXCEEDED` sent by the provider, whether
    it arrived as an HTTP status or inside a stream. An unavailable or overloaded provider is a
    [`ModelUnavailableError`][pydantic_ai.exceptions.ModelUnavailableError] instead.
    """


TransportPhase = Literal['pool', 'connect', 'write', 'read']
"""The stage of a request at which a transport failure happened; see
[`ModelConnectionError.phase`][pydantic_ai.exceptions.ModelConnectionError.phase]."""

RequestTimeoutSetting: TypeAlias = Literal['request_timeout', 'first_event_timeout']
"""The model setting whose timeout ran out; see
[`ModelRequestTimeout.setting`][pydantic_ai.exceptions.ModelRequestTimeout.setting]."""


class ModelConnectionError(ModelAPIError):
    """Raised when the request could not reach the provider, its response could not be read, or the provider timed it out.

    For example a refused connection, a reset connection, or a dropped stream. The transport library's exception
    is available as `__cause__`.
    """

    phase: TransportPhase | None
    """The stage of the request at which the transport failed, if known.

    - `'pool'`: waiting for a free connection in the local connection pool. The request was not sent.
    - `'connect'`: opening the connection to the provider. The request was not sent.
    - `'write'`: sending the request. It may have been partly or fully sent.
    - `'read'`: receiving the response, including a stream that broke off. The request was sent, so the provider
      may have acted on it.

    `None` when the transport error doesn't say, e.g. a connection closed at an unknown point, when retrieving
    credentials fails before the request is sent, and for a timeout the provider reports, which is not a transport
    error.
    """

    def __init__(
        self,
        model_name: str,
        message: str,
        *,
        phase: TransportPhase | None = None,
        body: object | None = None,
        provider_error_code: str | None = None,
        provider_error_type: str | None = None,
        retry_after: float | None = None,
        in_stream: bool = False,
    ):
        self.phase = phase
        super().__init__(
            model_name,
            message,
            body=body,
            provider_error_code=provider_error_code,
            provider_error_type=provider_error_type,
            retry_after=retry_after,
            in_stream=in_stream,
        )

    def __getstate__(self) -> dict[str, Any]:
        return {**super().__getstate__(), 'phase': self.phase}


class ModelTimeoutError(ModelConnectionError):
    """Raised when a single attempt at the request timed out, at the transport layer or at the provider.

    A transport timeout is the provider SDK's or HTTP client's own, controlled by
    [`ModelSettings['timeout']`][pydantic_ai.settings.ModelSettings.timeout], and applies to one attempt. A timeout
    the provider reports, like an HTTP 408 or Bedrock's `ModelTimeoutException`, is also a
    [`ModelHTTPError`][pydantic_ai.exceptions.ModelHTTPError], and its `phase` is `None`. A deadline over all attempts
    at a request is [`ModelSettings['request_timeout']`][pydantic_ai.settings.ModelSettings.request_timeout], which
    raises [`ModelRequestTimeout`][pydantic_ai.exceptions.ModelRequestTimeout] instead.
    """


class ModelRequestRejectedError(ModelAPIError):
    """Raised when the provider rejected the request itself, so sending it again unchanged won't succeed.

    For example an HTTP 400, 413 or 422, or a gRPC `INVALID_ARGUMENT`, when no more specific category applies.
    Its subclasses say why, where the provider does:
    [`ModelAuthenticationError`][pydantic_ai.exceptions.ModelAuthenticationError],
    [`ModelNotFoundError`][pydantic_ai.exceptions.ModelNotFoundError],
    [`ModelContextWindowExceededError`][pydantic_ai.exceptions.ModelContextWindowExceededError], and
    [`ModelSchemaTooComplexError`][pydantic_ai.exceptions.ModelSchemaTooComplexError].

    Exhausted credits are a [`ModelQuotaExceededError`][pydantic_ai.exceptions.ModelQuotaExceededError] instead, even
    when the provider sends them as a 400 like Anthropic does, since topping up the account fixes them.

    Another model or provider may still accept the request, so
    [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] falls back on it by default.
    """


class ModelContextWindowExceededError(ModelRequestRejectedError):
    """Raised when the provider rejected the request because the input exceeds the model's context window.

    Catch it to compact or truncate the message history and try again; see
    [Compaction](../capabilities/compaction.md). When a capability has a
    [`compact_history`][pydantic_ai.capabilities.AbstractCapability.compact_history] hook, an agent run first
    compacts a request the model rejected this way before any output, and sends it to the same model once more.
    An overflow reported as an HTTP 400 is also a
    [`ModelHTTPError`][pydantic_ai.exceptions.ModelHTTPError] with status 400, as before. A subclass of
    [`ModelRequestRejectedError`][pydantic_ai.exceptions.ModelRequestRejectedError].

    [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] falls back on it by default, since a later
    model may have a larger context window. See
    [Handling context window overflow](../models/overview.md#context-window-overflow) to change that.
    """


class ModelAuthenticationError(ModelRequestRejectedError):
    """Raised when the provider rejected the request's credentials, or doesn't allow them to make it.

    For example an HTTP 401 or 403, a gRPC `UNAUTHENTICATED` or `PERMISSION_DENIED`, or Bedrock's
    `AccessDeniedException`, `UnrecognizedClientException` or `ExpiredTokenException`. Check the API key or
    credentials, and that they have access to the model. A subclass of
    [`ModelRequestRejectedError`][pydantic_ai.exceptions.ModelRequestRejectedError].

    A 403 isn't always about credentials. OpenRouter also sends one for a guardrail block, without saying which it is,
    so that's a `ModelAuthenticationError` too, but input its moderation flagged is a plain
    `ModelRequestRejectedError`. Bedrock's `MPAgreementBeingCreated` 403, sent while the account's AWS Marketplace
    subscription to the model is being processed, is a
    [`ModelUnavailableError`][pydantic_ai.exceptions.ModelUnavailableError], since AWS says to retry it.
    """


class ModelNotFoundError(ModelRequestRejectedError):
    """Raised when the provider couldn't find the model, deployment or other resource the request names.

    For example an HTTP 404, a gRPC `NOT_FOUND`, Bedrock's `ResourceNotFoundException`, or OpenAI's
    `model_not_found`. When the provider says the model name is unknown,
    [`suggested_model_id`][pydantic_ai.exceptions.ModelHTTPError.suggested_model_id] may suggest a close known one.
    A 404 can also mean that the provider's base URL is wrong. A subclass of
    [`ModelRequestRejectedError`][pydantic_ai.exceptions.ModelRequestRejectedError].
    """


class ModelSchemaTooComplexError(ModelRequestRejectedError):
    """Raised when the provider rejected the request because it couldn't compile its strict schemas.

    For example Anthropic's 400 saying that the schema is too complex or that the compiled grammar is too large,
    which can arrive only after minutes of compiling, for strict tool schemas and a Native Output schema that are
    within the documented limits. Its [`hint`][pydantic_ai.exceptions.ModelHTTPError.hint] says how to simplify
    them. When the model chose Native Output for the request itself, because the output type didn't pick a mode, the
    run sends the request again in Tool Output instead of raising this, on the agent's model or one
    [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] moved the request to, but not on a model inside a
    [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel], which handles the error itself; see
    [Schema complexity limits](../models/anthropic.md#schema-complexity-limits). A subclass of
    [`ModelRequestRejectedError`][pydantic_ai.exceptions.ModelRequestRejectedError].

    It's not the [`UserError`][pydantic_ai.exceptions.UserError] Pydantic AI raises before sending a schema whose
    `$ref`s expand too far when inlined: this is the provider rejecting a request that was sent.
    """


ModelFeature: TypeAlias = Literal[
    'function_tools',
    'tool_output',
    'native_output',
    'text_output',
    'image_output',
    'tool_choice',
    'image_input',
    'audio_input',
    'video_input',
    'document_input',
    'uploaded_file_input',
]
"""A feature a request can ask of a model, which the model may not support; see
[`ModelFeatureUnsupportedError.feature`][pydantic_ai.exceptions.ModelFeatureUnsupportedError.feature].

- `'function_tools'`: [function tools](../tools.md).
- `'tool_output'`: [Tool Output](../output.md#tool-output).
- `'native_output'`: [Native Output](../output.md#native-output), which needs JSON schema output.
- `'text_output'`: plain text output.
- `'image_output'`: image output.
- `'tool_choice'`: a `tool_choice` setting that forces tool use.
- `'image_input'`: [`ImageUrl`][pydantic_ai.messages.ImageUrl] or image [`BinaryContent`][pydantic_ai.messages.BinaryContent] in a user prompt or tool return.
- `'audio_input'`: [`AudioUrl`][pydantic_ai.messages.AudioUrl] or audio [`BinaryContent`][pydantic_ai.messages.BinaryContent] in a user prompt or tool return.
- `'video_input'`: [`VideoUrl`][pydantic_ai.messages.VideoUrl] or video [`BinaryContent`][pydantic_ai.messages.BinaryContent] in a user prompt or tool return.
- `'document_input'`: [`DocumentUrl`][pydantic_ai.messages.DocumentUrl] or document [`BinaryContent`][pydantic_ai.messages.BinaryContent] in a user prompt or tool return.
- `'uploaded_file_input'`: an [`UploadedFile`][pydantic_ai.messages.UploadedFile], a file the provider holds by ID, that the API can't take.
"""


class ModelFeatureUnsupportedError(ModelRequestRejectedError, UserError):
    """Raised when a request asks for something this model can't do, but another model might.

    Pydantic AI usually raises it before sending the request, when the model's profile or class says it doesn't
    support the [`feature`][pydantic_ai.exceptions.ModelFeatureUnsupportedError.feature] the request asks for, like
    Native Output on a model without JSON schema output, so the request is never sent. A model class can also raise
    it for an API's rejection of a feature, like `OpenAIChatModel` for a 400 that rejects a forced `tool_choice`: that
    error is also a [`ModelHTTPError`][pydantic_ai.exceptions.ModelHTTPError], with the status and body. As a
    [`ModelRequestRejectedError`][pydantic_ai.exceptions.ModelRequestRejectedError],
    [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] and
    [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] fall back on it by default, to a model that may
    support the feature. It's also a [`UserError`][pydantic_ai.exceptions.UserError], as it was before it had a
    class of its own, so an existing `except UserError` keeps catching it.

    A request no model could serve, like one with an invalid setting, raises a plain `UserError` instead.
    """

    feature: ModelFeature | str
    """The feature the request asks for that this model, or its API, doesn't support.

    One of the [`ModelFeature`][pydantic_ai.exceptions.ModelFeature] values, or one specific to a model class.
    """

    def __init__(self, model_name: str, feature: ModelFeature | str, message: str):
        self.feature = feature
        super().__init__(model_name, message)

    def __reduce__(self) -> tuple[Any, ...]:
        return self.__class__, (self.model_name, self.feature, self.message), self.__getstate__()


class ModelRequestTimeout(ModelAPIError):
    """Raised when a model request didn't finish within its [`ModelSettings['request_timeout']`][pydantic_ai.settings.ModelSettings.request_timeout], or a streamed one produced no output within its [`ModelSettings['first_event_timeout']`][pydantic_ai.settings.ModelSettings.first_event_timeout].

    The deadlines are enforced by Pydantic AI around one request to one model, so they cover every attempt the
    provider SDK and HTTP transport make, and `request_timeout`'s covers reading a streamed response through its last
    chunk. [`setting`][pydantic_ai.exceptions.ModelRequestTimeout.setting] says which one ran out. Under a
    [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel], each model gets deadlines of its own, and its
    default `fallback_on` falls back on this error.
    """

    timeout: float
    """The timeout that ran out, in seconds."""

    setting: RequestTimeoutSetting
    """The model setting whose timeout ran out."""

    def __init__(
        self,
        model_name: str,
        timeout: float,
        *,
        setting: RequestTimeoutSetting = 'request_timeout',
    ):
        self.timeout = timeout
        self.setting = setting
        super().__init__(model_name, _request_timeout_message(model_name, timeout, setting))

    def __reduce__(self) -> tuple[Any, ...]:
        return self.__class__, (self.model_name, self.timeout), self.__getstate__()

    def __getstate__(self) -> dict[str, Any]:
        return {**super().__getstate__(), 'setting': self.setting}

    def __setstate__(self, state: dict[str, Any]) -> None:  # pyright: ignore[reportIncompatibleMethodOverride]
        super().__setstate__(state)
        self.setting = state.get('setting', 'request_timeout')
        self.message = _request_timeout_message(self.model_name, self.timeout, self.setting)
        self.args = (self.message,)


class _ModelResponseError(ModelAPIError, UnexpectedModelBehavior):
    """A response the model layer couldn't use, which is a model error and, until v3, an `UnexpectedModelBehavior`."""

    # TODO(v3): drop the `UnexpectedModelBehavior` base, which only keeps existing `except` clauses working, and raise
    # these from the sites that raise a plain `ModelAPIError` for the same kind of response (`check_json_response`,
    # `map_decode_errors`, OpenRouter's `null` `choices`). Until then, the base would make those non-retryable on
    # Temporal and change which `except` clause catches them.

    body: object | None
    """The response the provider sent, if available, as the SDK built it (which may fill in fields it left out)."""

    def __init__(self, model_name: str, message: str, *, body: object | None = None):
        super().__init__(model_name, message, body=body)
        # `ModelAPIError.__init__` reaches `UnexpectedModelBehavior.__init__` on its way to `AgentRunError`, which
        # resets `body` as it isn't passed along. It's the `ModelAPIError` field, which takes any body, not just a
        # string.
        self.body = body  # pyright: ignore[reportIncompatibleVariableOverride]

    def __str__(self) -> str:
        # Like every other `ModelAPIError`, not `UnexpectedModelBehavior`, which appends the body: a response body can
        # hold the whole completion, which doesn't belong in logs or error messages. It stays on `body`, so, like an
        # HTTP error's body, it still crosses a Temporal activity boundary in the `ApplicationError`'s details.
        return self.message


class ModelEmptyResponseError(_ModelResponseError):
    """Raised when the provider answered a request successfully but sent no response in it.

    For example a stream that ended before its first event, or a completion whose `choices` are empty. It's often a
    transient glitch on the provider's side, so sending the request again, or to another model, may well succeed.

    A [`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError], so
    [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] and
    [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] fall back on it by default. These responses used to
    raise a plain [`UnexpectedModelBehavior`][pydantic_ai.exceptions.UnexpectedModelBehavior], which this class still
    subclasses so `except UnexpectedModelBehavior` keeps catching it.

    Some adapters still raise a plain `ModelAPIError` for the same kind of response, so to handle all of them, catch
    `ModelAPIError`.

    Named in the `fallback_on` of [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] or
    [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel], or the `retry_on` of
    [`RetryOnModelErrors`][pydantic_ai.capabilities.RetryOnModelErrors], it also stands for a response the provider
    ended with `finish_reason='error'` and nothing the agent can act on, which isn't raised as an error; see
    [empty error responses](../capabilities/model-fallback.md#empty-error-responses). `ModelFallback` and
    `RetryOnModelErrors` name it by default.
    """


class ModelInvalidResponseError(_ModelResponseError):
    """Raised when the provider answered a request successfully but its response couldn't be used.

    For example a completion that doesn't match the API's schema, or a response the API doesn't allow, like an MCP
    sampling result that's not from the assistant. Unlike a
    [`ModelEmptyResponseError`][pydantic_ai.exceptions.ModelEmptyResponseError], sending the same request again
    often gets the same response, but another model or provider may answer it.

    A [`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError], so
    [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] and
    [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] fall back on it by default. These responses used to
    raise a plain [`UnexpectedModelBehavior`][pydantic_ai.exceptions.UnexpectedModelBehavior], which this class still
    subclasses so `except UnexpectedModelBehavior` keeps catching it.

    Some adapters still raise a plain `ModelAPIError` for the same kind of response, so to handle all of them, catch
    `ModelAPIError`.
    """


def _request_timeout_message(model_name: str, timeout: float, setting: RequestTimeoutSetting) -> str:
    message = f'Request to model {model_name!r} timed out after {timeout:g} seconds'
    if setting == 'first_event_timeout':
        message += ' without producing any output'
    return message


class ModelHTTPError(ModelAPIError):
    """Raised when a model provider response has a status code of 4xx or 5xx.

    An HTTP error that also belongs to an error category is an instance of that category too, e.g.
    `except ModelRateLimitError` catches a 429 and `except ModelHTTPError` still does.

    Errors that didn't come with an HTTP status of their own get the status the provider uses for the same error
    where that is clear, so they are handled the same way: xAI maps gRPC status codes (e.g. `RESOURCE_EXHAUSTED`
    to 429), OpenRouter uses the `code` of an error inside a 200 response, and an error inside an open stream gets
    the status of the same error before the stream opened, with
    [`in_stream`][pydantic_ai.exceptions.ModelAPIError.in_stream] set.
    """

    status_code: int
    """The HTTP status code returned by the API."""

    headers: dict[str, str] | None
    """Response headers from the provider, with keys lowercased for consistent access.

    For example, use `exc.headers.get('retry-after')` to read the `Retry-After` header
    regardless of provider casing.  `None` when the provider does not supply headers
    (e.g. gRPC-based providers or synthesised errors).
    """

    suggested_model_id: str | None
    """A close known model identifier suggested from a provider-confirmed model-name error."""

    hint: str | None
    """Guidance on resolving the error, appended to the exception message.

    For example, the account setting a provider requires.
    """

    def __init__(
        self,
        status_code: int,
        model_name: str,
        body: object | None = None,
        *,
        headers: Mapping[str, str] | None = None,
        suggested_model_id: str | None = None,
        hint: str | None = None,
        provider_error_code: str | None = None,
        provider_error_type: str | None = None,
        retry_after: float | None = None,
        in_stream: bool = False,
    ):
        self.status_code = status_code
        self.headers = {k.lower(): v for k, v in headers.items()} if headers is not None else None
        self.suggested_model_id = suggested_model_id
        self.hint = hint
        message = f'status_code: {status_code}, model_name: {model_name}, body: {body}'
        if suggested_model_id is not None:
            message += f'. Did you mean {suggested_model_id!r}?'
        if hint is not None:
            message += f'. {hint}'
        super().__init__(
            model_name=model_name,
            message=message,
            body=body,
            provider_error_code=provider_error_code,
            provider_error_type=provider_error_type,
            retry_after=retry_after if retry_after is not None else _parse_retry_after(self.headers),
            in_stream=in_stream,
        )

    def __reduce__(self) -> tuple[Any, ...]:
        return self.__class__, (self.status_code, self.model_name, self.body), self.__getstate__()

    def __getstate__(self) -> dict[str, Any]:
        return {
            **super().__getstate__(),
            'headers': self.headers,
            'suggested_model_id': self.suggested_model_id,
            'hint': self.hint,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:  # pyright: ignore[reportIncompatibleMethodOverride]
        super().__setstate__(state)
        self.headers = state.get('headers')
        self.suggested_model_id = state.get('suggested_model_id')
        if 'retry_after' not in state:
            # Pickled before `retry_after` was stored, so `__init__` saw no headers to read it from.
            self.retry_after = _parse_retry_after(self.headers)
        self.hint = state.get('hint')
        if self.suggested_model_id is not None:
            self.message += f'. Did you mean {self.suggested_model_id!r}?'
        if self.hint is not None:
            self.message += f'. {self.hint}'
        if self.suggested_model_id is not None or self.hint is not None:
            self.args = (self.message,)

    @staticmethod
    def for_category(
        category: type[
            ModelRateLimitError
            | ModelQuotaExceededError
            | ModelUnavailableError
            | ModelServerError
            | ModelTimeoutError
            | ModelRequestRejectedError
        ]
        | None,
        *,
        status_code: int,
        model_name: str,
        body: object | None = None,
        headers: Mapping[str, str] | None = None,
        suggested_model_id: str | None = None,
        hint: str | None = None,
        provider_error_code: str | None = None,
        provider_error_type: str | None = None,
        retry_after: float | None = None,
        in_stream: bool = False,
    ) -> ModelHTTPError:
        """Create a `ModelHTTPError` that is also an instance of the error `category`, as Pydantic AI's models raise.

        Use it in a [custom model](../models/overview.md#custom-models) or a test to raise an HTTP error that
        both `except ModelHTTPError` and `except` the category catch:

        ```python {title="for_category.py"}
        from pydantic_ai import ModelHTTPError, ModelRateLimitError

        error = ModelHTTPError.for_category(ModelRateLimitError, status_code=429, model_name='my-model')
        print(isinstance(error, ModelHTTPError), isinstance(error, ModelRateLimitError))
        #> True True
        ```

        Args:
            category: The error category, or `None` for a plain `ModelHTTPError`. One of
                [`ModelRateLimitError`][pydantic_ai.exceptions.ModelRateLimitError],
                [`ModelQuotaExceededError`][pydantic_ai.exceptions.ModelQuotaExceededError],
                [`ModelUnavailableError`][pydantic_ai.exceptions.ModelUnavailableError],
                [`ModelOverloadedError`][pydantic_ai.exceptions.ModelOverloadedError],
                [`ModelServerError`][pydantic_ai.exceptions.ModelServerError],
                [`ModelTimeoutError`][pydantic_ai.exceptions.ModelTimeoutError],
                [`ModelContextWindowExceededError`][pydantic_ai.exceptions.ModelContextWindowExceededError],
                [`ModelRequestRejectedError`][pydantic_ai.exceptions.ModelRequestRejectedError],
                [`ModelAuthenticationError`][pydantic_ai.exceptions.ModelAuthenticationError],
                [`ModelNotFoundError`][pydantic_ai.exceptions.ModelNotFoundError], or
                [`ModelSchemaTooComplexError`][pydantic_ai.exceptions.ModelSchemaTooComplexError].
            status_code: The HTTP status code.
            model_name: The name of the model.
            body: The body of the error response.
            headers: The response headers.
            suggested_model_id: A close known model identifier, for a model-name error.
            hint: Guidance on resolving the error, appended to the message.
            provider_error_code: The provider's machine-readable error code.
            provider_error_type: The provider's error type.
            retry_after: Seconds the provider asked to wait; read from `headers` when not given.
            in_stream: Whether the provider reported the error inside an already open stream.
        """
        if category is None:
            error_class = ModelHTTPError
        elif (error_class := _HTTP_CATEGORY_CLASSES.get(category)) is None:
            raise TypeError(f'{category.__name__} is not an error category an HTTP error can belong to.')
        return error_class(
            status_code,
            model_name,
            body,
            headers=headers,
            suggested_model_id=suggested_model_id,
            hint=hint,
            provider_error_code=provider_error_code,
            provider_error_type=provider_error_type,
            retry_after=retry_after,
            in_stream=in_stream,
        )

    @property
    def provider_retry_hint(self) -> bool | None:
        """Whether the provider said retrying the request may succeed, from its `x-should-retry` response header.

        `None` when the header is absent or isn't `true` or `false`. OpenAI and Anthropic send it, and their SDKs
        follow it when they retry.
        """
        if self.headers is None:
            return None
        return {'true': True, 'false': False}.get(self.headers.get('x-should-retry', '').strip().lower())


class _CategorizedHTTPError(ModelHTTPError):
    """The base of the classes `ModelHTTPError.for_category` raises, each also a subclass of one error category.

    They're private: catch `ModelHTTPError` or the category. Each takes its category's name, so the error reads as
    the category in tracebacks, `repr()`, OpenTelemetry spans and `ModelRequestAttempt.error`.
    """

    category: ClassVar[type[ModelAPIError]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls.category = next(base for base in cls.__bases__ if base is not _CategorizedHTTPError)
        cls.__name__ = cls.category.__name__
        cls.__qualname__ = cls.category.__qualname__

    def __reduce__(self) -> tuple[Any, ...]:
        # Pickle finds a class by its name, which is the category's, so rebuild the error from its category.
        return (
            _categorized_http_error,
            (self.category, self.status_code, self.model_name, self.body),
            self.__getstate__(),
        )


def _categorized_http_error(
    category: type[ModelAPIError], status_code: int, model_name: str, body: object | None
) -> ModelHTTPError:
    """Rebuild a pickled `_CategorizedHTTPError`; its state is restored afterwards."""
    return _HTTP_CATEGORY_CLASSES[category](status_code, model_name, body)


# Only the model adapters raise it, so nothing in this module reads it.
class _FeatureUnsupportedNotImplementedError(  # pyright: ignore[reportUnusedClass]
    ModelFeatureUnsupportedError, NotImplementedError
):
    """A `ModelFeatureUnsupportedError` that's also a `NotImplementedError`, for sites that raised one before."""


class _HTTPModelRateLimitError(_CategorizedHTTPError, ModelRateLimitError):
    pass


class _HTTPModelQuotaExceededError(_CategorizedHTTPError, ModelQuotaExceededError):
    pass


class _HTTPModelUnavailableError(_CategorizedHTTPError, ModelUnavailableError):
    pass


class _HTTPModelOverloadedError(_CategorizedHTTPError, ModelOverloadedError):
    pass


class _HTTPModelServerError(_CategorizedHTTPError, ModelServerError):
    pass


class _HTTPModelTimeoutError(_CategorizedHTTPError, ModelTimeoutError):
    pass


class _HTTPModelContextWindowExceededError(_CategorizedHTTPError, ModelContextWindowExceededError):
    pass


class _HTTPModelRequestRejectedError(_CategorizedHTTPError, ModelRequestRejectedError):
    pass


class _HTTPModelAuthenticationError(_CategorizedHTTPError, ModelAuthenticationError):
    pass


class _HTTPModelNotFoundError(_CategorizedHTTPError, ModelNotFoundError):
    pass


class _HTTPModelSchemaTooComplexError(_CategorizedHTTPError, ModelSchemaTooComplexError):
    pass


class _HTTPModelFeatureUnsupportedError(ModelFeatureUnsupportedError, _CategorizedHTTPError):
    """An API's rejection of a feature the request asked for, like the forced `tool_choice` `OpenAIChatModel` classifies.

    It isn't one of `ModelHTTPError.for_category`'s categories, as that has no `feature` to give it: it's built
    directly. `feature` defaults to `'tool_choice'`, the one rejection classified this way, so a durable engine that
    rebuilds the error from its status, model and body, then restores its state, gets the feature it recorded.
    """

    def __init__(
        self,
        status_code: int,
        model_name: str,
        body: object | None = None,
        *,
        feature: ModelFeature | str = 'tool_choice',
        headers: Mapping[str, str] | None = None,
        suggested_model_id: str | None = None,
        hint: str | None = None,
        provider_error_code: str | None = None,
        provider_error_type: str | None = None,
        retry_after: float | None = None,
        in_stream: bool = False,
    ):
        # `ModelFeatureUnsupportedError` comes first so the MRO reads as the category, but its `__init__` takes no
        # status, so `ModelHTTPError`'s runs directly.
        self.feature = feature
        ModelHTTPError.__init__(
            self,
            status_code,
            model_name,
            body,
            headers=headers,
            suggested_model_id=suggested_model_id,
            hint=hint,
            provider_error_code=provider_error_code,
            provider_error_type=provider_error_type,
            retry_after=retry_after,
            in_stream=in_stream,
        )

    def __reduce__(self) -> tuple[Any, ...]:
        # Pickle finds a class by its name, which is the category's, so rebuild the error with its feature.
        return (
            _http_feature_unsupported_error,
            (self.feature, self.status_code, self.model_name, self.body),
            self.__getstate__(),
        )


def _http_feature_unsupported_error(
    feature: ModelFeature | str, status_code: int, model_name: str, body: object | None
) -> ModelHTTPError:
    """Rebuild a pickled `_HTTPModelFeatureUnsupportedError`; its state is restored afterwards."""
    return _HTTPModelFeatureUnsupportedError(status_code, model_name, body, feature=feature)


_HTTP_CATEGORY_CLASSES: dict[type[ModelAPIError], type[_CategorizedHTTPError]] = {
    ModelRateLimitError: _HTTPModelRateLimitError,
    ModelQuotaExceededError: _HTTPModelQuotaExceededError,
    ModelUnavailableError: _HTTPModelUnavailableError,
    ModelOverloadedError: _HTTPModelOverloadedError,
    ModelServerError: _HTTPModelServerError,
    ModelTimeoutError: _HTTPModelTimeoutError,
    ModelContextWindowExceededError: _HTTPModelContextWindowExceededError,
    ModelRequestRejectedError: _HTTPModelRequestRejectedError,
    ModelAuthenticationError: _HTTPModelAuthenticationError,
    ModelNotFoundError: _HTTPModelNotFoundError,
    ModelSchemaTooComplexError: _HTTPModelSchemaTooComplexError,
}


def _parse_retry_after_ms(headers: Mapping[str, str]) -> float | None:
    """Seconds to wait before retrying, from the `retry-after-ms` header (keys lowercased), as OpenAI and Anthropic send it."""
    if (raw_ms := headers.get('retry-after-ms')) is None:
        return None
    try:
        milliseconds = float(raw_ms)
    except ValueError:
        return None
    if 0 <= milliseconds < float('inf'):
        return milliseconds / 1000
    return None


def _parse_retry_after(headers: Mapping[str, str] | None) -> float | None:
    """Seconds to wait before retrying, from the `retry-after-ms` or `Retry-After` header (keys lowercased).

    `retry-after-ms` is a number of milliseconds, as OpenAI and Anthropic send it. `Retry-After` is interpreted first
    as an integer number of seconds, then as an [HTTP-date](https://httpwg.org/specs/rfc9110.html#http.date).
    """
    if headers is None:
        return None
    if (seconds_from_ms := _parse_retry_after_ms(headers)) is not None:
        return seconds_from_ms
    raw = headers.get('retry-after')
    if raw is None:
        return None
    try:
        seconds = int(raw)
        if seconds < 0:
            return None
        return float(seconds)
    except (ValueError, OverflowError):
        pass
    try:
        retry_time = parsedate_to_datetime(raw)
        assert isinstance(retry_time, datetime)
        # asctime-date format (RFC 9110 §5.6.7) carries no timezone; treat as UTC.
        if retry_time.tzinfo is None:
            retry_time = retry_time.replace(tzinfo=UTC)
        wait = (retry_time - datetime.now(UTC)).total_seconds()
        return max(0.0, wait)
    except (ValueError, TypeError, AssertionError, OverflowError):
        return None


class FallbackExceptionGroup(ExceptionGroup[Any]):
    """A group of exceptions that can be raised when all fallback models fail."""

    attempts: Sequence[ModelRequestAttempt] = ()
    """Every attempt the [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] or the
    [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] capability made, in order.

    Unlike the grouped exceptions, this includes the usage of any response that was rejected by a
    `fallback_on` response handler, which the agent also adds to the run's
    [`RunUsage`][pydantic_ai.usage.RunUsage]. Only set on a group a `FallbackModel` or the agent raised
    itself: it doesn't survive a durable execution boundary, such as a `FallbackModel`'s group leaving a
    Temporal activity.
    """


class ToolRetryError(Exception):
    """Exception used to signal a retry message should be returned to the LLM.

    `tool_retry` is whichever part the retry travels as: a `ToolReturnPart` with `outcome='retried'`
    when it answers a tool call, a `RetryFeedbackPart` when it doesn't. A deprecated
    [`RetryPromptPart`][pydantic_ai.messages.RetryPromptPart] passed in is translated into the one it
    always meant.
    """

    tool_retry: RetryFeedbackPart | ToolReturnPart

    def __init__(
        self,
        tool_retry: RetryFeedbackPart | ToolReturnPart | RetryPromptPart,  # pyright: ignore[reportDeprecated]
    ):
        from .messages import (
            RetryPromptPart,  # pyright: ignore[reportDeprecated]  # TODO(v3): remove RetryPromptPart
            ToolReturnPart,
            _translate_legacy_retry_part,  # pyright: ignore[reportPrivateUsage]
        )

        # TODO(v3): remove `RetryPromptPart`
        if isinstance(tool_retry, RetryPromptPart):  # pyright: ignore[reportDeprecated]
            tool_retry = _translate_legacy_retry_part(tool_retry)
        self.tool_retry = tool_retry
        tool_name = tool_retry.tool_name if isinstance(tool_retry, ToolReturnPart) else None
        content = tool_retry.content
        if isinstance(content, list):
            # Validation errors read the way pydantic's own `ValidationError` text does, naming the tool
            # they're for: this is the `__cause__` of an "exceeded max retries" traceback, not the wire.
            # A list here is always error details: a retried tool return is only ever built with them.
            message = self._format_error_details(cast('list[pydantic_core.ErrorDetails]', content), tool_name)
        elif isinstance(tool_retry, ToolReturnPart):
            # Rendered the way `ToolFailedError` below renders its own part: the content without the
            # `{"error": ...}` wrapper a provider with no native error channel adds.
            message = tool_retry.model_response_str(wrap_if_error=False)
        else:
            message = content
        super().__init__(message)

    def __reduce__(self) -> tuple[type, tuple[Any, ...]]:
        return self.__class__, (self.tool_retry,)

    @staticmethod
    def _format_error_details(errors: list[pydantic_core.ErrorDetails], tool_name: str | None) -> str:
        """Format ErrorDetails as a human-readable message.

        We format manually rather than using ValidationError.from_exception_data because
        some error types (value_error, assertion_error, etc.) require an 'error' key in ctx,
        but when ErrorDetails are serialized, exception objects are stripped from ctx.
        The 'msg' field already contains the human-readable message, so we use that directly.
        A retried tool return carries each distinct `input` once, so a later error may have none.
        """
        error_count = len(errors)
        lines = [
            f'{error_count} validation error{"" if error_count == 1 else "s"}{f" for {tool_name!r}" if tool_name else ""}'
        ]
        for e in errors:
            loc = '.'.join(str(x) for x in e['loc']) if e['loc'] else '__root__'
            lines.append(loc)
            input_value = f', input_value={e["input"]!r}' if 'input' in e else ''
            lines.append(f'  {e["msg"]} [type={e["type"]}{input_value}]')
        return '\n'.join(lines)


class ToolFailedError(Exception):
    """Exception used to signal a failed `ToolReturnPart` should be returned to the LLM."""

    def __init__(self, tool_failed: ToolReturnPart):
        self.tool_failed = tool_failed
        # `content` may be non-`str` (a structured object or multimodal sequence), so stringify it
        # without the model-facing error wrapper in the human-readable exception message.
        super().__init__(tool_failed.model_response_str(wrap_if_error=False))

    def __reduce__(self) -> tuple[type, tuple[Any, ...]]:
        return self.__class__, (self.tool_failed,)


class OutputTokenLimitExceeded(UnexpectedModelBehavior):
    """Raised when a response reached the output token limit before the model finished its output.

    The limit is the [`max_tokens`][pydantic_ai.settings.ModelSettings.max_tokens] model setting, or the model's
    own limit, and the response's [`finish_reason`][pydantic_ai.messages.ModelResponse.finish_reason] is `'length'`.
    The agent raises it when the response has no output it can use, as re-prompting the model with the same limit
    would run into it again, including when [`NativeOutput`][pydantic_ai.output.NativeOutput] or
    [`PromptedOutput`][pydantic_ai.output.PromptedOutput] text was cut off into JSON that doesn't parse.
    Plain text output that was cut off is the run's output instead.

    Naming it in [`ModelFallback`][pydantic_ai.capabilities.ModelFallback]'s or
    [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel]'s `fallback_on`, as `ModelFallback` does by default,
    also rejects any response with `finish_reason='length'`, so the next model is tried.
    """


class IncompleteToolCall(OutputTokenLimitExceeded):
    """Error raised when a model stops due to token limit while emitting a tool call."""


class MessageHistoryMutatedWarning(Warning):
    """Warning raised when in-place mutation of the message history is detected at the end of a run.

    Mutating messages that are already part of the run's history in place (e.g.
    `ctx.messages[0].parts[0].content = '...'` from a tool) is not supported: the per-request
    `gen_ai.input.messages` span attribute caches each message's serialized form, so spans recorded
    after the mutation may not match the messages actually sent to the model. The run-level
    `pydantic_ai.all_messages` attribute is always serialized fresh and does reflect the mutation.
    To transform history mid-run, build new message or part objects instead — e.g. with
    `dataclasses.replace`, passing the message a new `parts` list (replacing a message in the
    history and reassigning its `parts` list are both safe) — for instance in a history processor
    ([`ProcessHistory`][pydantic_ai.capabilities.ProcessHistory]).

    The warning is best-effort: it's raised when a mutation is detected at the end of a successful
    run, which covers messages still present in the final history. Errored runs aren't checked —
    with warnings configured as errors, the warning would displace the run's own exception. Its
    absence does not guarantee that no stale span was recorded.
    """


class UnsupportedSettingWarning(UserWarning):
    """Warning emitted when a model ignores a [`ModelSettings`][pydantic_ai.settings.ModelSettings] field that a request relies on.

    Most settings a model doesn't support, like `temperature` or `seed`, are tuning knobs that are silently
    ignored, so the same settings work across models. This warning covers the ones whose absence changes what
    the request guarantees: `timeout`, `max_retries`, `stop_sequences`, `parallel_tool_calls=False` (when the
    request has function tools), `extra_headers` and `extra_body`. Each field's `Supported by:` list names the
    models that honor it. An OpenAI Responses model also emits it when
    [`openai_transport='websocket'`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_transport] asks
    for a WebSocket it can't open, such as on an unsupported setup or after a failed connection, and sends the
    request over HTTP.

    It's emitted wherever the setting comes from: the run, the agent, a capability or the model's own `settings`. The
    `stop_sequences` of an MCP server's sampling request don't warn, since the server chose them, not you.
    Named in the `fallback_on` of [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] or
    [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel], it's raised instead, as the attempt's error, so the
    request moves on to the next model rather than being sent without the setting.
    To turn it into an error, use a warnings filter:

    ```python {test="skip"}
    import warnings

    from pydantic_ai import UnsupportedSettingWarning

    warnings.filterwarnings('error', category=UnsupportedSettingWarning)
    ```
    """


class DeprecatedModelWarning(UserWarning):
    """Warning emitted when a request targets a model that its provider has deprecated or retired.

    It's emitted each time a model prepares a request it sends, streamed or not, for a model whose profile has a
    [`deprecation`][pydantic_ai.profiles.ModelProfile.deprecation]. The message names the model, its retirement
    date, the model the provider routes its requests to from then, if any, and the replacement the provider
    recommends, and links the provider's announcement. Creating the model doesn't warn. Python's warning filters
    decide how often it's shown.

    The profile is set for models on the Anthropic and OpenAI APIs and, for some Google models, on the Gemini API and
    Google Cloud, each with that API's dates, including through the Pydantic AI Gateway. It isn't set where another
    platform, such as Amazon Bedrock, Google Cloud's Vertex AI for Claude models or Azure, serves the same model on a
    schedule of its own. See [Deprecated models](../models/overview.md#deprecated-models).

    To turn it into an error, use a warnings filter:

    ```python {test="skip"}
    import warnings

    from pydantic_ai import DeprecatedModelWarning

    warnings.filterwarnings('error', category=DeprecatedModelWarning)
    ```
    """


class RequestLimitApproachingWarning(UserWarning):
    """Warning emitted once per run that is about to make its 40th model request under the default usage limits.

    A run that is given no `usage_limits` gets the default [`UsageLimits`][pydantic_ai.usage.UsageLimits], whose
    [`request_limit`][pydantic_ai.usage.UsageLimits.request_limit] of 50 raises
    [`UsageLimitExceeded`][pydantic_ai.exceptions.UsageLimitExceeded] instead of making a 51st request. This warns,
    once, when the run reaches 80% of that limit, so the limit is no surprise to a long agentic run. It's never
    emitted for a run that is passed `usage_limits`, whatever its `request_limit`, or for a run below 40 requests.

    For a long agentic run, pass a higher limit, e.g. `usage_limits=UsageLimits(request_limit=200)`. To silence the
    warning and keep the default limit, use a warnings filter:

    ```python
    import warnings

    from pydantic_ai import RequestLimitApproachingWarning

    warnings.filterwarnings('ignore', category=RequestLimitApproachingWarning)
    ```
    """


class PartialRubricWarning(UserWarning):
    """Warning emitted when a [decision model](../models/decision.md) asks a field that was likely meant as a rubric as a pick-one.

    A field whose options are the whole numbers from 0 upwards is scored as a rubric only when every level is
    described, and only as a deprecated inference: spell a rubric with [`Rubric()`][pydantic_ai.output.Rubric] or
    [`UseAsRubric`][pydantic_ai.UseAsRubric] instead, which refuse a level left undescribed rather than warn. When
    some levels are described and others are not, such as an `IntEnum` mixing in
    [`UseEnumMemberDocstrings`][pydantic_ai.UseEnumMemberDocstrings] with a docstring missing under one member, the
    field is asked as a pick-one instead, and this warning names it. To have it scored, replace
    `UseEnumMemberDocstrings` with [`UseAsRubric`][pydantic_ai.UseAsRubric], or use
    [`Rubric()`][pydantic_ai.output.Rubric].

    If the pick-one is what you want, silence it with a warnings filter:

    ```python {test="skip"}
    import warnings

    from pydantic_ai import PartialRubricWarning

    warnings.filterwarnings('ignore', category=PartialRubricWarning)
    ```
    """


class EnumDocstringsUnavailableWarning(UserWarning):
    """Warning emitted when an enum mixing in [`UseEnumMemberDocstrings`][pydantic_ai.UseEnumMemberDocstrings] has no source to read its member docstrings from.

    The docstrings are read from the enum's source, or from the notebook cell it was defined in. An enum with
    neither, such as one built by calling an opted-in enum class (`Priority('Urgency', {...})`), defined in a
    plain `python` REPL, or defined in a module installed as bytecode only (`.pyc` files without their `.py`
    source, as some frozen or compiled deployments do), is described to the model by its values alone, and this
    warning names it. Define it with a `class` statement in a notebook cell or in a module whose source is
    installed, or describe the options with [`Choices()`][pydantic_ai.output.Choices].

    If the plain values are what you want, silence it with a warnings filter:

    ```python {test="skip"}
    import warnings

    from pydantic_ai import EnumDocstringsUnavailableWarning

    warnings.filterwarnings('ignore', category=EnumDocstringsUnavailableWarning)
    ```
    """
