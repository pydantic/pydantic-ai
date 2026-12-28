from __future__ import annotations

import asyncio
import copy
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Mapping
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Required, Self, cast, get_type_hints

import anyio
from pydantic import ConfigDict, TypeAdapter, ValidationError, with_config
from temporalio import activity, workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError, ApplicationError, ChildWorkflowError
from temporalio.workflow import ActivityConfig, ChildWorkflowConfig
from typing_extensions import TypedDict, TypeIs

from pydantic_ai import AbstractToolset, FunctionToolset, ToolsetTool, WrapperToolset
from pydantic_ai._run_context import tool_function_scope
from pydantic_ai.durable_exec._engine_support import revalidate_function_args
from pydantic_ai.durable_exec._non_retryable import NON_RETRYABLE_ERRORS, is_non_retryable as _shared_is_non_retryable
from pydantic_ai.durable_exec._toolset import (
    FAILED_UNIT_SIDE_EFFECTS_KEY,
    CallToolResult,
    DurableToolsetBase,
    failed_unit_side_effects,
    resolve_tool_durable_config,
    unwrap_tool_call_result,
    wrap_tool_call_result,
)
from pydantic_ai.exceptions import FallbackExceptionGroup, UserError
from pydantic_ai.tools import AgentDepsT, RunContext, ToolDefinition
from pydantic_ai.toolsets._dynamic import DynamicToolset

from ._model_errors import retry_policy_type, shortest_next_retry_delay
from ._run_context import TemporalRunContext

if TYPE_CHECKING:
    from pydantic_ai.agent.abstract import AbstractAgent


@dataclass(kw_only=True)
@with_config(ConfigDict(arbitrary_types_allowed=True))
class GetToolsParams:
    serialized_run_context: Any


@dataclass(kw_only=True)
@with_config(ConfigDict(arbitrary_types_allowed=True))
class CallToolParams:
    name: str
    tool_args: dict[str, Any]
    serialized_run_context: Any
    tool_def: ToolDefinition | None
    original_name: str | None = None
    """The name the toolset holds the tool under, when a `prepare` function renamed it in `tool_def.name`."""


@dataclass(kw_only=True)
@with_config(ConfigDict(arbitrary_types_allowed=True))
class DynamicCallToolParams(CallToolParams):
    """A dynamic toolset's tool call, which also carries the fingerprint of the definition the run discovered.

    A class of its own, so the activity inputs of function and MCP tool calls stay byte-identical to what they were
    before it existed. An activity worker running an earlier version decodes a dynamic call into `CallToolParams`,
    which ignores the extra key, so on that worker the call runs unchecked, as it did before.
    """

    discovered_fingerprint: str | None = None
    """A fingerprint of the definition the dynamic toolset returned at discovery.

    It decodes as `None` from a payload recorded before it existed, which skips the check.
    """


@asynccontextmanager
async def heartbeating() -> AsyncGenerator[None]:
    """Emit periodic activity heartbeats in the background while the wrapped activity body runs.

    Every activity we register beats, so that a long-but-healthy activity isn't mistaken for a
    crashed worker, and so workflow cancellation stays deliverable (cancellation reaches an
    activity as a response to a heartbeat).

    The beat interval is derived from the activity's configured `heartbeat_timeout` so a
    custom (shorter or longer) timeout keeps working; the SDK additionally throttles
    outgoing heartbeats on its own. Without a configured timeout, heartbeats are inert but
    harmless, so a plain 5-second cadence is fine.

    The heartbeat task is supervised: if `beat()` itself crashes, the failure surfaces
    once the wrapped body completes, so the activity fails loudly instead of having
    silently run without heartbeats (the server would have failed the attempt via
    `heartbeat_timeout` anyway had the crash come early). An exception from the wrapped
    body always wins — a heartbeat failure never replaces it.
    """

    async def beat() -> None:
        timeout = activity.info().heartbeat_timeout
        interval = timeout.total_seconds() / 2 if timeout else 5.0
        while True:
            activity.heartbeat()
            await anyio.sleep(interval)

    task = asyncio.create_task(beat())
    try:
        yield
    except BaseException:
        # The body's exception is already propagating; a heartbeat failure must not replace it.
        task.cancel()
        with suppress(BaseException):
            await task
        raise
    else:
        task.cancel()
        with suppress(asyncio.CancelledError):
            # Anything but our own cancellation is a `beat()` crash — propagate it.
            await task


class TemporalWrapperToolset(WrapperToolset[AgentDepsT], ABC):
    @property
    def id(self) -> str:
        # An error is raised in `TemporalAgent` if no `id` is set.
        assert self.wrapped.id is not None
        return self.wrapped.id

    @property
    @abstractmethod
    def temporal_activities(self) -> list[Callable[..., Any]]:
        raise NotImplementedError

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        # Temporal-wrapped toolsets manage their wrapped toolset's lifecycle
        # per-activity (inside activities), not per-run.
        return self  # pragma: no cover

    async def for_run_step(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        # Temporal-wrapped toolsets manage their wrapped toolset's lifecycle
        # per-activity (inside activities), not per-run-step.
        return self

    def visit_and_replace(
        self, visitor: Callable[[AbstractToolset[AgentDepsT]], AbstractToolset[AgentDepsT]]
    ) -> AbstractToolset[AgentDepsT]:
        # Temporalized toolsets cannot be swapped out after the fact.
        return self  # pragma: no cover

    async def __aenter__(self) -> Self:
        if not workflow.in_workflow():
            await self.wrapped.__aenter__()
        return self

    async def __aexit__(self, *args: Any) -> bool | None:
        if not workflow.in_workflow():
            return await self.wrapped.__aexit__(*args)
        return None

    async def _wrap_call_tool_result(self, coro: Awaitable[Any]) -> CallToolResult:
        return await wrap_tool_call_result(coro)

    def _unwrap_call_tool_result(self, result: CallToolResult) -> Any:
        return unwrap_tool_call_result(result)


PAYLOAD_SIZE_ERROR_TYPES = ('PayloadsTooLarge', 'PayloadSizeError')
"""The failure types Temporal stamps on an activity whose payload exceeds the server blob-size limit.

Both spellings live inside the `>=1.24` range the `temporal` extra declares, so both are matched:
`temporalio` 1.31 moved the size check out of the Python SDK and into Temporal's Rust core, which stamps
`PayloadsTooLarge`; up to and including 1.30 the SDK raised a private `_PayloadSizeError` that its own
`DefaultFailureConverter` stamped `PayloadSizeError`.

Matched by name rather than by class either way: the check runs inside Temporal's own result-encoding
step, after the activity function has returned, so only the converted failure type ever reaches code we
own. On the pre-1.31 path the name comes from `DefaultFailureConverter` special-casing that private
class, and any other converter falls back to the class name -- so as `PydanticAIPlugin` deliberately
preserves a custom `failure_converter_class`, a user who supplies one that doesn't special-case it loses
both this guard and the non-retryable entry below. The core-stamped name has no such dependency.
"""


def is_non_retryable(
    error: BaseException,
    non_retryable_model_errors: tuple[type[Exception], ...] = (),
    retry_policy: RetryPolicy | None = None,
    policy_type: Callable[[BaseException], str] = retry_policy_type,
) -> bool:
    """Whether a retry can't fix `error` on Temporal.

    That's an error the shared [`is_non_retryable`][pydantic_ai.durable_exec.is_non_retryable] counts, one of
    `non_retryable_model_errors`, or an error whose `policy_type`, the type its `ApplicationError` would report on its
    own, `retry_policy` names in its `non_retryable_error_types`. A `FallbackExceptionGroup` from a `FallbackModel`
    whose models all failed counts only when every error in it does, so a chain that ran into rate limits or outages is
    still retried, and one whose errors the retry policy names on their own isn't.
    """
    if isinstance(error, FallbackExceptionGroup):
        return all(
            is_non_retryable(member, non_retryable_model_errors, retry_policy, policy_type)
            for member in error.exceptions
        )
    if _shared_is_non_retryable(error) or isinstance(error, non_retryable_model_errors):
        return True
    return retry_policy is not None and policy_type(error) in (retry_policy.non_retryable_error_types or ())


def with_non_retryable_errors(retry_policy: RetryPolicy | None) -> RetryPolicy:
    """Return a copy of `retry_policy` with the framework's non-retryable errors ensured.

    The policy names each class, and `non_retryable_subclasses_as_application_errors` covers their subclasses.
    """
    retry_policy = copy.copy(retry_policy) if retry_policy else RetryPolicy()
    existing = retry_policy.non_retryable_error_types or []
    additional = [
        *(error_type.__name__ for error_type in NON_RETRYABLE_ERRORS),
        # An over-limit payload is deterministic, so Temporal's default unlimited retries would resend the
        # same oversized result forever and hang the workflow instead of ever surfacing an error (#7110).
        *PAYLOAD_SIZE_ERROR_TYPES,
    ]
    retry_policy.non_retryable_error_types = [*existing, *(name for name in additional if name not in existing)]
    return retry_policy


@contextmanager
def non_retryable_subclasses_as_application_errors(
    non_retryable_model_errors: tuple[type[Exception], ...] = (),
) -> Generator[None]:
    """Raise a subclass of one of `NON_RETRYABLE_ERRORS` as a non-retryable `ApplicationError`.

    A retry policy's `non_retryable_error_types` matches the exact name of the error's class, so naming
    `UnexpectedModelBehavior` doesn't cover `ContentFilterError`, and naming `UserError` doesn't cover an
    application's own subclass of it. The `ApplicationError` keeps the error's class name and message, which is
    what Temporal reports for an exception it converts, and has the error as its cause. An error of a listed class
    itself is raised unchanged, as the policy already names it.

    A `FallbackExceptionGroup` is raised as a non-retryable `ApplicationError` when every error in it is
    non-retryable, counting `non_retryable_model_errors` and the activity's retry policy. Otherwise the retry policy
    retries it: when every retryable error in it is a model error whose provider asked for a wait with `retry_after`,
    as a retryable `ApplicationError` whose `next_retry_delay` is the shortest of those waits, the earliest some model
    in the chain should accept a request, and unchanged otherwise.
    """
    try:
        yield
    except NON_RETRYABLE_ERRORS as error:
        if type(error) in NON_RETRYABLE_ERRORS:
            raise
        raise ApplicationError(str(error), type=type(error).__name__, non_retryable=True) from error
    except FallbackExceptionGroup as error:
        retry_policy = activity.info().retry_policy if activity.in_activity() else None
        if is_non_retryable(error, non_retryable_model_errors, retry_policy):
            raise ApplicationError(str(error), type=type(error).__name__, non_retryable=True) from error
        retryable = [
            member
            for member in error.exceptions
            if not is_non_retryable(member, non_retryable_model_errors, retry_policy)
        ]
        next_retry_delay = shortest_next_retry_delay(retryable)
        if next_retry_delay is None:
            raise
        raise ApplicationError(str(error), type=type(error).__name__, next_retry_delay=next_retry_delay) from error


def _is_failed_unit_side_effects_detail(detail: object) -> bool:
    return isinstance(detail, dict) and FAILED_UNIT_SIDE_EFFECTS_KEY in detail


def with_failed_unit_side_effects(error: Exception) -> ApplicationError | None:
    """`error` as an `ApplicationError` that carries what the unit's body enqueued and emitted before it raised, if anything.

    The body's error crosses to the workflow as a failure, which keeps its class name, message and details, but not
    the attribute `carrying_unit_side_effects` set. So they ride as one more detail, after any the error already has,
    which the workflow reads back with `failed_unit_side_effects_from_details`. The class name, the message and the
    error it was raised from are what Temporal reports for an exception it converts itself, so a retry policy and a
    workflow that catches the error see the same failure as without the detail.

    A detail of the body's own `ApplicationError` under the same key, such as an upstream response it passed on, is
    left out, even when the body enqueued nothing: only this says what the body enqueued and emitted. `None` when
    there's nothing to add or leave out.
    """
    payload = failed_unit_side_effects(error)
    added = () if payload is None else ({FAILED_UNIT_SIDE_EFFECTS_KEY: payload},)
    if isinstance(error, ApplicationError):
        details = [detail for detail in error.details if not _is_failed_unit_side_effects_detail(detail)]
        if not added and len(details) == len(error.details):
            return None
        carried = ApplicationError(
            error.message,
            *details,
            *added,
            type=error.type,
            non_retryable=error.non_retryable,
            next_retry_delay=error.next_retry_delay,
            category=error.category,
        )
    elif not added:
        return None
    else:
        carried = ApplicationError(str(error), *added, type=type(error).__name__)
    carried.__cause__ = error.__cause__
    return carried.with_traceback(error.__traceback__)


@contextmanager
def failed_unit_side_effects_as_details() -> Generator[None]:
    """In a durable unit's activity, raise an error that ends a body that enqueued or emitted with those as a detail.

    See `with_failed_unit_side_effects`. Any other error is raised unchanged.
    """
    try:
        yield
    except Exception as error:
        if (carried := with_failed_unit_side_effects(error)) is None:
            raise
        raise carried from error.__cause__


def failed_unit_side_effects_from_details(error: BaseException) -> Any | None:
    """In the workflow, what a unit's body enqueued and emitted before the error its activity or child workflow failed with.

    Read from the last detail of the failure, where `with_failed_unit_side_effects` puts it. Looked up on `error`
    and the errors it was raised from, as the workflow may raise a rebuilt error, like a `RetryModelRequest`, from
    the activity's, but only down to the first activity or child workflow failure: one below that is a nested unit's,
    such as a tool activity of an agent a child workflow ran, which that agent's run already delivered.
    """
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ActivityError | ChildWorkflowError):
            cause = current.cause
            if (
                isinstance(cause, ApplicationError)
                and cause.details
                and _is_failed_unit_side_effects_detail(detail := cause.details[-1])
            ):
                return cast(dict[str, Any], detail)[FAILED_UNIT_SIDE_EFFECTS_KEY]
            return None
        current = current.__cause__
    return None


@contextmanager
def payload_size_errors(subject: str, remedy: str) -> Generator[None]:
    """Re-raise an over-limit activity payload as a `UserError` that points at the cause.

    Temporal rejects the payload during result encoding, so the failure that reaches the workflow says
    only that a limit was exceeded. Without this, an activity returning a large `BinaryImage` fails with
    a bare `[TMPRL1103] Attempted to upload payloads with size that exceeded the error limit` that
    mentions neither what produced it, nor the image, nor Pydantic AI, leaving no way to get from the
    error to the fix (#7110).

    The guard sits at the workflow side of the boundary rather than pre-checking the result size inside
    the activity, because the limit is a server setting an activity cannot read: Temporal reports it to
    the worker at startup and keeps it to itself. Passing Temporal's own sentence through is what carries
    the real numbers where it has them -- up to `temporalio` 1.30 it appended `Size: N bytes, Limit: M
    bytes`, which beats a hardcoded guess at the limit; from 1.31 the core-stamped failure drops them.

    Nothing here establishes what made the payload large, so the message offers the base64 budget as a
    likely explanation rather than asserting it: an over-limit payload can just as well be a large JSON
    tool return.

    Args:
        subject: What produced the over-limit payload, as a sentence without its final period.
        remedy: What the user can do about it, specific to what produced the payload.
    """
    try:
        yield
    except ActivityError as exc:
        cause = exc.__cause__
        if not isinstance(cause, ApplicationError) or cause.type not in PAYLOAD_SIZE_ERROR_TYPES:
            raise
        # 1.31's core-stamped message is a complete sentence ending in a period, while the pre-1.31 one
        # trails off in `Limit: M bytes`, so without this the two join as `...error limit.. Binary`.
        detail = cause.message.removesuffix('.')
        raise UserError(
            f'{subject}. {detail}. '
            'Binary content like an image is base64-encoded into the activity payload, so if that is the '
            f'cause, the raw-byte budget is about three quarters of the limit — roughly 1.5MB at the 2MB '
            f'default. {remedy} To keep large payloads out of the workflow history without changing what '
            'your tools or models return, configure Temporal external storage (or a claim-check '
            '`payload_codec`) on your `DataConverter` — `PydanticAIPlugin` preserves it, and it covers '
            'every payload in both directions. '
            'See https://pydantic.dev/docs/ai/harness/temporal/#large-payloads'
        ) from exc


@contextmanager
def tool_result_payload_errors(tool_name: str) -> Generator[None]:
    """Guard a tool-call activity's result against Temporal's payload size limit."""
    with payload_size_errors(
        f'Tool {tool_name!r} returned a result too large for Temporal',
        'Return a reference instead of the value itself, like a URL or a key your application resolves later.',
    ):
        yield


@contextmanager
def model_response_payload_errors(model_name: str) -> Generator[None]:
    """Guard a model-request activity's response against Temporal's payload size limit."""
    with payload_size_errors(
        f'The response from model {model_name!r} is too large for Temporal',
        'A generated image is the usual cause, so ask the model for a smaller one through the model settings.',
    ):
        yield


_ValidatedActivityConfig = with_config(ConfigDict(extra='forbid', arbitrary_types_allowed=True))(
    TypedDict(
        '_ValidatedActivityConfig',
        # The functional syntax is intentionally dynamic so new Temporal keys are included.
        get_type_hints(ActivityConfig, include_extras=True),  # pyright: ignore[reportArgumentType]
        total=ActivityConfig.__total__,
    )
)
"""A `typing_extensions.TypedDict` copy of `ActivityConfig` with unknown keys forbidden.

The copy is derived so it stays in sync when Temporal adds keys. `typing_extensions.TypedDict` is
required because Pydantic cannot generate schemas for `typing.TypedDict` on Python before 3.12.
"""


# Pyright cannot see that the dynamic `TypedDict` has the exact `ActivityConfig` annotations.
_activity_config_adapter = cast('TypeAdapter[ActivityConfig]', TypeAdapter(_ValidatedActivityConfig))


def validate_activity_config(config: ActivityConfig, source: str) -> ActivityConfig:
    """Return `config` validated into Temporal's own types, or raise a `UserError`.

    Unknown keys survive `ActivityConfig` construction (it's a `total=False` `TypedDict`) and only
    fail once they're splatted into `workflow.start_activity()` inside the workflow, where the
    resulting `TypeError` isn't one of `PydanticAIPlugin`'s `workflow_failure_exception_types` and
    so fails the workflow *task*, which Temporal retries forever.

    The validated config is returned rather than discarded because validation also coerces: a
    `'PT5M'` that came back from a round trip becomes a `timedelta`, and only the coerced value is
    something `start_activity()` accepts.

    `source` names where the config came from, for example '`model_activity_config`'.
    """
    try:
        return _activity_config_adapter.validate_python(config)
    except ValidationError as e:
        raise UserError(f'Invalid Temporal `ActivityConfig` in {source}: {e}') from e


_ValidatedChildWorkflowConfig = with_config(ConfigDict(extra='forbid', arbitrary_types_allowed=True))(
    TypedDict(
        '_ValidatedChildWorkflowConfig',
        get_type_hints(ChildWorkflowConfig, include_extras=True),  # pyright: ignore[reportArgumentType]
        total=ChildWorkflowConfig.__total__,
    )
)
_child_workflow_config_adapter = cast('TypeAdapter[ChildWorkflowConfig]', TypeAdapter(_ValidatedChildWorkflowConfig))


class ChildWorkflowOperationConfig(TypedDict, total=False):
    """Select a child workflow for a tool-call operation."""

    child_workflow: Required[ChildWorkflowConfig]


def is_child_workflow_metadata(value: object) -> TypeIs[ChildWorkflowOperationConfig]:
    """Whether a tool's `'temporal'` metadata value selects a child workflow."""
    return isinstance(value, dict) and 'child_workflow' in value


def validate_child_workflow_config(config: ChildWorkflowConfig, source: str) -> ChildWorkflowConfig:
    """Return `config` validated into Temporal's own types, or raise a `UserError`."""
    try:
        return _child_workflow_config_adapter.validate_python(config)
    except ValidationError as e:
        raise UserError(f'Invalid Temporal `ChildWorkflowConfig` in {source}: {e}') from e


def resolve_tool_activity_config(
    tool: ToolsetTool[Any] | None,
    tool_name: str,
    tool_activity_config: Mapping[str, ActivityConfig | Literal[False]],
) -> ActivityConfig | Literal[False]:
    """Resolve per-tool Temporal activity config.

    Reads `tool.tool_def.metadata['temporal']` first, then `tool.tool_def.durable`, then falls back to the
    explicit `tool_activity_config` dict keyed by tool name. Returns an `ActivityConfig` dict
    (possibly empty), or `False` to skip activity wrapping.

    The config is validated back into Temporal's own types: a `DynamicToolset`'s tools are
    discovered inside the get-tools activity, so their `ToolDefinition.metadata` returns to the
    workflow as JSON, where `timedelta(minutes=5)` has become `'PT5M'`, a `RetryPolicy` a plain
    dict, and an `ActivityCancellationType` an int. Handing those to
    `workflow.execute_activity` fails the workflow *task*, which Temporal retries forever;
    a `UserError` for what validation can't restore fails the workflow instead.
    """
    config = cast(
        'ActivityConfig | Literal[False]',
        resolve_tool_durable_config(
            tool,
            tool_name,
            tool_activity_config,
            metadata_key='temporal',
            config_type_label='ActivityConfig',
        ),
    )
    if config is False:
        return False
    try:
        config = _activity_config_adapter.validate_python(config)
    except ValidationError as e:
        raise UserError(f'Tool {tool_name!r} has an invalid Temporal `ActivityConfig`: {e}') from e
    if 'retry_policy' in config:
        config['retry_policy'] = with_non_retryable_errors(config.get('retry_policy'))
    return config


def toolset_temporal_activities(toolset: AbstractToolset[Any]) -> list[Callable[..., Any]]:
    """The Temporal activities a durable-wrapped toolset needs registered with the worker."""
    if isinstance(toolset, DurableToolsetBase):
        return toolset.durable_registrations
    if isinstance(toolset, TemporalWrapperToolset):
        return toolset.temporal_activities
    return []


async def call_tool_in_activity(
    toolset: FunctionToolset[AgentDepsT],
    name: str,
    tool_args: dict[str, Any],
    ctx: RunContext[AgentDepsT],
    tool: ToolsetTool[AgentDepsT],
) -> CallToolResult:
    args = revalidate_function_args(toolset, tool, tool_args)
    # The activity restores the run's context, so mark it here: a run a toolset starts isn't asked about by it.
    with tool_function_scope():
        return await wrap_tool_call_result(toolset.call_tool(name, args, ctx, tool))


def temporalize_toolset(
    toolset: AbstractToolset[AgentDepsT],
    activity_name_prefix: str,
    activity_config: ActivityConfig,
    tool_activity_config: dict[str, ActivityConfig | Literal[False]],
    deps_type: type[AgentDepsT],
    run_context_type: type[TemporalRunContext[AgentDepsT]] = TemporalRunContext[AgentDepsT],
    agent: AbstractAgent[AgentDepsT, Any] | None = None,
) -> AbstractToolset[AgentDepsT]:
    """Temporalize a toolset.

    Args:
        toolset: The toolset to temporalize.
        activity_name_prefix: Prefix for Temporal activity names.
        activity_config: The Temporal activity config to use.
        tool_activity_config: The Temporal activity config to use for specific tools identified by tool name.
        deps_type: The type of agent's dependencies object. It needs to be serializable using Pydantic's `TypeAdapter`.
        run_context_type: The `TemporalRunContext` (sub)class that's used to serialize and deserialize the run context.
        agent: The agent instance to attach to deserialized run contexts in activities.
    """
    if isinstance(toolset, FunctionToolset):
        from ._function_toolset import temporalize_function_toolset

        return temporalize_function_toolset(
            toolset,
            activity_name_prefix=activity_name_prefix,
            activity_config=activity_config,
            tool_activity_config=tool_activity_config,
            deps_type=deps_type,
            run_context_type=run_context_type,
            agent=agent,
        )

    if isinstance(toolset, DynamicToolset):
        from ._dynamic_toolset import temporalize_dynamic_toolset

        return temporalize_dynamic_toolset(
            toolset,
            activity_name_prefix=activity_name_prefix,
            activity_config=activity_config,
            tool_activity_config=tool_activity_config,
            deps_type=deps_type,
            run_context_type=run_context_type,
            agent=agent,
        )

    try:
        from pydantic_ai.mcp import MCPToolset

        from ._mcp_toolset import temporalize_mcp_toolset
    except ImportError:
        pass
    else:
        if isinstance(toolset, MCPToolset):
            return temporalize_mcp_toolset(
                toolset,
                activity_name_prefix=activity_name_prefix,
                activity_config=activity_config,
                tool_activity_config=tool_activity_config,
                deps_type=deps_type,
                run_context_type=run_context_type,
                agent=agent,
            )

    return toolset
