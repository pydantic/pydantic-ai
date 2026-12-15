"""Toolset for the `DynamicWorkflow` capability.

Exposes a single `run_workflow` tool: the model writes a Python orchestration
script (run in a Monty sandbox) that calls named sub-agents as async functions
and composes their results -- fan-out, chaining, voting, loops -- in one step.
"""

from __future__ import annotations

import asyncio
import contextvars
import copy
import importlib.util
import json
import sys
import warnings
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Annotated, Any, Generic, Literal, Protocol, Self, cast

from pydantic import Field, TypeAdapter
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import to_jsonable_python
from typing_extensions import TypedDict

from pydantic_ai import AbstractToolset, RunContext, ToolDefinition
from pydantic_ai.agent.abstract import AbstractAgent
from pydantic_ai.capabilities import AbstractCapability, WrapperCapability
from pydantic_ai.durable_exec import BaseDurabilityCapability, DurableRunContext
from pydantic_ai.exceptions import ModelRetry, UsageLimitExceeded, UserError
from pydantic_ai.function_signature import FunctionSignature, _is_python_identifier  # pyright: ignore[reportPrivateUsage]
from pydantic_ai.messages import (
    InstructionCapabilityPart,
    ModelMessage,
    ModelRequest,
    OperatorSource,
    OperatorText,
    SystemPromptPart,
    post_compaction_window,
)
from pydantic_ai.models import Model
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.toolsets.abstract import SchemaValidatorProt, ToolsetTool
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness.deny_unanswered._capability import find_deny_unanswered

try:
    from pydantic_monty import ResourceLimits
except ImportError as _import_error:  # pragma: no cover
    raise ImportError(
        'pydantic-monty is required for DynamicWorkflow. '
        'Install it with: uv add "pydantic-ai-harness[dynamic-workflow]"'
    ) from _import_error

from pydantic_ai_harness._monty_exec import (
    DispatchFn,
    MontyExecutor,
    MontyRunState,
    MontySandbox,
    PrintCapture,
    WorkerFailure,
    check_monty_sandbox,
    in_temporal_workflow,
    replay_safe_limits,
    resolve_limits,
    unbounded_replay_engine,
    worker_failure,
)
from pydantic_ai_harness._monty_turns import MontyFailure, exceeded_sandbox_limit
from pydantic_ai_harness._sub_agent_output import (
    ServingModelRecorder,
    cancel_pending_output,
    resumable_output_reason,
    without_resumable_outputs,
)
from pydantic_ai_harness._warn import renamed_duration_limit
from pydantic_ai_harness.dynamic_workflow._output_schema import OutputSchema, output_schema_type

if TYPE_CHECKING:
    from pydantic_ai_harness.aws_lambda._bridge import StepBridge
    from pydantic_ai_harness.aws_lambda._operation_backend import AWSLambdaOperationConfig

# Set while a workflow script is executing, so `get_tools` hides `run_workflow` from sub-agents
# running inside it -- workflows do not nest. asyncio copies the context into each task `asyncio.gather`
# schedules, so concurrently-dispatched sub-agents inherit this flag (the capability is asyncio-only).
_in_workflow: contextvars.ContextVar[bool] = contextvars.ContextVar(
    'pydantic_ai_harness.dynamic_workflow.in_workflow', default=False
)


class WorkflowResourceLimits(TypedDict, total=False):
    """Caps on the orchestration script's own sandbox resources (not sub-agent latency).

    A harness-owned view of the sandbox limits the capability supports, so the public API does
    not depend on the underlying sandbox's own types. Every field is optional; an omitted field
    keeps its backstop value.
    """

    max_duration_seconds: float
    """Ceiling on the time the script spends executing sandbox code. Monty checks it per bytecode
    step, so time spent awaiting sub-agents does not count against it -- neither a single `await`
    nor a concurrent `asyncio.gather` batch, because during that wait the script is suspended on
    the host, not running sandbox code. There is no default cap. Set one to bound a pure-CPU
    `while True` loop, which would otherwise burn a core in the sandbox worker -- the one runaway the
    sub-agent budgets do not catch. It doesn't apply in Temporal workflow code, where a timer could fire
    on the run but not on replay; a script that never yields can then hold the worker, and only
    Temporal's deadlock detector flags it.
    Sleeping is not execution time either, so when set, the script may also sleep for up to this
    long in total."""

    max_duration_secs: float
    """Deprecated: renamed to `max_duration_seconds`."""

    max_memory: int
    """Maximum sandbox memory, in bytes."""


# The keys `WorkflowResourceLimits` accepts, without the deprecated one `__post_init__` renames.
# A `total=False` TypedDict does not validate keys at runtime, so a typo (e.g. `max_durations_seconds`)
# would otherwise merge through and be silently dropped -- quietly disabling the only guard against
# a pure-CPU `while True`. We reject unknowns.
_RESOURCE_LIMIT_KEYS = frozenset(WorkflowResourceLimits.__annotations__) - {'max_duration_secs'}
# The backstop; no duration cap -- see `WorkflowResourceLimits.max_duration_seconds`.
_DEFAULT_RESOURCE_LIMITS: WorkflowResourceLimits = {'max_memory': 256 * 1024 * 1024}
_MODEL_SAFE_EXCEPTION_MESSAGE_TYPES = (UsageLimitExceeded,)
# Matches `Agent._prepare_output_schema` in `pydantic_ai/agent/__init__.py`.
_OUTPUT_VALIDATOR_CONFLICT = 'Cannot set a custom run `output_type` when the agent has output validators'
_MAX_COMPLETED_DISPATCHES = 20
_MAX_SCHEMA_ERRORS_PER_CALL = 8
_MAX_TASK_PREVIEW_CHARS = 120
_MAX_RESULT_PREVIEW_CHARS = 300
_TRUNCATED_MARKER = ' ... [truncated]'
# `SystemPromptPart.metadata` keys marking a reveal announcement an earlier version enqueued, before `AgentRevealPart`.
_REVEAL_TOOL_KEY = 'dynamic_workflow_tool'
_REVEAL_AGENT_KEY = 'dynamic_workflow_revealed_agent'
_STUB_BODY = 'raise NotImplementedError()'


def _resolve_resource_limits(limits: WorkflowResourceLimits | Literal['unlimited'] | None) -> ResourceLimits:
    """Resolve the public `resource_limits` value to the limits handed to the sandbox.

    A partial mapping merges *onto* the backstop rather than replacing it. Full semantics:
    `DynamicWorkflow.resource_limits`.
    """
    return resolve_limits(limits, keys=_RESOURCE_LIMIT_KEYS, defaults=_DEFAULT_RESOURCE_LIMITS)


class _WorkflowArgs(TypedDict):
    code: Annotated[str, Field(description='The Python orchestration script to execute in the sandbox.')]


_WORKFLOW_ARGS_ADAPTER = TypeAdapter(_WorkflowArgs)
_WORKFLOW_ARGS_JSON_SCHEMA = _WORKFLOW_ARGS_ADAPTER.json_schema()
_WORKFLOW_ARGS_VALIDATOR: SchemaValidatorProt = _WORKFLOW_ARGS_ADAPTER.validator  # pyright: ignore[reportAssignmentType]


class _SchemaAttemptsExhaustedError(RuntimeError):
    """A `run_workflow` call hit its rejected `output_schema` compilation cap."""

    def __init__(self, limit: int) -> None:
        super().__init__(
            f'This workflow call hit the limit of {limit} rejected output_schema attempts; '
            'fix the schema or call without output_schema in a new script.'
        )


class _CallSchemaGuard:
    """Bounds rejected `output_schema` compilations within a single `run_workflow` call."""

    def __init__(self, max_agent_calls: int) -> None:
        self._max_agent_calls = max_agent_calls
        self._failed_attempts = 0

    def parse(
        self, agent_name: str, kwargs: Mapping[str, object], *, allow_output_schema: bool, call_count: int
    ) -> tuple[str, type[JsonSchemaValue] | None]:
        has_schema = kwargs.get('output_schema') is not None
        if has_schema and call_count >= self._max_agent_calls:
            raise _BudgetExhaustedError(self._max_agent_calls)
        if has_schema and self._failed_attempts >= _MAX_SCHEMA_ERRORS_PER_CALL:
            raise _SchemaAttemptsExhaustedError(_MAX_SCHEMA_ERRORS_PER_CALL)
        try:
            return _dispatched_call(agent_name, kwargs, allow_output_schema=allow_output_schema)
        except TypeError:
            if has_schema:
                self._failed_attempts += 1
            raise


class _BudgetExhaustedError(RuntimeError):
    """The run's `max_agent_calls` budget is spent; no further sub-agent runs are allowed."""

    def __init__(self, max_agent_calls: int) -> None:
        super().__init__(f'sub-agent call budget ({max_agent_calls}) exhausted')


_WORKFLOW_BASE_DESCRIPTION = """\
Write and run a Python orchestration script in a sandbox to coordinate multiple sub-agents.

Use this to break a task across specialized sub-agents and combine their results in a single step --
fan work out in parallel, chain one agent's output into the next, vote across several, or loop until
done -- instead of delegating to one sub-agent at a time.

The sandbox uses Monty, a subset of Python. Key restrictions:
- **No third-party libraries**.
- **Importable standard-library modules**: `sys`, `typing`, `asyncio`, `math`, `json`, `re`,
  `unicodedata`, `datetime`, `time`, and `random`. Import what you use at the top of the script.
  There is no filesystem or environment access.
- **No clock or randomness**: `datetime.datetime.now()`, `datetime.date.today()`, `time.time()`,
  and unseeded `random` fail. `time.sleep` and `asyncio.sleep` really wait.

Each sub-agent below is an async function. Await it and pass `task` by keyword:
`result = await reviewer(task="...")`, not `reviewer("...")`; all parameters are keyword-only. A
sub-agent returns that agent's output: a string by default, or -- if it has a structured
`output_type` -- a dict, whose fields you read by subscript (`r["field"]`), not attribute
(`r.field`). Each sub-agent call is an independent run with no memory of earlier calls; include all
needed context in `task`. Run several at once with `asyncio.gather` rather than awaiting each
sequentially:

```python
import asyncio
reviews = await asyncio.gather(reviewer(task="check auth"), reviewer(task="check parsing"))
```

`asyncio.gather` accepts positional awaitables but no keyword arguments, including
`return_exceptions=True`. Other task creation and wait APIs are unavailable. A sub-agent failure
surfaces as `RuntimeError`: catch it with `try`/`except RuntimeError`, or let it abort the whole
script and retry.

The last expression's value is captured as the result -- you do **not** need to `print()` it, and
printing produces a string representation, not structured data. Use `print()` only for debug logging.
Return shapes: no print returns the last expression value (or `{}` if it is `None`); print plus a
non-`None` value returns `{"output": "<printed text>", "result": <last expression>}`; print plus
`None` returns `{"output": "<printed text>"}`. If a script fails after some sub-agent calls complete,
bounded previews of up to the 20 most recent results are reported so a retry can reuse untruncated
values.\
"""

_OUTPUT_SCHEMA_DESCRIPTION = """\
A sub-agent with an `output_schema` overload can return a result in a shape you choose: pass a JSON
schema with `"type": "object"`, and the call returns a dict validated against it instead of the
agent's own output. Write nested objects inline. The schema can use only these keywords:
{keywords}. Keep it within 1,000 values, 64,000 bytes, 32 levels deep, 16 `anyOf`/`allOf`/`oneOf` options in total,
64 `enum` entries in total, and 64 `properties`/`required` entries under `items`.

```python
finding = await researcher(task="...", output_schema={
    "type": "object",
    "properties": {"claim": {"type": "string"}, "confidence": {"type": "number"}},
    "required": ["claim", "confidence"],
})
```\
""".replace('{keywords}', ', '.join(f'`{keyword}`' for keyword in OutputSchema.__annotations__))


# Every sub-agent is exposed with the same fixed parameters -- `(*, task: str)` -- and a per-agent
# return schema, plus an `output_schema` overload for an entry that allows it. Render each catalog
# entry through core's `FunctionSignature` (the renderer code_mode and Pydantic AI already use).
# This keeps the catalog format consistent across capabilities, forces keyword-only `task` to
# match `dispatch` (which reads `kwargs['task']`), and renders docstrings safely -- a hand-rolled
# f-string breaks on a newline or a quote inside a description.
_SUB_AGENT_PARAMS_SCHEMA: dict[str, Any] = {
    'type': 'object',
    'properties': {'task': {'type': 'string'}},
    'required': ['task'],
}


@dataclass(frozen=True)
class WorkflowCall:
    """One sub-agent call a workflow script made, handed to a `WorkflowCallScheduler`."""

    agent_name: str
    """The sandbox function name the script called."""

    start: Callable[[], Awaitable[object]]
    """Runs the sub-agent and returns its output."""


class WorkflowCallScheduler(Protocol):
    """Decides when the sub-agent calls of one workflow script start.

    `DynamicWorkflow(call_scheduler=...)` creates one for each `run_workflow` call.
    """

    async def run(self, call: WorkflowCall) -> object:
        """Run one sub-agent call by awaiting `call.start()`, and return its output."""
        ...

    async def flush(self) -> None:
        """Called each time the script waits on its calls, once every call it made before the wait has reached `run`.

        A call the script is waiting on only completes once `run` awaits its `call.start()`, so a
        scheduler that holds calls back must release them here. A durable engine that batches the
        calls, like `AWSLambdaDurability`, takes its batch right after this returns, so under one a
        released call has to await `call.start()` without suspending first, or it misses the batch
        and the script waits on it indefinitely.
        """
        ...


def _apply_scheduler(
    scheduler: WorkflowCallScheduler, dispatch: DispatchFn, flush: Callable[[], Awaitable[None]] | None
) -> tuple[DispatchFn, Callable[[], Awaitable[None]]]:
    """Route each dispatch through `scheduler`, and run its `flush` before the engine's own."""

    async def scheduled(agent_name: str, kwargs: dict[str, Any]) -> object:
        dispatch_errors: list[Exception] = []

        async def start() -> object:
            try:
                return await dispatch(agent_name, kwargs)
            except Exception as exc:
                dispatch_errors.append(exc)
                raise

        try:
            return await scheduler.run(WorkflowCall(agent_name, start))
        except Exception as exc:
            if exc in dispatch_errors:
                raise
            # Like a sub-agent failure, a scheduler's own error reaches the script without host details.
            raise RuntimeError(f'call scheduler raised {type(exc).__name__}') from exc

    async def flush_scheduler() -> None:
        # Let a call dispatched in the last loop iteration reach `scheduler.run`.
        await asyncio.sleep(0)  # noqa: TID251  (not converted to anyio yet)
        await scheduler.flush()
        if flush is not None:
            await flush()

    return scheduled, flush_scheduler


def _lambda_bridge() -> StepBridge | None:
    """The AWS Lambda step bridge of the durable handler this runs in, if any."""
    # Only `run_durable` publishes a bridge, so a process that never imported it has none.
    if 'pydantic_ai_harness.aws_lambda._bridge' not in sys.modules:
        return None  # pragma: lax no cover - whether a test imported it first depends on test order
    from pydantic_ai_harness.aws_lambda._bridge import current_bridge

    return current_bridge()


@dataclass
class _Branch:
    run: Callable[[], Awaitable[Any]]
    config: AWSLambdaOperationConfig
    future: asyncio.Future[Any]


@dataclass
class _LambdaBranches:
    """Collects sub-agent runs and runs them as the branches of a Lambda `parallel` operation.

    Lambda numbers a context's steps in the order they start, so the steps of concurrent sub-agents
    would interleave by timing, and replay could hand one sub-agent's checkpoints to another. In a
    branch of their own, a sub-agent's steps are numbered within the branch, and a branch's ID derives
    from its position, which is the order the script dispatched the calls.
    """

    bridge: StepBridge
    name: str
    _pending: list[_Branch] = field(default_factory=list[_Branch])

    def submit(
        self, agent: AbstractAgent[Any, object], operation: Callable[[], Awaitable[Any]]
    ) -> asyncio.Future[Any] | None:
        """Add the run to the batch if `agent` runs under `AWSLambdaDurability`, else return `None`."""
        # The bridge is only active in a durable handler, which imported this.
        from pydantic_ai_harness.aws_lambda._capability import AWSLambdaDurability, operation_config

        durability = BaseDurabilityCapability.from_agent(agent)
        if not isinstance(durability, AWSLambdaDurability) or not durability.in_durable_context:
            return None
        branch = _Branch(operation, operation_config(durability), asyncio.get_running_loop().create_future())
        self._pending.append(branch)
        return branch.future

    async def flush(self) -> None:
        """Run the runs collected so far. `MontyExecutor` calls this before it resolves futures."""
        # Let a call dispatched in the last loop iteration reach `submit`.
        await asyncio.sleep(0)  # noqa: TID251  (not converted to anyio yet)
        pending, self._pending = self._pending, []
        # One `parallel` operation per serializer, so each run's result is checkpointed with its agent's.
        groups: dict[int, list[_Branch]] = {}
        for branch in pending:
            groups.setdefault(id(branch.config.serdes), []).append(branch)
        for group in groups.values():
            # If this raises, `MontyExecutor` cancels the dispatches waiting on these futures.
            results = await self.bridge.run_parallel(
                self.name, [branch.run for branch in group], group[0].config.parallel_config
            )
            for branch, result in zip(group, results):
                if not branch.future.done():  # pragma: no branch - only a cancelled dispatch is done early
                    branch.future.set_result(result)


def _unit_durability(
    ctx: RunContext[Any], agent: AbstractAgent[Any, object]
) -> tuple[BaseDurabilityCapability[Any], BaseDurabilityCapability[Any] | None] | None:
    """The durability a sub-agent runs on durably, and the one of the parent run that names its units, if it does."""
    durability = BaseDurabilityCapability.from_agent(agent)
    if durability is None or not durability.in_durable_context:
        return None
    parent = BaseDurabilityCapability.from_run_context(ctx)
    return durability, parent if parent is not None and parent.in_durable_context else None


class _SubAgentError(RuntimeError):
    """A sub-agent's error whose message is safe for the model; the script sees a `RuntimeError`."""


def _model_safe_error(
    agent_name: str, exc: Exception, output_type: type[JsonSchemaValue] | None = None
) -> RuntimeError:
    """An error for the script naming the failing sub-agent and the error's type, without host internals.

    File paths, deps and agent reprs and engine diagnostics stay on the host, unless the message is safe for the model.
    """
    message = f'sub-agent {agent_name!r} raised {type(exc).__name__}'
    if isinstance(exc, _MODEL_SAFE_EXCEPTION_MESSAGE_TYPES):
        message = f'{message}: {exc}'
    elif output_type is not None and isinstance(exc, UserError) and str(exc) == _OUTPUT_VALIDATOR_CONFLICT:
        message = f'{message}; it has output validators and cannot take output_schema, so call it without one'
    return _SubAgentError(message)


async def _cannot_run_concurrently(ctx: RunContext[Any], agent: AbstractAgent[Any, object]) -> bool:
    """Whether the agent runs durably on an engine where concurrent runs could read each other's recorded results.

    So it is when the parent run isn't durable too: its run ID, which names the units, changes on recovery.
    """
    if (found := _unit_durability(ctx, agent)) is None:
        return False
    durability, parent = found
    if not durability.engine_spec.steps_identified_by_start_order:
        return False
    return parent is None or not await durability.can_scope_concurrent_units(ctx)


def _agent_return_schema(agent: AbstractAgent[AgentDepsT, object]) -> dict[str, Any] | None:
    """The sub-agent's output JSON schema, or `None` when it cannot be derived.

    Output types that only the run's own caller can resume from (like `DeferredToolRequests`) are
    left out: the script cannot act on them, and a run that ends with one fails the call instead.
    """
    try:
        return agent.output_json_schema(output_type=without_resumable_outputs(agent.output_type))
    except Exception:
        return None


def _agent_signature(name: str, agent: AbstractAgent[AgentDepsT, object]) -> FunctionSignature:
    """Build the sandbox function signature for one sub-agent."""
    return FunctionSignature.from_schema(
        name=name,
        parameters_schema=_SUB_AGENT_PARAMS_SCHEMA,
        return_schema=_agent_return_schema(agent),
    )


def _with_output_schema_overload(name: str, rendered: str, body: str) -> str:
    """Overload a function so a call passing `output_schema` returns a dict."""
    return (
        f'@overload\n{rendered}\n\n'
        f'@overload\nasync def {name}(*, task: str, output_schema: dict[str, Any]) -> dict[str, Any]:\n'
        f'    {body}\n\n'
        f'async def {name}(*, task: str, output_schema: dict[str, Any] | None = None) -> Any:\n    {body}'
    )


def _signature_blocks(
    catalog: Mapping[str, WorkflowAgent[AgentDepsT]], shown: Sequence[str], *, body: str
) -> list[str]:
    """Render the `shown` sub-agents' type definitions and async functions.

    Type names are disambiguated against every agent in `catalog`, which holds the agents the
    model knew about when `shown` was first presented to it.
    """
    signatures = {name: _agent_signature(name, entry.agent) for name, entry in catalog.items()}
    conflicting = FunctionSignature.get_conflicting_type_names(list(signatures.values()))
    shown_signatures = [signatures[name] for name in shown]
    blocks = FunctionSignature.render_type_definitions(shown_signatures, conflicting)
    for signature in shown_signatures:
        rendered = signature.render(
            body,
            description=catalog[signature.name].resolved_description,
            is_async=True,
            conflicting_type_names=conflicting,
        )
        if catalog[signature.name].allow_output_schema:
            rendered = _with_output_schema_overload(signature.name, rendered, body)
        blocks.append(rendered)
    return blocks


def _render_catalog(catalog: Mapping[str, WorkflowAgent[AgentDepsT]], *, max_agent_calls: int) -> str:
    """Render the available sub-agents as async function signatures for the tool description."""
    listing = '```python\n' + '\n\n'.join(_signature_blocks(catalog, list(catalog), body='...')) + '\n```'
    budget = (
        f'This run can make at most {max_agent_calls} sub-agent calls in total -- one budget shared across '
        'every `run_workflow` call in the run, not per script; plan fan-out width accordingly.'
    )
    description = _WORKFLOW_BASE_DESCRIPTION
    if any(entry.allow_output_schema for entry in catalog.values()):
        description = f'{description}\n\n{_OUTPUT_SCHEMA_DESCRIPTION}'
    return f'{description}\n\n{budget}\n\nAvailable sub-agents:\n\n{listing}'


@dataclass(kw_only=True)
class AgentRevealPart(InstructionCapabilityPart, namespace='dynamic_workflow', name='agent_reveal'):
    """The notice `DynamicWorkflow` enqueues when `reveal()` makes a sub-agent callable mid-run.

    Its text carries the new function's signature, so the `run_workflow` description stays frozen and the prompt-cache
    prefix doesn't move. Find announcements in history by this type.
    """

    tool_name: str
    """The workflow tool the sub-agent can be called from. Never sent to the model."""

    agent_name: str
    """The name of the sub-agent it announces. Never sent to the model."""


def _reveal_announcement(
    name: str,
    catalog: Mapping[str, WorkflowAgent[AgentDepsT]],
    tool_name: str,
    *,
    explain_output_schema: bool,
) -> AgentRevealPart:
    """Announcement enqueued when a sub-agent is revealed mid-run.

    Delivered in the application's voice mid-conversation (not folded into the cached tool description), so the
    prompt-cache prefix stays stable while the model still learns the agent is now callable. `catalog` holds the agents
    up to and including `name`, in reveal order. `explain_output_schema` adds the `output_schema` instructions the
    frozen tool description lacks.
    """
    block = '\n\n'.join(_signature_blocks(catalog, [name], body='...'))
    content = (
        f'A new sub-agent is now available to call from inside the `{tool_name}` script:\n\n```python\n{block}\n```'
    )
    if explain_output_schema:
        content = f'{content}\n\n{_OUTPUT_SCHEMA_DESCRIPTION}'
    return AgentRevealPart(
        content=OperatorText(content),
        source=OperatorSource(),
        tool_name=tool_name,
        agent_name=name,
    )


def _revealed_agent(part: object, tool_name: str) -> str | None:
    """The sub-agent `part` announces for `tool_name`, or `None` if it isn't a reveal announcement.

    An announcement an earlier version enqueued is a `SystemPromptPart` marked by its metadata.
    """
    if isinstance(part, AgentRevealPart):
        return part.agent_name if part.tool_name == tool_name else None
    metadata = part.metadata if isinstance(part, SystemPromptPart) else None
    if metadata is not None and metadata.get(_REVEAL_TOOL_KEY) == tool_name:
        return metadata[_REVEAL_AGENT_KEY]
    return None


def _visible_revealed_agents(messages: Sequence[ModelMessage], tool_name: str) -> set[str]:
    """Names of the sub-agents whose reveal announcement is still in history after the latest compaction."""
    return {
        name
        for message in post_compaction_window(messages)
        if isinstance(message, ModelRequest)
        for part in message.parts
        if (name := _revealed_agent(part, tool_name)) is not None
    }


def _workflow_result(result: object, printed: str) -> object:
    """Shape the tool return: the script's result, its captured `print()` output, or both."""
    if not printed:
        return result if result is not None else {}
    if result is None:
        return {'output': printed}
    return {'output': printed, 'result': result}


@dataclass(frozen=True)
class _CompletedDispatch:
    """One sub-agent result completed by the failed workflow script."""

    agent_name: str
    task: str
    result: object


def _truncate_preview(value: str, max_chars: int) -> str:
    """Trim a preview with an explicit marker so the model can see it is incomplete."""
    if len(value) <= max_chars:
        return value
    return value[: max_chars - len(_TRUNCATED_MARKER)] + _TRUNCATED_MARKER


def _json_preview(value: object, max_chars: int) -> str:
    """Render a compact JSON preview of a completed sub-agent result."""
    rendered = json.dumps(value, ensure_ascii=True, separators=(',', ':'))
    return _truncate_preview(rendered, max_chars)


def _completed_dispatch_lines(completed: list[_CompletedDispatch]) -> list[str]:
    """Format the most recent completed sub-agent results for model-facing salvage."""
    shown = completed[-_MAX_COMPLETED_DISPATCHES:]
    lines = [
        f'{entry.agent_name}(task={json.dumps(_truncate_preview(entry.task, _MAX_TASK_PREVIEW_CHARS), ensure_ascii=True)})'
        f' -> {_json_preview(entry.result, _MAX_RESULT_PREVIEW_CHARS)}'
        for entry in shown
    ]
    omitted = len(completed) - len(shown)
    if omitted:
        lines.insert(0, f'... {omitted} earlier completed result(s) omitted ...')
    return lines


def _completed_retry_section(completed: list[_CompletedDispatch]) -> str:
    """Build the optional retry-message section listing salvageable completed results."""
    lines = _completed_dispatch_lines(completed)
    if not lines:
        return ''
    listing = '\n'.join(f'- {line}' for line in lines)
    return (
        '\n\nCompleted sub-agent results from the failed script '
        f'(up to {_MAX_COMPLETED_DISPATCHES} bounded previews; reuse untruncated values instead of re-calling them; '
        'their budget was already spent):\n'
        f'{listing}'
    )


def _budget_terminal_result(
    *,
    max_agent_calls: int,
    last_error: str,
    completed_dispatches: list[_CompletedDispatch],
) -> dict[str, object]:
    """Build the terminal result returned after the exact sub-agent-call budget is exhausted."""
    return {
        'error': (
            f'This run exhausted its sub-agent call budget ({max_agent_calls}). '
            'Conclude using the results already gathered; further sub-agent calls in '
            'this run will be refused.'
        ),
        'last_error': last_error,
        'completed': _completed_dispatch_lines(completed_dispatches),
    }


# What happened to the script, and the retry advice. Each `run_workflow` call runs in a fresh session, so
# the advice carries no state to recreate. `other` host errors re-raise in `call_tool` instead.
_WORKER_FAILURES: dict[WorkerFailure, tuple[str, str]] = {
    'time_limit': ('ran longer than its time limit and was stopped', 'Make it do less work per call.'),
    'crashed': ('crashed the sandbox worker', 'Revise the script and try again.'),
    'session_ended': ('lost its sandbox session before it finished', 'Try again.'),
    'connection_lost': ('lost its sandbox connection before it finished', 'Try again.'),
    'aborted': ('aborted inside the sandbox', 'Revise the script and try again.'),
}


def _schema_attempts_result(
    *,
    last_error: str,
    completed_dispatches: list[_CompletedDispatch],
) -> dict[str, object]:
    """Build the result returned after a script hits the per-call rejected `output_schema` cap."""
    return {
        'error': (
            f'This workflow call hit the limit of {_MAX_SCHEMA_ERRORS_PER_CALL} rejected output_schema '
            'attempts. Fix the schema or call without output_schema in a new script.'
        ),
        'last_error': last_error,
        'completed': _completed_dispatch_lines(completed_dispatches),
    }


def _failure_outcome(
    failure: MontyFailure,
    capture: PrintCapture,
    *,
    budget_exhausted: bool,
    schema_attempts_exhausted: bool,
    max_agent_calls: int,
    completed_dispatches: list[_CompletedDispatch],
) -> ModelRetry | dict[str, object]:
    """The retry to raise for a failed script, or the terminal result once the sub-agent budget is spent.

    The script may catch the budget error and fail later on something else, so `budget_exhausted` --
    not the reported error -- proves this script hit the budget; under gather, the reported error may
    also be an independently surfaced failure from the same batch.
    """
    match failure.kind:
        case 'typing':
            return ModelRetry(f'Type error in workflow:\n{capture.prepend_to(failure.display)}')
        case 'syntax':  # pragma: lax no cover
            # Backstop: the type checker parses the code first.
            return ModelRetry(f'Syntax error in workflow:\n{capture.prepend_to(failure.display)}')
        case 'runtime':
            error = capture.prepend_to(failure.display)
            if budget_exhausted:
                return _budget_terminal_result(
                    max_agent_calls=max_agent_calls, last_error=error, completed_dispatches=completed_dispatches
                )
            if schema_attempts_exhausted:
                return _schema_attempts_result(last_error=error, completed_dispatches=completed_dispatches)
            return ModelRetry(f'Runtime error in workflow:\n{error}{_completed_retry_section(completed_dispatches)}')
        case _:
            # The worker, its connection, or the host failed rather than the script. Completed sub-agent
            # results are listed so the retry can reuse them as plain values.
            what, advice = _WORKER_FAILURES[worker_failure(failure)]
            if budget_exhausted:
                # The budget error tells the model to conclude, so no retry advice here.
                return _budget_terminal_result(
                    max_agent_calls=max_agent_calls,
                    last_error=f'The workflow script {what} after exhausting the sub-agent budget.',
                    completed_dispatches=completed_dispatches,
                )
            return ModelRetry(f'The workflow script {what}. {advice}{_completed_retry_section(completed_dispatches)}')


def _completed_workflow_result(
    *,
    completed_output: object,
    printed: str,
    budget_exhausted: bool,
    schema_attempts_exhausted: bool,
    max_agent_calls: int,
    completed_dispatches: list[_CompletedDispatch],
) -> object:
    """Return a normal result unless the script caught a terminal budget or schema-attempt error."""
    if budget_exhausted:
        return _budget_terminal_result(
            max_agent_calls=max_agent_calls,
            last_error='The workflow caught the budget error and completed after exhausting the sub-agent budget.',
            completed_dispatches=completed_dispatches,
        )
    if schema_attempts_exhausted:
        return _schema_attempts_result(
            last_error='The workflow caught the schema-attempt limit error and completed.',
            completed_dispatches=completed_dispatches,
        )
    return _workflow_result(completed_output, printed)


WorkflowErrorKind = Literal['type_check', 'syntax', 'runtime', 'resource_limit', 'crashed', 'disconnected', 'panic']
"""What ended a failed `run_workflow` script, as recorded in `pydantic_ai.dynamic_workflow.error_kind`."""


class _StandaloneDynamicWorkflow(AbstractCapability[Any]):
    """Stands in as the capability a `DynamicWorkflowToolset` call records for when no capability owns it."""

    telemetry_namespace = 'dynamic_workflow'


_STANDALONE_DYNAMIC_WORKFLOW = _StandaloneDynamicWorkflow()


def _recording_ctx(ctx: RunContext[AgentDepsT]) -> RunContext[AgentDepsT]:
    """`ctx` as a capability's, so `ctx.instrumentation` records with it.

    A `DynamicWorkflowToolset` used without a registered `DynamicWorkflow`, such as one registered directly in
    `Agent(toolsets=[...])` or called directly, has no owning capability, so it records for a stand-in in the
    same namespace. A durable unit's context records without a capability already.
    """
    if (
        isinstance(ctx, DurableRunContext)
        or ctx._own_capability() is not None  # pyright: ignore[reportPrivateUsage]
        or ctx._calling_capability_id() is not None  # pyright: ignore[reportPrivateUsage]
    ):
        return ctx
    return ctx._attributed_to(_STANDALONE_DYNAMIC_WORKFLOW)  # pyright: ignore[reportPrivateUsage]


def _failure_attributes(failure: MontyFailure) -> dict[str, str]:
    """What ended the script, and the sandbox limit that stopped it, as `execute_tool` span attributes."""
    kind: WorkflowErrorKind
    match failure.kind:
        case 'typing':
            kind = 'type_check'
        case 'runtime':
            if (limit := exceeded_sandbox_limit(failure)) is not None:
                return {
                    'pydantic_ai.dynamic_workflow.error_kind': 'resource_limit',
                    'pydantic_ai.dynamic_workflow.limit': limit,
                }
            kind = 'runtime'
        case 'syntax' | 'crashed' | 'disconnected' | 'panic':
            kind = failure.kind
        case 'other' | 'not_stored':  # pragma: no cover - re-raised, or never from a script's own session
            raise AssertionError(f'unexpected workflow failure: {failure.kind}')
    return {'pydantic_ai.dynamic_workflow.error_kind': kind}


def _dispatched_call(
    agent_name: str, kwargs: Mapping[str, object], *, allow_output_schema: bool
) -> tuple[str, type[JsonSchemaValue] | None]:
    """The `task` a sandbox call to sub-agent `agent_name` passed, and the output type its `output_schema` asks for."""
    # Monty does not validate kwargs against the sandbox signature at runtime, and the static
    # check can be evaded through `Any` (e.g. `json.loads` results) -- so check here: a dropped
    # extra kwarg or a wrong-typed argument would otherwise run the sub-agent on silently-wrong
    # input. Each raises before the budget is touched.
    if 'task' not in kwargs:
        raise TypeError(f'{agent_name}() missing required keyword argument: task')
    accepted = ['task', 'output_schema'] if allow_output_schema else ['task']
    extra = sorted(set(kwargs) - set(accepted))
    if extra:
        raise TypeError(
            f'{agent_name}() got unexpected keyword argument(s): {", ".join(extra)}; only {" and ".join(accepted)}'
        )
    task = kwargs['task']
    if not isinstance(task, str):
        raise TypeError(f'{agent_name}() task must be a string, got {type(task).__name__}')
    schema = kwargs.get('output_schema')
    if schema is None:
        return task, None
    try:
        return task, output_schema_type(schema)
    except ValueError as exc:
        raise TypeError(f'{agent_name}() output_schema is not usable: {exc}') from exc


async def _run_recorded(run: Callable[[], Awaitable[object]]) -> dict[str, Any]:
    """Run one sub-agent with its failure carried as data, so its branch records it rather than failing."""
    try:
        return {'output': await run()}
    except RuntimeError as exc:
        return {'error': str(exc)}


@dataclass(frozen=True)
class WorkflowAgent(Generic[AgentDepsT]):
    """One sub-agent exposed to the orchestration script as an async function.

    `WorkflowAgent` is the per-use-site override for when the agent's own `name`
    or `description` is not what this workflow should show, such as renaming the
    sandbox function or re-describing the agent for this catalog. Passing a bare
    agent to `DynamicWorkflow(agents=[...])` is equivalent to `WorkflowAgent(agent)`.
    """

    agent: AbstractAgent[AgentDepsT, object]
    """The sub-agent to run when the script calls this function."""

    name: str | None = None
    """Sandbox function name; must be a valid Python identifier and unique across the
    workflow. Falls back to the agent's `name`."""

    description: str | None = None
    """Description shown to the model in the sub-agent catalog, rendered as the sandbox
    function's docstring. An explicit value, including `''`, overrides the agent's own
    `description`. When neither is set, the model sees only the bare signature."""

    allow_output_schema: bool = False
    """Let the script pass `output_schema`, an object JSON schema that replaces the agent's
    `output_type` for that call. The returned dict is validated against the schema, and the agent's
    own output type, including any validation it does, is bypassed for the call."""

    def __post_init__(self) -> None:
        if self.allow_output_schema and importlib.util.find_spec('jsonschema') is None:
            raise UserError(
                '`WorkflowAgent(allow_output_schema=True)` validates outputs with the `jsonschema` package. '
                'Install it with `pip install "pydantic-ai-harness[dynamic-workflow]"`.'
            )

    @property
    def resolved_name(self) -> str | None:
        """The sandbox function name: the explicit `name`, else the agent's `name`."""
        return self.name or self.agent.name

    @property
    def resolved_description(self) -> str | None:
        """The catalog description: the explicit `description`, else the agent's own `description`.

        An explicit empty string hides the agent's own description.
        """
        return self.description if self.description is not None else self.agent.description


def validate_workflow_agent(entry: WorkflowAgent[AgentDepsT], existing_names: set[str]) -> str:
    """Validate one sub-agent entry against the names already taken."""
    name = entry.resolved_name
    if not name:
        raise UserError(
            'DynamicWorkflow sub-agent has no `name` and its agent has no `name`; '
            'set `WorkflowAgent(name=...)` so it can be exposed as a sandbox function.'
        )
    if not _is_python_identifier(name):
        raise UserError(
            f'DynamicWorkflow sub-agent name {name!r} cannot be exposed as a sandbox function: '
            'it must be a Python identifier that is not a reserved keyword. Rename it.'
        )
    if name in existing_names:
        raise UserError(f'DynamicWorkflow has two sub-agents named {name!r}; names must be unique.')
    return name


def validate_workflow_settings(
    *,
    max_agent_calls: int,
    resource_limits: WorkflowResourceLimits | Literal['unlimited'] | None,
    monty_sandbox: MontySandbox | None,
) -> None:
    """Reject settings the toolset cannot run with, so the error points at the constructor call."""
    if max_agent_calls < 1:
        raise UserError('DynamicWorkflow `max_agent_calls` must be at least 1.')
    _resolve_resource_limits(resource_limits)
    check_monty_sandbox(monty_sandbox)


def index_workflow_agents(
    agents: Sequence[WorkflowAgent[AgentDepsT]],
) -> dict[str, WorkflowAgent[AgentDepsT]]:
    """Index validated sub-agent entries by resolved sandbox name."""
    if not agents:
        raise UserError('DynamicWorkflow requires at least one sub-agent in `agents`.')
    by_name: dict[str, WorkflowAgent[AgentDepsT]] = {}
    existing_names: set[str] = set()
    for entry in agents:
        name = validate_workflow_agent(entry, existing_names)
        existing_names.add(name)
        by_name[name] = entry
    return by_name


def _refuse_unbounded_scripts() -> None:
    """Raise in replayed orchestrator code that nothing bounds, where a script would have no time limit."""
    if (unbounded := unbounded_replay_engine()) is not None:
        raise UserError(
            f"`DynamicWorkflow` can't run scripts in this {unbounded.engine_name} "
            f'{unbounded.durable_container_noun}: {unbounded.engine_name} replays orchestrator code, so a '
            'script there has no time limit, and nothing stops one that computes forever. See '
            'https://github.com/pydantic/pydantic-ai/issues/14974.'
        )


@dataclass(kw_only=True)
class DynamicWorkflowToolset(AbstractToolset[AgentDepsT]):
    """Single-tool toolset that runs sub-agent orchestration scripts in a Monty sandbox."""

    agents: list[WorkflowAgent[AgentDepsT]]
    """Sub-agents callable from the orchestration script, each as an async function.

    `DynamicWorkflow.reveal()` is the only supported way to add a sub-agent mid-run.
    The toolset observes appends to this list as the reveal channel. Any entry that
    arrives invalid is a contract violation that raises."""

    tool_name: str = 'run_workflow'
    """Name of the tool exposed to the model."""

    max_agent_calls: int = 50
    """Maximum total sub-agent runs per agent run (an exact, host-enforced ceiling)."""

    max_retries: int = 3
    """Maximum retries for the `run_workflow` tool (syntax/runtime errors count as retries)."""

    forward_usage: bool = True
    """Share the parent run's `usage` accumulator with sub-agents. See
    `DynamicWorkflow.forward_usage` for what is and is not forwarded."""

    inherit_model: bool = False
    """Run every sub-agent with the parent run's resolved model instead of its constructed model.
    See `DynamicWorkflow.inherit_model` for when to use this."""

    sub_agent_usage_limits: UsageLimits | None = None
    """`UsageLimits` applied to every sub-agent run, replacing the parent run's limits or Pydantic AI's default.
    See `DynamicWorkflow.sub_agent_usage_limits` for the budgeting semantics."""

    resource_limits: WorkflowResourceLimits | Literal['unlimited'] | None = None
    """Sandbox limits guarding the orchestration script's own memory (not sub-agents).
    See `DynamicWorkflow.resource_limits` for the `None`/`'unlimited'`/partial-dict semantics."""

    call_scheduler: Callable[[RunContext[AgentDepsT]], WorkflowCallScheduler] | None = None
    """Creates the scheduler that decides when each script's sub-agent calls start.
    See `DynamicWorkflow.call_scheduler`."""

    monty_sandbox: MontySandbox | None = field(default=None, repr=False)
    """Where the orchestration script runs: a Monty server URL or a function that returns the remote pool.
    See `DynamicWorkflow.monty_sandbox`."""

    toolset_id: str | None = None
    """Stable toolset id; defaults to the tool name."""

    owning_capability: AbstractCapability[AgentDepsT] | None = None
    """The `DynamicWorkflow` capability this toolset belongs to, when capability-provided.

    Used to resolve whether the capability is visible to the model on the current step (deferred
    and unloaded means hidden), by identity against the run's capability registry -- ids cannot be
    used for this, because an id-less capability is registered under a run-generated key and a
    wrapper capability is registered in place of what it wraps. `None` (a toolset used directly,
    outside any capability) is always visible."""

    # Per-run count of sub-agent calls; reset on `for_run`.
    _call_count: int = field(default=0, init=False, repr=False)

    # Sub-agents indexed by resolved sandbox name; seeded from `agents` in `__post_init__` and
    # extended in place as runtime appends to `agents` are revealed (`_reveal_pending`).
    _by_name: dict[str, WorkflowAgent[AgentDepsT]] = field(init=False, repr=False)

    # Names rendered in the run-start catalog. Later entries require reveal announcements.
    _baseline_names: frozenset[str] = field(init=False, repr=False)

    # Reveal announcements queued during the current step but not yet present in message history.
    _in_flight_announcements: set[str] = field(default_factory=set[str], init=False, repr=False)
    _announcement_step: int | None = field(default=None, init=False, repr=False)

    # Tool description, frozen at run start. Rendered from the agents present when the run began
    # and never re-rendered after a reveal, so the description -- and thus the prompt-cache
    # prefix -- never changes mid-run.
    _description: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.resource_limits = renamed_duration_limit(self.resource_limits, 'DynamicWorkflowToolset')
        validate_workflow_settings(
            max_agent_calls=self.max_agent_calls, resource_limits=self.resource_limits, monty_sandbox=self.monty_sandbox
        )
        self._rebuild()

    def _rebuild(self) -> None:
        """Rebuild the name index and the frozen tool description from the current `agents`.

        Unusable entries raise `UserError`. `DynamicWorkflow.__post_init__` and
        `DynamicWorkflow.reveal()` validate entries eagerly, so this fails only when the
        lower-level toolset list was mutated outside those APIs.
        """
        by_name = index_workflow_agents(self.agents)
        self._by_name = by_name
        self._baseline_names = frozenset(by_name)
        self._in_flight_announcements = set[str]()
        self._announcement_step = None
        self._description = _render_catalog(by_name, max_agent_calls=self.max_agent_calls)

    @property
    def id(self) -> str | None:
        return self.toolset_id or self.tool_name

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> Self:
        """Fresh instance per run so the sub-agent-call budget is per-run.

        Clone shallowly, keeping `agents` shared so reveals stay visible to this run,
        reset the per-run call budget, and rebuild the per-run index. Entries are
        validated eagerly by `DynamicWorkflow.__post_init__` and `DynamicWorkflow.reveal()`,
        so a strict rebuild here cannot fail unless this list was mutated outside those
        APIs. That is unsupported and fails fast.
        """
        clone = copy.copy(self)
        clone._call_count = 0
        clone._rebuild()
        return clone

    def _fold_reveals(self, ctx: RunContext[AgentDepsT]) -> None:
        """Fold sub-agents appended to `agents` since the run started into the name index.

        Diffs the live `agents` list against the names already known (`_by_name`, which holds the
        baseline plus anything revealed so far) and folds each newcomer in so `dispatch` resolves
        it. Revealed entries absent from visible post-compaction history are announced again. The
        frozen `_description` is untouched, so the cached prompt prefix is unaffected.

        A newcomer whose name is missing, invalid, or already taken by a different
        sub-agent is a contract violation and raises `UserError`.

        Synchronous and await-free between snapshotting `agents` and mutating `_by_name`, so a
        concurrently-running `dispatch` never observes a half-revealed agent -- the same
        await-free-critical-section reasoning that keeps `max_agent_calls` exact under fan-out.
        """
        if self._announcement_step != ctx.run_step:
            self._in_flight_announcements.clear()
            self._announcement_step = ctx.run_step
        visible_announcements = _visible_revealed_agents(ctx.messages, self.tool_name)

        for entry in tuple(self.agents):
            name = entry.resolved_name
            existing = self._by_name.get(name) if name else None
            if existing is entry:
                assert name is not None
                if (
                    name in self._baseline_names
                    or name in visible_announcements
                    or name in self._in_flight_announcements
                ):
                    continue
            else:
                name = validate_workflow_agent(entry, set(self._by_name))
                self._by_name[name] = entry
            self._in_flight_announcements.add(name)
            catalog = self._catalog_through(name)
            try:
                ctx.enqueue(
                    _reveal_announcement(
                        name,
                        catalog,
                        self.tool_name,
                        explain_output_schema=entry.allow_output_schema
                        and not any(other.allow_output_schema for known, other in catalog.items() if known != name),
                    )
                )
            except UserError as exc:
                warnings.warn(
                    f'DynamicWorkflow revealed sub-agent {name!r}, but could not enqueue its announcement: '
                    f'{exc}. It is callable in this run, but the model will not see the reveal message.',
                    stacklevel=2,
                )

    def _visible_to_model(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Whether this toolset's capability is visible to the model on this step.

        A deferred capability's toolset still gets `get_tools` calls while unloaded (its tool
        is indexed for `load_capability`/`search_tools`), but announcing a reveal then would
        leak the sub-agent signature into the conversation while the catalog is still hidden.

        The owning capability is resolved against the run's registry by identity, unwrapping
        `WrapperCapability` chains -- a wrapper over a leaf capability is registered in place of
        the leaf, and its `defer_loading`/registry id are what core keys loading on. Matching by
        id instead would misfire both ways: an id-less capability is registered under a
        run-generated key (so a lookup by tool name can hit an unrelated capability), and a
        deferred wrapper hides a non-deferred inner capability. No registry match (a toolset used
        directly, outside any capability) means always visible.
        """
        owner = self.owning_capability
        if owner is None:
            return True
        for capability_id, registered in ctx.capabilities.items():
            candidate: AbstractCapability[AgentDepsT] | None = registered
            while candidate is not None:
                if candidate is owner:
                    if registered.defer_loading is not True:
                        return True
                    return capability_id in ctx.loaded_capability_ids
                candidate = candidate.wrapped if isinstance(candidate, WrapperCapability) else None
        return True

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        # Workflows do not nest: a sub-agent running inside a workflow script is not offered its own.
        if _in_workflow.get():
            return {}
        # Skip reveal processing while the capability is deferred and unloaded: the newcomers
        # stay pending in `agents` and are folded in and announced on the first step after the
        # model loads the capability.
        if self._visible_to_model(ctx):
            self._fold_reveals(ctx)
        return {
            self.tool_name: ToolsetTool(
                toolset=self,
                tool_def=ToolDefinition(
                    name=self.tool_name,
                    description=self._description,
                    parameters_json_schema=_WORKFLOW_ARGS_JSON_SCHEMA,
                    metadata={'code_arg_name': 'code', 'code_arg_language': 'python'},
                    sequential=True,
                ),
                max_retries=self.max_retries,
                args_validator=_WORKFLOW_ARGS_VALIDATOR,
            )
        }

    async def _run_one(
        self,
        agent_name: str,
        task: str,
        ctx: RunContext[AgentDepsT],
        branches: _LambdaBranches | None = None,
        output_type: type[JsonSchemaValue] | None = None,
    ) -> Any:
        """Run one sub-agent against the shared per-run budget.

        The budget check + increment must stay suspension-free: there must be no `await`
        between them. asyncio only switches tasks at suspension points, so an await-free
        check-then-increment is atomic across the concurrently-gathered dispatches, which
        is what makes `max_agent_calls` an exact ceiling under fan-out. Insert an `await`
        here (e.g. an async permission check) and the count can race past the limit; you
        would then need an explicit reservation instead.

        This exists precisely because `usage_limits` cannot give an exact ceiling here:
        core's own limit check is split from its increment by the model-request `await`
        (a TOCTOU race -- N gathered sub-agents all pass the check before any increments;
        measured ~20x overshoot). Until the run loop reserves before requesting, tree-wide
        caps stay best-effort (see `forward_usage` / `sub_agent_usage_limits` docstrings).
        """
        if self._call_count >= self.max_agent_calls:
            raise _BudgetExhaustedError(self.max_agent_calls)
        self._call_count += 1
        agent = self._by_name[agent_name].agent
        # Also suspension-free: concurrent dispatches join the batch in dispatch order.
        run = partial(self._run_sub_agent, agent_name, task, ctx, output_type)
        branch = branches.submit(agent, partial(_run_recorded, run)) if branches else None
        if branch is not None:
            recorded = await branch
            if 'error' in recorded:
                raise RuntimeError(recorded['error'])
            return recorded['output']
        parent = BaseDurabilityCapability.from_run_context(ctx)
        if parent is None or not parent.in_durable_context:
            return await run()
        # A delegate without durability of its own still runs in the parent's container, where tools it calls may
        # record steps, so it gets a unit of the parent's.
        found = _unit_durability(ctx, agent)
        engine = found[0] if found is not None else parent
        # Named by the parent run, in dispatch order, before the call first waits, so concurrent calls' units keep
        # their results; the delegate's name keeps different delegates' units apart. A unit shares the parent's live
        # usage, so limits see every sibling's spending, as without one.
        key = parent.next_concurrent_unit_key(ctx, f'sub-agent-{agent_name}')
        try:
            runner = await engine.dispatch_concurrent_unit(ctx, key)
            return await (runner(run) if runner is not None else run())
        except Exception as exc:
            # The sub-agent's own error, as `_run_sub_agent` raised it, even unpickled from the unit's result, is safe
            # for the model; the engine's own, such as a checkpoint mismatch naming internal steps, stays on the host.
            if isinstance(exc, _SubAgentError):
                raise
            raise _model_safe_error(agent_name, exc) from exc

    async def _run_sub_agent(
        self,
        agent_name: str,
        task: str,
        ctx: RunContext[AgentDepsT],
        output_type: type[JsonSchemaValue] | None,
    ) -> Any:
        """Run one sub-agent, with `output_type` replacing its own, and return its output as JSON-compatible data."""
        # `ctx.model` is an `AbstractModel`; only a request-response `Model` can drive a sub-agent
        # run. A realtime run's model isn't one, so fall back to the sub-agent's own default rather
        # than forwarding a model it cannot run with. Bind to a local, then `cast` to recover
        # `Model[Any]` from the generic `Model` (which `isinstance` narrows to `Model[Unknown]`),
        # mirroring core's own `reinject_system_prompt` idiom.
        ctx_model = ctx.model
        inherited_model = cast('Model[Any]', ctx_model) if self.inherit_model and isinstance(ctx_model, Model) else None
        serving_model = ServingModelRecorder()
        usage_limits = self.sub_agent_usage_limits
        if usage_limits is None and self.forward_usage:
            # Shared usage is checked against the parent's limits, so they bound the whole tree.
            usage_limits = ctx.usage_limits
        # Interim: a general hook for capabilities to pass themselves on to child runs (#13135) replaces this.
        deny = find_deny_unanswered(ctx)
        run = partial(
            self._by_name[agent_name].agent.run,
            task,
            deps=ctx.deps,
            model=inherited_model,
            usage=ctx.usage if self.forward_usage else None,
            usage_limits=usage_limits,
            capabilities=[serving_model, *([deny] if deny is not None else [])],
        )
        try:
            # Without a schema, `output_type` is left out: core rejects it on an agent with output validators.
            result = await (run() if output_type is None else run(output_type=output_type))
            reason = resumable_output_reason(result.output)
            if reason is None:
                return to_jsonable_python(result.output)
            # The script can't check on a request the sub-agent left pending, so it's cancelled.
            await cancel_pending_output(result.output, serving_model)
        except Exception as exc:
            raise _model_safe_error(agent_name, exc, output_type) from exc
        raise _SubAgentError(
            f'sub-agent {agent_name!r} {reason}; a workflow script cannot resume it, '
            'so do the task another way, or without this sub-agent'
        )

    def _build_type_check_stubs(self) -> str:
        """Render sub-agent signatures as stubs for Monty's static type checker.

        Fed to `checkout(type_check=True, type_check_stubs=...)`, they let `feed_start`
        reject a positional `task`, a misspelled function, or a wrong-typed argument
        before the script runs -- costing a retry but no sub-agent budget. Each
        `run_workflow` call is a fresh sandbox with no accumulated state, so the check
        is always sound.

        Every sub-agent is rendered as the model was shown it: the baseline as in the frozen tool
        description, and each revealed agent as in its announcement, so a type name the model read
        is the one the checker knows.
        """
        baseline = {name: entry for name, entry in self._by_name.items() if name in self._baseline_names}
        parts = ['import asyncio\nfrom typing import Any, TypedDict, NotRequired, Literal, overload']
        parts.extend(_signature_blocks(baseline, list(baseline), body=_STUB_BODY))
        for name in self._by_name:
            if name not in self._baseline_names:
                parts.extend(_signature_blocks(self._catalog_through(name), [name], body=_STUB_BODY))
        return '\n\n'.join(parts)

    def _catalog_through(self, name: str) -> dict[str, WorkflowAgent[AgentDepsT]]:
        """The sub-agents known when `name` was revealed: those before it in reveal order, and itself."""
        names = list(self._by_name)
        return {known: self._by_name[known] for known in names[: names.index(name) + 1]}

    def _schedule(
        self,
        ctx: RunContext[AgentDepsT],
        dispatch: DispatchFn,
        branches: _LambdaBranches | None,
        *,
        sequential: bool,
    ) -> tuple[DispatchFn, Callable[[], Awaitable[None]] | None]:
        """The executor's `dispatch` and `flush`, routed through `call_scheduler` when one is set."""
        # Exclusive: under `global_sequential`, calls start only after `flush`, one at a time in
        # dispatch order, so neither the Lambda batch nor a scheduler applies.
        if sequential:
            return dispatch, None
        flush = branches.flush if branches is not None else None
        if self.call_scheduler is None:
            return dispatch, flush
        return _apply_scheduler(self.call_scheduler(ctx), dispatch, flush)

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT], tool: ToolsetTool[AgentDepsT]
    ) -> Any:
        _refuse_unbounded_scripts()
        code = tool_args['code']
        failure_attributes: dict[str, str] = {}
        budget_exhausted = False
        schema_attempts_exhausted = False
        completed_dispatches: list[_CompletedDispatch] = []
        schema_guard = _CallSchemaGuard(self.max_agent_calls)

        async def dispatch(agent_name: str, kwargs: dict[str, Any]) -> Any:
            nonlocal budget_exhausted, schema_attempts_exhausted
            try:
                task, output_type = schema_guard.parse(
                    agent_name,
                    kwargs,
                    allow_output_schema=self._by_name[agent_name].allow_output_schema,
                    call_count=self._call_count,
                )
                output = await self._run_one(agent_name, task, ctx, branches, output_type)
            except _BudgetExhaustedError:
                budget_exhausted = True
                raise
            except _SchemaAttemptsExhaustedError:
                schema_attempts_exhausted = True
                raise
            completed_dispatches.append(_CompletedDispatch(agent_name=agent_name, task=task, result=output))
            return output

        in_temporal = in_temporal_workflow()
        bridge = _lambda_bridge()
        branches = _LambdaBranches(bridge, self.tool_name) if bridge is not None else None
        # Without Lambda's branches, concurrent sub-agents on an engine that can't scope their units, such as a DBOS
        # workflow recorded before units, run one at a time, as they did when it was recorded.
        sequential = branches is None and any(
            [await _cannot_run_concurrently(ctx, w.agent) for w in self._by_name.values()]
        )
        scheduled_dispatch, flush = self._schedule(ctx, dispatch, branches, sequential=sequential)
        configured = _resolve_resource_limits(self.resource_limits)
        limits = replay_safe_limits(configured, replayed=in_temporal)
        capture = PrintCapture()
        type_check_stubs = self._build_type_check_stubs()
        in_workflow_token = _in_workflow.set(True)
        monty = MontyRunState(sandbox=self.monty_sandbox)
        try:
            session = await monty.get_session(
                type_check=True, type_check_stubs=type_check_stubs, limits=limits, use_portal=in_temporal
            )
            # `_by_name` is not mutated while a script executes (reveals land in `get_tools`,
            # which does not interleave with `call_tool`), so it is a stable name registry for
            # the whole script.
            executor = MontyExecutor(
                dispatch=scheduled_dispatch,
                valid_names=self._by_name,
                flush=flush,
                global_sequential=sequential,
                portal=monty.portal,
                max_sleep_seconds=configured.get('max_feed_duration_secs'),
            )
            try:
                completed = await executor.run(partial(session.feed_start, code, print_callback=capture.callback))
            except BaseException as exc:
                failure = MontyFailure.from_error(exc)
                if failure is None or failure.kind == 'other':
                    # An interruption such as cancellation, or a host error such as a call scheduler's `flush` or
                    # the Lambda bridge's `flush`: the caller handles it, and its text never reaches the model.
                    raise
                failure_attributes = _failure_attributes(failure)
                outcome = _failure_outcome(
                    failure,
                    capture,
                    budget_exhausted=budget_exhausted,
                    schema_attempts_exhausted=schema_attempts_exhausted,
                    max_agent_calls=self.max_agent_calls,
                    completed_dispatches=completed_dispatches,
                )
                if isinstance(outcome, ModelRetry):
                    raise outcome from exc
                return outcome
        finally:
            _recording_ctx(ctx).instrumentation.annotate_tool_call(
                {'pydantic_ai.dynamic_workflow.budget_exhausted': budget_exhausted, **failure_attributes}
            )
            _in_workflow.reset(in_workflow_token)
            await monty.aclose()

        # Monty lets workflow code catch host exceptions. Exhausting the budget or schema-attempt
        # cap remains terminal even if the script catches that error and otherwise finishes normally.
        return _completed_workflow_result(
            completed_output=completed.output,
            printed=capture.joined,
            budget_exhausted=budget_exhausted,
            schema_attempts_exhausted=schema_attempts_exhausted,
            max_agent_calls=self.max_agent_calls,
            completed_dispatches=completed_dispatches,
        )
