"""Code mode toolset that runs LLM-generated Python in a Monty sandbox."""

from __future__ import annotations

import inspect
import keyword
import warnings
from collections.abc import AsyncGenerator, Awaitable, Callable, Container, Coroutine, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import islice
from typing import TYPE_CHECKING, Any, Literal, Self, TypeAlias

import anyio
from pydantic import TypeAdapter
from pydantic_core import to_json, to_jsonable_python
from typing_extensions import TypedDict, TypeIs

from pydantic_ai import AbstractToolset, RunContext, ToolDefinition, WrapperToolset
from pydantic_ai._tool_execution import NestedCallContent, NestedCallSegment
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.durable_exec import DurabilityEngineSpec
from pydantic_ai.durable_exec._capability_operation import durable_operation_dispatch
from pydantic_ai.durable_exec._patches import replay_patched
from pydantic_ai.exceptions import ModelRetry, ToolFailed, ToolRetryError, UsageLimitExceeded, UserError
from pydantic_ai.function_signature import FunctionSignature
from pydantic_ai.messages import (
    AgentStreamEvent,
    InstructionPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnContent,
    ToolReturnPart,
    _rebuild_recorded_file,  # pyright: ignore[reportPrivateUsage]
    _recording_files,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.tool_manager import ParallelExecutionMode, ToolManager
from pydantic_ai.tools import AgentDepsT, ToolSelector, matches_tool_selector
from pydantic_ai.toolsets.abstract import SchemaValidatorProt, ToolsetTool

try:
    from pydantic_monty import (
        AbstractOS,
        AsyncMontyRemote,
        ExternalModule,
        MontyComplete,
        MountDir,
        OsFunction,
        OsHandler,
        OSPolicy,
        ResourceLimits,
    )
except ImportError as _import_error:  # pragma: no cover
    raise ImportError(
        'pydantic-monty is required for CodeMode. Install it with: pip install "pydantic-ai-harness[code-mode]"'
    ) from _import_error
from pydantic_ai_harness._code_tools import (
    BLOCKED_CALL_REFUSAL,
    NestedCallOutcome,
    RunEndingError,
    can_be_sandboxed,
    contains_multimodal,
    from_native_capability,
    partition_callable_tools,
    record_nested_call,
    run_nested_call,
    sanitize_tool_name,
    schema_arg_names,
    signatures_and_conflicts,
    strictest_ui_visibility,
)
from pydantic_ai_harness._monty_exec import (
    MontyExecutor,
    MontyRunState,
    MontySandbox,
    MontyStoresNoSessions,
    MontyTurnFailed,
    MontyTurnUnavailable,
    PrintCapture,
    Snapshot,
    TurnComplete,
    TurnFeed,
    WorkerFailure,
    check_monty_sandbox,
    in_durable_task_orchestration,
    in_temporal_workflow,
    module_attrs,
    module_functions,
    replay_safe_limits,
    resolve_limits,
    unbounded_replay_engine,
    worker_failure,
)
from pydantic_ai_harness._monty_turns import (
    SANDBOX_LIMIT_MARKERS,
    MontyFailure,
    MontyTurn,
    SandboxLimit,
    TurnRequest,
    exceeded_sandbox_limit,
    model_safe_result,
)
from pydantic_ai_harness._mount_guard import requires_read_only_mounts
from pydantic_ai_harness._warn import (
    HarnessDeprecationWarning,
    renamed_duration_limit,
    renamed_selector,
    stacklevel_past_positional_shim,
    warn_argument_renamed,
)
from pydantic_ai_harness.code_mode._parts import RUN_CODE_KIND, RUN_CODE_TOOL_NAME, RunCodeArgs
from pydantic_ai_harness.code_mode._repl_store import CodeModeReplStore, PersistentRepl
from pydantic_ai_harness.guardrails._capability import input_guardrails_allow
from pydantic_ai_harness.guardrails._exceptions import GuardrailError, OutputBlocked

if TYPE_CHECKING:
    from anyio.from_thread import BlockingPortal
    from opentelemetry.util.types import AttributeValue

    from pydantic_ai_harness.code_mode._speculation import SpeculationCoordinator, SpeculativeCall

# Deprecated: a positional `(name, args, kwargs)` OS callback. Pass Monty's keyword-only `OsHandler`
# instead; this form is still accepted and will be removed in the next breaking release.
CodeModeOSCallback = Callable[[OsFunction, tuple[object, ...], dict[str, object]], object]
# Accepted by `CodeMode.os_access`: a ready-made OS implementation or a handler that decides each call.
CodeModeOS = AbstractOS | OsHandler | CodeModeOSCallback
# Accepted by `CodeMode.os_policy`: Monty's session policies, merged key by key over the defaults.
CodeModeOSPolicy = OSPolicy
# Accepted by `CodeMode.mount`: one or more host-directory mounts.
CodeModeMount = MountDir | list[MountDir]

# Bounds for the nested-call summary appended to a budget-exhaustion retry. Monty caps printed
# output at 10 MiB by raising, which suits a stream the model asked for but not a summary the
# host adds to an error, so these are separate and much smaller: the summary exists to identify
# calls, not to redeliver their payloads.
_RETRY_VALUE_PREVIEW_CHARS = 120
_RETRY_PREVIEW_ITEMS = 5
_RETRY_SUMMARY_MAX_CHARS = 2000


_DURABLE_TURNS_PATCH = 'pydantic_ai_harness.code_mode.durable_turns'
_ASYNC_SEQUENTIAL_PATCH = 'pydantic_ai_harness.code_mode.async_sequential_tools'


def monty_sandbox_from_url(
    monty_sandbox: MontySandbox | None, monty_sandbox_url: str | None, owner: str
) -> MontySandbox | None:
    """The `monty_sandbox` to use, moving the deprecated `monty_sandbox_url` into it."""
    if monty_sandbox_url is None:
        return monty_sandbox
    if monty_sandbox is not None:
        raise UserError('Pass `monty_sandbox` only; `monty_sandbox_url` is its deprecated form.')
    warn_argument_renamed(owner, 'monty_sandbox_url', 'monty_sandbox', stacklevel=5)
    return monty_sandbox_url


def _is_os_handler(os_access: CodeModeOS) -> TypeIs[AbstractOS | OsHandler]:
    """Whether `os_access` takes Monty's keyword call, rather than the deprecated positional one.

    Only a callable that takes `(name, args, kwargs)` positionally and cannot take Monty's keyword
    call counts as positional. Anything else is passed to Monty unchanged, so a malformed handler
    gets Monty's own error rather than a deprecation warning.
    """
    if isinstance(os_access, AbstractOS):
        return True
    try:
        signature = inspect.signature(os_access)
    except (TypeError, ValueError):  # pragma: no cover - builtins and some C callables have no signature
        return True
    return _binds(signature, name='os.getenv', args=(), kwargs={}, is_async=False) or not _binds(
        signature, 'os.getenv', (), {}
    )


def _binds(signature: inspect.Signature, *args: object, **kwargs: object) -> bool:
    try:
        signature.bind(*args, **kwargs)
    except TypeError:
        return False
    return True


def as_os_handler(os_access: CodeModeOS | None) -> AbstractOS | OsHandler | None:
    """Return `os_access` in the keyword-only shape Monty calls, warning once for the positional form.

    Called from the `__post_init__` of the dataclasses that take `os_access`, which store the result:
    their per-run copies re-run `__post_init__` and then see a handler that needs no warning.
    """
    if os_access is None or _is_os_handler(os_access):
        return os_access
    warnings.warn(
        'A positional `os_access(name, args, kwargs)` callback is deprecated. Accept keyword arguments '
        'instead, as `pydantic_monty.OsHandler` does: `def handler(*, name, args, kwargs, **_): ...`. '
        'The positional form will be removed in the next breaking release.',
        category=HarnessDeprecationWarning,
        # this function, `__post_init__`, the dataclass `__init__`, then the caller (plus shim when wrapped)
        stacklevel=stacklevel_past_positional_shim(4),
    )
    callback: Callable[..., object] = os_access

    def handler(*, name: OsFunction, args: tuple[Any, ...], kwargs: dict[str, Any], **_: Any) -> object:
        return callback(name, args, kwargs)

    return handler


def _downgrade_mount(mount: MountDir) -> MountDir:
    if mount.mode != 'read-write':
        return mount
    return MountDir(
        virtual_path=mount.virtual_path,
        host_path=mount.host_path,
        mode='read-only',
        write_bytes_limit=mount.write_bytes_limit,
    )


def downgrade_read_write_mounts(mount: CodeModeMount) -> CodeModeMount:
    """`mount`, with `'read-write'` mounts downgraded to `'read-only'` (`'overlay'` and `'read-only'` stay as-is)."""
    if isinstance(mount, list):
        return [_downgrade_mount(item) for item in mount]
    return _downgrade_mount(mount)


def _in_replayed_durable_code(ctx: RunContext[object]) -> bool:
    """Whether this code runs in a durable container the engine replays, where an elapsed-time limit could diverge.

    Engines that run container code once, such as Prefect and Render Workflows, keep the limit.
    """
    return ctx.durability.replays_code


def _in_temporal_agent_workflow(ctx: RunContext[object]) -> bool:
    """Whether this runs in a Temporal workflow with no durability capability active, as under `TemporalAgent`.

    TODO(v3): remove with the deprecated `TemporalAgent`, whose runs have no capability to declare an engine spec.
    """
    return not ctx.durability.active and in_temporal_workflow()


def _replaying_engine(ctx: RunContext[object]) -> tuple[str, str] | None:
    """The name of the engine replaying this code and what it calls that code, or `None` where nothing replays it.

    There an elapsed-time limit could make a replay diverge, so `CodeMode` drops it: this is the one gate for both
    dropping the limit and warning that it's dropped. Read from `ctx.durability`, which names the engine for messages,
    and the name keys the once-per-engine warning.
    """
    durability = ctx.durability
    # The `is not None` checks only narrow the types: `replays_code`, `name` and `container_noun` read the same
    # engine spec, so when it replays code both nouns are set.
    if (
        _in_replayed_durable_code(ctx)
        and (name := durability.name) is not None
        and (container := durability.container_noun) is not None
    ):
        return name, container
    if _in_temporal_agent_workflow(ctx):
        # The deprecated `TemporalAgent` attaches no durability capability, but the limit is dropped all the same.
        return _TEMPORAL_AGENT_ENGINE
    return None


_TEMPORAL_AGENT_ENGINE: tuple[str, str] = ('Temporal', 'workflow')
"""`TEMPORAL_ENGINE_SPEC`'s engine name and container noun, for the deprecated `TemporalAgent`.

Spelled out so this module doesn't import Temporal's package, which needs `temporalio`; a Temporal test checks they
match the spec.
"""


warned_duration_ignored: set[str] = set()
"""The engines whose ignored `max_duration_seconds` this process has already warned about."""


def _warn_duration_ignored(
    configured: CodeModeResourceLimits | Literal['unlimited'] | None, engine: str, container: str
) -> None:
    """Warn, once per engine per process, that an explicit `max_duration_seconds` is dropped in replayed code.

    Once per engine rather than per `CodeMode` or per run: the run copies the toolset, so an instance
    can't remember it warned, and a long-running worker would otherwise repeat the same line on every run.
    A `None` value asks for no limit, so there is nothing to ignore.
    """
    if (
        not isinstance(configured, dict)
        or configured.get('max_duration_seconds') is None
        or engine in warned_duration_ignored
    ):
        return
    warnings.warn(
        f'`max_duration_seconds` is ignored under {engine}: Code Mode runs in {container} code there, which is '
        'replayed, so a time limit could make a replay diverge. Put long-running work in a tool configured to run '
        f'as a durable unit outside the {container}.',
        category=UserWarning,
        stacklevel=2,
    )
    # After the warning: one promoted to an error must not make the next run skip it and drop the limit unannounced.
    warned_duration_ignored.add(engine)


def _blocks_thread_wakeups(ctx: RunContext[object]) -> bool:
    """Whether the durable container's event loop can't be woken from another thread, as the engine spec declares.

    Monty completes each call from a thread of its own, so there it's called through a blocking portal, which
    holds orchestrator code until the sandbox suspends. A snippet's turns therefore run in their own durable
    units where they can.
    """
    return not ctx.durability.thread_wakeable_loop or _in_temporal_agent_workflow(ctx)


def _durable_run_ending_error_types(ctx: RunContext[object]) -> tuple[type[BaseException], ...]:
    """The errors from a sandbox call that fail a durable run instead of reaching the sandbox.

    The errors the run's durable engine fails a diverged replay with, and `UserError`: a configuration
    error the model can't fix, such as an engine refusing to wait for an external event, fails the run as
    it does for a direct tool call, rather than reaching the model as a retry a `try/except` can hide.
    """
    durability = ctx.durability
    if not durability.active:
        return ()
    return (UserError, *durability.nondeterminism_error_types)


def _refuse_storeless_server(unbounded: DurabilityEngineSpec | None) -> None:
    """Raise when turns had to be activities, since the snippet would otherwise rerun in orchestrator code."""
    if unbounded is not None:
        raise UserError(
            f"The `monty_sandbox` server doesn't store sessions, which `CodeMode` needs to run each turn in its own "
            f'{unbounded.durable_unit_noun} in this {unbounded.engine_name} {unbounded.durable_container_noun}. '
            'Use a Monty server with a session store.'
        )


def _mentions_sandbox_limit(error: MontyFailure) -> SandboxLimit | None:
    """Which `CodeModeResourceLimits` limit this runtime error's wording names, or `None` for anything else.

    Derived from `SANDBOX_LIMIT_MARKERS` rather than from a check per limit, so recognising a new
    limit is a table entry and forgetting one is a test failure.

    This gates the started-call summary, so it deliberately errs toward inclusion and matches on
    Monty's wording alone. A nested tool that fails with one of these phrases in its own message is
    misread, and that costs nothing: the summary only states which calls really started, which is
    true regardless of why the snippet ended. Session resets and telemetry use the stricter
    `exceeded_sandbox_limit` instead.
    """
    for limit, marker in SANDBOX_LIMIT_MARKERS.items():
        if marker in error.message:
            return limit
    return None


def _elided(count: int, shown: int, unit: str) -> str:
    """Note how much a preview left out, or nothing when it left out nothing."""
    return f' ... ({count} {unit} total)' if count > shown else ''


def _preview(value: Any, *, nested: bool = False) -> str:
    """Render a value for an error message, cutting it before rendering rather than after.

    Rendering first and slicing after would copy the whole payload to produce 120 characters: a
    20 MB tool result cost 40 MB of allocation that way, spent while the host is already handling
    a resource failure. So each shape is cut at the source instead.

    Only the shapes a tool result or argument can take are rendered: text, bytes, and containers
    of those, one level deep. A nested container is reported by size rather than expanded, which
    bounds the work without recursing to arbitrary depth. Anything else is named by type, since
    calling `repr` on it is the unbounded allocation this exists to avoid -- a `BinaryContent`
    result would otherwise render its entire payload.
    """
    limit = _RETRY_VALUE_PREVIEW_CHARS
    items = _RETRY_PREVIEW_ITEMS
    # `isinstance` on a bare `list`/`dict` narrows to an unparameterized generic, which reads as
    # partially unknown under strict typing. Keeping an unnarrowed alias lets the checks stay
    # `isinstance`, so subclasses still match, while the element access stays typed.
    raw: Any = value
    if isinstance(value, str):
        return repr(value[:limit]) + _elided(len(value), limit, 'chars')
    if isinstance(value, (bytes, bytearray)):
        return repr(bytes(value[:limit])) + _elided(len(value), limit, 'bytes')
    if isinstance(value, (list, tuple)):
        if nested:
            return f'[{len(raw)} items]'
        rendered = ', '.join(_preview(item, nested=True) for item in raw[:items])
        return f'[{rendered}]' + _elided(len(raw), items, 'items')
    if isinstance(value, dict):
        if nested:
            return f'{{{len(raw)} items}}'
        rendered = ', '.join(
            f'{_preview(key, nested=True)}: {_preview(item, nested=True)}' for key, item in islice(raw.items(), items)
        )
        return '{' + rendered + '}' + _elided(len(raw), items, 'items')
    if value is None or isinstance(value, (int, float)):
        return repr(value)
    return f'<{type(value).__name__}>'


def _describe_calls(calls: dict[str, ToolCallPart], outcome: Callable[[str], str]) -> str:
    """One line per call, naming it with its arguments and `outcome` of its ID, inside a size cap."""
    lines: list[str] = []
    used = 0
    for call_id, call in calls.items():
        line = f'- {call.tool_name}({_preview(call.args)}) {outcome(call_id)}'
        if used + len(line) > _RETRY_SUMMARY_MAX_CHARS:
            lines.append(f'- ... and {len(calls) - len(lines)} more not shown')
            break
        lines.append(line)
        used += len(line)
    return '\n'.join(lines)


def _returned_outcome(result: ToolReturnPart) -> str:
    """How a nested call with a recorded return settled."""
    # `ToolReturnPart.outcome` also allows 'interrupted' and 'retried', but this only ever sees parts
    # recorded for nested calls, which set 'denied', or 'failed' for a nested call that raised
    # `ToolFailed`, or leave the default 'success'. Record any further outcome here rather than
    # letting it fall through and read as a return.
    if result.outcome == 'denied':
        return 'was denied and did not run'
    if result.outcome == 'failed':
        return f'failed: {_preview(result.content)}'
    return f'returned {_preview(result.content)}'


def _describe_unawaited_calls(execution: RunCodeExecution) -> str:
    """Report the nested calls the code started but never awaited, which it shows only as unresolved futures.

    The calls ran on the host regardless, so without this the model can't tell they did and repeats them.
    """
    calls = {call_id: execution.nested_calls[call_id] for call_id in execution.unawaited_call_ids}

    def outcome(call_id: str) -> str:
        if (result := execution.nested_returns.get(call_id)) is not None:
            return _returned_outcome(result)
        if (error := execution.nested_errors.get(call_id)) is not None:
            return f'failed: {_preview(str(error))}'
        return (
            'was stopped when the code finished, before it returned, and may already have applied its change: '
            'check its effect before calling it again'
        )

    if len(calls) == 1:
        header = (
            '1 nested tool call was not awaited, so the code got an unresolved future instead of its result, but it'
        )
        again = 'Calling it again'
    else:
        header = (
            f'{len(calls)} nested tool calls were not awaited, so the code got unresolved futures instead of their '
            'results, but each one'
        )
        again = 'Calling one again'
    return (
        f'{header} started anyway:\n{_describe_calls(calls, outcome)}\n'
        f'{again} repeats whatever it already did. Use `await` to get a result.'
    )


def _describe_started_calls(calls: dict[str, ToolCallPart], returns: dict[str, ToolReturnPart]) -> str:
    """Report how many nested calls started, with per-call detail inside a size cap.

    Keyed off `calls` rather than `returns` because a call that raised has no recorded return, and
    a tool can commit a side effect before raising. Those are the calls most likely to have left
    partial state, so omitting them by kind would hide exactly what the model needs to check.

    The per-call lines are bounded, so a long run drops the tail and says how many it dropped. The
    total is always exact: it is the part that survives truncation, and it is what tells the model
    the list it can see is incomplete.
    """

    def outcome(call_id: str) -> str:
        result = returns.get(call_id)
        if result is None:
            return 'did not finish, so it may have applied a partial change'
        return _returned_outcome(result)

    return (
        f'{len(calls)} nested tool calls started before execution stopped:\n'
        + _describe_calls(calls, outcome)
        + f'\nAccount for all {len(calls)} before retrying; repeating a call repeats whatever it already did.'
    )


class CodeModeResourceLimits(TypedDict, total=False):
    """Caps on the sandbox code executed by `run_code`."""

    max_duration_seconds: float
    """Sandbox execution time allowed to each `run_code` snippet; time awaiting tools does not count.

    Sleeping is not execution time, so each snippet may also sleep for up to this long in total.
    """
    max_duration_secs: float
    """Deprecated: renamed to `max_duration_seconds`."""
    max_memory: int
    max_suspensions: int
    """Cumulative host-interaction budget per session, not a per-snippet tool-call count.

    External calls, OS callbacks, name lookups and future resolutions consume this budget.
    Omission keeps Monty's finite default of 1,000; it cannot be disabled.
    """
    max_recursion_depth: int
    """Deepest sandbox call stack before `RecursionError`. Omission keeps Monty's default of 1,000; it cannot be disabled.

    Values passed to or from tools nested deeper than it arrive truncated to `'<deeply nested>'`.
    """


# Without the deprecated key, which `__post_init__` renames.
_RESOURCE_LIMIT_KEYS = frozenset(CodeModeResourceLimits.__annotations__) - {'max_duration_secs'}
_DEFAULT_RESOURCE_LIMITS: CodeModeResourceLimits = {
    'max_duration_seconds': 30,
    'max_memory': 256 * 1024 * 1024,
    'max_suspensions': 1000,
}


def _resolve_resource_limits(limits: CodeModeResourceLimits | Literal['unlimited'] | None) -> ResourceLimits:
    """Merge caller overrides onto the `run_code` backstop."""
    return resolve_limits(limits, keys=_RESOURCE_LIMIT_KEYS, defaults=_DEFAULT_RESOURCE_LIMITS)


class _RunCodeArgs(RunCodeArgs):
    # Keeps the schema title the model has always been sent; the fields come from `RunCodeArgs`.
    pass


_CODE_MODE_TOOLSET_ID = 'code_mode'
_CATALOG_INSTRUCTION_NAME = 'catalog'
_TOOL_SEARCH_NATIVE_ID = 'tool_search'
"""The `with_native` value that marks a member of the native tool search's corpus (`ToolSearchTool.kind`)."""


_Placement: TypeAlias = Literal['native', 'sandboxed', 'hidden']
"""Where `CodeModeToolset.get_tools` puts a wrapped tool: on the wire, inside `run_code`, or nowhere yet."""


def _place_hidden_tools(placements: dict[str, _Placement], tools: Mapping[str, ToolsetTool[Any]]) -> set[str]:
    """Decide which not-yet-revealed tools `run_code` will take over stay off the wire until they're revealed.

    With `dynamic_catalog`, a deferred tool that will be sandboxed once revealed is never declared natively:
    it's found through the local `search_tools` function or by loading its capability, and from then on
    appears only in the catalog, whose change is appended to history. Declaring it natively first and
    dropping the declaration on reveal would change the request's tools prefix.

    Without a local `search_tools` (the `'bm25'` and `'regex'` strategies), only the native tool search can
    find a corpus member, so a hidden one is declared for it.

    Returns the corpus members that stay native but are searched locally instead: when the selector sandboxes
    some of the Tool Search corpus and keeps the rest native, the native search would take `search_tools` off
    the wire and could only find the tools it declares. Taking the native ones out of its corpus drops the
    native search instead, so `search_tools` finds every corpus member, and a native one is revealed by
    appending it like any locally found tool. The answer depends only on the selector, not on what's been
    revealed, so it holds for the whole run.
    """
    corpus = [name for name, tool in tools.items() if tool.tool_def.with_native == _TOOL_SEARCH_NATIVE_ID]
    local_search = any(
        tool.tool_def.tool_kind == 'tool-search' and placements[name] == 'native' for name, tool in tools.items()
    )
    if not local_search:
        placements.update({name: 'native' for name in corpus if placements[name] == 'hidden'})
        return set()
    native = {name for name in corpus if placements[name] == 'native'}
    sandboxes_corpus = any(placements[name] != 'native' for name in corpus)
    return native if sandboxes_corpus else set()


def _split_by_placement(
    placements: Mapping[str, _Placement], tools: Mapping[str, ToolsetTool[AgentDepsT]], searched_locally: set[str]
) -> tuple[dict[str, ToolsetTool[AgentDepsT]], dict[str, ToolsetTool[AgentDepsT]]]:
    """The sandboxed and the native tools, taking the `searched_locally` ones out of the native search's corpus."""
    sandboxed = {name: tools[name] for name, where in placements.items() if where == 'sandboxed'}
    native = {
        name: replace(tool, tool_def=replace(tool.tool_def, with_native=None)) if name in searched_locally else tool
        for name, tool in ((name, tools[name]) for name, where in placements.items() if where == 'native')
    }
    return sandboxed, native


_RUN_CODE_ADAPTER = TypeAdapter(_RunCodeArgs)
_RUN_CODE_JSON_SCHEMA = _RUN_CODE_ADAPTER.json_schema()
_RUN_CODE_ARGS_VALIDATOR: SchemaValidatorProt = _RUN_CODE_ADAPTER.validator  # pyright: ignore[reportAssignmentType]
# Used to serialize tool return values before sending into Monty.
_TOOL_RETURN_CONTENT_TA: TypeAdapter[Any] = TypeAdapter(ToolReturnContent)

# Values Monty holds as-is. `bytes` is here because Monty carries binary payloads
# natively and JSON would utf-8 decode them, which arbitrary bytes fail. `Ellipsis`
# is here because Monty holds it and JSON has no form for it at all.
_SANDBOX_NATIVE_SCALARS = (str, bytes, bytearray, bool, int, float, type(None), type(Ellipsis))
# Leaves `_jsonable_for_sandbox` returns as they are, so they skip the call.
_PLAIN_SANDBOX_SCALARS = frozenset({str, bool, int, float, type(None)})


def _jsonable_key(key: Any) -> Any:
    """Render one mapping key the way `to_jsonable_python` renders JSON object keys.

    JSON object keys are always strings, so `_build_type_check_stubs` declares every
    mapping as `dict[str, ...]` whatever the Python key type is. Left alone, a `Decimal`
    key is rejected by Monty and an `int` key silently contradicts that stub, so a
    snippet indexing with the declared `str` raises `KeyError` at runtime.
    """
    if type(key) is str:
        return key
    (jsonable_key,) = to_jsonable_python({key: None})
    return jsonable_key


def _jsonable_for_sandbox(value: Any) -> Any:
    """Render the leaves Monty cannot hold as the JSON values the stubs describe.

    `_build_type_check_stubs` derives each stub from the tool's JSON schema, so a
    `Decimal`, `UUID` or `datetime` field is declared `str` there. A Python-mode dump
    keeps the original objects instead: Monty rejects `Decimal` and `UUID` outright,
    and a `datetime` arrives where the stub promised a `str`, so the type check passes
    and the snippet fails at runtime.

    `bytes` and `bytearray` are the deliberate exception: they cross as themselves
    rather than as the `str` their stub declares, because Monty carries binary natively
    and encoding it would change what every binary payload looks like inside the sandbox.
    """
    if isinstance(value, _SANDBOX_NATIVE_SCALARS):
        return value
    if isinstance(value, Mapping):
        return _jsonable_mapping_for_sandbox(value)  # pyright: ignore[reportUnknownArgumentType]
    if isinstance(value, (list, tuple, set, frozenset)):
        return [item if type(item) in _PLAIN_SANDBOX_SCALARS else _jsonable_for_sandbox(item) for item in value]  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
    return to_jsonable_python(value)


def _rebuild_returned_files(result: Any, record: frozenset[str]) -> Any:
    """Rebuild the file items in a snippet's result that tools handed the sandbox, so they reach the model as files.

    Only the result itself, or an item of a list or tuple it is, is rebuilt, and only if `record` holds it: a file
    nested deeper, a mapping the snippet built, and one a tool returned as data stay as they are, whatever their shape.
    """
    if isinstance(result, list | tuple):
        items = [_rebuild_recorded_file(item, record) for item in result]  # pyright: ignore[reportUnknownVariableType]
        return tuple(items) if isinstance(result, tuple) else items
    return _rebuild_recorded_file(result, record)


def _jsonable_mapping_for_sandbox(value: Mapping[Any, Any]) -> dict[Any, Any]:
    """`_jsonable_for_sandbox` for a mapping, refusing two keys that render as the same JSON key."""
    jsonable: dict[Any, Any] = {}
    for key, item in value.items():
        jsonable_key = _jsonable_key(key)
        if jsonable_key in jsonable:
            raise UserError(
                f'A tool returned a mapping where key {key!r} renders as the JSON key '
                f'{jsonable_key!r}, which an earlier key already produced. The sandbox holds '
                'one entry per JSON key, so one of the two values would be dropped.'
            )
        jsonable[jsonable_key] = item if type(item) in _PLAIN_SANDBOX_SCALARS else _jsonable_for_sandbox(item)
    return jsonable


# Every module the sandbox imports, as `test_advertised_modules_cover_every_importable_module` checks against
# Monty. The `run_code` description lists them, and `check_external_modules` refuses their top-level names, since
# `import math` reaches Monty's module, never an external one of that name.
_SANDBOX_MODULES = (
    'sys',
    'typing',
    'asyncio',
    'math',
    'json',
    're',
    'unicodedata',
    'datetime',
    'time',
    'random',
    'os',
    'pathlib',
    'collections',
    'itertools',
    'functools',
    'dataclasses',
    'copy',
    'base64',
    'binascii',
    'bisect',
    'csv',
    'decimal',
    'fnmatch',
    'hashlib',
    'os.path',
    'tomllib',
    'annotationlib',
    'colorsys',
    'keyword',
    'stat',
    'statistics',
)

_RUN_CODE_DESCRIPTION_HEAD = f"""\
Write and run Python code in a sandboxed environment.

The sandbox uses Monty, a subset of Python. Key restrictions:
- **No third-party libraries**: only the standard library modules listed below can be used
- **Importable standard library modules**: {', '.join(f'`{name}`' for name in _SANDBOX_MODULES)}. These must be imported before use, just like in regular Python."""

# Timing/OS restriction line, swapped depending on what host access the agent
# configured. Three states, because `mount` and `os` enable different things:
# a `mount` only exposes filesystem paths, while environment and clock calls
# require an `os` handler.
_SLEEP_SENTENCE = '`time.sleep` and `asyncio.sleep` really wait.'
_POLICY_CLOCK_SENTENCE = f'`datetime.datetime.now()`, `datetime.date.today()`, and `time.time()` read the clock configured for this sandbox. {_SLEEP_SENTENCE}'
_NO_OS_RESTRICTION = (
    '- **No filesystem, environment, or clock**: `pathlib.Path` I/O, `os.getenv`/`os.environ`, '
    '`datetime.datetime.now()`, `datetime.date.today()`, and `time.time()` are unavailable here '
    '(no filesystem mount or OS handler is configured). `os` and `pathlib` import successfully, but '
    f'their I/O operations are not supported in this configuration. {_SLEEP_SENTENCE}'
)
_MOUNT_ONLY_NOTE = (
    '- **Mounted filesystem access**: `pathlib.Path` operations under the configured mount '
    'point(s) are routed to the host. `os.getenv`/`os.environ`, `datetime.datetime.now()`, '
    f'`datetime.date.today()`, and `time.time()` remain unavailable. {_SLEEP_SENTENCE}'
)
_OS_ENABLED_NOTE = (
    '- **Configured OS access**: `pathlib.Path` operations, `os.getenv`/`os.environ`, '
    '`datetime.datetime.now()`, `datetime.date.today()`, and `time.time()` are routed to the OS '
    f'handler configured for this agent (availability depends on that configuration). {_SLEEP_SENTENCE}'
)
# The variants used when `os_policy` gives the sandbox a clock of its own: the notes above without
# their "clock unavailable" or "clock routed to the handler" claim, plus the clock sentence.
_NO_OS_WITH_CLOCK_NOTE = (
    '- **No filesystem or environment**: `pathlib.Path` I/O and `os.getenv`/`os.environ` are unavailable here '
    '(no filesystem mount or OS handler is configured). `os` and `pathlib` import successfully, but their I/O '
    f'operations are not supported in this configuration. {_POLICY_CLOCK_SENTENCE}'
)
_MOUNT_ONLY_WITH_CLOCK_NOTE = (
    '- **Mounted filesystem access**: `pathlib.Path` operations under the configured mount '
    f'point(s) are routed to the host. `os.getenv`/`os.environ` remain unavailable. {_POLICY_CLOCK_SENTENCE}'
)
_OS_ENABLED_WITH_CLOCK_NOTE = (
    '- **Configured OS access**: `pathlib.Path` operations and `os.getenv`/`os.environ` are routed to the OS '
    f'handler configured for this agent (availability depends on that configuration). {_POLICY_CLOCK_SENTENCE}'
)
_MOUNT_LIFETIME_NOTE = (
    "- **Mount write lifetime**: writes through a `mode='overlay'` mount last only for the current "
    "`run_code` call. Use `mode='read-write'` when later calls need to read those writes."
)

_RUN_CODE_DESCRIPTION_TAIL = """\
- **No `import *`**: wildcard imports are not supported

State is preserved between calls (REPL-style). Set `restart: true` to reset state.

The last expression's value is automatically captured as the return value -- you do **not** need to \
`print()` it. End the snippet with the value to return as a bare expression. A final assignment stores \
the value but does not return it. A final expression that evaluates to `None` is treated as no result. \
Without a non-`None` final expression or print output, `run_code` returns `{}`. For example:

```python
result = some_expression
result
```

Avoid `print()` for return values as it produces Python string representations, not structured data. \
Use `print()` only for supplementary logging or debug output.

Returns a non-`None` last expression's value directly when nothing is printed. With `print()` output \
and no non-`None` final expression, returns `{"output": "<printed text>"}`. With `print()` output and a \
plain, non-`None` final expression, returns \
`{"output": "<printed text>", "result": <last expression>}`. With `print()` output and a multimodal \
final expression, returns a list with the printed text followed by the native content.\
"""


def _policy_has_clock(os_policy: CodeModeOSPolicy | None) -> bool:
    """Whether `os_policy` gives the sandbox a clock of its own rather than routing it to `os_access`."""
    return os_policy is not None and os_policy.get('datetime', 'call_host') != 'call_host'


def _module_stubs(modules: Mapping[str, ExternalModule]) -> dict[str, str | None]:
    """Each module in `modules` and each of its submodules, by dotted name, with its `.pyi` stubs."""
    return {name: module.stubs for name, module, _ in module_attrs(modules)}


def check_external_modules(modules: Mapping[str, ExternalModule]) -> None:
    """Reject module names the sandbox can't import, and modules without the stubs the model and type checker read."""
    for name in modules:
        if not name.isidentifier() or keyword.iskeyword(name):
            raise UserError(
                f'`external_modules` key {name!r} is not a module name. '
                'Use a top-level name and nest submodules as `ExternalModule` attributes.'
            )
        if name in _SANDBOX_MODULES:
            raise UserError(
                f'`external_modules` key {name!r} names a module Monty already provides, '
                'so the sandbox would import that one. Pick another name.'
            )
    if missing := [name for name, stubs in _module_stubs(modules).items() if not stubs]:
        raise UserError(
            '`external_modules` entries need `.pyi` stubs, which the model and the type checker read. '
            f'Missing for: {", ".join(map(repr, missing))}. Pass them as `ExternalModule(..., stubs=...)`.'
        )


def _host_modules_note(modules: Mapping[str, ExternalModule]) -> str:
    """The `run_code` description line that tells the model which host modules it can import, with their stubs."""
    if not modules:
        return ''
    blocks = '\n\n'.join(f'# {name}\n{stubs}' for name, stubs in _module_stubs(modules).items())
    return (
        '- **Host modules**: these modules can also be imported, and their functions run on the host, '
        f'outside the sandbox:\n\n```python\n{blocks}\n```'
    )


def _base_description(*, has_os: bool, has_mount: bool, has_clock: bool, host_modules: str) -> str:
    """Assemble the `run_code` base description with the right OS-access restriction line.

    `os` routes environment, clock, and filesystem calls; a `mount` alone only
    exposes filesystem paths, so a mount-only sandbox must not advertise env or
    clock access (the model would generate calls that fail and burn retries).
    `has_clock` says `os_policy` gives the sandbox a clock of its own, which the
    note then advertises instead of calling it unavailable or routed to `os`.
    `host_modules` is the `external_modules` line, empty without any.
    """
    if has_os:
        restriction = _OS_ENABLED_WITH_CLOCK_NOTE if has_clock else _OS_ENABLED_NOTE
    elif has_mount:
        restriction = _MOUNT_ONLY_WITH_CLOCK_NOTE if has_clock else _MOUNT_ONLY_NOTE
    else:
        restriction = _NO_OS_WITH_CLOCK_NOTE if has_clock else _NO_OS_RESTRICTION
    if has_mount:
        restriction = f'{restriction}\n{_MOUNT_LIFETIME_NOTE}'
    if host_modules:
        restriction = f'{restriction}\n{host_modules}'
    return f'{_RUN_CODE_DESCRIPTION_HEAD}\n{restriction}\n{_RUN_CODE_DESCRIPTION_TAIL}'


def _functions_header(*, has_sync: bool, has_async: bool) -> str:
    """Build the functions-header paragraph for the `run_code` tool description."""
    if has_sync and not has_async:
        return (
            '\nThe following functions are available inside the sandbox. Call them directly '
            '(do **not** redefine or import them). All parameters are keyword-only.'
            ' All tool functions are synchronous: call them directly, e.g. `tool_name(arg=value)`.'
        )
    base = (
        '\nThe following functions are available inside the sandbox. These functions are already defined'
        ' in the sandbox; call them by name without redefining or importing them.'
        ' All parameters are keyword-only.'
    )
    if has_async and not has_sync:
        return base + (
            ' All tool functions are async: invoke them with `await`,'
            ' e.g. `await tool_name(arg=value)`.'
            ' Calling without `await` returns an unresolved future, not the value.'
            # A separate paragraph that leads with the import: next to "without importing them",
            # models drop `import asyncio` and the first snippet fails the type check.
            '\n\nTo run calls concurrently, first `import asyncio`, then use `await asyncio.gather(...)`'
            ' with positional awaitables.'
            ' Monty does not support `asyncio.gather` keyword arguments or other task creation'
            ' and wait APIs.'
        )
    return base + (
        ' Async functions (`async def`) must be invoked with `await`,'
        ' e.g. `await tool_name(arg=value)`.'
        ' Sync functions (`def`) are called directly, e.g. `tool_name(arg=value)`.'
        '\n\nTo run async calls concurrently, first `import asyncio`, then use `await asyncio.gather(...)`'
        ' with positional awaitables.'
        ' Monty does not support `asyncio.gather` keyword arguments or other task creation'
        ' and wait APIs.'
    )


_OUTPUT_FUNCTION_NOTE = (
    'Calling this submits the final output of the agent run and stops the code. If the output is rejected, '
    'the errors are returned instead, and variables defined so far are kept, so you can fix the value and call it again.'
)


_SEARCH_TOOLS_MODIFIER = (
    ' Note: discovered tools become callable as functions inside the run_code sandbox in subsequent invocations.'
)


def _tool_search_addendum(search_tool_name: str) -> str:
    return (
        f'\n\nNot all functions may be available initially.'
        f' Use the `{search_tool_name}` tool to discover additional functions'
        f' that will become callable in subsequent `run_code` invocations.'
    )


class CodeModeReturnSchemaWarning(UserWarning):
    """A sandboxed tool has no return schema, so its generated signature shows `-> Any`.

    The model then writes code against a result shape it has to guess. A function tool gets a
    return schema from its return annotation; an MCP tool gets one when its server declares an
    `outputSchema`. When the tools come from a server you do not control, silence this category
    alone with `warnings.filterwarnings('ignore', category=CodeModeReturnSchemaWarning)`.
    """


def _warn_missing_return_schemas(names: Sequence[str]) -> None:
    """Warn once for every tool whose sandbox signature will show `-> Any`.

    MCP servers commonly omit output schemas, so the tools are named in one warning rather
    than one warning each.
    """
    if not names:
        return
    if len(names) == 1:
        message = f'CodeMode: tool {names[0]!r} has no return schema; its signature will show `-> Any`'
    else:
        listed = ', '.join(repr(name) for name in names)
        message = f'CodeMode: {len(names)} tools have no return schema ({listed}); their signatures will show `-> Any`'
    warnings.warn(
        f'{message}, which may reduce code mode effectiveness. Add a return annotation to a function tool, '
        'or an `outputSchema` to an MCP tool; to silence this, filter `CodeModeReturnSchemaWarning`.',
        CodeModeReturnSchemaWarning,
        stacklevel=3,
    )


def global_mode_is_sequential(get_mode: Callable[[], ParallelExecutionMode]) -> bool:
    """Whether the run-scoped execution mode forces sandbox tool calls to run sequentially.

    Only `'sequential'` does. `'parallel_ordered_events'` runs top-level tool calls concurrently and
    orders only their result events, which nested sandbox calls do not emit, so it dispatches them
    concurrently like `'parallel'`. `DBOSDurability` defaults to that mode, so serializing there
    would make every `asyncio.gather` in a DBOS run cost the sum of its calls' latencies.
    """
    return get_mode() == 'sequential'


@dataclass(kw_only=True)
class _RunCodeTool(ToolsetTool[AgentDepsT]):
    """ToolsetTool subclass that caches data computed during `get_tools`.

    Avoids a redundant `get_tools` call in `call_tool` by storing the
    callable tool definitions and name mapping on the tool instance itself.
    Follows the same pattern as `_SearchTool` in pydantic-ai's
    `ToolSearchToolset`.
    """

    callable_defs: dict[str, ToolDefinition]
    """Tool definitions callable from inside the sandbox, keyed by (possibly sanitized) name."""

    sanitized_to_original: dict[str, str]
    """Maps sanitized Python-safe names back to original tool names (only for renamed tools)."""

    wrapped_tools: dict[str, ToolsetTool[AgentDepsT]]
    """The wrapped toolset's tools, keyed by original name."""

    output_names: dict[str, str] = field(default_factory=dict[str, str])
    """Maps the sandbox names of output functions (`allow_final_output`) to the output tools they submit to."""

    inline_names: frozenset[str] = frozenset()
    """The sandbox functions rendered as `def` and resolved inline: output functions, and `sequential` tools in a durable run recorded before they were `async def`."""


RunCodeErrorKind = Literal[
    'syntax', 'type_check', 'runtime', 'resource_limit', 'crashed', 'disconnected', 'panic', 'host'
]
"""What ended a failed `run_code` call, as recorded in `pydantic_ai.code_mode.error_kind`."""


class _StandaloneCodeMode(AbstractCapability[Any]):
    """Stands in as the capability a `CodeModeToolset` call records for when no capability owns it."""

    telemetry_namespace = 'code_mode'


_STANDALONE_CODE_MODE = _StandaloneCodeMode()


def _recording_ctx(ctx: RunContext[AgentDepsT]) -> RunContext[AgentDepsT]:
    """`ctx` attributed to a stand-in in this toolset's namespace, so `ctx.instrumentation` accepts its keys.

    Always the stand-in, not the capability that owns the call: a `CodeModeToolset` can be registered directly in
    `Agent(toolsets=[...])` with no owner, or returned from any capability's `get_toolset()`, whose namespace
    isn't this one. The toolset only annotates the tool call span, which records no capability.
    """
    return ctx._attributed_to(_STANDALONE_CODE_MODE)  # pyright: ignore[reportPrivateUsage]


@dataclass(frozen=True)
class RunCodeFailure:
    """How a `run_code` call failed, for its `execute_tool` span."""

    kind: RunCodeErrorKind
    limit: SandboxLimit | None = None
    """The sandbox limit that stopped the code, when `kind` is `'resource_limit'`."""


@dataclass
class RunCodeExecution:
    """Mutable state for one model-visible `run_code` call.

    Normal execution uses one feed. Eager execution shares this object across several feeds so
    nested-call IDs, budgets, output, and metadata do not reset between statements.
    """

    parent_tool_call_id: str
    feeds: list[str] = field(default_factory=list[str])
    """The code of each feed so far: the whole snippet, or under eager execution each statement run while it streams."""
    capture: PrintCapture = field(default_factory=PrintCapture)
    call_count: int = 0
    budget_exhausted: bool = False
    nested_calls: dict[str, ToolCallPart] = field(default_factory=dict[str, ToolCallPart])
    nested_returns: dict[str, ToolReturnPart] = field(default_factory=dict[str, ToolReturnPart])
    # Nested `ToolReturn.content` never enters the sandbox; it reaches the model on the `run_code` return.
    # Each call reserves its slot when it starts, so concurrent calls keep call order, as core does.
    user_content: dict[str, NestedCallSegment | None] = field(default_factory=dict[str, NestedCallSegment | None])
    # Each nested call's error, by call ID in the order the calls settled. Monty hands back only an
    # uncaught error's text, so this is how the feed tells that a `ToolFailed` escaped the snippet.
    nested_errors: dict[str, Exception] = field(default_factory=dict[str, Exception])
    # An error that ends the run, like a usage limit a nested call hit or a guardrail blocking a call or a
    # submission. Snippet code can catch it at the call site, so the feed re-raises it once it stops.
    run_ending_error: RunEndingError | None = None
    # Set once the snippet calls an output function (`allow_final_output`): `'accepted'`, or the
    # retry the rejected output answers `run_code` with. The snippet stops there either way.
    output_submission: Literal['accepted'] | ToolReturnPart | None = None
    # Set by the feed that failed; eager execution fails before `run_code`'s span opens, so it is recorded later.
    failure: RunCodeFailure | None = None
    # The digests of the typed file items tool results handed the sandbox: the session's record, which each
    # feed points this at, so a file kept in a variable can be returned by a later call.
    file_digests: set[str] = field(default_factory=set[str])
    # Speculative launches dispatches took over, which the feed stops if it ends before they do.
    claimed_launches: list[SpeculativeCall] = field(default_factory=list['SpeculativeCall'])
    # The nested call ID each of the current feed's dispatches runs, by the coroutine the executor got for it.
    dispatched_calls: dict[Coroutine[Any, Any, Any], str] = field(default_factory=dict[Coroutine[Any, Any, Any], str])
    # Nested calls that started but whose outcome the code never received, because it never awaited them.
    unawaited_call_ids: list[str] = field(default_factory=list[str])

    def dispatching(self, tool_call_id: str, call: Coroutine[Any, Any, Any]) -> Coroutine[Any, Any, Any]:
        """Remember that `call` runs the nested call `tool_call_id`, for `record_unawaited`, and return it."""
        self.dispatched_calls[call] = tool_call_id
        return call

    def record_unawaited(self, undelivered: Sequence[Coroutine[Any, Any, object]]) -> None:
        """Record the nested calls among a finished feed's `undelivered` dispatches that started running.

        One stopped before it started, or denied, ran nothing, so it is left out.
        """
        for call in undelivered:
            tool_call_id = self.dispatched_calls.get(call)
            if tool_call_id is None or tool_call_id not in self.nested_calls:
                continue
            if (result := self.nested_returns.get(tool_call_id)) is not None and result.outcome == 'denied':
                continue
            self.unawaited_call_ids.append(tool_call_id)

    async def stop_claimed_launches(self) -> None:
        """Cancel each claimed launch still running, for a dispatch that could not stop its own.

        A cancelled dispatch stops its launch, but a task cancelled before its first step never runs its coroutine,
        and the claim took the launch off every queue, so nothing else would before the run ends. The wait is
        bounded: a launch gives up on its tool after `CANCEL_TIMEOUT_SECONDS`.
        """
        for launch in self.claimed_launches:
            launch.work.cancel()
        with anyio.CancelScope(shield=True):
            for launch in self.claimed_launches:
                await launch.work.wait()
        self.claimed_launches.clear()

    @property
    def output_accepted(self) -> bool:
        """Whether the snippet submitted an output that was accepted."""
        return self.output_submission == 'accepted'

    def record_outcome(self, ctx: RunContext[Any]) -> None:
        """Put how this call ended (budget, error kind, limit) on its `execute_tool` span."""
        attributes: dict[str, AttributeValue] = {'pydantic_ai.code_mode.budget_exhausted': self.budget_exhausted}
        if self.failure is not None:
            attributes['pydantic_ai.code_mode.error_kind'] = self.failure.kind
            if self.failure.limit is not None:
                attributes['pydantic_ai.code_mode.limit'] = self.failure.limit
        _recording_ctx(ctx).instrumentation.annotate_tool_call(attributes)

    def next_tool_call_id(self, *, max_tool_calls: int) -> str:
        """Reserve nested-call budget and return the next stable child call ID."""
        if self.call_count >= max_tool_calls:
            self.budget_exhausted = True
            raise RuntimeError(
                f'Code mode allows {max_tool_calls} nested tool calls per `run_code` call '
                'and this snippet asked for more. Call fewer tools, for example by filtering '
                'the inputs first, or split the work across several `run_code` calls.'
            )
        self.call_count += 1
        tool_call_id = f'{self.parent_tool_call_id}__{self.call_count}'
        self.user_content[tool_call_id] = None
        return tool_call_id

    def finish(self, call_part: ToolCallPart, outcome: NestedCallOutcome) -> Any:
        """Record a nested call's outcome in history, then hand the sandbox its value or its error."""
        record_nested_call(
            call_part, outcome, calls=self.nested_calls, returns=self.nested_returns, user_content=self.user_content
        )
        if outcome.error is not None:
            self.nested_errors[call_part.tool_call_id] = outcome.error
            if outcome.run_ending_error is not None:
                self.run_ending_error = outcome.run_ending_error
            raise outcome.error
        # Serialize to JSON-compatible form so Monty receives only plain data, recording the file items in it.
        with _recording_files() as digests:
            content = _TOOL_RETURN_CONTENT_TA.dump_python(outcome.content, warnings=False)
        self.file_digests.update(digests)
        return _jsonable_for_sandbox(content)

    def make_tool_return(self, result: Any) -> ToolReturn[Any]:
        """Build the single public result for the logical `run_code` call."""
        output = self.capture.joined
        if self.unawaited_call_ids:
            # The code shows each of these as an unresolved future, so this is what tells the model they ran.
            note = _describe_unawaited_calls(self)
            output = f'{output}\n{note}' if output else note
        if not output:
            return_value: Any = result if result is not None else {}
        elif result is None:
            return_value = {'output': output}
        elif contains_multimodal(result):
            return_value = [output, *result] if isinstance(result, list) else [output, result]
        else:
            return_value = {'output': output, 'result': result}

        return ToolReturn(
            return_value=return_value,
            content=NestedCallContent([segment for segment in self.user_content.values() if segment is not None])
            or None,
            metadata={
                'code_mode': True,
                'tool_calls': self.nested_calls,
                'tool_returns': self.nested_returns,
            },
        )


_RUNNING_CELL: ContextVar[Callable[[], RunningCell] | None] = ContextVar('code_mode_running_cell', default=None)


@dataclass(frozen=True)
class RunningCell:
    """The `run_code` call a nested tool call runs inside, as `running_cell` returns it."""

    tool_call_id: str
    """The `run_code` call's id."""
    code: str
    """The code run so far: the whole snippet, or under eager execution the statements fed while the model writes it."""
    tool_calls: Mapping[str, ToolCallPart]
    """The nested calls the cell made so far, by id, as its `run_code` return's metadata records them."""
    tool_returns: Mapping[str, ToolReturnPart]
    """What those calls returned so far, by id."""


def running_cell(ctx: RunContext[Any]) -> RunningCell | None:
    """The `run_code` cell the tool call `ctx` is for runs inside, for its hooks such as `before_tool_execute`.

    `None` outside a cell: for the `run_code` call itself, and for the calls of another agent run a cell's call
    started, such as a delegate's. A call `speculate` launches early sees its cell's code as streamed so far, and
    only itself among the cell's calls.
    """
    cell = _RUNNING_CELL.get()
    running = cell() if cell is not None else None
    return running if running is not None and ctx.tool_call_id in running.tool_calls else None


@contextmanager
def running_cell_scope(cell: Callable[[], RunningCell]) -> Generator[None]:
    """Make `cell` the cell that `running_cell` reads for the nested calls started inside this block."""
    token = _RUNNING_CELL.set(cell)
    try:
        yield
    finally:
        _RUNNING_CELL.reset(token)


def _cell_of(execution: RunCodeExecution) -> RunningCell:
    return RunningCell(
        execution.parent_tool_call_id,
        '\n'.join(execution.feeds),
        dict(execution.nested_calls),
        dict(execution.nested_returns),
    )


def _started_calls_note(execution: RunCodeExecution) -> str:
    """The nested calls `execution` started, for a retry message, or `''` when none did."""
    # A failure that resets the session has no traceback saying what already ran, so the
    # model would otherwise repeat the side effects of calls that started.
    if not execution.nested_calls:
        return ''
    return f'\n\n{_describe_started_calls(execution.nested_calls, execution.nested_returns)}'


_TIME_LIMIT_MESSAGE = (
    'The code ran longer than its time limit and was stopped, so the session was reset. '
    'Re-run any imports, recreate any state you need, and make the code do less work per call.'
)
# The REPL keeps state between snippets, so each retry says what the reset lost.
_WORKER_FAILURE_ADVICE: dict[WorkerFailure, str] = {
    'time_limit': _TIME_LIMIT_MESSAGE,
    'crashed': 'The code crashed the sandbox worker and the session was reset. Revise the code and try again.',
    'session_ended': (
        'The sandbox session ended; state is lost. Re-run any imports, recreate any state '
        'you need, and continue in a fresh session.'
    ),
    'connection_lost': (
        'The sandbox connection was lost and the session was reset. Re-run any imports, '
        'recreate any state you need, and try again.'
    ),
    'other': 'Code execution failed and the session was reset. Re-run any imports, recreate any state you need, and try again.',
    'aborted': 'The code aborted inside the sandbox and the session was reset. Revise the code and try again.',
}


def _refuse_after_output(execution: RunCodeExecution) -> None:
    """Refuse a sandbox call once the code submitted the final output, or a guardrail blocked a call.

    Code that caught the stop doesn't get to run more functions, including after a submission an output
    guardrail blocked or a tool call a tool guardrail blocked, both of which end the run.
    """
    if execution.output_submission is not None or isinstance(execution.run_ending_error, OutputBlocked):
        raise RuntimeError(
            'This code already submitted the final output, or had a submission blocked, so it cannot call more '
            'functions.'
        )
    if isinstance(execution.run_ending_error, GuardrailError):
        raise RuntimeError(BLOCKED_CALL_REFUSAL)


def _raise_run_ending_error(execution: RunCodeExecution) -> None:
    """Re-raise the error that ends the run, which the snippet may have caught at its call site."""
    if execution.run_ending_error is not None:
        raise execution.run_ending_error


def _raise_escaped_tool_failed(error: MontyFailure, execution: RunCodeExecution, *, reset_advice: str) -> None:
    """Raise a `ToolFailed` when the snippet ended on a nested call's uncaught `ToolFailed`.

    Raising it from `run_code` gives the model a failed result that spends no retry, as calling the
    tool directly does. Its `__cause__` is the instance the tool raised, so a `ToolFailed` subclass
    and its data reach `run_code`'s error hooks. Monty passes an error a nested call raised back as a plain `Exception` with
    the same message and nothing else, so the latest nested error with that message decides. Only a
    snippet that handles a `ToolFailed` and another error with exactly the same text can be misread:
    raising its own `Exception` with that text after catching the `ToolFailed` reads as the failure,
    and re-raising a saved `ToolFailed` after a later nested error with that text reads as a retry.
    A message Monty does not carry unchanged, such as one with a lone surrogate, falls back to a retry.
    Telling these apart exactly needs Monty to carry the exception type across the boundary.

    The session is already reset when the server could not keep it after the error, and
    `reset_advice` then tells the model so.
    """
    if error.type_name != 'Exception':
        return
    escaped = next(
        (nested for nested in reversed(execution.nested_errors.values()) if error.message == str(nested)), None
    )
    if not isinstance(escaped, ToolFailed):
        return
    _raise_run_ending_error(execution)
    content = execution.capture.prepend_to(str(escaped))
    if len(execution.nested_calls) > 1:
        # Without a traceback, this is what tells the model which other calls already ran, so it
        # does not repeat their side effects.
        returns = dict(execution.nested_returns)
        for call_id, nested in execution.nested_errors.items():
            if isinstance(nested, ToolFailed):
                tool_name = execution.nested_calls[call_id].tool_name
                returns[call_id] = ToolReturnPart(
                    tool_name=tool_name, content=nested.message, tool_call_id=call_id, outcome='failed'
                )
        content += f'\n\n{_describe_started_calls(execution.nested_calls, returns)}'
    raise ToolFailed(content + reset_advice) from escaped


def _runtime_failure_retry(
    error: MontyFailure, execution: RunCodeExecution, *, limit: SandboxLimit | None, reset_advice: str
) -> ModelRetry:
    """Build the retry for an uncaught sandbox runtime error, including any session-reset advice."""
    # Tool errors (e.g. a wrapped tool's `ModelRetry`) re-raise in the sandbox and surface
    # here if uncaught. Re-wrapping a `ModelRetry` is fine: the display keeps its message
    # and the model still gets a retry.
    message = f'Runtime error:\n{execution.capture.prepend_to(error.display)}'
    if execution.budget_exhausted or _mentions_sandbox_limit(error) is not None or reset_advice:
        # A retry is the only record the model gets of an uncaught failure, and these
        # calls already started. Without them the model reruns their side effects when
        # it retries. Asking which limit tripped, rather than testing one flag per limit,
        # is what keeps a newly added limit from quietly losing this. It matters most on
        # the duration path, which resets the session and with it the REPL state the model
        # would otherwise reconstruct from.
        message += _started_calls_note(execution)
    message += reset_advice
    if limit == 'max_suspensions':
        # Unlike a timeout, this limit has a traceback, so a tool could raise the same text.
        # Keep the advice conditional.
        message += (
            "\n\nIf this reports the sandbox session's `max_suspensions` limit, "
            'its cumulative host-interaction budget is exhausted. Further tool calls, '
            'OS callbacks, name lookups and future resolutions need a fresh session; '
            'revising the snippet does not replenish this budget. Pure Python using '
            'existing state may still work. Pass `restart: true` to start a fresh '
            'session; that discards all REPL variables, imports and definitions. '
            'Check the calls already started before continuing, and do not replay '
            'completed side effects.'
        )
    _raise_run_ending_error(execution)
    return ModelRetry(message)


@dataclass
class CodeModeToolset(WrapperToolset[AgentDepsT]):
    """Implementation toolset for the `CodeMode` capability.

    Exposes a single `run_code` tool alongside any native (non-sandboxed) tools.
    Tools selected by `tools` are presented to the model as Python
    function signatures inside the `run_code` tool description and become
    callable from the sandbox at runtime. Non-selected tools remain visible
    to the model as normal tool calls.

    Some tools always stay native rather than being sandboxed:

    - Tools annotated `model_facing=True` (such as `search_tools`, `load_capability`, and
      `ComputerUse`'s `computer`; those kinds also stay native when `model_facing` is
      unset, while `model_facing=False` lets them be sandboxed).
    - `defer_loading=True` tools, until tool search or capability loading reveals them.
    - `unless_native` tools, so `Model.prepare_request` can drop them when the
      provider supports the native tool.

    Under the default `'all'` selector, `requires_approval=True` and external tools
    (`ToolDefinition.defer`) also stay native, so their deferred calls work as usual. An
    explicit selector can sandbox them for an agent with a `HandleDeferredToolCalls` handler.

    To keep a Tool Search corpus native even after discovery (e.g. for prompt-cache
    stability), pass a `tools` selector that excludes tools with `with_native` set.
    """

    tools: ToolSelector[AgentDepsT] = 'all'
    """Which wrapped tools to sandbox inside `run_code`. Non-matching tools
    are exposed as native tools."""

    max_retries: int = 3
    """Maximum number of retries for the `run_code` tool (syntax errors count as retries)."""

    # Keyword-only: `os_access`, `mount`, and `dynamic_catalog` shipped as positional parameters,
    # so inserting these into the positional sequence would silently rebind existing callers'
    # arguments (an `OSAccess` passed fourth would land in `max_tool_calls`).
    native_capabilities: Sequence[type[AbstractCapability[Any]]] = field(default=(), kw_only=True)
    """Capability classes whose tools stay native, matched against each tool's contributing capability."""

    max_tool_calls: int = field(default=100, kw_only=True)
    """Maximum nested tool calls dispatched by one `run_code` invocation.

    Budget is reserved before each call is scheduled, so a snippet cannot allocate host tasks
    beyond this many. Calls past the budget are refused at the sandbox call site.
    """

    resource_limits: CodeModeResourceLimits | Literal['unlimited'] | None = field(default=None, kw_only=True)
    """Sandbox execution limits.

    `None` applies a 30-second execution and 256 MiB heap backstop. `max_duration_seconds` is per
    snippet: no single `run_code` snippet runs longer than it, and it is not a run-wide budget.
    `'unlimited'` removes the time and memory caps, but Monty's finite suspension and recursion
    caps still apply. Set `max_suspensions` to bound cumulative host interactions across consecutive snippets.
    """

    os_access: CodeModeOS | None = None
    """Give sandboxed code environment variables, the clock, and file I/O through a handler you provide; unset, they are unavailable."""

    mount: CodeModeMount | None = None
    """Host directories to expose to sandboxed `pathlib` code; each mount's `mode` controls whether writes reach the host."""

    os_policy: CodeModeOSPolicy | None = field(default=None, kw_only=True)
    """Monty session policies (clock, timezone, sleep, randomness), merged key by key over the defaults.

    See [`CodeMode.os_policy`][pydantic_ai_harness.CodeMode.os_policy].
    """

    external_modules: Mapping[str, ExternalModule] | None = field(default=None, kw_only=True)
    """Host modules sandboxed code can import, keyed by module name.

    See [`CodeMode.external_modules`][pydantic_ai_harness.CodeMode.external_modules].
    """

    monty_sandbox: str | Callable[[], AsyncMontyRemote | Awaitable[AsyncMontyRemote]] | None = field(
        default=None, kw_only=True, repr=False
    )
    """Where sandboxed code runs: an `http://`, `https://`, `ws://`, or `wss://` URL of the server root, with no path, query, or fragment, which connects without a key, or a sync or async function that returns a `pydantic_monty.AsyncMontyRemote`."""

    monty_sandbox_url: str | None = field(default=None, kw_only=True, repr=False)
    """Deprecated: pass `monty_sandbox=url` instead."""

    tool_selector: ToolSelector[AgentDepsT] | None = field(default=None, kw_only=True, repr=False)
    """Deprecated: renamed to `tools`."""

    dynamic_catalog: bool = False
    """Move the sandboxed-tool catalog out of `run_code.description` and into instructions.

    When `False` (default), every sandboxed tool's signature is rendered into the
    `run_code` description, which lives in the prompt-cache-keyed tool-definitions block.
    When `True`, the description keeps only the static base prose and the catalog is
    surfaced as a dynamic [`InstructionPart`][pydantic_ai.messages.InstructionPart] via
    [`get_instructions`][pydantic_ai_harness.code_mode.CodeModeToolset.get_instructions],
    with the id `toolset:code_mode:catalog` and `on_change='append'`, so a change to it is
    appended to the conversation instead of rewriting the instructions. Deferred tools the
    selector sandboxes are then kept off the wire until they're revealed, and from then on are
    callable only inside `run_code`, so a discovery doesn't change the request's tools either.

    The [`CodeMode`][pydantic_ai_harness.CodeMode] capability defaults to `True`; this toolset
    deliberately keeps `False` for direct construction, so a hand-built toolset keeps its behavior.
    """

    allow_final_output: bool = field(default=False, kw_only=True)
    """Make the agent's outputs callable from the sandbox, so code can submit the run's final output.

    See [`CodeMode.allow_final_output`][pydantic_ai_harness.CodeMode.allow_final_output].
    """

    repl_store: CodeModeReplStore[AgentDepsT] | None = field(default=None, kw_only=True, repr=False)
    """Keep the `run_code` REPL across agent runs in this store; unset, each run starts a fresh REPL.

    Not used under durable execution.
    """

    capability: AbstractCapability[AgentDepsT] | None = field(default=None, kw_only=True, repr=False)
    """The run's `CodeMode` instance, when this toolset was built by one.

    `run_code` is attributed to it the way a capability's own toolset tools are, so capability
    events emitted from inside the sandbox dispatch carry the right owner.
    """

    speculation: SpeculationCoordinator[AgentDepsT] | None = field(default=None, kw_only=True, repr=False)
    """Per-run claim store for calls launched while `run_code` arguments stream.

    `CodeMode` creates one per run when `speculate` is set. The stream watcher launches calls
    into it and the dispatch path below claims them; `for_run_step` copies share it by reference.
    """

    # Shared by `for_run_step` copies so they use the same REPL session and the original entered
    # instance can close it. `for_run` leaves this unset, giving concurrent runs isolated state.
    _run_state: MontyRunState | None = field(default=None, init=False, repr=False, compare=False)

    # Shared with `_run_state`: created on entry when `repl_store` is set, saved on exit.
    _repl: PersistentRepl[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)

    # Catalog string stashed during `get_tools` (when `dynamic_catalog`) and read back by
    # `get_instructions` in the same step. Empty when there's nothing to surface.
    _last_catalog: str = field(default='', init=False, repr=False)

    # Tools already named in a `CodeModeReturnSchemaWarning`, so the warning is not repeated every
    # step. Reset on `for_run` because each run gets a fresh instance.
    _warned_missing_return_schema: set[str] = field(default_factory=set[str], init=False, repr=False)

    # Derived from `external_modules` in `__post_init__`.
    _module_functions: dict[str, Callable[..., object]] = field(init=False, repr=False, compare=False)
    _host_modules_note: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # Converted once here, so the copies `for_run` and `for_run_step` make do not warn again.
        self.tools, self.tool_selector = (
            renamed_selector('CodeModeToolset', 'tool_selector', self.tool_selector, self.tools),
            None,
        )
        self.os_access = as_os_handler(self.os_access)
        self.monty_sandbox = monty_sandbox_from_url(self.monty_sandbox, self.monty_sandbox_url, 'CodeModeToolset')
        self.monty_sandbox_url = None
        self.resource_limits = renamed_duration_limit(self.resource_limits, 'CodeModeToolset')
        modules = self.external_modules or {}
        check_external_modules(modules)
        self._module_functions = module_functions(modules)
        self._host_modules_note = _host_modules_note(modules)

    @property
    def id(self) -> str | None:
        """`'code_mode'` with `dynamic_catalog`, which qualifies the catalog block into `toolset:code_mode:catalog`, else `None`."""
        return _CODE_MODE_TOOLSET_ID if self.dynamic_catalog else None

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        """Return a fresh toolset instance with isolated REPL state for this agent run."""
        wrapped = await self.wrapped.for_run(ctx)
        return replace(self, wrapped=wrapped)

    async def for_run_step(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        """Update the wrapped toolset for this step while preserving REPL state."""
        new_wrapped = await self.wrapped.for_run_step(ctx)
        if new_wrapped is self.wrapped:
            return self
        new_self = replace(self, wrapped=new_wrapped)
        new_self._run_state = self._run_state
        new_self._repl = self._repl
        new_self._warned_missing_return_schema = self._warned_missing_return_schema
        new_self._last_catalog = self._last_catalog
        return new_self

    async def __aenter__(self) -> Self:
        """Enter the wrapped toolset and prepare lazy Monty resources for this run."""
        # Reject misconfiguration when the run starts rather than at the first `run_code` call,
        # which may be many model steps later. The resolved value is recomputed at checkout.
        _resolve_resource_limits(self.resource_limits)
        if self.max_tool_calls < 1:
            raise UserError('`max_tool_calls` must be at least 1')
        check_monty_sandbox(self.monty_sandbox)
        await self.wrapped.__aenter__()
        self._run_state = MontyRunState(
            sandbox=self.monty_sandbox, os_policy=self.os_policy, external_modules=self.external_modules
        )
        self._repl = (
            None
            if self.repl_store is None
            else PersistentRepl(self.repl_store, limits=_resolve_resource_limits(self.resource_limits))
        )
        return self

    async def __aexit__(self, *args: Any) -> bool | None:
        """Exit the wrapped toolset, then tear down the worker pool."""
        run_state = self._run_state
        assert run_state is not None
        repl, self._repl = self._repl, None
        self._run_state = None
        try:
            if self.speculation is not None:
                await self.speculation.aclose()
            return await self.wrapped.__aexit__(*args)
        finally:
            try:
                if repl is not None:
                    await repl.save(run_state)
            finally:
                await run_state.aclose()

    @classmethod
    def from_run_context(cls, ctx: RunContext[AgentDepsT]) -> Self | None:
        """Return the active step's toolset of this class, or `None` when the run does not use one."""
        tool_manager = ctx.tool_manager
        if tool_manager is None or tool_manager.tools is None:
            return None
        tool = tool_manager.tools.get(RUN_CODE_TOOL_NAME)
        if tool is None:
            return None  # pragma: no cover - `CodeMode` always contributes `run_code`
        return tool.toolset if isinstance(tool.toolset, cls) else None

    async def _functions_revealed_by(self, ctx: RunContext[AgentDepsT], names: Sequence[str]) -> dict[str, str]:
        """Map each of `names` that revealing it adds to `run_code` to the function name code calls it by.

        Called while this step's tools are current, for tools a search just found: the next step sandboxes
        the ones the selector picks, and where two names sanitize to the same function, the one listed
        first keeps it, exactly as `get_tools` will. Names already callable, kept native, or hidden behind
        another name map to nothing.
        """
        tool_manager = ctx.tool_manager
        run_code = (
            None if tool_manager is None or tool_manager.tools is None else tool_manager.tools.get(RUN_CODE_TOOL_NAME)
        )
        if not isinstance(run_code, _RunCodeTool):
            return {}  # pragma: no cover - the agent installs this step's tools before any tool runs
        current = {run_code.sanitized_to_original.get(function, function) for function in run_code.callable_defs}
        revealed = set(names) - current
        owners: dict[str, str] = {}
        for name, tool in run_code.wrapped_tools.items():
            if name in current or (
                name in revealed and can_be_sandboxed(tool.tool_def) and await self._selects(ctx, tool.tool_def)
            ):
                owners.setdefault(sanitize_tool_name(name), name)
        return {name: function for function, name in owners.items() if name in revealed}

    async def observe_stream_event(self, event: AgentStreamEvent, ctx: RunContext[AgentDepsT]) -> None:
        """Feed one model stream event to the streamed execution tiers this toolset runs."""
        if self.speculation is not None:
            await self.speculation.observe(event, ctx)

    async def get_instructions(
        self, ctx: RunContext[AgentDepsT]
    ) -> str | InstructionPart | Sequence[str | InstructionPart] | None:
        """Surface the tool catalog as a dynamic instruction when `dynamic_catalog` is set.

        The catalog is stashed by `get_tools` earlier in the same step. It's named `'catalog'`,
        which this toolset's id qualifies into `toolset:code_mode:catalog`, and uses
        `on_change='append'`, so a discovery appends the updated catalog to the message history
        instead of rewriting the instructions. It's returned even while empty, which renders as
        nothing, so the run's first instructions already hold it and the first function to appear
        is appended too. When `dynamic_catalog` is off we defer entirely to the wrapped toolset.
        """
        # Through `super()`, so the wrapped toolsets' parts are relayed under their own ids, not this toolset's.
        upstream = await super().get_instructions(ctx)
        catalog_part = self._catalog_instruction()
        if catalog_part is None:
            return upstream
        if upstream is None:
            return catalog_part
        assert not isinstance(upstream, str | InstructionPart), '`WrapperToolset.get_instructions` returns a list'
        return [*upstream, catalog_part]

    def _catalog_instruction(self) -> InstructionPart | None:
        """The catalog `get_tools` stashed this step, as the instruction block that carries it, possibly empty."""
        if not self.dynamic_catalog:
            return None
        return InstructionPart(
            content=self._last_catalog, dynamic=True, name=_CATALOG_INSTRUCTION_NAME, on_change='append'
        )

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        """Return the `run_code` tool plus any native (non-sandboxed) tools."""
        wrapped_tools = await self.wrapped.get_tools(ctx)

        placements: dict[str, _Placement] = {}
        for name, tool in wrapped_tools.items():
            placements[name] = await self._place_tool(ctx, tool.tool_def)
        searched_locally = _place_hidden_tools(placements, wrapped_tools) if self.dynamic_catalog else set[str]()
        sandboxed_tools, native_tools = _split_by_placement(placements, wrapped_tools, searched_locally)

        callable_defs, sanitized_to_original = self._partition_callable_tools(sandboxed_tools)

        if self.speculation is not None:
            self.speculation.stash_step(
                wrapped=self.wrapped,
                wrapped_tools=wrapped_tools,
                sanitized_to_original=sanitized_to_original,
                callable_defs=callable_defs,
            )

        output_names = self._add_output_functions(ctx, callable_defs) if self.allow_final_output else {}
        inline_names = set(output_names)
        sequential = {name for name, tool_def in callable_defs.items() if tool_def.sequential}
        if sequential and not await self._renders_sequential_async(ctx):
            inline_names |= sequential

        # `dynamic_catalog` keeps the catalog out of `run_code.description` (cache-stable
        # tool-defs block) and surfaces it via `get_instructions` instead. Stash it for the
        # `get_instructions` call later this step; empty string means "nothing to surface".
        # The base prose stays host-aware in both modes -- its OS/mount restriction line is
        # static (it doesn't change per discovery), so it belongs in the cached description.
        has_os = self.os_access is not None
        has_mount = self.mount is not None
        has_clock = _policy_has_clock(self.os_policy)
        if self.dynamic_catalog:
            description = _base_description(
                has_os=has_os, has_mount=has_mount, has_clock=has_clock, host_modules=self._host_modules_note
            )
            self._last_catalog = self._render_catalog(callable_defs, inline_names)
        else:
            description = self._build_description(
                callable_defs,
                inline_names,
                has_os=has_os,
                has_mount=has_mount,
                has_clock=has_clock,
                host_modules=self._host_modules_note,
            )
            self._last_catalog = ''

        if RUN_CODE_TOOL_NAME in native_tools:
            raise UserError(
                f"Tool name '{RUN_CODE_TOOL_NAME}' is reserved for code mode. Rename your tool to avoid conflicts."
            )

        # When the tool search tool is present, append context about run_code to its
        # description and add a discovery note to the run_code description. It is found by its
        # `tool_kind`, since its name can be prefixed.
        search_tool_name = next(
            (name for name, tool in native_tools.items() if tool.tool_def.tool_kind == 'tool-search'), None
        )
        if search_tool_name is not None:
            search_tool = native_tools[search_tool_name]
            native_tools[search_tool_name] = replace(
                search_tool,
                tool_def=replace(
                    search_tool.tool_def,
                    description=(search_tool.tool_def.description or '') + _SEARCH_TOOLS_MODIFIER,
                ),
            )
            description += _tool_search_addendum(search_tool_name)

        result: dict[str, ToolsetTool[AgentDepsT]] = dict(native_tools)
        result[RUN_CODE_TOOL_NAME] = _RunCodeTool(
            toolset=self,
            tool_def=ToolDefinition(
                name=RUN_CODE_TOOL_NAME,
                description=description,
                parameters_json_schema=_RUN_CODE_JSON_SCHEMA,
                metadata={'code_arg_name': 'code', 'code_arg_language': 'python'},
                sequential=True,
                tool_kind=RUN_CODE_KIND,
                capability_id=self._capability_id(ctx),
                ui_visibility=strictest_ui_visibility(callable_defs.values()),
            ),
            max_retries=self.max_retries,
            args_validator=_RUN_CODE_ARGS_VALIDATOR,
            callable_defs=callable_defs,
            sanitized_to_original=sanitized_to_original,
            wrapped_tools=wrapped_tools,
            output_names=output_names,
            inline_names=frozenset(inline_names),
        )
        return result

    async def _renders_sequential_async(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Whether `sequential` tools are `async def`, which a durable run recorded before that keeps `def` for its replay.

        Asked only once a step has a `sequential` tool, so a run without one records nothing for it, and fixed from
        then on, so every later step renders the same catalog.
        """
        run_state = self._run_state
        if run_state is None:
            return True
        if run_state.async_sequential is None:
            run_state.async_sequential = await replay_patched(ctx, _ASYNC_SEQUENTIAL_PATCH)
        return run_state.async_sequential

    @staticmethod
    def _add_output_functions(ctx: RunContext[AgentDepsT], callable_defs: dict[str, ToolDefinition]) -> dict[str, str]:
        """Add a sandbox function per output the run can submit, returning their sandbox names mapped to the output's.

        They're rendered as `def` and resolved inline, so a call completes before the next statement, and declared to
        return `None`, since a call stops the snippet instead of returning.
        """
        output_names: dict[str, str] = {}
        for tool_def in ctx.output_tools.values():
            safe_name = sanitize_tool_name(tool_def.name)
            if safe_name in callable_defs or safe_name == RUN_CODE_TOOL_NAME:
                raise UserError(
                    f'Output tool {tool_def.name!r} conflicts with a function already available in the code mode '
                    'sandbox. Rename one of them, for example with `ToolOutput(name=...)`.'
                )
            callable_defs[safe_name] = replace(
                tool_def,
                name=safe_name,
                description=f'{tool_def.description or ""}\n\n{_OUTPUT_FUNCTION_NOTE}'.strip(),
                return_schema={'type': 'null'},
            )
            output_names[safe_name] = tool_def.name
        return output_names

    async def _place_tool(self, ctx: RunContext[AgentDepsT], tool_def: ToolDefinition) -> _Placement:
        """Where `get_tools` puts one wrapped tool, before `_place_hidden_tools` settles the hidden ones."""
        if not can_be_sandboxed(tool_def):
            return 'native'
        if not ctx.is_tool_available(tool_def):
            # Use the run's public availability predicate so Tool Search and deferred
            # capability reveals share the same wire-side semantics. A hidden tool stays
            # native until revealed and is sandboxed from then on, unless
            # `_place_hidden_tools` keeps it off the wire altogether.
            hidden = self.dynamic_catalog and await self._selects(ctx, tool_def)
            return 'hidden' if hidden else 'native'
        if await self._selects(ctx, tool_def):
            return 'sandboxed'
        return 'native'

    async def _selects(self, ctx: RunContext[AgentDepsT], tool_def: ToolDefinition) -> bool:
        """Whether `tools` sandboxes `tool_def`; `'all'` leaves `ToolDefinition.defer` tools native."""
        if self.tools == 'all' and tool_def.defer:
            return False
        if from_native_capability(ctx, tool_def, self.native_capabilities):
            return False
        return await matches_tool_selector(self.tools, ctx, tool_def)

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT], tool: ToolsetTool[AgentDepsT]
    ) -> Any:
        """Execute Python code in the sandbox, or pass through to a native tool."""
        run_code_tool = self._as_run_code_tool(tool)
        if run_code_tool is None:
            # Native (non-sandboxed) tool -- pass through to the wrapped toolset.
            with self.speculation.unsafe_call() if self.speculation is not None else nullcontext():
                return await self.wrapped.call_tool(name, tool_args, ctx, tool)

        code = tool_args['code']
        restart = tool_args.get('restart', False)

        run_state = self._run_state
        assert run_state is not None, '`CodeModeToolset` must be entered before calling `run_code`'

        if restart:
            repl = self._persistent_repl(ctx)
            if repl is not None:
                repl.restart(ctx)
            await run_state.reset()

        execution = RunCodeExecution(parent_tool_call_id=ctx.tool_call_id or 'pyd_ai_code_mode')
        try:
            result = await self._execute_code(code, ctx, run_code_tool, execution)
        finally:
            execution.record_outcome(ctx)
        return await self._complete(ctx, execution, result)

    async def _complete(self, ctx: RunContext[AgentDepsT], execution: RunCodeExecution, result: Any) -> ToolReturn[Any]:
        """Build the public result for a `run_code` call that ran to completion.

        Speculative launches the snippet never claimed are evicted only here, on success: a
        snippet that failed into a retry keeps them, so the retry can adopt them under its fresh
        tool call id. What speculation bought goes on the return's history-only metadata, where
        traces and UIs can read it without spending the model's tokens on it every turn.
        """
        tool_return = execution.make_tool_return(result)
        if self.speculation is not None:
            summary = await self.speculation.evict_part(ctx, execution.parent_tool_call_id)
            if summary is not None:
                metadata: dict[str, Any] | None = tool_return.metadata
                assert metadata is not None, '`make_tool_return` always attaches metadata'
                metadata['speculation'] = summary
        return tool_return

    @staticmethod
    def _as_run_code_tool(tool: ToolsetTool[AgentDepsT]) -> _RunCodeTool[AgentDepsT] | None:
        return tool if isinstance(tool, _RunCodeTool) else None

    def _persistent_repl(self, ctx: RunContext[AgentDepsT]) -> PersistentRepl[AgentDepsT] | None:
        """The run's link to `repl_store`, or `None` without one or under durable execution.

        A durable workflow replays its code, so store I/O there would need to be deterministic.
        """
        return None if ctx.durability.active else self._repl

    def _capability_id(self, ctx: RunContext[AgentDepsT]) -> str | None:
        """The id `capability` is registered under this run, so `run_code` is attributed to it."""
        if self.capability is None:
            return None
        return next((run_id for run_id, cap in ctx.capabilities.items() if cap is self.capability), None)

    def _turn_operation(self, ctx: RunContext[AgentDepsT]) -> Callable[[TurnRequest], Awaitable[MontyTurn]] | None:
        """`CodeMode`'s `monty_turn` operation for this run, or `None` when it isn't bound.

        It is bound only for a `CodeMode` with an `id` that was on the agent when it was built, so one a
        `DynamicCapability` returns has none. It also needs the run's durability capability to be
        executing this code: another engine's dispatcher, such as an inner agent's `TemporalDurability` in an
        Azure Durable Task orchestration, runs the turn inline outside its own durable container.
        """
        from pydantic_ai_harness.code_mode._capability import CodeMode  # imports this module

        capability = self.capability
        if (
            not isinstance(capability, CodeMode)
            or not ctx.durability.active
            or durable_operation_dispatch(ctx, capability, 'monty_turn') is None
        ):
            return None
        return partial(capability._monty_turn, ctx)  # pyright: ignore[reportPrivateUsage]

    def _turn_config_blockers(self) -> list[str]:
        """The settings that keep Monty turns out of activities, each as the change that would allow them.

        An `os_access` handler may use workflow APIs, and Monty restarts a mount's `write_bytes_limit`
        count and drops its `'overlay'` writes when a stored session loads, so turns move out only
        where they behave as they do in orchestrator code.
        """
        blockers: list[str] = []
        if self.monty_sandbox is None:
            blockers.append('set `monty_sandbox` to a Monty server that stores sessions')
        if self.os_access is not None:
            blockers.append('remove `os_access`')
        mounts = self.mount if isinstance(self.mount, list) else [self.mount] if self.mount is not None else []
        if any(mount.mode == 'overlay' or mount.write_bytes_limit is not None for mount in mounts):
            blockers.append("use only mounts without `mode='overlay'` or `write_bytes_limit`")
        return blockers

    def _durable_turn(self, ctx: RunContext[AgentDepsT]) -> Callable[[TurnRequest], Awaitable[MontyTurn]] | None:
        """The operation that runs each Monty turn in an activity, or `None` to run turns here.

        A remote sandbox otherwise keeps the workflow waiting on the network while a snippet computes:
        Temporal fails a workflow task that does not yield within 2 seconds, and nothing stops a snippet
        in Azure Durable Task orchestrator code. The answer is fixed for the run, so every `run_code`
        call takes the same path, and under Temporal `workflow.patched` keeps runs that started before
        this existed on the path they started on.
        """
        run_turn = self._turn_operation(ctx)
        if run_turn is None or self._turn_config_blockers():
            return None
        if in_temporal_workflow():
            from temporalio import workflow  # only once a workflow is known to be running

            if not workflow.patched(_DURABLE_TURNS_PATCH):
                return None
        return run_turn

    def _refuse_unbounded_snippets(self, ctx: RunContext[AgentDepsT]) -> DurabilityEngineSpec | None:
        """The engine whose replayed code nothing bounds, if this run is in it; raise unless turns can be activities.

        Only there do a snippet's turns have to run as activities, where `max_duration_seconds` stops them.
        """
        if (spec := unbounded_replay_engine()) is None:
            return None
        blockers = self._turn_config_blockers()
        if self._turn_operation(ctx) is None:
            blockers.append(
                'give `CodeMode` an `id` and add it to the agent directly, not from a `DynamicCapability`'
                if ctx.durability.active
                else f'add {spec.engine_name} durability to the agent that runs `CodeMode`'
            )
        if blockers:
            raise UserError(
                f"`CodeMode` can't run snippets in this {spec.engine_name} {spec.durable_container_noun}: "
                f'{spec.engine_name} replays orchestrator code, so a snippet there has no time limit, and nothing '
                f'stops one that computes forever. To run each turn in its own {spec.durable_unit_noun}, where '
                f'`max_duration_seconds` applies, {"; ".join(blockers)}.'
            )
        return spec

    async def _feed_start(
        self,
        ctx: RunContext[AgentDepsT],
        run_state: MontyRunState,
        code: str,
        capture: PrintCapture,
        *,
        type_check_stubs: str | None,
        limits: ResourceLimits,
        blocks_thread_wakeups: bool,
    ) -> tuple[Callable[[], Awaitable[Snapshot]], BlockingPortal | None]:
        """How to start feeding `code`, and the portal to call Monty through: in turns, or on the live session."""
        read_only_mounts = requires_read_only_mounts(tuple(ctx.capabilities.values()), ctx)
        if blocks_thread_wakeups and run_state.stores_sessions and (run_turn := self._durable_turn(ctx)) is not None:
            # The configured limits: Monty's elapsed-time check is replay-safe in an activity, and it is
            # what stops a turn, since neither engine's timeout stops a running activity.
            feed = TurnFeed(
                run_turn,
                run_state,
                capture,
                _resolve_resource_limits(self.resource_limits),
                read_only_mounts=read_only_mounts,
                escaped=in_durable_task_orchestration(),
            )
            return partial(feed.start, code, type_check_stubs), None
        type_check = type_check_stubs is not None
        if (engine := _replaying_engine(ctx)) is not None:
            _warn_duration_ignored(self.resource_limits, *engine)
        session = await run_state.get_session(
            type_check=type_check, type_check_stubs=type_check_stubs, limits=limits, use_portal=blocks_thread_wakeups
        )
        start = partial(
            session.feed_start,
            code,
            print_callback=capture.callback,
            # Already converted in `__post_init__`; this narrows the field's type.
            os=as_os_handler(self.os_access),
            mount=downgrade_read_write_mounts(self.mount)
            if read_only_mounts and self.mount is not None
            else self.mount,
            skip_type_check=not type_check,
        )
        return start, run_state.portal

    async def _feed(
        self,
        executor: MontyExecutor,
        start: Callable[[], Awaitable[Snapshot]],
        run_state: MontyRunState,
        execution: RunCodeExecution,
        *,
        fresh_repl: bool,
    ) -> MontyComplete | TurnComplete:
        """Run the snippet from `start`, turning a failure into the retry the model sees."""
        try:
            completed = await executor.run(start)
            execution.record_unawaited(executor.undelivered)
        except MontyStoresNoSessions:
            raise
        except executor.reraise:
            # The durable engine fails the run with it, as it does for a direct tool call.
            await run_state.reset()
            raise
        except BaseException as exc:
            retry = await self._feed_failure_retry(exc, run_state, execution, fresh_repl=fresh_repl)
            if retry is None:
                raise
            raise retry from exc
        finally:
            await execution.stop_claimed_launches()
            execution.dispatched_calls.clear()
        run_state.has_executed_feed = True
        return completed

    async def _execute_code(
        self,
        code: str,
        ctx: RunContext[AgentDepsT],
        tool: _RunCodeTool[AgentDepsT],
        execution: RunCodeExecution,
    ) -> Any:
        """Execute one REPL feed and accumulate it into a logical `run_code` call.

        Once the snippet has called an output function, the outcome of that call decides the result,
        whatever happened in the feed after it: an accepted output completes `run_code` (and later eager
        feeds of the same call don't run), and a rejected one answers it with the rejection.
        """
        if execution.output_accepted:
            return None
        execution.feeds.append(code)
        result: Any = None
        try:
            result = await self._run_feed(code, ctx, tool, execution)
        except UsageLimitExceeded:
            raise
        except Exception:
            if execution.output_submission is None:
                raise
        if isinstance(rejection := execution.output_submission, ToolReturnPart):
            # The history keeps the calls the snippet made, the rejected output call among them.
            rejection = replace(rejection, metadata=execution.make_tool_return(None).metadata)
            if execution.capture.joined:
                # Keep what the snippet printed before it was stopped, as for any other failed snippet.
                content = rejection.content
                feedback = content if isinstance(content, str) else to_json(content, indent=2).decode()
                rejection = replace(
                    rejection, content=execution.capture.prepend_to(f'The output was rejected:\n{feedback}')
                )
            raise ToolRetryError(rejection)
        return None if execution.output_accepted else result

    async def _run_feed(
        self,
        code: str,
        ctx: RunContext[AgentDepsT],
        tool: _RunCodeTool[AgentDepsT],
        execution: RunCodeExecution,
    ) -> Any:
        """Run one REPL feed, turning sandbox failures into retries for the model."""
        run_state = self._run_state
        assert run_state is not None, '`CodeModeToolset` must be entered before calling `run_code`'
        unbounded = self._refuse_unbounded_snippets(ctx)

        repl = self._persistent_repl(ctx)
        if repl is not None:
            await repl.begin(ctx)
        fresh_repl = not run_state.has_executed_feed

        callable_defs = tool.callable_defs

        # Build a ToolManager for the sandbox's inner tools so that sandboxed
        # tool calls go through the standard validation/execution path. We
        # inherit `root_capability` from the agent's ToolManager (for capability
        # hooks) but use the *wrapped* toolset and its tools.
        # See https://github.com/pydantic/pydantic-ai/pull/4307
        parent_tm = ctx.tool_manager
        assert parent_tm is not None, 'CodeModeToolset requires ctx.tool_manager to be set'
        tool_manager = ToolManager(
            toolset=self.wrapped,
            root_capability=parent_tm.root_capability,
            ctx=ctx,
            tools=tool.wrapped_tools,
        )

        # Tools flagged `sequential` are rendered as `async def` like the rest, unless the durable run predates that
        # (see `_renders_sequential_async`); the executor settles each one alone.
        global_sequential = global_mode_is_sequential(tool_manager.get_parallel_execution_mode)
        sequential_tools = {name for name, td in callable_defs.items() if td.sequential}

        speculation = self.speculation
        if speculation is not None and not ctx.durability.active:
            # The code is complete here, so every literal eligible call not already in flight
            # launches now; the snippet's sequential awaits then collect from tasks that are all
            # already running instead of blocking one another.
            await speculation.prelaunch_for_execution(ctx, execution, code)

        # Type-check only the first executed snippet. Monty's checker can reject valid later
        # snippets that reuse imports or pass a runtime-validated dict to a TypedDict parameter.
        type_check = fresh_repl and bool(callable_defs or self.external_modules)
        type_check_stubs = self._build_type_check_stubs(callable_defs, tool.inline_names) if type_check else None

        # One collector is reused across eager feeds. This keeps the same output cap and error
        # behavior as a normal call while presenting one combined result to the model.
        capture = execution.capture

        # Where the engine's loop can't be woken from another thread, a snippet's turns run in durable units when
        # they can. Under Azure Durable Task they always do (see `_refuse_unbounded_snippets`), so only Temporal
        # calls a live session through the portal.
        blocks_thread_wakeups = _blocks_thread_wakeups(ctx)
        configured = _resolve_resource_limits(self.resource_limits)
        limits = replay_safe_limits(configured, replayed=_replaying_engine(ctx) is not None)
        reraise = _durable_run_ending_error_types(ctx)
        if repl is not None and await repl.restore(run_state, limits=limits, use_portal=blocks_thread_wakeups):
            # The type checker would reject the names the restored state defines.
            fresh_repl = type_check = False
        # Set after any restore, which can reset the session and with it the record.
        execution.file_digests = run_state.file_digests
        executor = partial(
            MontyExecutor,
            dispatch=partial(self._dispatch_tool_call, ctx, execution, tool_manager, tool),
            valid_names=callable_defs,
            sequential_names=sequential_tools,
            inline_names=set(tool.inline_names),
            global_sequential=global_sequential,
            # The configured limit, kept under durable execution too: Monty's elapsed-time
            # check is dropped where the engine replays, but sleeps are charged what they request.
            max_sleep_seconds=configured.get('max_feed_duration_secs'),
            # Already converted in `__post_init__`; this narrows the field's type.
            os_handler=as_os_handler(self.os_access),
            module_functions=self._module_functions,
            module_call_guard=partial(self._module_call_guard, ctx, execution),
            reraise=reraise,
        )

        async def run_feed() -> MontyComplete | TurnComplete:
            start, portal = await self._feed_start(
                ctx,
                run_state,
                code,
                capture,
                type_check_stubs=type_check_stubs if type_check else None,
                limits=limits,
                blocks_thread_wakeups=blocks_thread_wakeups,
            )
            return await self._feed(executor(portal=portal), start, run_state, execution, fresh_repl=fresh_repl)

        try:
            completed = await run_feed()
        except MontyStoresNoSessions:
            _refuse_storeless_server(unbounded)
            # The first turn ran no code, so the snippet runs in the workflow, as before turns were activities.
            run_state.stores_sessions = False
            completed = await run_feed()

        _raise_run_ending_error(execution)
        result = completed.output
        if result is not None:
            result = model_safe_result(_rebuild_returned_files(result, frozenset(run_state.file_digests)))

        return result

    async def _runtime_error_retry(
        self, error: MontyFailure, run_state: MontyRunState, execution: RunCodeExecution
    ) -> ModelRetry:
        """Record an uncaught runtime error, resetting the session when the error left it unusable.

        Raises `ToolFailed` instead when the snippet let a nested call's `ToolFailed` escape.
        """
        # The snippet ran, so a session kept after its error holds what it defined.
        run_state.has_executed_feed = True
        limit = exceeded_sandbox_limit(error)
        reset_advice = self._runtime_reset_advice(limit, session_lost=error.session_lost)
        if reset_advice:
            await run_state.reset()
        # A run-ending error ends the call instead (raised by `_runtime_failure_retry`, after an escaped
        # `ToolFailed`), so the failure is recorded only when none is pending.
        if execution.run_ending_error is None:
            execution.failure = RunCodeFailure('runtime' if limit is None else 'resource_limit', limit=limit)
        _raise_escaped_tool_failed(error, execution, reset_advice=reset_advice)
        return _runtime_failure_retry(error, execution, limit=limit, reset_advice=reset_advice)

    @staticmethod
    def _runtime_reset_advice(limit: SandboxLimit | None, *, session_lost: bool) -> str:
        """What the retry tells the model when a runtime error leaves the session to reset, or `''` to keep it.

        A timeout stops the snippet mid-step, Monty does not guarantee heap integrity after a memory
        limit fires, and a server that could not keep the session has already dropped it.
        """
        if limit == 'max_duration_seconds':
            advice = _TIME_LIMIT_MESSAGE
        elif limit == 'max_memory':
            advice = (
                'The sandbox ran out of memory and the session was reset. '
                'Re-run any imports, recreate any state you need, and use less memory: '
                'process smaller batches, avoid large intermediate values, and print less output.'
            )
        elif session_lost:
            advice = (
                'The sandbox could not keep the session after this error, so it was reset. '
                'Re-run any imports and recreate any state you need.'
            )
        else:
            return ''
        return f'\n\n{advice}'

    async def _feed_failure_retry(
        self, error: BaseException, run_state: MontyRunState, execution: RunCodeExecution, *, fresh_repl: bool
    ) -> ModelRetry | None:
        """Reset the session a failed feed left unusable and build the retry to raise for it.

        Returns `None` for an interruption, which the caller re-raises unchanged. Raises `ToolFailed`
        instead when the snippet let a nested call's `ToolFailed` escape.
        """
        if isinstance(error, MontyTurnUnavailable):
            await run_state.reset()
            raise error.error
        failure = error.failure if isinstance(error, MontyTurnFailed) else MontyFailure.from_error(error)
        if failure is None:
            # An interruption re-raises unchanged after dropping the suspended session.
            await run_state.reset()
            return None
        capture = execution.capture
        match failure.kind:
            case 'syntax':
                if fresh_repl:
                    # No code ran, so discard the checkout-time type stubs. A later step may expose
                    # a different tool catalog (for example after Tool Search discovers a tool).
                    await run_state.reset()
                execution.failure = RunCodeFailure('syntax')
                return ModelRetry(f'Syntax error in code:\n{capture.prepend_to(failure.display)}')
            case 'typing':
                # Typing errors can only come from the fresh-feed check above.
                await run_state.reset()
                execution.failure = RunCodeFailure('type_check')
                return ModelRetry(f'Type error in code:\n{capture.prepend_to(failure.display)}')
            case 'runtime':
                return await self._runtime_error_retry(failure, run_state, execution)
            case 'not_stored':
                # Retrying soon would meet the same refusal, so the run fails with the reason.
                await run_state.reset()
                raise UserError(failure.display)
            case 'crashed' | 'disconnected' | 'other' | 'panic':  # pragma: no branch
                # The worker, its connection, or the host failed rather than the code, so the REPL state
                # can't be trusted: reset, and the retry starts from a fresh, type-checked session.
                await run_state.reset()
                _raise_run_ending_error(execution)
                kind = worker_failure(failure)
                execution.failure = RunCodeFailure('host' if failure.kind == 'other' else failure.kind)
                message = _WORKER_FAILURE_ADVICE[kind]
                if kind == 'other':
                    # A remote pool's error text can carry its URL or credentials, so only the type is shown.
                    remote = self.monty_sandbox is not None
                    shown = failure.type_name if remote else f'{failure.type_name}: {failure.display}'
                    message += f'\n{capture.prepend_to(shown)}'
                return ModelRetry(f'{message}{_started_calls_note(execution)}')

    def _dispatch_tool_call(
        self,
        ctx: RunContext[AgentDepsT],
        execution: RunCodeExecution,
        tool_manager: ToolManager[AgentDepsT],
        tool: _RunCodeTool[AgentDepsT],
        sandbox_name: str,
        kwargs: dict[str, Any],
    ) -> Coroutine[Any, Any, Any]:
        """Reserve nested-call budget, then build the coroutine that runs the call.

        The reservation is synchronous because the executor turns each deferred call into an
        `asyncio.Task` as soon as this returns, without yielding to the event loop in between.
        Counting inside the coroutine would let one `asyncio.gather` over many calls allocate a
        host task per call before the first check ran, which is the cost the budget bounds.
        Refusing here means no task is created; the executor hands the error to the sandbox at
        the call site, so calls that already completed keep their recorded results.
        """
        _refuse_after_output(execution)
        original_name = tool.sanitized_to_original.get(sandbox_name, sandbox_name)
        tool_call_id = execution.next_tool_call_id(max_tool_calls=self.max_tool_calls)
        args = schema_arg_names(tool.callable_defs[sandbox_name], kwargs)
        if (output_name := tool.output_names.get(sandbox_name)) is not None:
            return self._submit_output(
                ctx, execution, ToolCallPart(tool_name=output_name, args=args, tool_call_id=tool_call_id)
            )
        call_part = ToolCallPart(tool_name=original_name, args=args, tool_call_id=tool_call_id)
        speculation = self.speculation
        if speculation is not None:
            claimed = speculation.claim(execution.parent_tool_call_id, sandbox_name, kwargs)
            if claimed is not None:
                execution.claimed_launches.append(claimed)
                return execution.dispatching(tool_call_id, speculation.adopt(ctx, execution, claimed, call_part))
        return execution.dispatching(
            tool_call_id, self._run_tool_call(ctx, execution, tool_manager, sandbox_name, call_part)
        )

    @asynccontextmanager
    async def _module_call_guard(
        self, ctx: RunContext[AgentDepsT], execution: RunCodeExecution, name: str
    ) -> AsyncGenerator[None]:
        """Refuse a host module call a tool call would be refused for, and bracket it for speculation.

        Eager statements run while the model streams, so a module function waits for a parallel input
        guard's verdict as a tool call does. It may write state a speculative read already saw, so it is
        an unsafe call.
        """
        _refuse_after_output(execution)
        if not await input_guardrails_allow(ctx):
            raise RuntimeError(f'{name!r} did not run: an input guardrail did not allow the prompt.')
        with self.speculation.unsafe_call() if self.speculation is not None else nullcontext():
            yield

    async def _run_tool_call(
        self,
        ctx: RunContext[AgentDepsT],
        execution: RunCodeExecution,
        tool_manager: ToolManager[AgentDepsT],
        sandbox_name: str,
        call_part: ToolCallPart,
    ) -> Any:
        """Run a single tool call dispatched from inside the sandbox.

        Returns the serialized tool result on success. On failure, the exception propagates:
        the execution loop passes it back into Monty via `ExternalException` so the sandbox
        sees it at the `await` site.
        """
        execution.nested_calls[call_part.tool_call_id] = call_part
        speculation = self.speculation
        guard: AbstractContextManager[None] = nullcontext()
        if speculation is not None and speculation.eligible(sandbox_name):
            await speculation.report_miss(ctx, execution, sandbox_name, call_part)
        elif speculation is not None:
            guard = speculation.unsafe_call()
        with running_cell_scope(lambda: _cell_of(execution)), guard:
            return execution.finish(call_part, await run_nested_call(tool_manager, call_part))

    @staticmethod
    async def _submit_output(ctx: RunContext[AgentDepsT], execution: RunCodeExecution, call_part: ToolCallPart) -> None:
        """Submit the run's output from the sandbox, then stop the snippet by raising at its call site.

        Raising a regular exception (rather than one Monty can't deliver into the sandbox) keeps the
        REPL usable, so after a rejection the model can fix the variables it built and call again.
        """
        tool_call_id = call_part.tool_call_id
        execution.nested_calls[tool_call_id] = call_part
        # An output function can have side effects, so it waits for a parallel input guard like any tool.
        if not await input_guardrails_allow(ctx):
            raise RuntimeError(
                f'Output {call_part.tool_name!r} was not submitted: an input guardrail did not allow the prompt.'
            )
        try:
            await ctx.submit_output(call_part.tool_name, call_part.args_as_dict())
        except ToolRetryError as e:
            rejection = e.tool_retry
            assert isinstance(rejection, ToolReturnPart), '`submit_output` answers the `run_code` call'
            execution.output_submission = rejection
            execution.nested_returns[tool_call_id] = replace(
                rejection, tool_name=call_part.tool_name, tool_call_id=tool_call_id
            )
            raise RuntimeError('The output was rejected, so the code stopped here.') from None
        except (UsageLimitExceeded, OutputBlocked) as e:
            # Both end the run, as they would outside the sandbox. Snippet code can catch them at the call
            # site, so the feed re-raises them once it stops.
            execution.run_ending_error = e
            raise
        execution.output_submission = 'accepted'
        execution.nested_returns[tool_call_id] = ToolReturnPart(
            tool_name=call_part.tool_name, content='Final output submitted.', tool_call_id=tool_call_id
        )
        raise RuntimeError('The final output was submitted, so the code stopped here.')

    def _partition_callable_tools(
        self, wrapped_tools: dict[str, ToolsetTool[AgentDepsT]]
    ) -> tuple[dict[str, ToolDefinition], dict[str, str]]:
        """Partition via `partition_callable_tools`, warning once per tool lacking a return schema."""
        callable_defs, sanitized_to_original = partition_callable_tools(
            wrapped_tools, owner='CodeMode', reserved_name=RUN_CODE_TOOL_NAME
        )
        missing_return_schema: list[str] = []
        for safe_name, td in callable_defs.items():
            name = sanitized_to_original.get(safe_name, safe_name)
            if td.return_schema is None and name not in self._warned_missing_return_schema:
                missing_return_schema.append(name)
        _warn_missing_return_schemas(missing_return_schema)
        # Recorded only once warned, so a warning escalated to an error is raised again next time.
        self._warned_missing_return_schema.update(missing_return_schema)
        return callable_defs, sanitized_to_original

    @staticmethod
    def _build_description(
        callable_defs: dict[str, ToolDefinition],
        inline_names: Container[str],
        *,
        has_os: bool,
        has_mount: bool,
        has_clock: bool,
        host_modules: str,
    ) -> str:
        """Render the `run_code` description: base prose + TypedDicts + function signatures."""
        base = _base_description(has_os=has_os, has_mount=has_mount, has_clock=has_clock, host_modules=host_modules)
        catalog = CodeModeToolset._render_catalog(callable_defs, inline_names)
        if not catalog:
            return base
        return base + '\n\n' + catalog

    @staticmethod
    def _render_catalog(callable_defs: dict[str, ToolDefinition], inline_names: Container[str]) -> str:
        """Render the functions-header + TypedDict + function-signature blocks, or `''` if no defs.

        Excludes the `run_code` base prose; the catalog is the discovery-driven portion that's
        cache-hostile when carried in `run_code.description`. Used by `_build_description`
        (default static-description path) and by `get_instructions` (the `dynamic_catalog`
        path, which moves it into instructions instead).
        """
        if not callable_defs:
            return ''

        sigs, conflicting = signatures_and_conflicts(callable_defs)
        type_blocks = FunctionSignature.render_type_definitions(sigs, conflicting)
        function_blocks = [
            td.render_signature('...', is_async=name not in inline_names, conflicting_type_names=conflicting)
            for name, td in callable_defs.items()
        ]

        has_sync = any(name in inline_names for name in callable_defs)
        has_async = any(name not in inline_names for name in callable_defs)
        sections = [_functions_header(has_sync=has_sync, has_async=has_async)]
        if type_blocks:
            sections.append('```python\n' + '\n\n'.join(type_blocks) + '\n```')
        sections.append('```python\n' + '\n\n'.join(function_blocks) + '\n```')
        return '\n\n'.join(sections)

    @staticmethod
    def _build_type_check_stubs(callable_defs: dict[str, ToolDefinition], inline_names: Container[str]) -> str:
        """Build Python stubs for Monty's static type checker."""
        sigs, conflicting = signatures_and_conflicts(callable_defs)
        parts = ['import asyncio\nfrom typing import Any, TypedDict, NotRequired, Literal']
        type_blocks = FunctionSignature.render_type_definitions(sigs, conflicting)
        parts.extend(type_blocks)
        parts.extend(
            td.render_signature(
                'raise NotImplementedError()', is_async=name not in inline_names, conflicting_type_names=conflicting
            )
            for name, td in callable_defs.items()
        )
        return '\n\n'.join(parts)
