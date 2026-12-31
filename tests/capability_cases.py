"""One case per capability: how the suite builds it, and what two of it on one agent mean.

Every capability class a package ships has an entry in its package's `CASES`: this module's for
`pydantic_ai.capabilities` and `pydantic_ai.models`, `tests/harness/capability_cases.py` for Pydantic AI
Harness. `test_every_capability_has_a_case` fails until a new one gets an entry, so adding a capability is
one entry that says what two of it mean (`combine`), and, when its defaults can't build it, how to (`build`)
or why it can't run offline (`Unbuildable`). The suites that run over every capability read their cases from
here: `tests/test_history_append_only.py` and `tests/test_capability_combine.py`, and their Harness twins. A case
whose `calls` run its tools is also run by the `CONTRACTS` at the end of this module, which
`tests/harness/test_capability_contracts.py` checks, and under each durable engine, by
`tests/harness/test_durable_tool_io.py` (DBOS), `tests/harness/test_durable_temporal_replay.py` (Temporal),
`tests/harness/test_durable_prefect.py` (Prefect), `tests/harness/test_durable_aws_lambda.py` (AWS Lambda),
`tests/harness/test_durable_absurd.py` (Absurd), `tests/harness/test_durable_pgtask.py` (pgtask) and
`tests/harness/test_durable_azure_durable_task.py` (Azure Durable Task), which check the units its calls record against
its `durable_steps`. A case whose capability contributes a toolset or a tool hook
declares `calls`, or an exemption from `DECLARES_CALLS` with its reason. A public capability's calls
are defined once, in `pydantic_ai.capabilities.conformance.CALLS` (`pydantic_ai_harness.conformance.CALLS` for
Pydantic AI Harness), which a third-party durable engine's suite runs, and its case refers to them; only a case
whose calls need a stand-in from the tests defines its calls here.
`agent_docs/capability-conformance.md` lists what each area's contracts require of a capability.

This module imports nothing from Pydantic AI Harness: `tests/conftest.py` leaves `tests/harness` out of a
lane that doesn't install it, and the core suites import this module on every lane.
"""

from __future__ import annotations

import copy
import importlib
import pkgutil
import warnings
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal, TypeGuard, assert_never, cast, get_args
from unittest.mock import patch

import httpx2

from pydantic_ai import CapabilityEvent, RunContext
from pydantic_ai._ssrf import ResolvedUrl, extract_host_and_port
from pydantic_ai.capabilities import (
    MCP,
    Caching,
    Citations,
    CombinedCapability,
    CompactionThreshold,
    DynamicCapability,
    Egress,
    EgressProxy,
    FileUnderstanding,
    HandleDeferredToolCalls,
    ImageGeneration,
    Inbox,
    InboxMessage,
    Instrumentation,
    LocalWorkspace,
    ModelFallback,
    ModelFromCredentials,
    ModelInstructions,
    NativeCompaction,
    NativeTool,
    PrefixTools,
    PrepareOutputTools,
    PrepareTools,
    ProcessEventStream,
    ProcessHistory,
    RaiseContentFilterError,
    ReinjectSystemPrompt,
    ResolveModelId,
    SelectModel,
    Thinking,
    ToolSearch,
    Toolset,
    UseThreadExecutor,
    WebFetch,
    WebSearch,
    WindowsWorkspace,
    WrapperCapability,
    XSearch,
    conformance,
)
from pydantic_ai.capabilities._context_state import ContextState
from pydantic_ai.capabilities.abstract import AbstractCapability
from pydantic_ai.capabilities.conformance import CALLS, Calls, ScenarioRun
from pydantic_ai.durable_exec.conformance import Recovery, Support
from pydantic_ai.messages import (
    Authority,
    BinaryContent,
    FileUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UploadedFile,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestContext, ModelSelectionContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.native_tools import CodeExecutionTool, WebFetchTool, WebSearchTool, XSearchTool
from pydantic_ai.toolsets import FunctionToolset

from .append_only import Fixture, drain_events
from .manifests import Exempt

if TYPE_CHECKING:
    from fastmcp.server import FastMCP


CORE_CAPABILITY_PACKAGES = ('pydantic_ai.capabilities', 'pydantic_ai.models')
"""The packages whose capability classes `CASES` covers."""


@dataclass
class Anonymous:
    """No default `id`, and two of them really do coexist: two different things, both active.

    The run derives a distinct id per occurrence instead. A user who gives two the same `id`
    explicitly gets the base `combine`, which raises -- that is a mistake, not a composition.
    """

    reason: str


@dataclass
class Rejected:
    """No default `id`, and two never coexist because something else rejects them.

    Distinct from `Collides`, which is about tool names. A durability capability is refused by the
    engine's own `from_agent` lookup, which runs before an `id` would matter -- so the reason it
    cannot repeat has nothing to do with this table's subject, and saying "tool names" would be
    wrong.
    """

    reason: str


@dataclass
class Collides:
    """No default `id`, and two of them never coexist: their toolsets register the same tool names.

    A fact about the capability, not a preference. It is recorded here because the alternative --
    an `Anonymous` reason like "one per rooted directory" -- describes a configuration the fixed
    tool names make unreachable, and nothing would catch the drift.

    Whether these should instead declare a default `id`, so that two merge, is a decision for each
    capability's owner: merging `FileSystem` would union allow-lists, which widens access. This
    table records where the question applies rather than answering it silently.
    """

    reason: str
    make: (
        Callable[[Callable[..., AbstractCapability[None]]], tuple[AbstractCapability[None], AbstractCapability[None]]]
        | None
    ) = None
    """Builds two from the discovered class, when two can be built without credentials or a network.

    Takes the class rather than closing over an import: these capabilities live in optional groups,
    and a module-level import would break the whole file on a lane that installs none of them.
    """


@dataclass
class Combines:
    """A default `id`: two of these are one configuration stated twice, and `combine` resolves them."""

    reason: str
    make: Callable[[], tuple[AbstractCapability[None], AbstractCapability[None]]]
    """Builds two instances that state *different* configuration, so a merge is observable."""
    # `Any`: each check takes its own capability type, which no single parameter type admits.
    check: Callable[[Any], None]
    """Asserts what survived. Reads derived state too, not just the declared fields."""
    companions: Callable[[AbstractCapability[None]], Sequence[AbstractCapability[None]]] = lambda _: ()
    """What the agent needs beside one of these to run, such as the `WorkLog` a `ResetCompaction` names."""


@dataclass
class Narrows:
    """A default `id` and a `combine` that narrows rather than unions: two that disagree raise.

    The access-boundary case in "Deciding What Two Of It Mean"
    (`src/pydantic_ai_harness/agent_docs/capability-authoring.md`), for connections to a provider: merging
    two field by field could send one account's credential to another's server or drop `read_only`. `make`
    takes the class, like `Collides`, because these live in optional groups that a module-level import would
    break.
    """

    reason: str
    make: Callable[[Callable[..., AbstractCapability[None]]], tuple[AbstractCapability[None], AbstractCapability[None]]]
    """Builds two that differ, from the discovered class, without credentials or a network."""

    match: str = 'disagree on'
    """What the refusal of two that differ says."""


Policy = Anonymous | Collides | Combines | Narrows | Rejected


@dataclass(frozen=True)
class Unbuildable:
    """A capability the suites can't construct offline, with the reason."""

    reason: str


@dataclass(frozen=True)
class DurableSteps:
    """The durable units a case's calls record under each engine, in the order they record them.

    The names are persisted: a workflow recorded by one release replays by them in the next, so `DURABLE_DBOS`,
    `DURABLE_TEMPORAL`, `DURABLE_PREFECT`, `DURABLE_AWS_LAMBDA`, `DURABLE_ABSURD`, `DURABLE_PGTASK` and
    `DURABLE_AZURE_DURABLE_TASK` fail when a case records anything else. The run's own model requests are left out,
    as every case makes one per call, one per follow-up its calls' `follow_ups` counts, and one to answer. A case whose
    tools do no I/O through a durable unit records nothing, which is checked too.
    """

    dbos: tuple[str, ...] = ()
    """DBOS step names, without the `<agent name>__` prefix: `capability__<id>.<operation>` for a
    `durable_operation` or a workspace call, `mcp_server__<toolset id>.<operation>` for an MCP server."""
    temporal: tuple[str, ...] = ()
    """Temporal activity names, without the `agent__<agent name>__` prefix: `toolset__<toolset id>__call_tool` for a
    function tool, which runs in its activity, `capability__<id>__<operation>` for a `durable_operation` that
    workflow code calls, and `mcp_server__<toolset id>__<operation>` for an MCP server."""
    prefect: tuple[str, ...] = ()
    """Prefect task names, without the `<agent name>__` prefix of a task named after the agent (such as a workspace's
    `workspace_create_token`): `Call Tool: <tool name>` for a function tool, `Capability: <id>.<operation>` for a
    `durable_operation`, and `Get MCP Tools: <toolset id>`, `Get MCP Instructions: <toolset id>` and
    `Call MCP Tool: <tool name>` for an MCP server."""
    aws_lambda: tuple[str, ...] = ()
    """AWS Lambda step names, without the `<agent name>__` prefix: `function_toolset__<toolset id>.call_tool:<tool
    name>` for a function tool, `capability__<id>.<operation>` for a `durable_operation` or a workspace call, and
    `mcp_server__<toolset id>.<operation>` for an MCP server."""
    absurd: tuple[str, ...] = ()
    """Absurd step names, without the `<agent name>__` prefix or the `#<n>` that tells a step's repeats apart:
    `function_toolset__<toolset id>.call_tool:<tool name>` for a function tool, `capability__<id>.<operation>` for a
    `durable_operation` or a workspace call, and `mcp_server__<toolset id>.<operation>` for an MCP server."""
    pgtask: tuple[str, ...] = ()
    """pgtask step names, without the `<agent name>__` prefix or the occurrence that tells a step's repeats apart:
    `function_toolset__<toolset id>.call_tool:<tool name>` for a function tool, `capability__<id>.<operation>` for a
    `durable_operation` or a workspace call, and `mcp_server__<toolset id>.<operation>` for an MCP server."""
    azure_durable_task: tuple[str, ...] = ()
    """Azure Durable Task activity names, without the `<agent name>__` prefix, escaped as an activity name is, with each
    `-` doubled and any other character an activity name can't hold as `-x<hex>-`.

    Only activities are units: unlike pgtask's, they don't name the tool a toolset's call ran, and a patch or an
    external event isn't an activity, so neither is listed."""
    streams: bool = False
    """Whether the run's model requests are streamed units (`model.request_stream`, `model_request_stream`), as they
    are when a capability listens for events. The unit's name is persisted like the others, so a case whose model
    unit flips between the two fails."""
    requests: tuple[str, ...] = ()
    """The requests the calls make, as the built-in engines' suites count them in `REQUESTS`, one entry per time made:
    a case's stand-in that stops making its request then fails its cells, instead of passing with nothing to repeat."""

    def for_engine(
        self, engine: Literal['dbos', 'temporal', 'prefect', 'aws_lambda', 'absurd', 'pgtask', 'azure_durable_task']
    ) -> tuple[str, ...]:
        """The units the calls record under `engine`."""
        match engine:
            case 'dbos':
                return self.dbos
            case 'temporal':
                return self.temporal
            case 'prefect':
                return self.prefect
            case 'aws_lambda':
                return self.aws_lambda
            case 'absurd':
                return self.absurd
            case 'pgtask':
                return self.pgtask
            case 'azure_durable_task':
                return self.azure_durable_task
            case _:
                assert_never(engine)


Channel = Literal['instructions', 'tool_definitions', 'tool_returns', 'capability_parts']
"""Where a stream reaches the model: the instruction blocks, the tools it is offered, the returns of the tools it
called, or the capability parts enqueued into the conversation."""

SourceKind = Literal['operator', 'workspace', 'tool-result', 'user', 'model', 'imported', 'capability']
"""Who wrote a stream's text, as a `CapabilityPartSource`'s `source_kind` names them. Text a capability sends in
a channel other than `'capability_parts'` has the author the channel gives it: the application's own code for
instructions and tool definitions, a tool for a tool return."""


@dataclass(frozen=True)
class Stream:
    """One kind of text a capability writes to the model, and the authority it carries by default.

    Every field but `unsent` is required, so an incomplete declaration is a type error rather than a gap C7 finds.
    """

    channel: Channel
    author: SourceKind
    authority: Authority
    """The most authority the stream reaches the model with when nothing is configured, which C7 checks."""
    override: str | None
    """The `__init__` argument that sets `authority`, such as `'feedback_authority'`, or `None` while it has none."""
    unsent: str | None = None
    """Why a plain run of the case's calls can't send the stream, which C7 then doesn't require it to."""


@dataclass(frozen=True)
class CapabilityCase:
    """One capability: what two of it on one agent mean, and how the suites build it."""

    combine: Policy
    """What two of it on one agent mean, checked by `test_capability_combine_policy_holds`."""
    build: Fixture | Unbuildable | None = None
    """How to build it in a test's `tmp_path`: `None` for its defaults, or why it can't run offline."""
    requires: str | None = None
    """The module its optional dependency group provides, when its module needs one; a test skips it without."""
    env: Mapping[str, str] = field(default_factory=dict[str, str])
    """Credentials it checks when it's built; nothing is sent, as the scripted model never calls its tools."""
    calls: conformance.Calls | None = None
    """Calls that run its tools, for the contracts and suites that call them: the public ones, from `CALLS`, unless
    they need a stand-in from the tests."""
    streams: tuple[Stream, ...] | None = None
    """Every kind of text it writes to the model, for C7: `()` for a capability that writes none, `None` while its
    streams are undeclared, which `DECLARES_STREAMS` exempts until they are."""
    durable_steps: DurableSteps = DurableSteps()
    """What the calls record under each durable engine, run one per response."""
    moves_cache_prefix: str | None = None
    """Why running the calls rewrites earlier history by design, which moves the prompt-cache prefix: a suite
    that runs them one per response marks the run `moves_cache_prefix` with it."""
    launches_python: str | None = None
    """Why running the calls launches a Python interpreter, such as a kernel process: a suite that runs them marks
    the test `subprocess` with it, as `conditional`, since a durable engine may refuse the case before it launches.
    A contract whose test only builds the case launches nothing, so its test isn't marked."""

    @property
    def reason(self) -> str:
        """Why two of it mean what `combine` says, which is what classifies the capability."""
        return self.combine.reason

    @property
    def fixture(self) -> Fixture | None:
        """`build`, for a suite that already left out the unbuildable cases."""
        assert not isinstance(self.build, Unbuildable), f'an unbuildable case was built: {self.build.reason}'
        return self.build


def _is_capability_class(obj: object) -> TypeGuard[type[AbstractCapability[None]]]:
    """Whether `obj` is a capability class, and not something that merely looks like one."""
    if not isinstance(obj, type):
        return False
    try:
        return issubclass(obj, AbstractCapability)
    except TypeError:  # pragma: lax no cover
        return False


def caused_by_missing_dependency(exc: BaseException) -> bool:
    """Whether `exc` is an uninstalled optional group rather than a broken capability.

    Follows the chain rather than matching a type, because the same condition reaches this walk in
    three shapes: `ModuleNotFoundError` from the import itself, a plain `ImportError` from a module
    that re-raises install guidance, and a `UserError` a capability raises while constructing
    something at import time. The last two are raised inside an `except ImportError` block, so the
    original is on `__cause__` or `__context__` either way.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, ImportError):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


def import_package_modules(
    packages: Sequence[str], *, optional: Sequence[str] = ()
) -> list[tuple[str, ModuleType | None]]:
    """Import every module under `packages` and `optional`, returning each name with its module.

    A module whose optional dependency group is not installed has `None` in place of the module, and
    a package in `optional` that is not installed at all is left out. Any other import error is raised.
    """
    imported: list[tuple[str, ModuleType | None]] = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for package_name in (*packages, *optional):
            try:
                package = importlib.import_module(package_name)
            except ModuleNotFoundError as exc:
                if package_name not in optional or exc.name != package_name:
                    raise
                continue
            for module_info in pkgutil.walk_packages(package.__path__, f'{package_name}.'):
                try:
                    module = importlib.import_module(module_info.name)
                except Exception as exc:
                    if not caused_by_missing_dependency(exc):
                        # A real failure -- a broken module, a bad constant -- has to surface.
                        # Swallowing it drops the module's contents from the walk, and a check over them
                        # then passes because what it should have caught is invisible rather than absent.
                        # That is not hypothetical: it is how `AWSLambdaDurability` reached this branch
                        # with no policy entry while the exhaustiveness check was green locally.
                        raise
                    imported.append((module_info.name, None))
                else:
                    imported.append((module_info.name, module))
    return imported


def shipped_capability_types(packages: Sequence[str]) -> tuple[dict[str, type[AbstractCapability[None]]], list[str]]:
    """Every capability class in `packages`, public or not, and the modules the walk skipped.

    Walks the packages rather than reading an export list, so a capability that is never re-exported
    is still covered. Modules whose optional dependency group is not installed are skipped -- the
    import error means the capability could not have been used either.
    """
    found: dict[str, type[AbstractCapability[None]]] = {}
    classes: set[type[AbstractCapability[None]]] = set()
    skipped: list[str] = []
    for module_name, module in import_package_modules(packages):
        # A `conformance` module's classes are stand-ins its suites build, not capabilities the package ships.
        if module_name.rsplit('.', 1)[-1] == 'conformance':
            continue
        if module is None:
            skipped.append(module_name)
            continue
        owner = f'{module_name.split(".")[0]}.'
        for obj in vars(module).values():
            if _is_capability_class(obj) and obj is not AbstractCapability and obj.__module__.startswith(owner):
                found[obj.__name__] = obj
                classes.add(obj)
    # `CASES` is keyed by name, so two classes sharing one would collapse into a single entry and let
    # whichever lost ship with no case at all -- the exact gap this guards.
    assert len(found) == len(classes), (
        f'two capability classes share a name: {sorted(cls.__module__ + "." + cls.__name__ for cls in classes)}'
    )
    return found, skipped


def _mcp_server() -> FastMCP[None]:
    from fastmcp.server import FastMCP

    server: FastMCP[None] = FastMCP('extra', instructions='Extra server instructions.')

    @server.tool()
    def extra_tool() -> str:
        # The contracts only list this server's tool; the public `CALLS['MCP']` calls one on its own server.
        return 'extra'  # pragma: no cover

    return server


def _mcp_capability(_: Path) -> MCP[Any]:
    from pydantic_ai.mcp import MCPToolset

    return MCP(local=MCPToolset(_mcp_server()))


def lowered(calls: Calls) -> Calls:
    """`calls` as they run when their capability is lowered to `'none'`, which can offer its tools through a different
    tool, such as `MCP`'s bridge: the public `CALLS` run them as they're named natively."""
    return next(
        (LOWERED_CALLS[name] for name, public in CALLS.items() if public is calls and name in LOWERED_CALLS), calls
    )


def _lowerable_mcp(_: Path) -> list[AbstractCapability[None]]:
    """`CALLS['MCP']`'s server, with the capability `id` that names its bridge tool at `'none'`."""
    from fastmcp.server import FastMCP

    from pydantic_ai.mcp import MCPToolset

    server: FastMCP[None] = FastMCP('extra', instructions='Extra server instructions.')

    @server.tool()
    def extra_tool() -> str:
        return 'extra'

    return [MCP(local=MCPToolset(server, id='extra'), id='extra')]


LOWERED_CALLS: dict[str, Calls] = {
    'MCP': replace(
        CALLS['MCP'],
        made=(('call_mcp_c8dee78f_tool', {'tool_name': 'extra_tool', 'args_json': '{}'}),),
        build=_lowerable_mcp,
    ),
}
"""The public calls that run differently once lowered to `'none'`, by capability: the tests' own, so the public `CALLS`
stay as they are."""


def _no_op_tool() -> str:
    """Do nothing."""
    return 'ok'  # pragma: no cover


ECHO_STEPS = DurableSteps(
    temporal=('toolset__echo__call_tool',),
    prefect=('Call Tool: echo',),
    aws_lambda=('function_toolset__echo.call_tool:echo',),
    absurd=('function_toolset__echo.call_tool:echo',),
    pgtask=('function_toolset__echo.call_tool:echo',),
    azure_durable_task=('function_toolset__echo.call_tool',),
)
"""What a call to the `echo` tool records under each durable engine: `echo` does no I/O, so only the activity Temporal
runs it in, the task Prefect does, the step AWS Lambda, Absurd and pgtask do, and the activity Azure Durable Task
does."""


def _keep_history(messages: list[ModelMessage]) -> list[ModelMessage]:
    return messages


class _EmptyInboxSource:
    async def read(
        self,
        ctx: RunContext[object],
        *,
        address: str,
        read_key: str,
        at_end: bool,
    ) -> Sequence[InboxMessage]:
        return ()


def _keep_model(ctx: ModelSelectionContext[None]) -> Model:
    assert ctx.model is not None
    return ctx.model


def _check_caching(merged: Caching) -> None:
    assert merged.retention == '1h', 'a scalar takes the later value'


def _check_thinking(merged: Thinking) -> None:
    assert merged.effort == 'high', 'a scalar takes the later value'


def _check_web_search(merged: WebSearch) -> None:
    assert merged.allowed_domains == ['a.com', 'b.com'], 'allow-lists are unioned, not replaced'
    # The native tool is what reaches the provider, so the merge has to reach it too.
    assert isinstance(merged.native, WebSearchTool)
    assert merged.native.allowed_domains == ['a.com', 'b.com'], (
        'the merged allow-list must reach the native tool, or the request goes out unrestricted'
    )


def _check_web_fetch(merged: WebFetch) -> None:
    assert merged.allowed_domains == ['a.com', 'b.com']
    assert isinstance(merged.native, WebFetchTool)
    assert merged.native.allowed_domains == ['a.com', 'b.com']


def _check_reinject(merged: ReinjectSystemPrompt) -> None:
    assert merged.replace_existing is True


def _check_content_filter(merged: RaiseContentFilterError) -> None:
    assert merged.id == 'raise_content_filter_error'


def _check_citations(merged: Citations) -> None:
    assert merged.id == 'citations'


def _check_x_search(merged: XSearch) -> None:
    assert merged.allowed_x_handles == ['a', 'b']
    assert isinstance(merged.native, XSearchTool)
    assert merged.native.allowed_x_handles == ['a', 'b']


def _check_image_generation(merged: ImageGeneration) -> None:
    assert merged.quality == 'high'


def _check_file_understanding(merged: FileUnderstanding) -> None:
    assert merged.instructions == 'One sentence.', 'a scalar takes the later value'


def _check_instrumentation(merged: Instrumentation) -> None:
    assert merged.settings is not None
    assert merged.settings.include_content is False, 'a scalar takes the later value'


_FIRST_EXECUTOR = ThreadPoolExecutor(1, 'first')
_SECOND_EXECUTOR = ThreadPoolExecutor(1, 'second')


def _check_local_workspace(merged: LocalWorkspace[None]) -> None:
    # One environment: the later workspace replaces the earlier whole, so the first one's `env` never leaks.
    assert (merged.working_dir, merged.env, merged.read_only) == ('/second', None, False)


def _windows_workspaces() -> tuple[WindowsWorkspace[None], WindowsWorkspace[None]]:
    # Built as if on Windows, which they need; combining them touches no backend.
    with patch('pydantic_ai.workspaces.windows._on_windows', return_value=True):
        return WindowsWorkspace('/first', env={'FIRST_SECRET': 'x'}, read_only=True), WindowsWorkspace('/second')


def _check_tool_search(merged: ToolSearch) -> None:
    assert merged.max_results == 20, 'a scalar takes the later value'


def _check_native_compaction(merged: NativeCompaction) -> None:
    assert merged.focus_as_system_prompt is True, 'a scalar takes the later value'


def _check_compaction_threshold(merged: CompactionThreshold) -> None:
    assert (merged.fraction, merged.tokens, merged.context_window) == (None, 1000, None), (
        'the later threshold replaces the earlier one whole'
    )


def _check_thread_executor(merged: UseThreadExecutor) -> None:
    assert merged.executor is _SECOND_EXECUTOR, 'the executor that would have shadowed the other'


CASES: dict[str, CapabilityCase] = {
    # -- One per agent: a default `id`, and `combine` says what two of them mean. --
    'Caching': CapabilityCase(
        Combines(
            'an agent has one caching configuration',
            lambda: (Caching('5m'), Caching('1h')),
            _check_caching,
        )
    ),
    'Thinking': CapabilityCase(
        Combines(
            'an agent has one thinking configuration',
            lambda: (Thinking(effort='low'), Thinking(effort='high')),
            _check_thinking,
        )
    ),
    'WebSearch': CapabilityCase(
        Combines(
            'one web search configuration, but its allow-list must not be silently widened',
            lambda: (WebSearch(allowed_domains=['a.com']), WebSearch(allowed_domains=['b.com'])),
            _check_web_search,
        )
    ),
    'WebFetch': CapabilityCase(
        Combines(
            'one web fetch configuration, same allow-list concern as `WebSearch`',
            lambda: (WebFetch(allowed_domains=['a.com']), WebFetch(allowed_domains=['b.com'])),
            _check_web_fetch,
        )
    ),
    'XSearch': CapabilityCase(
        Combines(
            'one X search configuration',
            lambda: (
                XSearch(fallback_subagent_model='xai:grok-4.3', allowed_x_handles=['a']),
                XSearch(fallback_subagent_model='xai:grok-4.3', allowed_x_handles=['b']),
            ),
            _check_x_search,
        ),
        build=lambda _: XSearch(fallback_subagent_model=TestModel()),
    ),
    'ImageGeneration': CapabilityCase(
        Combines(
            'one image generation configuration',
            lambda: (
                ImageGeneration(fallback_subagent_model='openai-responses:gpt-5.4', quality='low'),
                ImageGeneration(fallback_subagent_model='openai-responses:gpt-5.4', quality='high'),
            ),
            _check_image_generation,
        )
    ),
    'FileUnderstanding': CapabilityCase(
        Combines(
            'an agent describes files one way',
            lambda: (
                FileUnderstanding(fallback_subagent_model='openai:gpt-5.6-sol'),
                FileUnderstanding(fallback_subagent_model='openai:gpt-5.6-sol', instructions='One sentence.'),
            ),
            _check_file_understanding,
        ),
        build=lambda _: FileUnderstanding(fallback_subagent_model=TestModel()),
    ),
    'Instrumentation': CapabilityCase(
        Combines(
            'an agent is instrumented one way',
            lambda: (
                Instrumentation(settings=InstrumentationSettings(include_content=True)),
                Instrumentation(settings=InstrumentationSettings(include_content=False)),
            ),
            _check_instrumentation,
        ),
        calls=CALLS['Instrumentation'],
        durable_steps=ECHO_STEPS,
        streams=(),
    ),
    'ReinjectSystemPrompt': CapabilityCase(
        Combines(
            'one reinjection policy per agent',
            lambda: (ReinjectSystemPrompt(), ReinjectSystemPrompt(replace_existing=True)),
            _check_reinject,
        )
    ),
    'Citations': CapabilityCase(
        Combines(
            'carries no configuration at all, so two are interchangeable',
            lambda: (Citations(), Citations()),
            _check_citations,
        )
    ),
    'RaiseContentFilterError': CapabilityCase(
        Combines(
            'carries no configuration at all, so two are interchangeable',
            lambda: (RaiseContentFilterError(), RaiseContentFilterError()),
            _check_content_filter,
        )
    ),
    'Egress': CapabilityCase(
        Narrows(
            'one egress route per run: two different proxies are refused rather than merged or replaced',
            lambda cls: (
                cls(EgressProxy('http://127.0.0.1:4750', headers={'X-First': '1'})),
                cls('http://127.0.0.1:4751'),
            ),
            match='name different proxies',
        ),
        build=lambda _: Egress('http://127.0.0.1:4750'),
        streams=(),
    ),
    'LocalWorkspace': CapabilityCase(
        Combines(
            'the later configuration replaces the earlier one whole',
            lambda: (LocalWorkspace('/first', env={'FIRST_SECRET': 'x'}, read_only=True), LocalWorkspace('/second')),
            _check_local_workspace,
        ),
        build=lambda tmp_path: LocalWorkspace(tmp_path),
    ),
    'WindowsWorkspace': CapabilityCase(
        Combines(
            'the later configuration replaces the earlier one whole, as with `LocalWorkspace`',
            _windows_workspaces,
            _check_local_workspace,
        ),
        build=Unbuildable(
            "Builds only on Windows; it's `LocalWorkspace` with another backend, which adds nothing to the conversation."
        ),
    ),
    'ToolSearch': CapabilityCase(
        Combines(
            'one tool-discovery configuration per agent',
            lambda: (ToolSearch(max_results=5), ToolSearch(max_results=20)),
            _check_tool_search,
        )
    ),
    'NativeCompaction': CapabilityCase(
        Combines(
            'an agent compacts natively one way',
            lambda: (NativeCompaction(), NativeCompaction(focus_as_system_prompt=True)),
            _check_native_compaction,
        )
    ),
    'CompactionThreshold': CapabilityCase(
        Combines(
            'an agent compacts past one threshold, and a `fraction` and `tokens` from two would conflict',
            # A window of its own, so it runs on a model whose window isn't known without warning.
            lambda: (CompactionThreshold(fraction=0.5, context_window=1000), CompactionThreshold(tokens=1000)),
            _check_compaction_threshold,
        ),
        # A window of its own: the suites that build every case run it on models whose window isn't known.
        build=lambda _: CompactionThreshold(tokens=1000),
    ),
    'UseThreadExecutor': CapabilityCase(
        Combines(
            'exactly one executor is in effect; nesting already made this last-wins implicitly',
            lambda: (UseThreadExecutor(_FIRST_EXECUTOR), UseThreadExecutor(_SECOND_EXECUTOR)),
            _check_thread_executor,
        ),
        build=lambda _: UseThreadExecutor(ThreadPoolExecutor(max_workers=1)),
    ),
    'ModelInstructions': CapabilityCase(
        Narrows(
            'one block per id; merging two mappings would let one shadow the other, so two that differ need their own ids',
            lambda cls: (cls({'*': 'One.'}), cls({'*': 'Two.'})),
        ),
        build=lambda _: ModelInstructions({'*': 'Instructions for every model.'}),
    ),
    # -- Several of these is the normal case, so they stay anonymous. --
    'Capability': CapabilityCase(Anonymous('a generic bundle; several per agent is the usual shape')),
    'CombinedCapability': CapabilityCase(
        Anonymous('structural container; nesting is the semantic'),
        build=lambda _: CombinedCapability([Thinking()]),
    ),
    'WrapperCapability': CapabilityCase(
        Anonymous('structural wrapper; nesting is the semantic'),
        build=lambda _: WrapperCapability(Thinking()),
    ),
    'PrefixTools': CapabilityCase(
        Anonymous('structural wrapper, applied once per wrapped capability'),
        build=lambda _: PrefixTools(Toolset(FunctionToolset([_no_op_tool])), prefix='extra'),
        calls=CALLS['PrefixTools'],
        durable_steps=ECHO_STEPS,
    ),
    'DynamicCapability': CapabilityCase(
        Anonymous('one per capability function'),
        build=lambda _: DynamicCapability(lambda ctx: Thinking()),
    ),
    'ResolvedDynamicCapability': CapabilityCase(Anonymous('the resolved form of a `DynamicCapability`')),
    'PerStepDynamicCapability': CapabilityCase(
        Anonymous('the resolved form of a `DynamicCapability(per_run_step=True)`')
    ),
    'NativeTool': CapabilityCase(
        Anonymous('one per native tool'),
        build=lambda _: NativeTool(CodeExecutionTool()),
    ),
    'NativeOrLocalTool': CapabilityCase(
        Anonymous('used directly it is parameterized by the tools passed to it'),
        build=Unbuildable(
            'Base class that needs a subclass; `WebSearch`, `WebFetch`, `XSearch` and `MCP` are its cases.'
        ),
    ),
    'MCP': CapabilityCase(
        Anonymous(
            'several servers per agent is the normal case; the URL derives its *toolset* id, not a capability id'
        ),
        build=_mcp_capability,
        requires='fastmcp',
        calls=CALLS['MCP'],
        # The server's instructions are left out, as `include_instructions` is off by default.
        durable_steps=DurableSteps(
            dbos=('mcp_server__extra.get_tools', 'mcp_server__extra.call_tool'),
            temporal=('mcp_server__extra__get_tools', 'mcp_server__extra__call_tool'),
            prefect=('Get MCP Tools: extra', 'Call MCP Tool: extra_tool'),
            aws_lambda=('mcp_server__extra.get_tools', 'mcp_server__extra.call_tool'),
            absurd=('mcp_server__extra.get_tools', 'mcp_server__extra.call_tool'),
            pgtask=('mcp_server__extra.get_tools', 'mcp_server__extra.call_tool'),
            azure_durable_task=('mcp_server__extra.get_tools', 'mcp_server__extra.call_tool'),
        ),
    ),
    'ContextState': CapabilityCase(
        Anonymous(
            'internal: `@agent.state` builds one per key; two with different keys state two streams, and with the '
            'same key the later one wins'
        ),
        build=lambda _: ContextState(key='ui_state', value=lambda ctx: {'items': ['milk']}, authority='user'),
    ),
    'Toolset': CapabilityCase(
        Anonymous('one per toolset'),
        build=lambda _: Toolset(FunctionToolset([_no_op_tool])),
        calls=CALLS['Toolset'],
        durable_steps=ECHO_STEPS,
    ),
    'Hooks': CapabilityCase(Anonymous('several hook bundles compose')),
    'Inbox': CapabilityCase(
        Narrows(
            'one inbox per id; pass distinct `id=` values to mount multiple sources',
            lambda cls: (
                cls(source=_EmptyInboxSource(), max_per_read=5),
                cls(source=_EmptyInboxSource(), max_per_read=10),
            ),
        ),
        build=lambda _: Inbox(source=_EmptyInboxSource()),
        streams=(),
    ),
    'HandleDeferredToolCalls': CapabilityCase(
        Anonymous('`CombinedCapability` chains handlers via `remaining`'),
        build=lambda _: HandleDeferredToolCalls(lambda ctx, requests: requests.build_results()),
        calls=CALLS['HandleDeferredToolCalls'],
        durable_steps=ECHO_STEPS,
    ),
    'RequestInput': CapabilityCase(
        Anonymous('deprecated alias of `HandleDeferredToolCalls`, chained the same way'),
        build=Unbuildable(
            "Deprecated alias of `HandleDeferredToolCalls` with a handler that takes a resume token, which that class's "
            'case covers; constructing it warns.'
        ),
    ),
    'ResolveModelId': CapabilityCase(
        Anonymous('returns `None` to let a later capability resolve; chaining is the feature'),
        build=lambda _: ResolveModelId(lambda ctx, model_id: None),
    ),
    'SelectModel': CapabilityCase(
        Anonymous('receives the lower-precedence model; chaining is designed'),
        build=lambda _: SelectModel(_keep_model),
    ),
    'ModelFromCredentials': CapabilityCase(
        Anonymous('each instance walks its own chain of usable candidates, as `ModelFallback` does'),
        # A `Model` instance is always usable; the step's model answers, so it's never sent anything.
        build=lambda _: ModelFromCredentials(TestModel()),
        # It only chooses the step's model: no text reaches the model from it.
        streams=(),
    ),
    'ModelFallback': CapabilityCase(
        Anonymous('each instance walks its own chain; the innermost handles a failure first'),
        # Built alone, the step's model answers, so this fallback model is never sent anything. Its `calls` make
        # the step's model unavailable for the first request, so their fallback makes the call.
        build=lambda _: ModelFallback(TestModel()),
        calls=CALLS['ModelFallback'],
        # Prefect, AWS Lambda, Absurd and pgtask name a model request's unit after its model, so the fallback model's
        # request is a unit of its own. Temporal and Azure Durable Task count it as one of the step's model requests.
        durable_steps=DurableSteps(
            temporal=ECHO_STEPS.temporal,
            prefect=('Model Request: conformance:fallback', *ECHO_STEPS.prefect),
            aws_lambda=('model.request.conformance:fallback', *ECHO_STEPS.aws_lambda),
            absurd=('model.request.conformance:fallback', *ECHO_STEPS.absurd),
            pgtask=('model.request.conformance:fallback', *ECHO_STEPS.pgtask),
            azure_durable_task=ECHO_STEPS.azure_durable_task,
        ),
    ),
    'RetryOnModelErrors': CapabilityCase(
        Anonymous(
            'each instance retries its own `retry_on`; all count the same attempts at a model against their `max_attempts`'
        )
    ),
    'BatchModelRequests': CapabilityCase(
        Anonymous('each instance is its own batching pool; a model already batched is not batched again'),
        build=Unbuildable(
            "Sends each request through the provider's batch API, which the scenario doesn't serve. A batch item's "
            "body is built by the same code as the model's own request, so it's the unbatched request's (see the "
            "providers' `batch_encode` tests)."
        ),
    ),
    'ProcessHistory': CapabilityCase(
        Anonymous('history processors stack'),
        build=lambda _: ProcessHistory(_keep_history),
    ),
    'ProcessEventStream': CapabilityCase(
        Anonymous('event-stream processors stack'),
        build=lambda _: ProcessEventStream(drain_events),
    ),
    'PrepareTools': CapabilityCase(
        Anonymous('tool preparers stack'),
        build=lambda _: PrepareTools(lambda ctx, tools: tools),
    ),
    'PrepareOutputTools': CapabilityCase(
        Anonymous('output-tool preparers stack'),
        build=lambda _: PrepareOutputTools(lambda ctx, tools: tools),
    ),
    'SetToolMetadata': CapabilityCase(
        Anonymous('one per `ToolSelector`; several selectors compose'),
        calls=CALLS['SetToolMetadata'],
        durable_steps=ECHO_STEPS,
        streams=(),
    ),
    'IncludeToolReturnSchemas': CapabilityCase(
        Anonymous('one per `ToolSelector`; several selectors compose'),
        calls=CALLS['IncludeToolReturnSchemas'],
        durable_steps=ECHO_STEPS,
        streams=(Stream('tool_definitions', 'operator', 'operator', None),),
    ),
    'DeferredCapabilityLoader': CapabilityCase(Anonymous('auto-injected only when absent')),
    'PendingMessageDrainCapability': CapabilityCase(Anonymous('auto-injected only when absent')),
    '_GroupMember': CapabilityCase(Anonymous('internal: dispatches a deferred group member, never registered')),
    'AnthropicCompaction': CapabilityCase(
        Anonymous('each appends its own compaction edit to `anthropic_context_management`, so two send both edits')
    ),
    'OpenAICompaction': CapabilityCase(
        Anonymous(
            'stateful, each defers to an `openai_context_management` already in the model settings; stateless, each '
            'runs its own trigger before the request'
        )
    ),
}
"""Every core capability, keyed by class name."""


@dataclass(frozen=True)
class Contract:
    """A property every case it applies to must have, checked by a test of its own over those cases.

    A case it applies to is checked unless `exempt` names it with a reason, which is where a capability that
    breaks the property on main is recorded, linked to the issue that tracks it.
    """

    name: str
    applies: Callable[[str, CapabilityCase], bool]
    """Whether it applies to the case of the capability with this class name."""
    exempt: Mapping[str, Exempt] = field(default_factory=dict[str, Exempt])


RENAMED = Contract(
    'renamed',
    applies=lambda _, case: case.calls is not None,
    exempt={
        'DeduplicateFileReads': Exempt(
            'its documented `file_key` example matches `read_file` by name, so under a prefix it never '
            'deduplicates: https://github.com/pydantic/pydantic-ai/issues/13967'
        ),
        **dict.fromkeys(
            ('CodeMode', 'IPythonCodeMode', 'ToolBridge'),
            Exempt(
                'its tools come from its wrapper toolset, which `PrefixTools` leaves unprefixed: '
                'https://github.com/pydantic/pydantic-ai/issues/14537'
            ),
        ),
    },
)
"""A capability's tools behave the same under `prefix_tools()`: a tool, hook or event found by name breaks it.

A tool return that quotes a tool by the name the model sees, such as `BackgroundTools`' acknowledgement, is the same
reply under a prefix: the comparison reads `'<prefix>_<tool>'` in it as `'<tool>'`, for every case.
"""


def _buildable(_: str, case: CapabilityCase) -> bool:
    return not isinstance(case.build, Unbuildable)


_ISSUES = 'https://github.com/pydantic/pydantic-ai/issues/'
_UNSET_ID_KEEPS_TOOLSET_ID = (
    f'with `id=None` the capability is anonymous, but its toolset keeps the default id: {_ISSUES}13968'
)
_SEPARATE_TOOLSET_ID = (
    'its toolset id is kept apart from the capability id, so durable operation names do not change (#10904): '
    f'{_ISSUES}13968'
)
_SKILLS_ID = (
    'its `__init__` takes no `id`, since two `Skills` combine into one; its `list_skills` and `load_skill` toolset '
    "has an id of its own, so a durable engine names their activities apart from `read_skill_file`'s"
)
_NO_DEFAULT_ID = f'it declares no default id, but its toolset has a fixed one: {_ISSUES}9233'
_USERS_TOOLSET = 'its toolset is one the user built, which keeps the id the user gave it'
_WRAPPED_TOOLSET = "it wraps another capability, whose toolset keeps that capability's id"

UNSET_ID = Contract(
    'unset_id',
    applies=_buildable,
    exempt={
        **dict.fromkeys(
            (
                'CompactOnRequest',
                'DayAI',
                'GitHub',
                'Linear',
                'Macroscope',
                'Memory',
                'Notion',
                'Ordinal',
                'Pixeltable',
                'PostHog',
                'PruneToolResults',
                'Pylon',
                'Slack',
                'SmartSearch',
                'ToolOutputLimits',
            ),
            Exempt(_UNSET_ID_KEEPS_TOOLSET_ID),
        ),
        'Planning': Exempt(f'{_UNSET_ID_KEEPS_TOOLSET_ID}; it hardcodes the toolset id (#10904)'),
        'ConversationSearch': Exempt(_SEPARATE_TOOLSET_ID),
        'PlaywrightBrowser': Exempt(_SEPARATE_TOOLSET_ID),
        'FileSystem': Exempt(_NO_DEFAULT_ID),
        'Shell': Exempt(_NO_DEFAULT_ID),
        'BrowserUse': Exempt(_NO_DEFAULT_ID),
        'Skills': Exempt(_SKILLS_ID),
    },
)
"""Built with its defaults, and with `id=None`, a capability's id is the id of every toolset it builds.

This is what both answers to what an unset `id` means (#13968) share: the default everywhere, or no id
anywhere. A capability made of others is checked through its parts, which are cases of their own.
"""

CUSTOM_ID = Contract(
    'custom_id',
    applies=_buildable,
    exempt={
        'ConversationSearch': Exempt(_SEPARATE_TOOLSET_ID),
        'PlaywrightBrowser': Exempt(_SEPARATE_TOOLSET_ID),
        'Planning': Exempt(f'its toolset hardcodes the id `planning`: {_ISSUES}13968'),
        'MCP': Exempt(_USERS_TOOLSET),
        'Toolset': Exempt(_USERS_TOOLSET),
        'PrefixTools': Exempt(_WRAPPED_TOOLSET),
        'Skills': Exempt(_SKILLS_ID),
    },
)
"""A capability built with a custom `id` gives it to every toolset it builds, so two with distinct ids never
share a toolset id, which a durable engine names its units after."""

TOOLSET_ID = Contract(
    'toolset_id',
    applies=_buildable,
    exempt={
        'MCP': Exempt(_USERS_TOOLSET),
        'Toolset': Exempt(_USERS_TOOLSET),
        'PrefixTools': Exempt(_WRAPPED_TOOLSET),
        'Capability': Exempt(
            "a bundle of the toolsets and tools the user passes it, which take the id the user gives it; it's "
            'anonymous, since several per agent is the usual shape'
        ),
        'DynamicCapability': Exempt(
            'the capability its function returns builds the toolset, and is a case of its own; one per capability '
            'function, so it has no id of its own to give its toolset'
        ),
    },
)
"""Built with its defaults, every leaf toolset a capability builds has an `id` of its own, the capability's by
default, since a durable engine names its units after it and Temporal refuses an agent with an id-less leaf.

A hostname-derived MCP id doesn't count: Temporal only names activities after an id that was chosen.
"""

COMBINE_FIXED_POINT = Contract(
    'combine_fixed_point',
    applies=lambda name, case: isinstance(case.combine, Combines) and _buildable(name, case),
    exempt={
        'SubAgents': Exempt(f'stating one roster twice raises on the repeated sub-agent name: {_ISSUES}13966'),
    },
)
"""A configuration stated twice is the same as stating it once, for one of `make`'s pair and for what the pair
combines into: the same instructions, tool definitions, model settings and native tools reach the model."""

FORWARDS_USAGE = Contract('forwards_usage', applies=lambda _, case: case.calls is not None)
"""Every request a capability's calls send, nested runs included, counts toward the run's usage and stays within
its `request_limit`, which a nested run that leaves out the run's usage or limits breaks."""

WORKSPACE_FROM_FUNCTION = Contract('workspace_from_function', applies=_buildable)
"""A capability that uses the run's workspace works the same when a capability function supplies it, which the run
selects before any `for_run`."""

PENDING_CALLS = 'pending: C0 backfill'
"""How an exemption from `declares_calls` starts when the case can have `calls`, but nobody has written them yet."""

DECLARES_CALLS = Contract(
    'declares_calls',
    applies=_buildable,
    exempt={
        'Capability': Exempt(
            'a bundle of what the user passes it; each toolset and hook it holds is a case of its own'
        ),
        'DynamicCapability': Exempt('the capability its function returns runs the tools, and is a case of its own'),
        'WrapperCapability': Exempt('forwards every hook to the capability it wraps, which is a case of its own'),
        'Hooks': Exempt(
            "runs the user's hook functions and registers none by default; `tests/test_capability_hooks.py` covers each"
        ),
        'AzureDurableTaskDurability': Exempt(
            'a durable engine: its wrapper toolset runs tools only inside a Durable Task worker'
        ),
        'BubblewrappedWorkspace': Exempt('needs a sandbox backend: the `bwrap` binary and user namespaces'),
        'PlaywrightBrowser': Exempt('needs a browser that Playwright launches'),
        'ToolSearch': Exempt(
            f'{PENDING_CALLS}; other tools run through it, so its calls run a tool of a case beside it'
        ),
        **dict.fromkeys(
            (
                'Pixeltable',
                'RequireVerification',
                'ToolCallJudge',
                'ToolOutputLimits',
                'XSearch',
            ),
            Exempt(PENDING_CALLS),
        ),
    },
)
"""A capability that contributes a toolset, a wrapper toolset or a tool hook declares `calls` that run its tools.

Every contract that runs a capability's tools applies only to a case with `calls`, so without them it passes
vacuously. An exemption says why the tools can't run offline; one whose reason starts with `PENDING_CALLS` is a
case still to be backfilled, which `test_pending_calls_backfill` counts.
"""

PENDING_STREAMS = 'pending: C7 backfill'
"""How an exemption from `declares_streams` starts: the capability's streams are still to be declared."""

_PENDING_STREAMS = tuple(
    """
    Advisor AnnounceCurrentTime AnnounceWorkingDirectory AnthropicCompaction ApprovalReviewer AskUser
    AzureDurableTaskDurability BackgroundTools BenchmarkInstructions BoxLiteSandbox BoxdSandbox BrowserUse
    BubblewrappedWorkspace Caching Capability CapabilityCreation Citations ClampOversizedMessages ClearToolResults
    CodeMode Coder CombinedCapability CompactOnRequest CompactionThreshold ComputerUse ConversationSearch
    ConvertFiles DayAI DaytonaSandbox DeduplicateFileReads DelegatedTask DelegationReports DenyUnanswered DetectLoops
    DockerContainer DynamicCapability DynamicOutput E2BSandbox ExaAgent ExaSearch FallbackCompaction FileSystem
    FileUnderstanding GitHub Goal Grain HandleDeferredToolCalls Hooks IPythonCodeMode ImageGeneration
    InContextCompaction InputGuardrail KeenableSearch KubernetesSandbox LabelCrossModelHistory Linear LocalStack
    LocalWorkspace LogfireMCP MCP Macroscope ManagedPrompt ModalSandbox ModelFallback ModelInstructions
    NativeCompaction NativeTool Notion OpenAICompaction OpenSandbox Ordinal OutputGuardrail Peers Permissions
    Pixeltable PlanMode PlanModeGuard PlaywrightBrowser PostHog PrefixTools PrepareOutputTools PrepareTools
    ProcessEventStream ProcessHistory PromptInjectionDefender PruneToolResults PydanticAIDocs Pylon
    RaiseContentFilterError ReinjectSystemPrompt RelevanceCompaction RenderSandbox RepairToolArguments RepoContext
    ReportContextUsage ReportStaleFiles ReportToolErrors RequireVerification Researcher ResetCompaction
    ResolveModelId RetryOnModelErrors SelectModel Shell ShellJobReports Skills Slack SlidingWindowCompaction
    SmartSearch SmolSandbox SpendLimits SpritesSandbox StackOne StepPersistence StreamGuardrail SubAgents
    SummarizingCompaction Thinking TieredCompaction Timers ToolBridge ToolBudgets ToolCallJudge ToolGuardrail
    ToolOutputLimits ToolSearch Toolset TrajectoryJudge UseThreadExecutor WarnNearLimits WarnOnCacheBusts WebFetch
    WebSearch WorkLog WrapUpAtLimits WrapperCapability XSearch YouResearch YouSearch
    """.split()
)
"""The cases whose `streams` are still to be declared: a PR that declares one removes it from here."""

DECLARES_STREAMS = Contract(
    'declares_streams',
    applies=_buildable,
    exempt=dict.fromkeys(_PENDING_STREAMS, Exempt(PENDING_STREAMS)),
)
"""C7: every capability declares `streams`, the kinds of text it writes to the model and the authority of each.

`()` says it writes none. One whose reason starts with `PENDING_STREAMS` is a case still to be declared, which
`test_pending_streams_backfill` counts.
"""

SENDS_ONLY_ITS_STREAMS = Contract('sends_only_its_streams', applies=lambda _, case: case.streams is not None)
"""C7: a run of the case's `calls` (one plain turn for a case without) sends the model nothing in a channel, or from
an author, its `streams` doesn't declare, and nothing with more authority than the stream declares.

A part no channel covers, such as plain user text the capability enqueues or a system prompt a hook adds only to the
request, fails too. So does a declared stream the run never sends, unless it carries an `unsent` reason.
"""

SINK = Contract('sink', applies=lambda _, case: case.calls is not None)
"""C2: lowered to `with_authority('none')`, a capability's calls send none of its text as a system message, leave no
system message in the history, and every `ModelResponse` in the history is one the model returned.

The first part is the check `Model.prepare_messages` runs on every request, which `tests/conftest.py` turns on; this
contract runs each case's calls below `'operator'`, where there is lowered text for it to find. That check takes every
system message in the history it's handed for the application's, so the second part catches one a capability writes
into the history itself: the contract's agent has no system prompt, so the application wrote none.
"""

Engine = Literal[
    'dbos', 'temporal', 'prefect', 'aws_lambda', 'absurd', 'pgtask', 'azure_durable_task', 'render', 'hatchet'
]
"""A durable execution engine, core or Harness."""

ENGINES: tuple[Engine, ...] = get_args(Engine)

ENGINE_CAPABILITIES: Mapping[Engine, str] = {
    'dbos': 'DBOSDurability',
    'temporal': 'TemporalDurability',
    'prefect': 'PrefectDurability',
    'aws_lambda': 'AWSLambdaDurability',
    'absurd': 'AbsurdDurability',
    'pgtask': 'PGTaskDurability',
    'azure_durable_task': 'AzureDurableTaskDurability',
    'render': 'RenderWorkflows',
    'hatchet': 'HatchetDurability',
}
"""The durability capability of each engine: every public `BaseDurabilityCapability` must be one of them."""

ENGINE_SUPPORT_MODULES: Mapping[Engine, str] = {
    'dbos': 'pydantic_ai.durable_exec.dbos._conformance',
    'temporal': 'pydantic_ai.durable_exec.temporal._conformance',
    'prefect': 'pydantic_ai.durable_exec.prefect._conformance',
    'aws_lambda': 'pydantic_ai_harness.aws_lambda._conformance',
    'absurd': 'pydantic_ai_harness.absurd._conformance',
    'pgtask': 'pydantic_ai_harness.pgtask._conformance',
    'azure_durable_task': 'pydantic_ai_harness.azure_durable_task._conformance',
    'render': 'pydantic_ai_harness.render._conformance',
    'hatchet': 'pydantic_ai.durable_exec.hatchet._conformance',
}
"""The support table of each engine: a module with its `SUPPORT` and `RECOVERY`.

The tables live in the engines' own packages, as plain data: the `DurableEngineSuite` subclasses and the docs
generator (`scripts/durable_exec_support.py`) read them. An engine that doesn't run the suite yet lists only what is
measured elsewhere. Importing a table imports its engine's SDK, through its package.
"""

PENDING_ENGINES: tuple[Engine, ...] = ('render', 'hatchet')
"""The engines that don't run `DurableEngineSuite` yet, whose tables list only what is measured elsewhere.

It may only shrink, which `test_every_durability_capability_has_a_suite` pins: a new engine joins with a suite.
"""

UNTESTED_ISSUE = 12291
"""Tracks running `DurableEngineSuite` under every engine."""


Scenario = Literal[
    'BackgroundTools.runs_in_background',
    'BackgroundTools.survives_approval_wait',
    'BackgroundTools.reports_in_call_order',
    'RunContext.emit_from_tool',
    'RunContext.enqueue_from_tool',
    'RunContext.emit_in_unit',
    'RunContext.enqueue_in_unit',
    'RunContext.emit_enqueue_from_hook',
    'FunctionToolset.returns_file_shaped_data',
]
"""A scenario a capability, `RunContext` or a function tool must handle under every engine, named `<owner>.<scenario>`.

A case is D1's bar on a capability's `calls`, run one per response; a scenario is a run of its own, such as a
background call kept running across a mid-run approval, which its capability's tests script. An engine's support
table has a cell for each that it doesn't support. What each scenario checks:

- `BackgroundTools.runs_in_background`: a tool marked `background` replies that it is running in the background,
  and its result arrives later as a follow-up message.
- `BackgroundTools.survives_approval_wait`: while that call is still running, the model calls a tool that needs
  approval, which a `HandleDeferredToolCalls` handler that takes a resume token answers mid-run. The call keeps
  running across the wait, without the run suspending, and its result arrives.
- `BackgroundTools.reports_in_call_order`: the model calls two background tools in one response, and the second
  finishes first. Their results still arrive in the order the model called them.
- `RunContext.*`: `ctx.emit` and `ctx.enqueue` from a function tool, from inside a durable unit (a
  `@durable_operation`), and from a hook. What the run observes, its custom and capability events and enqueued
  messages, must be the same after recovery or replay, each once. The public `SCENARIO_RUNS`
  (`pydantic_ai.capabilities.conformance`) scripts them, and every `DurableEngineSuite` subclass runs them.
- `FunctionToolset.returns_file_shaped_data`: a function tool returns plain dicts shaped like serialized file parts
  (`FILE_SHAPED_DATA`). The result comes back from the engine's durable unit as the same data it is in process: the
  request after the call holds it unchanged, with no file part anywhere in it, and no file is downloaded.
  `TEST_SCENARIO_RUNS` scripts it for the built-in engines' suites, and `tests/harness/test_durable_file_shaped_data.py`
  runs it under the engines still pending.
"""

SCENARIOS: tuple[Scenario, ...] = get_args(Scenario)


FILE_SHAPED_DATA: list[dict[str, Any]] = [
    {'kind': 'image-url', 'url': 'https://files.example.test/chart.png', 'media_type': 'image/png'},
    {
        'kind': 'document-url',
        'url': 'https://files.example.test/report.pdf',
        'media_type': 'application/pdf',
        'identifier': 'report',
    },
    {'kind': 'uploaded-file', 'file_id': 'file-report', 'provider_name': 'openai', 'media_type': 'application/pdf'},
    {'rows': [{'kind': 'image-url', 'url': 'https://files.example.test/nested.png', 'media_type': 'image/png'}]},
]
"""What the `FunctionToolset.returns_file_shaped_data` tool returns: plain data shaped like serialized `ImageUrl`,
`DocumentUrl` and `UploadedFile` parts, one of them nested. Its URLs are on a reserved test domain."""

FILE_SHAPED_DATA_KEPT = 'file-shaped data came back as data'
"""What `file_shaped_data_verdict` says when the tool's data came back unchanged."""


def file_shaped_data_tool() -> FunctionToolset[None]:
    """A toolset with one `work` tool, which returns `FILE_SHAPED_DATA`."""
    toolset = FunctionToolset[None](id='scenario')

    @toolset.tool_plain
    def work() -> list[dict[str, Any]]:
        return copy.deepcopy(FILE_SHAPED_DATA)

    return toolset


def _file_parts(value: object) -> Iterator[object]:
    """The file parts anywhere in `value`, a message part's content."""
    if isinstance(value, FileUrl | BinaryContent | UploadedFile):
        yield value
    elif isinstance(value, dict):
        for item in cast(dict[str, object], value).values():
            yield from _file_parts(item)
    elif isinstance(value, list | tuple):
        for item in cast(Sequence[object], value):
            yield from _file_parts(item)


def file_shaped_data_verdict(messages: Sequence[ModelMessage]) -> str:
    """`FILE_SHAPED_DATA_KEPT` when the request `messages` hold what `work` returned unchanged and no file part.

    Otherwise what they hold instead, which a scenario's check shows as the difference.
    """
    contents = [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart | ToolReturnPart)
    ]
    returned = [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'work'
    ]
    files = [part for content in contents for part in _file_parts(content)]
    if returned == [FILE_SHAPED_DATA] and not files:
        return FILE_SHAPED_DATA_KEPT
    return f'`work` returned {returned!r}, and the request holds the file parts {files!r}'


def file_shaped_data_model() -> FunctionModel:
    """A model that calls `work`, then answers with `file_shaped_data_verdict` of the request it is sent after it.

    For an engine without the suite, whose harness reports the run's output.
    """

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[ToolCallPart('work', {}, tool_call_id='work-call')])
        return ModelResponse(parts=[TextPart(file_shaped_data_verdict(messages))])

    return FunctionModel(respond)


@dataclass(kw_only=True)
class _FileShapedDataNote(CapabilityEvent, namespace='file_shaped_data'):
    """What `_ReportsToolData` emits: `file_shaped_data_verdict` of the request after `work`."""

    text: str


@dataclass
class _ReportsToolData(AbstractCapability[None]):
    """Emits `file_shaped_data_verdict` of the request after `work`, from a hook, in workflow code."""

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        last = ctx.messages[-1] if ctx.messages else None
        if isinstance(last, ModelRequest) and any(
            isinstance(part, ToolReturnPart) and part.tool_name == 'work' for part in last.parts
        ):
            await ctx.emit(_FileShapedDataNote(text=file_shaped_data_verdict(request_context.messages)))
        return request_context


@contextmanager
def refusing_file_downloads() -> Generator[list[str]]:
    """Route every file download to a transport that refuses it, and yield the URLs one was attempted for.

    Host names resolve to themselves, so a download of a URL on a reserved test domain reaches the transport.
    """
    attempted: list[str] = []

    def refuse(request: httpx2.Request) -> httpx2.Response:
        attempted.append(str(request.url))
        raise AssertionError(f'no file may be downloaded, but {request.url} was')

    def create_http_client(*, timeout: float | httpx2.Timeout) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(refuse))

    async def resolve(url: str, allow_local: bool) -> ResolvedUrl:
        hostname, path, port, is_https = extract_host_and_port(url)
        return ResolvedUrl(resolved_ip=hostname, hostname=hostname, port=port, is_https=is_https, path=path)

    with (
        patch('pydantic_ai._ssrf.create_async_httpx2_client', create_http_client),
        patch('pydantic_ai._ssrf.validate_and_resolve_url', resolve),
    ):
        yield attempted


TEST_SCENARIO_RUNS: Mapping[Scenario, ScenarioRun] = {
    'FunctionToolset.returns_file_shaped_data': ScenarioRun(
        Calls((('work', {}),), build=lambda _: [file_shaped_data_tool(), _ReportsToolData()]),
        observed=(f'event:{FILE_SHAPED_DATA_KEPT}',),
    ),
}
"""The scenarios the built-in engines' suites run besides the public `SCENARIO_RUNS`: they check this repository's
own tool-result handling, so a third-party engine's suite doesn't run them."""


@dataclass(frozen=True)
class EngineTable:
    """An engine's support table, read from its `_conformance.py`."""

    support: Mapping[str, Support]
    recovery: Recovery


def engine_table(engine: Engine) -> EngineTable:
    """The support table of `engine`, from `ENGINE_SUPPORT_MODULES`. Importing it imports the engine's SDK."""
    module = importlib.import_module(ENGINE_SUPPORT_MODULES[engine])
    support: Mapping[str, Support] = module.SUPPORT
    recovery: Recovery = module.RECOVERY
    return EngineTable(support, recovery)


class _EngineExemptions(Mapping[str, Exempt]):
    """The cases an engine's support table marks `refused` or `broken`, which its D1 contract exempts.

    It reads the table on first use, as importing it imports the engine's SDK: without the SDK, which a lane
    without the engine's suite lacks, it exempts nothing.
    """

    def __init__(self, engine: Engine) -> None:
        self._engine: Engine = engine

    @cached_property
    def _cells(self) -> dict[str, Exempt]:
        try:
            cells = engine_table(self._engine).support
        except ImportError:  # pragma: lax no cover
            return {}
        return {
            name: Exempt(cell.reason if cell.issue is None else f'{cell.reason}: {_ISSUES}{cell.issue}')
            for name, cell in cells.items()
            if name not in SCENARIOS and cell.level in ('refused', 'broken')
        }

    def __getitem__(self, key: str) -> Exempt:
        return self._cells[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._cells)

    def __len__(self) -> int:
        return len(self._cells)


DURABLE_DBOS = Contract(
    'durable_dbos', applies=lambda _, case: case.calls is not None, exempt=_EngineExemptions('dbos')
)
"""D1: in a DBOS workflow, a case's calls record the steps its `durable_steps.dbos` lists, and recovering the
workflow, from after its last step or from part of its record, makes none of their requests again.

DBOS runs a function tool in workflow code, so a request the tool makes outside a `durable_operation` or a
workspace call is made again on every recovery. `TestDBOS` (`tests/harness/test_durable_tool_io.py`) checks it.
Its exemptions are the cases DBOS's support table marks `refused` or `broken`.
"""

DURABLE_TEMPORAL = Contract(
    'durable_temporal', applies=lambda _, case: case.calls is not None, exempt=_EngineExemptions('temporal')
)
"""D1: in a Temporal workflow, a case's calls schedule the activities its `durable_steps.temporal` lists, and a
`Replayer` replays the recorded history equal, without a request. `TestTemporal`
(`tests/harness/test_durable_temporal_replay.py`) checks it. Its exemptions are the cases Temporal's support table
marks `refused` or `broken`.

Temporal runs a function tool in an activity named after its toolset's `id`, which every case's toolset has, so what
replays is the workflow code around it: hooks, instructions and workflow-side tools.
"""

DURABLE_PREFECT = Contract(
    'durable_prefect', applies=lambda _, case: case.calls is not None, exempt=_EngineExemptions('prefect')
)
"""D1: in a Prefect flow, a case's calls run the tasks its `durable_steps.prefect` lists, and retrying the flow run
returns their recorded results, without a request. `TestPrefect` (`tests/harness/test_durable_prefect.py`) checks it.
Its exemptions are the cases Prefect's support table marks `refused` or `broken`.

Prefect runs a function tool in a task named after the tool (`Call Tool: <tool name>`), and only for a toolset with an
`id`, which is what makes its tools durable. What a retry runs again is the flow code around the tasks: hooks,
instructions and flow-side tools.
"""

DURABLE_AWS_LAMBDA = Contract(
    'durable_aws_lambda', applies=lambda _, case: case.calls is not None, exempt=_EngineExemptions('aws_lambda')
)
"""D1: in an AWS Lambda durable execution, a case's calls record the steps its `durable_steps.aws_lambda` lists, and
replaying the recorded checkpoints, as a re-invocation does, serves their results without a request. `TestAWSLambda`
(`tests/harness/test_durable_aws_lambda.py`) checks it. Its exemptions are the cases AWS Lambda's support table marks
`refused` or `broken`.

AWS Lambda runs a function tool in a step named after its toolset's `id`, so the tool's own I/O is recorded, and what
a re-invocation runs again is the orchestrator code around the steps: hooks, instructions and event handlers.
"""

DURABLE_ABSURD = Contract(
    'durable_absurd', applies=lambda _, case: case.calls is not None, exempt=_EngineExemptions('absurd')
)
"""D1: in an Absurd task, a case's calls record the checkpoints its `durable_steps.absurd` lists, and a retry of the
task, which Absurd runs again from its stored checkpoints, serves their results without a request. `TestAbsurd`
(`tests/harness/test_durable_absurd.py`) checks it. Its exemptions are the cases Absurd's support table marks
`refused` or `broken`.

Absurd runs a function tool in a step named after its toolset's `id`, so the tool's own I/O is recorded, and what a
retry runs again is the task handler's code around the steps: hooks, instructions and event handlers.
"""

DURABLE_PGTASK = Contract(
    'durable_pgtask', applies=lambda _, case: case.calls is not None, exempt=_EngineExemptions('pgtask')
)
"""D1: in a pgtask task, a case's calls record the checkpoints its `durable_steps.pgtask` lists, and a retry of the
task, which pgtask runs again from its stored checkpoints, serves their results without a request. `TestPGTask`
(`tests/harness/test_durable_pgtask.py`) checks it. Its exemptions are the cases pgtask's support table marks
`refused` or `broken`.

pgtask runs a function tool in a step named after its toolset's `id`, so the tool's own I/O is recorded, and what a
retry runs again is the task handler's code around the steps: hooks, instructions and event handlers.
"""

DURABLE_AZURE_DURABLE_TASK = Contract(
    'durable_azure_durable_task',
    applies=lambda _, case: case.calls is not None,
    exempt=_EngineExemptions('azure_durable_task'),
)
"""D1: in a Durable Task orchestration, a case's calls record the activities its `durable_steps.azure_durable_task`
lists, and a replay of the orchestration from its history serves their results without a request.
`TestAzureDurableTask` (`tests/harness/test_durable_azure_durable_task.py`) checks it. Its exemptions are the cases
Azure Durable Task's support table marks `refused` or `broken`.

Azure Durable Task runs a function tool in an activity named after its toolset's `id`, so the tool's own I/O is
recorded, and what a replay runs again is the orchestrator's code around the activities: hooks, instructions and event
handlers.
"""

DEFAULT_ID_MATCHES_COMBINE = Contract('default_id_matches_combine', applies=lambda _name, _case: True)
"""A capability's class declares a default `id`, as `_declares_default_id` reads it, exactly when its `combine`
policy says two of it are one: `Combines` and `Narrows` declare one, so two meet and `combine` resolves them;
`Anonymous`, `Collides` and `Rejected` declare none. A new policy fails it until it is classified. It reads the
class, not an instance, so it applies to every case, the unbuildable and the private ones included. An exemption
can still only name a public case, as `test_every_exemption_names_a_case_the_contract_applies_to` checks them
against `PUBLIC`."""

CONTRACTS = (
    RENAMED,
    UNSET_ID,
    CUSTOM_ID,
    TOOLSET_ID,
    COMBINE_FIXED_POINT,
    FORWARDS_USAGE,
    WORKSPACE_FROM_FUNCTION,
    DECLARES_CALLS,
    SINK,
    DURABLE_DBOS,
    DURABLE_TEMPORAL,
    DURABLE_PREFECT,
    DURABLE_AWS_LAMBDA,
    DURABLE_ABSURD,
    DURABLE_PGTASK,
    DURABLE_AZURE_DURABLE_TASK,
    DEFAULT_ID_MATCHES_COMBINE,
    DECLARES_STREAMS,
    SENDS_ONLY_ITS_STREAMS,
)
"""Every contract, so a meta-test can check each one's exemptions."""
