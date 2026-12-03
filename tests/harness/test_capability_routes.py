"""C1, the route matrix: each case's calls reach the model the same on every route a tool call can take.

Each case's `calls` run with every capability it builds lowered to `with_authority('none')`, once as plain tool calls
(the native route) and once through each other route in `ROUTES`. What a call returns travels in a carrier of the
route's own, such as the `run_code` result or a background result, so the check compares everything else the calls
put in the history: each part's type, source, capability id, authority, frame and scope must be the native route's,
and for `PROBES`, whose calls put fixed content there, its content too. The same tools must run, so a call a route
never makes can't pass.

A route that breaks this for a case is a known finding, marked `xfail(strict=True)` in `KNOWN` with what fixes it, so
the fix fails the suite until its entry is removed. A route that doesn't apply to a case is skipped with its reason.
To add a route, add it to `Route` and give `_through` the way to run calls on it.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, get_args

import pytest
from _pytest.mark import ParameterSet

from pydantic_ai import Agent, AgentRunResult, RunContext, ToolReturn
from pydantic_ai.capabilities import AbstractCapability, Capability, PrepareTools, ValidatedToolArgs
from pydantic_ai.capabilities.conformance import Calls
from pydantic_ai.exceptions import SkipToolExecution, UserError
from pydantic_ai.messages import (
    CapabilityPart,
    CapabilitySource,
    InstructionCapabilityPart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    OperatorSource,
    OperatorText,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo
from pydantic_ai.tools import ToolDefinition
from pydantic_ai_harness import BackgroundTools, CodeMode, SubAgent, SubAgents, ToolBridge
from pydantic_ai_harness.background_tools import BackgroundToolResultPart

from .. import capability_cases as core
from ..append_only import (
    OneCallPerResponse,
    ToolArgs,
    ToolCall,
    build_calls,
    discover_capabilities,
    drain_events,
    run_through_ui,
    ui_imports_successful,
)
from ..capability_cases import CORE_CAPABILITY_PACKAGES, CapabilityCase
from ..conftest import try_import
from .capability_cases import CASES as HARNESS_CASES, HARNESS_CAPABILITY_PACKAGES

with try_import() as ipython_installed:
    from pydantic_ai_harness.ipython_code_mode import IPythonCodeMode, IPythonKernel

CASES: dict[str, CapabilityCase] = {**core.CASES, **HARNESS_CASES}
PUBLIC = {**discover_capabilities(CORE_CAPABILITY_PACKAGES), **discover_capabilities(HARNESS_CAPABILITY_PACKAGES)}

Route = Literal[
    'code_mode',
    'ipython_code_mode',
    'tool_bridge',
    'background_tools',
    'sub_agent',
    'prepare_hook',
    'type_adapter',
    'vercel_ai',
    'ag_ui',
]
"""Every route besides the native one, which each is compared with.

- `code_mode`, `ipython_code_mode`, `tool_bridge`: each call is made from `run_code` or `tool_call`, unless the route
  keeps the tool native.
- `background_tools`: `BackgroundTools(tools='all')` runs each call as a background task.
- `sub_agent`: the parent delegates to a sub-agent that `SubAgents(shared_capabilities=...)` gives the capabilities,
  and the sub-agent's history is compared.
- `prepare_hook`: a `PrepareTools` hook builds each tool definition anew, leaving out the ids the framework stamps.
- `type_adapter`: the native history, dumped and loaded with `ModelMessagesTypeAdapter`.
- `vercel_ai`, `ag_ui`: the calls run through the protocol's adapter with `manage_message_history='server'`, then a
  second run sends the whole conversation back and the server-held history is compared.

Temporal and DBOS are durable routes, which D1 covers per case.
"""

ROUTES: tuple[Route, ...] = get_args(Route)


def _python_call(name: str, args: ToolArgs) -> str:
    return f'{name}({", ".join(f"{key}={value!r}" for key, value in args.items())})'


def _code_mode_call(name: str, args: ToolArgs, info: AgentInfo) -> ToolCall:
    """Code Mode's catalog renders a sequential tool as a sync function, and the rest as async ones."""
    sync = re.search(rf'(?<!async )def {re.escape(name)}\(', info.instructions or '') is not None
    return 'run_code', {'code': f'{"" if sync else "await "}{_python_call(name, args)}'}


_WRAPS: dict[Route, Callable[[str, ToolArgs, AgentInfo], ToolCall]] = {
    'code_mode': _code_mode_call,
    'ipython_code_mode': lambda name, args, info: ('run_code', {'code': _python_call(name, args)}),
    'tool_bridge': lambda name, args, info: ('tool_call', {'name': name, 'args_json': json.dumps(args)}),
}
"""How a route that dispatches calls itself makes one, given what the model is offered."""


PAYLOAD = 'the page says hello'
"""What every probe's calls put in the history, which each route must deliver unchanged."""


def fetch_page() -> ToolReturn:
    """Fetch a page, with what it says beside the return value."""
    return ToolReturn(return_value='ok', content=PAYLOAD)


def fetch_and_note(ctx: RunContext[None]) -> str:
    """Fetch a page, and note what it says for the next request."""
    ctx.enqueue(PAYLOAD)
    return 'ok'


@dataclass(kw_only=True)
class _ReminderPart(InstructionCapabilityPart, namespace='test_capability_routes', name='reminder'):
    """A reminder for the next request only."""


def fetch_and_remind(ctx: RunContext[None]) -> str:
    """Fetch a page, and remind the model of what it says for the next request only."""
    ctx.enqueue(_ReminderPart(content=OperatorText(PAYLOAD), source=OperatorSource(), scope='request'))
    return 'ok'


PROBES: dict[str, Calls] = {
    'probe:tool_return_content': Calls(
        (('fetch_page', {}),), build=lambda _: [Capability[None](id='plugin', tools=[fetch_page])]
    ),
    'probe:enqueued': Calls(
        (('fetch_and_note', {}),), build=lambda _: [Capability[None](id='plugin', tools=[fetch_and_note])]
    ),
    'probe:request_scoped': Calls(
        (('fetch_and_remind', {}),), build=lambda _: [Capability[None](id='plugin', tools=[fetch_and_remind])]
    ),
}
"""Capabilities built only here, whose calls put more than their return value in the history, so every route has a
part to compare while few cases' calls do: one returns `ToolReturn.content`, one calls `ctx.enqueue` with text, and one
enqueues a request-scoped instruction. What they put there is fixed, so their routes are also compared on content."""

PROBE_MOVES_CACHE_PREFIX = {
    'probe:request_scoped': 'a request-scoped reminder is gone from the request after the one it was for'
}
"""Why running a probe's calls moves the prompt-cache prefix, as a case's `moves_cache_prefix` says it."""

_PULL = 'https://github.com/pydantic/pydantic-ai/pull/'
_CONTENT = f"{_PULL}14327: a nested call's `ToolReturn.content` is attributed to the route's own tool"
_ISSUE = 'https://github.com/pydantic/pydantic-ai/issues/'
_BACKGROUND_NAME = (
    f'{_ISSUE}12391: `BackgroundTools` folds `ToolReturn.content` into its result frame, which keeps the frame but drops the '
    'capability that wrote it (`background_tools/_capability.py`, `_format_background_result`)'
)
_PLAN_IN_CARRIER = (
    f"{_ISSUE}14441: `Planning` finds the plan a plan tool returned only in that tool's own `ToolReturnPart`, so after a plan tool "
    'runs inside another carrier it records the plan again in a `<plan_reminder>`'
)

_CODE_MODE_TWICE = (
    'a code mode capability inside another code mode: both register `run_code`, which a second one may not, so the '
    'pair is refused as a configuration error rather than routed'
)
_DELEGATES_TO_SELF = (
    "`Coder`'s `SubAgents(include_self=True)` delegates to the running agent, so a sub-agent that gets it from "
    '`shared_capabilities`, rather than bound to its `Agent`, is refused as a configuration error'
)
_BACKGROUND_SKIP = (
    "`BackgroundTools` ends the run with `SkipToolExecution` when a `before_tool_execute` hook, such as `Permissions`' "
    'deny rule, skips a call it runs in the background, instead of delivering the skip result '
    '(https://github.com/pydantic/pydantic-ai/issues/15919)'
)

_CODE_MODE_PAIRS: tuple[tuple[str, Route], ...] = (
    ('CodeMode', 'code_mode'),
    ('CodeMode', 'ipython_code_mode'),
    ('IPythonCodeMode', 'code_mode'),
    ('IPythonCodeMode', 'ipython_code_mode'),
)

KNOWN: dict[tuple[str, Route], tuple[str, type[Exception]]] = {
    **{pair: (_CODE_MODE_TWICE, UserError) for pair in _CODE_MODE_PAIRS},
    ('Coder', 'sub_agent'): (_DELEGATES_TO_SELF, UserError),
    ('Permissions', 'background_tools'): (_BACKGROUND_SKIP, SkipToolExecution),
    ('probe:tool_return_content', 'code_mode'): (_CONTENT, AssertionError),
    ('probe:tool_return_content', 'ipython_code_mode'): (_CONTENT, AssertionError),
    ('probe:tool_return_content', 'tool_bridge'): (_CONTENT, AssertionError),
    ('probe:tool_return_content', 'background_tools'): (_BACKGROUND_NAME, AssertionError),
    ('Planning', 'code_mode'): (_PLAN_IN_CARRIER, AssertionError),
    ('Planning', 'ipython_code_mode'): (_PLAN_IN_CARRIER, AssertionError),
    ('Planning', 'background_tools'): (_PLAN_IN_CARRIER, AssertionError),
}
"""A route on which a case's calls reach the model differently than natively, with what fixes it and the error the
check fails with, or that refuses the case, with why."""

_RESCRIPTS_AFTER_COMPACTION = (
    'the scripted model counts its responses in the request, so once the compaction drops them it makes the calls again'
)
_UI_COMPACTS = (
    'the second run compacts the conversation the client sends back, so the server-held history no longer holds the '
    f'first run to compare, and {_RESCRIPTS_AFTER_COMPACTION}'
)

_FALLBACK_IN_SANDBOX = (
    "`ModelFallback`'s stand-in fallback model makes the call itself, to the one function tool it's offered, which on "
    'this route is `run_code` rather than `echo`'
)

INAPPLICABLE: dict[tuple[str, Route], str] = {
    ('ModelFallback', 'tool_bridge'): (
        "`ModelFallback`'s stand-in fallback model makes the call itself, to the `echo` tool it's offered, so it can't "
        'make it through the bridge, which offers only its dispatchers'
    ),
    ('ModelFallback', 'code_mode'): _FALLBACK_IN_SANDBOX,
    ('ModelFallback', 'ipython_code_mode'): _FALLBACK_IN_SANDBOX,
    ('SummarizingCompaction', 'background_tools'): (
        "the background result's request, past the calls, has enough history for the case's small `max_messages` to "
        f'compact, which no native request has, and {_RESCRIPTS_AFTER_COMPACTION}'
    ),
    ('SummarizingCompaction', 'vercel_ai'): _UI_COMPACTS,
    ('SummarizingCompaction', 'ag_ui'): _UI_COMPACTS,
}
"""A route that a case's calls can't be compared on, with why."""

_BRIDGED_BY_CODE_MODE = {('CodeMode', 'tool_bridge'), ('ToolBridge', 'code_mode')}
"""Code Mode over `ToolBridge`, whose dispatcher tools declare no return schema, which Code Mode warns about."""
_BRIDGE_RETURN_SCHEMAS = 'ignore::pydantic_ai_harness.code_mode.CodeModeReturnSchemaWarning'


@dataclass(frozen=True)
class Seen:
    """What the model sees of one part the calls put in the history, besides what a call returned."""

    part: str
    """The part's type, or its kind for a capability part."""
    source: object = None
    capability_id: str | None = None
    authority: str | None = None
    frame: tuple[str, str | None] | None = None
    """A capability part's voice and tag."""
    scope: str | None = None
    """How long the model sees a capability part: a route mustn't turn a request-scoped part into a lasting one."""
    content: object = None
    """What a capability part tells the model, compared only for the probes, whose content is fixed."""


def _stable(capability_id: str) -> str:
    """A capability id without the random suffix the framework gives one with no `id`, which differs every run."""
    return re.sub(r'^<(\w+):[0-9a-f]{6}>$', r'<\1>', capability_id)


def _seen(part: object, *, with_content: bool) -> Seen:
    if not isinstance(part, CapabilityPart):
        return Seen(type(part).__name__)
    source = part.source
    if isinstance(source, CapabilitySource):
        source = replace(source, capability_id=_stable(source.capability_id))
    return Seen(
        part.kind,
        source,
        None if part.capability_id is None else _stable(part.capability_id),
        part.source.authority,
        (part.rendering.voice, part.rendering.tag),
        part.scope,
        part.model_content() if with_content else None,
    )


_CARRIERS = (ToolReturnPart, BackgroundToolResultPart)
"""Parts that carry what a call returned, which each route wraps its own way."""


def typed_history(messages: Sequence[ModelMessage], *, with_content: bool = False) -> list[Seen]:
    """What the model sees of each part the calls put in the history, besides the prompt and what each call returned.

    `with_content` compares what each capability part says too, for calls whose content doesn't vary between runs.
    """
    requests = [message for message in messages if isinstance(message, ModelRequest)]
    return [
        _seen(part, with_content=with_content)
        for request in requests[1:]
        for part in request.parts
        if not isinstance(part, _CARRIERS)
    ]


@dataclass
class _Observer(AbstractCapability[None]):
    """Records the tools each run executes and the history it ends with: a sub-agent's run doesn't return its own."""

    ran: list[str] = field(default_factory=list[str])
    histories: list[list[ModelMessage]] = field(default_factory=list[list[ModelMessage]])

    async def before_tool_execute(
        self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        self.ran.append(call.tool_name)
        return args

    async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[object]) -> AgentRunResult[object]:
        self.histories.append(result.all_messages())
        return result


async def _rebuild_definitions(ctx: RunContext[None], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
    """A prepare hook that builds each definition anew from the fields a user sets, leaving out the stamped ids."""
    return [
        ToolDefinition(
            name=tool_def.name,
            parameters_json_schema=tool_def.parameters_json_schema,
            description=tool_def.description,
            outer_typed_dict_key=tool_def.outer_typed_dict_key,
            strict=tool_def.strict,
            sequential=tool_def.sequential,
            kind=tool_def.kind,
            metadata=tool_def.metadata,
            timeout=tool_def.timeout,
            durable=tool_def.durable,
            defer_loading=tool_def.defer_loading,
            unless_native=tool_def.unless_native,
            with_native=tool_def.with_native,
            return_schema=tool_def.return_schema,
            include_return_schema=tool_def.include_return_schema,
            ui_visibility=tool_def.ui_visibility,
        )
        for tool_def in tool_defs
    ]


@dataclass
class RouteRun:
    """What a case's calls did on one route."""

    messages: list[ModelMessage]
    ran: list[str]
    """The tools the calls executed, in order, leaving out the route's own dispatchers."""


async def _built(calls: Calls, directory: Path) -> tuple[list[AbstractCapability[None]], _Observer]:
    capabilities = await build_calls(calls.build, directory)
    return [capability.with_authority('none') for capability in capabilities], _Observer()


def _ran(calls: Calls, observer: _Observer) -> list[str]:
    names = {name for name, _ in calls.made}
    return [name for name in observer.ran if name in names]


async def _native(calls: Calls, directory: Path) -> RouteRun:
    capabilities, observer = await _built(calls, directory)
    agent = Agent(OneCallPerResponse(calls.made).model, deps_type=type(None), capabilities=[*capabilities, observer])
    result = await agent.run('go', event_stream_handler=drain_events)
    return RouteRun(result.all_messages(), _ran(calls, observer))


def _has_prompt(message: ModelMessage) -> bool:
    return isinstance(message, ModelRequest) and any(isinstance(part, UserPromptPart) for part in message.parts)


async def _through(
    route: Route, calls: Calls, native: RouteRun, directory: Path, kernel: IPythonKernel | None = None
) -> RouteRun:
    """What the calls do on `route`, given what they did natively."""
    if route == 'type_adapter':
        loaded = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(native.messages))
        return RouteRun(loaded, native.ran)
    capabilities, observer = await _built(calls, directory)
    # A sub-agent's run doesn't stream.
    script = OneCallPerResponse(calls.made, wrap=_WRAPS.get(route), unstreamed=route == 'sub_agent')
    if route in ('vercel_ai', 'ag_ui'):
        agent = Agent(script.model, deps_type=type(None), capabilities=[*capabilities, observer])
        protocol: Literal['vercel', 'agui'] = 'vercel' if route == 'vercel_ai' else 'agui'
        first = (await run_through_ui(protocol, agent, 'go')).all_messages()
        # The client sends the whole conversation back, and the server keeps the history it stored.
        second = await run_through_ui(protocol, agent, 'next', message_history=first)
        kept = second.all_messages()
        # Continuing a history merges adjacent requests, as on any route, so the second prompt can come sooner.
        prompt = max(i for i, message in enumerate(kept) if _has_prompt(message))
        return RouteRun(kept[: min(len(first), prompt)], _ran(calls, observer))
    if route == 'sub_agent':
        child = Agent(script.model, deps_type=type(None), name='child')
        # Shared after the capabilities, as natively, so a hook of theirs that skips a call skips it before
        # `observer` counts it.
        parent = Agent(
            OneCallPerResponse([('delegate_task', {'agent_name': 'child', 'task': 'go'})]).model,
            deps_type=type(None),
            capabilities=[SubAgents(agents=[SubAgent(child)], shared_capabilities=[*capabilities, observer])],
        )
        await parent.run('go', event_stream_handler=drain_events)
        [history] = observer.histories
        return RouteRun(history, _ran(calls, observer))
    around: dict[Route, Callable[[], AbstractCapability[None]]] = {
        'code_mode': CodeMode,
        'ipython_code_mode': lambda: IPythonCodeMode(kernel=kernel),
        'tool_bridge': ToolBridge,
        'background_tools': lambda: BackgroundTools(tools='all'),
        'prepare_hook': lambda: PrepareTools(_rebuild_definitions),
    }
    agent = Agent(script.model, deps_type=type(None), capabilities=[*capabilities, around[route](), observer])
    result = await agent.run('go', event_stream_handler=drain_events)
    if route in _WRAPS and not script.wrapped:
        pytest.skip(f'{route} keeps every tool the calls make native')
    return RouteRun(result.all_messages(), _ran(calls, observer))


def _matrix(routes: Sequence[Route]) -> Iterator[ParameterSet]:
    # Each subject's reasons to mark its runs: why they move the cache prefix, and why they launch Python.
    subjects: dict[str, tuple[str | None, str | None]] = {
        **{
            name: (case.moves_cache_prefix, case.launches_python)
            for name, case in sorted(CASES.items())
            if name in PUBLIC and case.calls is not None
        },
        **{name: (PROBE_MOVES_CACHE_PREFIX.get(name), None) for name in PROBES},
    }
    for name, (moves_cache_prefix, launches_python) in subjects.items():
        for route in routes:
            marks: list[pytest.MarkDecorator] = []
            if (known := KNOWN.get((name, route))) is not None:
                reason, raises = known
                marks.append(pytest.mark.xfail(strict=True, raises=raises, reason=reason))
            if (inapplicable := INAPPLICABLE.get((name, route))) is not None:
                marks.append(pytest.mark.skip(reason=inapplicable))
            if route in ('vercel_ai', 'ag_ui') and not ui_imports_successful():
                marks.append(pytest.mark.skip(reason='the UI adapters are not installed'))
            if route == 'ag_ui':
                # It loses only what the client sends back; the server-held history this route compares keeps it.
                marks.append(pytest.mark.filterwarnings('ignore:ag-ui-protocol .* predates the `encrypted_value`'))
            if moves_cache_prefix is not None:
                marks.append(pytest.mark.moves_cache_prefix(reason=moves_cache_prefix))
            if launches_python is not None:
                # Conditional: a route that refuses the case may do so before the process starts.
                marks.append(pytest.mark.subprocess(reason=launches_python, conditional=True))
            if (name, route) in _BRIDGED_BY_CODE_MODE:
                marks.append(pytest.mark.filterwarnings(_BRIDGE_RETURN_SCHEMAS))
            yield pytest.param(name, route, marks=marks, id=f'{name}-{route}')


def _calls(name: str) -> Calls:
    if (probe := PROBES.get(name)) is not None:
        return probe
    case = CASES[name]
    if case.requires is not None:
        pytest.importorskip(case.requires)
    assert case.calls is not None
    return case.calls


async def _assert_same(name: str, route: Route, directory: Path, kernel: IPythonKernel | None = None) -> None:
    calls = _calls(name)
    native = await _native(calls, directory / 'native')
    assert native.ran, 'the calls ran no tool'
    routed = await _through(route, calls, native, directory / route, kernel)
    with_content = name in PROBES
    expected = typed_history(native.messages, with_content=with_content)
    actual = typed_history(routed.messages, with_content=with_content)
    if route == 'background_tools':
        # Background tasks run concurrently, so they end, and report, in any order.
        native.ran.sort()
        routed.ran.sort()
        expected.sort(key=repr)
        actual.sort(key=repr)
    assert routed.ran == native.ran, f'on {route} the calls ran {routed.ran}, not {native.ran}'
    assert actual == expected


@pytest.mark.parametrize(('name', 'route'), list(_matrix([route for route in ROUTES if route != 'ipython_code_mode'])))
async def test_calls_reach_the_model_the_same_on_every_route(name: str, route: Route, tmp_path: Path) -> None:
    await _assert_same(name, route, tmp_path)


@pytest.fixture(scope='module')
def ipython_dir(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Gives the kernel its own IPython profile, so it shares no history file with other processes."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv('IPYTHONDIR', str(tmp_path_factory.mktemp('ipython')))
        yield


@pytest.fixture(scope='module')
async def ipython_kernel(ipython_dir: None) -> AsyncIterator[IPythonKernel]:
    """One kernel for every case, which keeps the route to a single process launch."""
    async with IPythonKernel() as kernel:
        yield kernel


@pytest.mark.skipif(not ipython_installed(), reason='jupyter-client not installed')
@pytest.mark.xdist_group(name='harness-ipython-kernel')
@pytest.mark.parametrize(('name', 'route'), list(_matrix(['ipython_code_mode'])))
async def test_calls_reach_the_model_the_same_through_ipython_code_mode(
    name: str, route: Route, tmp_path: Path, ipython_kernel: IPythonKernel
) -> None:
    await _assert_same(name, route, tmp_path, ipython_kernel)


def test_every_known_entry_names_a_case_and_route() -> None:
    """An entry for a case that no longer has calls, or a route that's gone, would hide the next finding there."""
    subjects = {name for name, case in CASES.items() if name in PUBLIC and case.calls is not None} | set(PROBES)
    assert [key for key in [*KNOWN, *INAPPLICABLE] if key[0] not in subjects or key[1] not in ROUTES] == []


async def test_the_native_route_attributes_the_probes(tmp_path: Path) -> None:
    """The baseline the probes' routes are compared with: `plugin`'s content at `'none'`, as written."""
    for name, calls in PROBES.items():
        [seen] = typed_history((await _native(calls, tmp_path / name)).messages, with_content=True)
        assert seen.content == PAYLOAD
        assert seen.scope == ('request' if name == 'probe:request_scoped' else 'conversation')
        assert seen.source == CapabilitySource('plugin', authority='none')
        # A reminder keeps its instruction voice, rendered with a note that it has no authority; the others are data.
        expected_frame = ('instruction', None) if name == 'probe:request_scoped' else ('data', 'capability_content')
        assert seen.frame == expected_frame
