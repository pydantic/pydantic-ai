"""C1, the route matrix: each case's calls reach the model the same on every route a tool call can take.

Each case's `calls` run with every capability it builds lowered to `with_authority('none')`, once as plain tool calls
(the native route) and once through each other route in `ROUTES`. A lowered capability's tools are offered through its
gate tool, which `run_code` and `ToolBridge` never wrap, so on those routes (`OPERATOR_ROUTES`) both runs keep the
capabilities at `'operator'` instead. What a call returns travels in a carrier of the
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
import warnings
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from datetime import UTC, datetime, tzinfo
from pathlib import Path
from typing import Literal, get_args

import pytest
from _pytest.mark import ParameterSet

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, PrepareTools
from pydantic_ai.capabilities.conformance import Calls
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    Authority,
    CapabilitySource,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo
from pydantic_ai.tools import ToolDefinition
from pydantic_ai_harness import BackgroundTools, CodeMode, SubAgent, SubAgents, ToolBridge
from pydantic_ai_harness.code_mode import CodeModeReturnSchemaWarning

from ..append_only import OneCallPerResponse, ToolArgs, ToolCall, drain_events, run_through_ui, ui_imports_successful
from ..conftest import try_import
from .capability_runs import (
    CASES,
    PAYLOAD,
    PROBE_MOVES_CACHE_PREFIX,
    PROBES,
    PUBLIC,
    SUBJECTS,
    RouteRun,
    build_lowered,
    calls_at,
    case_calls,
    run_native,
    tools_ran,
    typed_history,
)

with try_import() as ipython_installed:
    from pydantic_ai_harness.ipython_code_mode import IPythonCodeMode, IPythonKernel

_FROZEN_NOW = datetime(2026, 12, 23, 3, 30, tzinfo=UTC)
"""The stamp every request in this module carries, so no run crosses an hour boundary another doesn't."""


class _FrozenDatetime(datetime):
    @classmethod
    def now(cls, tz: tzinfo | None = None) -> datetime:
        return _FROZEN_NOW.astimezone(tz) if tz is not None else _FROZEN_NOW.replace(tzinfo=None)


@pytest.fixture(autouse=True)
def _freeze_request_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin request stamps (`pydantic_ai._utils.now_utc` reads this `datetime`).

    `LogfireMCP._current_utc` states the hour of the last request's stamp, appended when it changes. The native and
    routed runs execute one after the other, so an hour boundary inside one run but not the other appends an extra
    `InstructionDeltaPart` to that run alone (https://github.com/pydantic/pydantic-ai/issues/19568). Frozen, both
    runs state the same hour.
    """
    monkeypatch.setattr('pydantic_ai._utils.datetime', _FrozenDatetime)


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

OPERATOR_ROUTES: frozenset[Route] = frozenset({'code_mode', 'ipython_code_mode', 'tool_bridge'})
"""Routes that only dispatch tools whose definitions are the operator's: a capability below `'operator'` offers its
tools through its gate tool, which the route leaves native, so the calls run with the capabilities at `'operator'`."""


def _authority(route: Route) -> Authority:
    return 'operator' if route in OPERATOR_ROUTES else 'none'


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


_ISSUE = 'https://github.com/pydantic/pydantic-ai/issues/'
_BACKGROUND_NAME = (
    f'{_ISSUE}12391: `BackgroundTools` folds `ToolReturn.content` into its result frame, which keeps the frame but drops the '
    'capability that wrote it (`background_tools/_capability.py`, `_format_background_result`)'
)

_CODE_MODE_TWICE = (
    'a code mode capability inside another code mode: both register `run_code`, which a second one may not, so the '
    'pair is refused as a configuration error rather than routed'
)
_DELEGATES_TO_SELF = (
    "`Coder`'s `SubAgents(include_self=True)` delegates to the running agent, so a sub-agent that gets it from "
    '`shared_capabilities`, rather than bound to its `Agent`, is refused as a configuration error'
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
    ('ComputerUse', 'ipython_code_mode'): (
        'refused: an attached workspace with no ref, so `IPythonCodeMode` will not run it on the host',
        UserError,
    ),
    ('probe:tool_return_content', 'background_tools'): (_BACKGROUND_NAME, AssertionError),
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
        f"the background result's extra request, past the calls, is compacted too, and {_RESCRIPTS_AFTER_COMPACTION}"
    ),
    ('SummarizingCompaction', 'vercel_ai'): _UI_COMPACTS,
    ('SummarizingCompaction', 'ag_ui'): _UI_COMPACTS,
    ('Freehand', 'background_tools'): (
        "`Freehand`'s per-turn status meter enqueues one request-scoped `FreehandMeterPart` per model request, so "
        "`background_tools`'s extra waiting request records one more meter part than native"
    ),
    # Lowered, its call goes through a gate tool whose catalog is in the first request, which the summary replaces
    # with less, so the compaction it requests is kept.
    ('CompactOnRequest', 'vercel_ai'): _UI_COMPACTS,
    ('CompactOnRequest', 'ag_ui'): _UI_COMPACTS,
    **{
        (probe, route): (
            "a probe's capability is at `'none'` to show what its content says, and a capability below `'operator'` "
            'offers its tools through its gate tool, which this route leaves native'
        )
        for probe in PROBES
        for route in OPERATOR_ROUTES
    },
}
"""A route that a case's calls can't be compared on, with why."""

_BRIDGED_BY_CODE_MODE = {('CodeMode', 'tool_bridge'), ('ToolBridge', 'code_mode')}
"""Code Mode over `ToolBridge`, whose dispatcher tools declare no return schema, which Code Mode warns about."""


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
            tool_kind=tool_def.tool_kind,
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


def _has_prompt(message: ModelMessage) -> bool:
    return isinstance(message, ModelRequest) and any(isinstance(part, UserPromptPart) for part in message.parts)


async def _through(
    route: Route,
    calls: Calls,
    native: RouteRun,
    directory: Path,
    kernel: IPythonKernel | None = None,
    authority: Authority = 'none',
) -> RouteRun:
    """What the calls do on `route`, given what they did natively, with the capabilities at `authority`."""
    if route == 'type_adapter':
        loaded = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(native.messages))
        return RouteRun(loaded, native.ran)
    capabilities, observer = await build_lowered(calls, directory, authority)
    # A sub-agent's run doesn't stream.
    script = OneCallPerResponse(
        calls_at(calls, authority).made, wrap=_WRAPS.get(route), unstreamed=route == 'sub_agent'
    )
    if route in ('vercel_ai', 'ag_ui'):
        agent = Agent(script.model, deps_type=type(None), capabilities=[*capabilities, observer])
        protocol: Literal['vercel', 'agui'] = 'vercel' if route == 'vercel_ai' else 'agui'
        first = (await run_through_ui(protocol, agent, 'go')).all_messages()
        # The client sends the whole conversation back, and the server keeps the history it stored, up to the second
        # prompt's request. Continuing a history merges adjacent requests, as on any route, so that prompt is the
        # last one in the history, not necessarily at `len(first)`; anything else the server stores before it is
        # compared.
        kept = (await run_through_ui(protocol, agent, 'next', message_history=first)).all_messages()
        prompt = max(i for i, message in enumerate(kept) if _has_prompt(message))
        return RouteRun(kept[:prompt], tools_ran(calls, observer))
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
        return RouteRun(history, tools_ran(calls, observer))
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
    return RouteRun(result.all_messages(), tools_ran(calls, observer))


def _subjects_meta() -> dict[str, tuple[str | None, str | None]]:
    return {
        **{
            name: (case.moves_cache_prefix, case.launches_python)
            for name, case in sorted(CASES.items())
            if name in PUBLIC and case.calls is not None
        },
        **{name: (PROBE_MOVES_CACHE_PREFIX.get(name), None) for name in PROBES},
    }


def _subject_params() -> Iterator[ParameterSet]:
    for name, (moves_cache_prefix, launches_python) in _subjects_meta().items():
        if launches_python is not None:
            # Subjects that spawn a child kernel per run (e.g. `IPythonCodeMode`) fan out per route so each item stays
            # well under the per-test time budget and runs in parallel across workers.
            for route in _NON_IPYTHON_ROUTES:
                marks: list[pytest.MarkDecorator] = [pytest.mark.subprocess(reason=launches_python, conditional=True)]
                if moves_cache_prefix is not None:  # pragma: no cover
                    marks.append(pytest.mark.moves_cache_prefix(reason=moves_cache_prefix))
                yield pytest.param(name, (route,), marks=marks, id=f'{name}-{route}')
            continue
        marks = []
        if moves_cache_prefix is not None:
            marks.append(pytest.mark.moves_cache_prefix(reason=moves_cache_prefix))
        yield pytest.param(name, _NON_IPYTHON_ROUTES, marks=marks, id=name)


def _matrix(routes: Sequence[Route]) -> Iterator[ParameterSet]:
    for name, (moves_cache_prefix, launches_python) in _subjects_meta().items():
        for route in routes:
            marks: list[pytest.MarkDecorator] = []
            if (known := KNOWN.get((name, route))) is not None:
                reason, raises = known
                marks.append(pytest.mark.xfail(strict=True, raises=raises, reason=reason))
            if (inapplicable := INAPPLICABLE.get((name, route))) is not None:
                marks.append(pytest.mark.skip(reason=inapplicable))
            if moves_cache_prefix is not None:
                marks.append(pytest.mark.moves_cache_prefix(reason=moves_cache_prefix))
            if launches_python is not None:
                # Conditional: a route that refuses the case may do so before the process starts.
                marks.append(pytest.mark.subprocess(reason=launches_python, conditional=True))
            yield pytest.param(name, route, marks=marks, id=f'{name}-{route}')


async def _assert_same(
    name: str,
    route: Route,
    directory: Path,
    kernel: IPythonKernel | None = None,
    authority: Authority | None = None,
    native_cache: dict[Authority, tuple[RouteRun, Path]] | None = None,
) -> None:
    calls = case_calls(name)
    authority = _authority(route) if authority is None else authority
    if native_cache is not None and authority in native_cache:
        native, native_dir = native_cache[authority]
    else:
        native_dir = directory / f'native-{authority}'
        native = await run_native(calls, native_dir, authority)
        assert native.ran, 'the calls ran no tool'
        if native_cache is not None:
            native_cache[authority] = (native, native_dir)
    routed = await _through(route, calls, native, directory / route, kernel, authority)
    with_content = name in PROBES
    expected = typed_history(native.messages, with_content=with_content, root=native_dir)
    # A file's path is compared under the directory its run built the capabilities in.
    routed_root = native_dir if route == 'type_adapter' else directory / route
    actual = typed_history(routed.messages, with_content=with_content, root=routed_root)
    expected_ran = list(native.ran)
    if route == 'background_tools':
        # Background tasks run concurrently, so they end, and report, in any order.
        expected_ran.sort()
        routed.ran.sort()
        expected.sort(key=repr)
        actual.sort(key=repr)
    assert routed.ran == expected_ran, f'on {route} the calls ran {routed.ran}, not {expected_ran}'
    assert actual == expected


_NON_IPYTHON_ROUTES: tuple[Route, ...] = tuple(route for route in ROUTES if route != 'ipython_code_mode')


@pytest.mark.parametrize(('name', 'routes'), list(_subject_params()))
async def test_calls_reach_the_model_the_same_on_every_route(
    name: str, routes: tuple[Route, ...], tmp_path: Path
) -> None:
    native_cache: dict[Authority, tuple[RouteRun, Path]] = {}
    ui_ok = ui_imports_successful()
    skipped: list[str] = []
    for route in routes:
        if (name, route) in INAPPLICABLE:
            continue
        if route in ('vercel_ai', 'ag_ui') and not ui_ok:  # pragma: lax no cover
            skipped.append(f'{route}: ui extras not installed')
            continue
        with warnings.catch_warnings():
            if route == 'ag_ui':
                # It loses only what the client sends back; the server-held history this route compares keeps it.
                warnings.filterwarnings('ignore', 'ag-ui-protocol .* predates the `encrypted_value`')
            if (name, route) in _BRIDGED_BY_CODE_MODE:
                warnings.filterwarnings('ignore', category=CodeModeReturnSchemaWarning)
            if (known := KNOWN.get((name, route))) is not None:
                _, raises = known
                with pytest.raises(raises):
                    await _assert_same(name, route, tmp_path, native_cache=native_cache)
            else:
                try:
                    await _assert_same(name, route, tmp_path, native_cache=native_cache)
                except pytest.skip.Exception as exc:
                    skipped.append(f'{route}: {exc}')
    if skipped:
        pytest.skip('; '.join(skipped))


@pytest.fixture(scope='module')
async def ipython_kernel() -> AsyncIterator[IPythonKernel]:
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


async def test_a_hook_skipping_an_operator_call_run_in_the_background(tmp_path: Path) -> None:
    """At `'operator'`, as the matrix runs it below `'operator'` the deny rule skips the call the gate tool dispatches."""
    await _assert_same('Permissions', 'background_tools', tmp_path, authority='operator')


def test_every_known_entry_names_a_case_and_route() -> None:
    """An entry for a case that no longer has calls, or a route that's gone, would hide the next finding there."""
    assert [key for key in [*KNOWN, *INAPPLICABLE] if key[0] not in SUBJECTS or key[1] not in ROUTES] == []


async def test_the_native_route_attributes_the_probes(tmp_path: Path) -> None:
    """The baseline the probes' routes are compared with: `plugin`'s content at `'none'`, as written."""
    for name, calls in PROBES.items():
        [seen] = typed_history((await run_native(calls, tmp_path / name)).messages, with_content=True)
        assert seen.content == PAYLOAD
        assert seen.scope == ('request' if name == 'probe:request_scoped' else 'conversation')
        assert seen.source == CapabilitySource('plugin', authority='none')
        # A reminder keeps its instruction voice, rendered with a note that it has no authority; the others are data.
        expected_frame = ('instruction', None) if name == 'probe:request_scoped' else ('data', 'capability_content')
        assert seen.frame == expected_frame
