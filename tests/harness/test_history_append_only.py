"""Every Harness capability keeps a conversation's requests append-only.

See `tests/append_only.py` for the scenario and the three invariants it checks, and
`tests/test_history_append_only.py` for the core capabilities. Every public capability class in
`pydantic_ai_harness` runs, constructed with its defaults or with the `build` of its case in
`tests/harness/capability_cases.py`, unless that `build` is `Unbuildable`, saying why it can't run offline.
Capabilities that keep state change it mid-conversation through `SCENARIOS`, and the clock moves an hour
between requests.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import pytest

from pydantic_ai import Agent, RunContext, Tool
from pydantic_ai.capabilities import (
    AbstractCapability,
    Capability,
    CompactionThreshold,
    LocalWorkspace,
    ToolSearch,
    Toolset,
)
from pydantic_ai.capabilities.abstract import leaf_capabilities
from pydantic_ai.messages import (
    CapabilityInstructionSource,
    InstructionDeltaPart,
    InstructionId,
    ModelMessage,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness import (
    CodeMode,
    CompactOnRequest,
    FileSystem,
    Peers,
    ReportStaleFiles,
    SummarizingCompaction,
    SystemReminders,
)
from pydantic_ai_harness.peers import InMemoryPeerNetwork, PeerSender, read_peer_message
from pydantic_ai_harness.repair_tool_arguments import RepairToolArguments
from pydantic_ai_harness.report_stale_files import StaleFilesPart
from pydantic_ai_harness.shell import Shell, ShellJobFinishedPart, ShellJobWatcher
from pydantic_ai_harness.sub_agents import (
    DelegationReports,
    DelegationTaskEvent,
    DelegationTasks,
    SubAgent,
    SubAgents,
    TaskOutputPart,
)
from pydantic_ai_harness.system_reminders import LLMReminder, Reminder

from .._timeouts import READINESS_WAIT_TIMEOUT
from ..append_only import (
    PROVIDERS,
    Allowed,
    ConversationResult,
    Fixture,
    Known,
    Provider,
    Scenario,
    Turn,
    build_capabilities,
    check_conversation,
    discover_capabilities,
    inject_clock,
    run_conversation,
    skip_unless_installed,
)
from ..capability_cases import Unbuildable
from .capability_cases import CASES, HARNESS_CAPABILITY_PACKAGES
from .shell._context import fake_job


def _run_look_up(topic: str) -> tuple[str, dict[str, object]]:
    return 'run_code', {'code': f'await look_up(topic={topic!r})'}


def _bridge_look_up(topic: str) -> tuple[str, dict[str, str]]:
    return 'tool_call', {'name': 'look_up', 'args_json': f'{{"topic": "{topic}"}}'}


def _forecast(city: str) -> str:
    """Get the weather forecast for a city."""
    return f'Sunny in {city}.'


def _tides(port: str) -> str:
    """Get the tide times for a port."""
    return f'High tide at noon in {port}.'


def _deferred_forecast_and_tides() -> AbstractCapability[object]:
    return Toolset(
        FunctionToolset(
            [Tool(_forecast, name='forecast', defer_loading=True), Tool(_tides, name='tides', defer_loading=True)]
        )
    )


def _forecasting() -> AbstractCapability[object]:
    return Capability(
        id='forecasting', description='Weather forecasts.', tools=[Tool(_forecast, name='forecast')], defer_loading=True
    )


def _open_forecasting(ctx: RunContext[object]) -> str:
    """Open the forecasting capability."""
    ctx.load_capability('forecasting')
    return 'Opened.'


def _summarized_load(
    load: tuple[str, dict[str, object]], *extra: AbstractCapability[object]
) -> Callable[[Path], tuple[list[AbstractCapability[object]], Scenario, Callable[[ConversationResult], None]]]:
    """Load `forecasting` and call `forecast` in the first run; the continued run compacts, then calls it again.

    A load the summary replaced is recorded again right after it as a `CapabilityLoadDeltaPart` and the reveal of its
    tools (#11770), whether the model or code loaded it, so the requests after the compaction only append, and the
    model's call to the tool the load revealed still runs.
    """
    scenario = Scenario(
        turns=(
            Turn(calls=(load,)),
            Turn(calls=(('forecast', {'city': 'Paris'}),)),
            Turn(text='Sunny in Paris.'),
            # The second run's second request compacts, and the model then calls the tool the load revealed.
            Turn(calls=(('look_up', {'topic': 'sports'}),)),
            Turn(calls=(('forecast', {'city': 'Brest'}),)),
            Turn(text='Sunny in Brest.'),
        ),
    )

    def still_loaded(result: ConversationResult) -> None:
        returns = [
            part.content
            for message in result.history
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == 'forecast'
        ]
        assert returns[-1] == 'Sunny in Brest.', f'the call after the compaction was refused: {returns[-1]!r}'

    def conversation(
        tmp_path: Path,
    ) -> tuple[list[AbstractCapability[object]], Scenario, Callable[[ConversationResult], None]]:
        compaction = SummarizingCompaction(TestModel(), keep_messages=2)
        return (
            [CompactionThreshold(tokens=_SECOND_RUN_TOKENS), compaction, _forecasting(), *extra],
            scenario,
            still_loaded,
        )

    return conversation


_SECOND_RUN_TOKENS = 30
"""A threshold the load conversations first cross on the second run's second request."""

_SEARCHED_SECOND_RUN_TOKENS = 25
"""The same for the Tool Search conversation, whose turns are shorter."""


def _tidal() -> AbstractCapability[object]:
    return Capability(id='tidal', description='Tide times.', tools=[Tool(_tides, name='tides')], defer_loading=True)


def _run_code(code: str) -> tuple[str, dict[str, object]]:
    return 'run_code', {'code': code}


def _code_mode_discoveries(
    tides_discovery: tuple[str, Mapping[str, object]],
    tides_call: tuple[str, Mapping[str, object]],
    forecast_discovery: tuple[str, Mapping[str, object]] = ('search_tools', {'queries': ['forecast']}),
) -> Scenario:
    """Reveal `forecast` and call it from code in the first run, then reveal and call `tides` in the continued one.

    The continued run starts from history that went through a JSON round trip, and is streamed.
    """
    return Scenario(
        turns=(
            Turn(calls=((forecast_discovery[0], dict(forecast_discovery[1])),)),
            Turn(calls=(_run_code("await forecast(city='Paris')"),)),
            Turn(text='Sunny in Paris.'),
            Turn(calls=((tides_discovery[0], dict(tides_discovery[1])),)),
            Turn(calls=((tides_call[0], dict(tides_call[1])),)),
            Turn(text='High tide at noon.'),
        ),
        serialize_history=True,
    )


_SEARCH_TIDES = ('search_tools', {'queries': ['tides']})
_LOAD_TIDAL = ('load_capability', {'id': 'tidal'})
_TIDES_FROM_CODE = _run_code("await tides(port='Brest')")
_CODE_MODE_SEARCHES = _code_mode_discoveries(_SEARCH_TIDES, _TIDES_FROM_CODE)
_CODE_MODE_LOADS = _code_mode_discoveries(_LOAD_TIDAL, _TIDES_FROM_CODE, ('load_capability', {'id': 'forecasting'}))


VARIANTS: dict[str, tuple[Fixture, Scenario]] = {
    # A lasting reminder is recorded on each firing and sent again on every later request, so it only ever appends.
    "SystemReminders(scope='conversation')": (
        lambda _: SystemReminders(
            reminders=[Reminder('Cite your sources.', interval=2, tag=None, scope='conversation')]
        ),
        Scenario(),
    ),
    # Each firing records a framework note and the generated text for good, so they must only ever be appended.
    'SystemReminders(LLMReminder)': (
        lambda _: SystemReminders(
            dynamic_reminders=[LLMReminder(TestModel(custom_output_text='Refocus.'), interval=2)]
        ),
        Scenario(),
    ),
    'CodeMode(dynamic_catalog=True)': (
        lambda _: [
            CodeMode(dynamic_catalog=True),
            ToolSearch(strategy='keywords'),
            Toolset(FunctionToolset([Tool(_forecast, name='forecast', defer_loading=True)])),
        ],
        Scenario(
            look_up=_run_look_up,
            # Discover the deferred tool in the first run, then call it from code in the second.
            state_calls=(
                ('search_tools', {'queries': ['forecast']}),
                ('run_code', {'code': "await forecast(city='Paris')"}),
            ),
        ),
    ),
    # docs/harness/code-mode.md#tool-search-interaction: with the default `dynamic_catalog=True`, every discovery
    # below appends to the conversation, whichever way the tool is found and whether search is native or local.
    'CodeMode+ToolSearch': (
        lambda _: [CodeMode(), ToolSearch(), _deferred_forecast_and_tides()],
        _CODE_MODE_SEARCHES,
    ),
    'CodeMode+Capability(defer_loading=True)': (
        lambda _: [CodeMode(), _forecasting(), _tidal()],
        _CODE_MODE_LOADS,
    ),
    'CodeMode+ToolSearch+Capability(defer_loading=True)': (
        lambda _: [
            CodeMode(),
            ToolSearch(),
            Toolset(FunctionToolset([Tool(_forecast, name='forecast', defer_loading=True)])),
            _tidal(),
        ],
        _code_mode_discoveries(_LOAD_TIDAL, _TIDES_FROM_CODE),
    ),
    # A Tool Search corpus kept fully native: never folded into `run_code`, called directly once found.
    'CodeMode(tools=not-in-corpus)+ToolSearch': (
        lambda _: [
            CodeMode(tools=lambda ctx, td: td.with_native is None),
            ToolSearch(strategy='keywords'),
            _deferred_forecast_and_tides(),
        ],
        _code_mode_discoveries(_SEARCH_TIDES, ('tides', {'port': 'Brest'})),
    ),
    # One deferred tool sandboxed, another kept native: `search_tools` searches both, and the native search isn't sent.
    'CodeMode(tools=not-tides)+ToolSearch': (
        lambda _: [
            CodeMode(tools=lambda ctx, td: td.name != 'tides'),
            ToolSearch(strategy='keywords'),
            _deferred_forecast_and_tides(),
        ],
        _code_mode_discoveries(_SEARCH_TIDES, ('tides', {'port': 'Brest'})),
    ),
    # The same with the default strategy, which uses the provider's native tool search where there is one.
    'CodeMode(tools=not-tides)+ToolSearch()': (
        lambda _: [
            CodeMode(tools=lambda ctx, td: td.name != 'tides'),
            ToolSearch(),
            _deferred_forecast_and_tides(),
        ],
        _code_mode_discoveries(_SEARCH_TIDES, ('tides', {'port': 'Brest'})),
    ),
    # A discovery the summary replaced is recorded again as a reveal right after it (#11493), so the tool stays
    # callable without another search, and the requests after the compaction only append.
    'SummarizingCompaction+ToolSearch': (
        lambda _: [
            CompactionThreshold(tokens=_SEARCHED_SECOND_RUN_TOKENS),
            SummarizingCompaction(TestModel(), keep_messages=2),
            ToolSearch(strategy='keywords'),
            _deferred_forecast_and_tides(),
        ],
        Scenario(
            turns=(
                Turn(calls=(('search_tools', {'queries': ['forecast']}),)),
                Turn(calls=(('forecast', {'city': 'Paris'}),)),
                Turn(text='Sunny in Paris.'),
                # The second run's second request compacts, and the model then calls the tool it found in the first.
                Turn(calls=(('look_up', {'topic': 'sports'}),)),
                Turn(calls=(('forecast', {'city': 'Brest'}),)),
                Turn(text='Sunny in Brest.'),
            ),
        ),
    ),
    # `CompactOnRequest` only asks: the strategy listed with it compacts when the model calls `compact_context`.
    'CompactOnRequest+SummarizingCompaction': (
        lambda _: [CompactOnRequest(), SummarizingCompaction(TestModel(), keep_messages=2)],
        Scenario(state_calls=(('compact_context', {'focus': 'the forecast'}),)),
    ),
    # The documented contrast: the catalog lives in `run_code`'s description.
    'CodeMode(dynamic_catalog=False)+ToolSearch': (
        lambda _: [CodeMode(dynamic_catalog=False), ToolSearch(strategy='keywords'), _deferred_forecast_and_tides()],
        _CODE_MODE_SEARCHES,
    ),
    'CodeMode(dynamic_catalog=False)+Capability(defer_loading=True)': (
        lambda _: [CodeMode(dynamic_catalog=False), _forecasting(), _tidal()],
        _CODE_MODE_LOADS,
    ),
}
"""Non-default configurations worth their own case, keyed by a case name."""

SCENARIOS: dict[str, Scenario] = {
    # As core's `agent:effort_change`: the Responses model has a mid-conversation effort channel; Chat Completions
    # uses gpt-5.2, which accepts function tools at each effort.
    'AdaptiveReasoning': Scenario(model_names={'openai-responses': 'gpt-6.1-sol', 'openai-chat': 'gpt-5.2'}),
    'CodeMode': Scenario(look_up=_run_look_up),
    'ToolBridge': Scenario(look_up=_bridge_look_up),
    # A button pressed in one step stays held into the run's next step, which releases it.
    'ComputerUse': Scenario(
        turns=(
            Turn(calls=(('computer', {'actions': [{'type': 'mouse_down'}]}),)),
            Turn(calls=(('computer', {'actions': [{'type': 'mouse_up'}, {'type': 'screenshot'}]}),)),
            Turn(text='Clicked.'),
            Turn(calls=(('look_up', {'topic': 'sports'}),)),
            Turn(text='Here is more.'),
        )
    ),
    'DeduplicateFileReads': Scenario(
        state_calls=(('read_file', {'path': 'notes.md'}), ('read_file', {'path': 'notes.md'}))
    ),
    'FileSystem': Scenario(
        state_calls=(
            ('write_file', {'path': 'notes.md', 'content': 'Sunny.\n'}),
            ('edit_file', {'path': 'notes.md', 'old_text': 'Sunny.', 'new_text': 'Rainy.'}),
        )
    ),
    'Memory': Scenario(
        state_calls=(
            ('write_memory', {'content': 'The user follows the weather.'}),
            ('write_memory', {'content': 'The user follows sports too.'}),
        )
    ),
    'Planning': Scenario(
        state_calls=(('add_task', {'content': 'Check the weather'}), ('add_task', {'content': 'Check the sports'}))
    ),
    # The first run's second step prunes the first step's result.
    'PruneToolResults': Scenario(state_calls=(('prune_tool_result', {'tool_call_id': '', 'summary': 'Quiet.'}),)),
    # Each run ends with a review round, which takes a turn of its own.
    'RefineOutput': Scenario(
        turns=(
            Turn(calls=(('look_up', {'topic': 'weather'}),)),
            Turn(calls=(('look_up', {'topic': 'news'}),)),
            Turn(text='Here is the weather and the news.'),
            Turn(text='Here is the weather and the news, checked.'),
            Turn(calls=(('look_up', {'topic': 'sports'}),)),
            Turn(text='Here is more.'),
            Turn(text='Here is more, checked.'),
        )
    ),
    # The first run edits, is sent back to verify, and passes a check; the second makes no edit.
    'RequireVerification': Scenario(
        turns=(
            Turn(calls=(('write_file', {'path': 'weather.py', 'content': 'FORECAST = "sunny"\n'}),)),
            Turn(text='Saved the forecast.'),
            Turn(calls=(('run_command', {'command': 'true'}),)),
            Turn(text='Saved and verified the forecast.'),
            Turn(calls=(('look_up', {'topic': 'sports'}),)),
            Turn(text='Here is more.'),
        )
    ),
    'RepoContext': Scenario(
        state_calls=(
            ('edit_file', {'path': 'AGENTS.md', 'old_text': 'short', 'new_text': 'very short'}),
            ('write_file', {'path': 'docs/AGENTS.md', 'content': 'Docs are in Markdown.\n'}),
        )
    ),
}
"""Conversations that change a capability's state, or call tools the way the capability exposes them."""

_ISSUES = 'https://github.com/pydantic/pydantic-ai/issues/'
_PULLS = 'https://github.com/pydantic/pydantic-ai/pull/'


KNOWN: dict[str, tuple[Known, ...]] = {}
"""Expected failures, each linked to the issue or PR that fixes it. Remove an entry when its fix lands."""

_COMPACTION = 'Compaction rewrites history by design, once per time its threshold is crossed'

_HISTORY = (('messages', 'user-prompt'), ('messages', 'model-response'), ('messages', 'tool-return'))
"""Every kind of history part, for compaction, which may rewrite any of them (but not the system prompt or tools)."""

ALLOWED: dict[str, Allowed] = {
    'AdaptiveReasoning': Allowed(
        'docs/harness/adaptive-reasoning.md: an API without a mid-conversation effort channel gets each change as the '
        'request-level effort, which is part of the cache key',
        (('settings', 'setting:reasoning_effort'),),
        max_moves=3,
        providers=('openai-chat',),
    ),
    'CompactOnRequest+SummarizingCompaction': Allowed(
        'Compaction rewrites history by design, once per accepted `compact_context` request from the model',
        _HISTORY,
    ),
    # Chat Completions has no deferred-tool channel, so a loaded capability's tools join `tools` (docs/tools-advanced.md).
    # The working directory it names moves nothing: Anthropic and OpenAI Responses keep the prefix.
    'FileSystem(defer_loading=True)': Allowed(
        "On Chat Completions a load adds the capability's tools to `tools`, as documented",
        tuple(
            ('tools', f'tool:{name}')
            for name in (
                'read_file',
                'write_file',
                'edit_file',
                'list_directory',
                'search_files',
                'find_files',
                'create_directory',
                'file_info',
            )
        ),
        providers=('openai-chat',),
    ),
    # A compaction: it clears the superseded read and puts its note of what it cleared ahead of the history.
    'DeduplicateFileReads': Allowed(
        f'{_COMPACTION}: it clears superseded file reads, as documented, once the model reads a file again',
        _HISTORY,
    ),
    'PruneToolResults': Allowed(
        'Replaces the tool result the model pruned, once per accepted `prune_tool_result` call',
        (('messages', 'tool-return'),),
    ),
    # The compaction, which removes the load's reveal of `forecast` (sent as a system message) with the rest, and on
    # Chat Completions, which has no deferred-tool channel, the first run's reveal adding `forecast` to `tools`
    # (docs/tools-advanced.md). The load recorded again after the summary, and the statement of the capability's
    # instructions that follows it, must move nothing more. Only Chat Completions needs the second move, but
    # `Allowed` can't vary `max_moves` by provider.
    **{
        name: Allowed(
            f'{_COMPACTION}; on Chat Completions a load also adds its tools to `tools`, as documented',
            (*_HISTORY, ('messages', 'system-prompt'), ('tools', 'tool:forecast')),
            max_moves=2,
        )
        for name in (
            'SummarizingCompaction+Capability(defer_loading=True)',
            'SummarizingCompaction+RunContext.load_capability',
        )
    },
    # The compaction, and on Chat Completions, which has no deferred-tool channel, the first run's reveal adding
    # `forecast` to `tools` (docs/tools-advanced.md). The reveal recorded after the summary must move nothing more.
    # Only Chat Completions needs the second move: Anthropic and OpenAI Responses move once, for the compaction,
    # but `Allowed` can't vary `max_moves` by provider.
    'SummarizingCompaction+ToolSearch': Allowed(
        f'{_COMPACTION}; on Chat Completions a local reveal also adds the tool to `tools`, as documented',
        (*_HISTORY, ('tools', 'tool:search_tools')),
        max_moves=2,
    ),
    'WarnNearLimits': Allowed(
        f'Request-scoped system prompt ({_PULLS}10561): sent for one request, then left out. Anthropic clears it '
        'natively with `clear_at`; elsewhere it is a request-only tail',
        (('messages', 'system-prompt'),),
        tail=True,
        records=('request-scoped system prompt',),
        providers=('openai-responses', 'openai-chat'),
    ),
    'ReportRemainingBudget': Allowed(
        f'Request-scoped system prompt ({_ISSUES}9019): sent for one request, then left out. Anthropic clears it '
        'natively with `clear_at`; elsewhere it is a request-only tail',
        (('messages', 'system-prompt'),),
        tail=True,
        records=('request-scoped system prompt',),
        providers=('openai-responses', 'openai-chat'),
    ),
    'Freehand': Allowed(
        'Request-scoped per-turn status meter (`FreehandMeterPart`): sent for one request, then left out. Anthropic '
        'clears it natively with `clear_at`; elsewhere it is a request-only tail',
        (('messages', 'system-prompt'),),
        tail=True,
        records=('request-scoped system prompt',),
        providers=('openai-responses', 'openai-chat'),
    ),
    'ReportStaleFiles': Allowed(
        'Request-scoped stale-file notice: sent for one request, then left out. Anthropic clears it natively with '
        '`clear_at`; elsewhere it is a request-only tail',
        (('messages', 'system-prompt'),),
        tail=True,
        records=('request-scoped system prompt',),
        providers=('openai-responses', 'openai-chat'),
    ),
    'SystemReminders': Allowed(
        f'Request-scoped system prompt ({_PULLS}9712): sent for one request, then left out. Anthropic clears it '
        'natively with `clear_at`; elsewhere it is a request-only tail',
        (('messages', 'system-prompt'),),
        tail=True,
        records=('request-scoped system prompt',),
        providers=('openai-responses', 'openai-chat'),
    ),
    # docs/harness/code-mode.md#tool-search-interaction: each discovery grows `run_code`'s description, and deferred
    # tools are declared to the native tool search and dropped when they move into `run_code`. Once the last one has
    # moved, the emptied corpus swaps the native search for the local `search_tools`, so the earlier native search
    # exchange is sent as a function call from then on, in the same request whose tools already changed.
    'CodeMode(dynamic_catalog=False)+ToolSearch': Allowed(
        '`dynamic_catalog=False` rewrites `run_code` on each discovery, as documented',
        (
            ('tools', 'tool:run_code'),
            ('tools', 'tool:forecast'),
            ('tools', 'tool:tides'),
            ('tools', 'tool:tool_search'),
            ('deferred-tools', 'tool:forecast'),
            ('deferred-tools', 'tool:tides'),
            ('messages', 'tool-return'),
            ('messages', 'model-response'),
        ),
        max_moves=2,
    ),
    'CodeMode(dynamic_catalog=False)+Capability(defer_loading=True)': Allowed(
        '`dynamic_catalog=False` rewrites `run_code` on each capability load, as documented',
        (('tools', 'tool:run_code'), ('deferred-tools', 'tool:forecast'), ('deferred-tools', 'tool:tides')),
        max_moves=2,
    ),
    # docs/harness/code-mode.md#tool-search-interaction: a selector that sandboxes one deferred tool and keeps
    # another native has `search_tools` search both, so neither is declared before it's found. Chat Completions
    # has no deferred-tool channel, so the native `tides` is added to `tools` when it's found (docs/tools-advanced.md).
    **{
        name: Allowed(
            'Chat Completions has no native tool search, so a native reveal adds the tool to `tools`, as documented',
            (('tools', 'tool:search_tools'), ('tools', 'tool:run_code')),
            providers=('openai-chat',),
        )
        for name in ('CodeMode(tools=not-tides)+ToolSearch', 'CodeMode(tools=not-tides)+ToolSearch()')
    },
    # docs/tools-advanced.md: the local `search_tools` fallback reveals a tool by adding it to `tools`.
    'CodeMode(tools=not-in-corpus)+ToolSearch': Allowed(
        'Chat Completions has no native tool search, so each native reveal adds the tool to `tools`, as documented',
        (('tools', 'tool:search_tools'), ('tools', 'tool:run_code')),
        max_moves=2,
        providers=('openai-chat',),
    ),
}
"""Documented prefix movers, checked exactly."""

CAPABILITIES = discover_capabilities(HARNESS_CAPABILITY_PACKAGES)


_REPORT = 'The logs show one error.'


def _delegation_reports(
    tmp_path: Path,
) -> tuple[list[AbstractCapability[object]], Scenario, Callable[[ConversationResult], None]]:
    """A background delegation that settles between the runs, and its report delivered in the second.

    The parent delegates in the background and answers; the child finishes; the second run, continued from
    stored history, gets the report when it would otherwise end and makes one more request. The check holds
    whatever shape the report takes: it only needs the child's output to reach history once.
    """
    settled = asyncio.Event()

    async def observe(update: DelegationTaskEvent) -> None:
        if update.task.status == 'finished':
            settled.set()

    async def child_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield _REPORT

    owner = DelegationTasks(directory=tmp_path / 'tasks', observer=observe)
    child = Agent(FunctionModel(stream_function=child_stream), deps_type=object, name='worker')

    @asynccontextmanager
    async def owning() -> AsyncGenerator[None]:
        async with owner.opened():
            with owner.bind():
                yield

    async def settle() -> None:
        with anyio.fail_after(10):
            await settled.wait()

    def delivered_once(result: ConversationResult) -> None:
        parts = [part for message in result.history for part in getattr(message, 'parts', ()) if _REPORT in str(part)]
        assert len(parts) == 1, f'expected the report in history once, found {len(parts)}'
        # Delivered as a typed `<task_output>` capability part, which survives serialization as one.
        (part,) = parts
        assert isinstance(part, TaskOutputPart), f'expected a task report, found {part!r}'
        assert part.content == _REPORT

    scenario = Scenario(
        turns=(
            Turn(calls=(('delegate_task', {'agent_name': 'worker', 'task': 'Check the logs.', 'background': True}),)),
            Turn(text='I started a check of the logs.'),
            Turn(calls=(('look_up', {'topic': 'sports'}),)),
            Turn(text='Here is more.'),
            Turn(text='The check found one error.'),
        ),
        serialize_history=True,
        run_kwargs={'conversation_id': 'parent'},
        around=owning,
        between_runs=settle,
    )
    capabilities: list[AbstractCapability[object]] = [
        SubAgents(agents=[SubAgent(child)], agent_folders=None),
        DelegationReports(owner, conversation_id='parent'),
    ]
    return capabilities, scenario, delivered_once


_PEER_NOTE = 'The deploy finished.'


def _peer_message(
    tmp_path: Path,
) -> tuple[list[AbstractCapability[object]], Scenario, Callable[[ConversationResult], None]]:
    """A peer message that arrives between the runs enters the second run's history once, as peer data."""
    network = InMemoryPeerNetwork()

    async def send() -> None:
        await network.deliver(
            sender=PeerSender(id='ops', handle='ops'),
            recipient='self',
            text=_PEER_NOTE,
            idempotency_key='ops:1',
        )

    def delivered_once(result: ConversationResult) -> None:
        parts = [
            part for message in result.history for part in getattr(message, 'parts', ()) if _PEER_NOTE in str(part)
        ]
        assert len(parts) == 1, f'expected the peer message in history once, found {len(parts)}'
        assert read_peer_message(parts[0]) is not None, f'expected a peer message, found {parts[0]!r}'

    return [Peers(network=network, address='self')], Scenario(between_runs=send), delivered_once


def _stale_files(
    tmp_path: Path,
) -> tuple[list[AbstractCapability[None]], Scenario, Callable[[ConversationResult], None]]:
    """A file the model read and edited changes from outside between the runs, so the second run gets notices."""
    notes = tmp_path / 'notes.md'
    notes.write_text('Sunny.\n')

    async def change() -> None:
        notes.write_text('Snowy.\n')

    def notified(result: ConversationResult) -> None:
        parts = [
            part
            for message in result.history
            for part in getattr(message, 'parts', ())
            if isinstance(part, StaleFilesPart)
        ]
        assert parts, 'expected a stale-file notice in the second run'

    scenario = Scenario(
        state_calls=(
            ('read_file', {'path': 'notes.md'}),
            ('edit_file', {'path': 'notes.md', 'old_text': 'Sunny.', 'new_text': 'Rainy.'}),
        ),
        between_runs=change,
    )
    return [ReportStaleFiles(), FileSystem(), LocalWorkspace(tmp_path)], scenario, notified


def _deferred_workspace(
    tmp_path: Path,
) -> tuple[list[AbstractCapability[None]], Scenario, Callable[[ConversationResult], None]]:
    """A deferred `FileSystem` names the working directory in its loaded block; the second run restates it unchanged."""
    (tmp_path / 'notes.md').write_text('Sunny.\n')
    line = f'The working directory is "{tmp_path.resolve()}".'

    def stated_once(result: ConversationResult) -> None:
        # The load in the first run records the block with the line; the second run doesn't record it again.
        block_id = InstructionId(CapabilityInstructionSource('file_system'))
        # Every delta of the block counts, so a later withdrawal or a restatement without the line fails too.
        statements = [
            part.content
            for message in result.history
            for part in getattr(message, 'parts', ())
            if isinstance(part, InstructionDeltaPart) and part.id == block_id
        ]
        assert len(statements) == 1, f'expected the block stated once, found {statements!r}'
        assert line in (statements[0] or ''), f'expected the working directory in the block, found {statements!r}'
        # Only the second run reads the file, so this fails if the loaded capability's tools were refused there.
        reads = [
            part.content
            for message in result.history
            for part in getattr(message, 'parts', ())
            if isinstance(part, ToolReturnPart) and part.tool_name == 'read_file'
        ]
        assert len(reads) == 1 and 'Sunny.' in str(reads[0]), f'the second run could not read the file: {reads!r}'

    scenario = Scenario(state_calls=(('load_capability', {'id': 'file_system'}), ('read_file', {'path': 'notes.md'})))
    return [FileSystem(id='file_system', defer_loading=True), LocalWorkspace(tmp_path)], scenario, stated_once


def _shell_job_reports(
    tmp_path: Path,
) -> tuple[list[AbstractCapability[object]], Scenario, Callable[[ConversationResult], None]]:
    """A background shell job that finishes between runs enters the second run's history once as `ShellJobFinishedPart`."""
    woken = anyio.Event()
    finished = anyio.Event()

    def wake() -> None:
        woken.set()

    watcher = ShellJobWatcher(
        conversation_id=lambda: 'parent',
        can_wake=lambda: True,
        wake=wake,
        poll_min=0.01,
        poll_max=0.01,
    )

    async def job_status() -> tuple[bool, int | None]:
        return (not finished.is_set(), 0 if finished.is_set() else None)

    async def job_alive() -> bool:
        return not finished.is_set()  # pragma: no cover

    job = fake_job(
        status=job_status,
        is_alive=job_alive,
        launch_tool='start_command',
        conversation_id='parent',
        tool_call_id='call_1',
        output_path=str(tmp_path / 'output.log'),
    )

    @asynccontextmanager
    async def watching() -> AsyncGenerator[None]:
        async with watcher.opened():
            watcher.on_job_started(job)
            yield

    async def settle() -> None:
        finished.set()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await woken.wait()

    def delivered_once(result: ConversationResult) -> None:
        parts = [
            part
            for message in result.history
            for part in getattr(message, 'parts', ())
            if isinstance(part, ShellJobFinishedPart)
        ]
        assert len(parts) == 1, f'expected one shell job notice in history, found {len(parts)}'
        assert parts[0].launch_tool == 'start_command'
        assert parts[0].exit_code == 0

    scenario = Scenario(
        turns=(
            Turn(text='First turn.'),
            Turn(calls=(('look_up', {'topic': 'sports'}),)),
            Turn(text='Noted the finished job.'),
        ),
        serialize_history=True,
        run_kwargs={'conversation_id': 'parent'},
        around=watching,
        between_runs=settle,
    )
    capabilities: list[AbstractCapability[object]] = [
        LocalWorkspace(tmp_path),
        Shell(denied_commands=[]),
        watcher.reports(),
    ]
    return capabilities, scenario, delivered_once


CONVERSATIONS = {
    'FileSystem(defer_loading=True)': _deferred_workspace,
    'Peers': _peer_message,
    'ReportStaleFiles': _stale_files,
    'DelegationReports': _delegation_reports,
    'ShellJobWatcher.reports()': _shell_job_reports,
    'SummarizingCompaction+Capability(defer_loading=True)': _summarized_load(
        ('load_capability', {'id': 'forecasting'})
    ),
    'SummarizingCompaction+RunContext.load_capability': _summarized_load(
        ('open_forecasting', {}), Toolset(FunctionToolset([Tool(_open_forecasting, name='open_forecasting')]))
    ),
}
"""Capabilities whose behavior needs a conversation of its own, with the check it must also pass."""


UNBUILDABLE = {name for name, case in CASES.items() if isinstance(case.build, Unbuildable)}


def test_every_table_entry_names_a_capability():
    """Every table entry names a capability that still exists, so renames and removals don't leave dead rows."""
    tables = SCENARIOS.keys() | KNOWN.keys() | ALLOWED.keys()
    stale = tables - CAPABILITIES.keys() - VARIANTS.keys() - CONVERSATIONS.keys()
    assert not stale, f'entries for capabilities that no longer exist: {sorted(stale)}'


def test_only_coder_repairs_tool_arguments_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """`Coder` is the one capability that turns `RepairToolArguments` on; every other one leaves arguments as sent."""
    for name in sorted(CAPABILITIES.keys() - UNBUILDABLE):
        case = CASES[name]
        try:
            skip_unless_installed(name, case.requires)
        except pytest.skip.Exception:  # pragma: lax no cover
            continue
        with monkeypatch.context() as mp:
            for key, value in case.env.items():
                mp.setenv(key, value)
            case_dir = tmp_path / name
            case_dir.mkdir()
            if name in CONVERSATIONS:
                capabilities = CONVERSATIONS[name](case_dir)[0]
            else:
                capabilities = build_capabilities(name, CAPABILITIES[name].load, CASES[name].fixture, case_dir)
            leaves = [leaf for capability in capabilities for leaf in leaf_capabilities(capability)]
            repairs = any(isinstance(leaf, RepairToolArguments) for leaf in leaves)
            assert repairs == (name in {'Coder', 'RepairToolArguments'}), name


# Capabilities with custom scenarios, provider-specific prefix behavior, or compaction/framing hooks run against all
# three providers; plain default-scenario capabilities are provider-agnostic and run against one representative provider.
_MULTI_PROVIDER_CASES: frozenset[str] = frozenset(
    SCENARIOS.keys()
    | VARIANTS.keys()
    | CONVERSATIONS.keys()
    | ALLOWED.keys()
    | KNOWN.keys()
    | {
        'Coder',
        'Researcher',
        'ClearToolResults',
        'ClampOversizedMessages',
        'SlidingWindowCompaction',
        'ResetCompaction',
        'TieredCompaction',
        'RelevanceCompaction',
    }
)
_ALL_CASE_NAMES: list[str] = sorted(CAPABILITIES.keys() - UNBUILDABLE) + sorted(
    VARIANTS.keys() | CONVERSATIONS.keys() - CAPABILITIES.keys() | (CONVERSATIONS.keys() & UNBUILDABLE)
)


@pytest.mark.parametrize(
    ('name', 'provider'),
    [
        pytest.param(name, provider, id=f'{name}-{provider}')
        for name in _ALL_CASE_NAMES
        for provider in (PROVIDERS if name in _MULTI_PROVIDER_CASES else ('anthropic',))
    ],
)
async def test_conversation_only_appends(
    name: str, provider: Provider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, allow_model_requests: None
):
    if (case := CASES.get(name)) is not None:
        skip_unless_installed(name, case.requires)
        for key, value in case.env.items():
            monkeypatch.setenv(key, value)
    check: Callable[[ConversationResult], None] | None = None
    if name in CONVERSATIONS:
        capabilities, scenario, check = CONVERSATIONS[name](tmp_path)
    elif name in VARIANTS:
        fixture, scenario = VARIANTS[name]
        capabilities = build_capabilities(name, lambda: AbstractCapability, fixture, tmp_path)
    else:
        # A case's build may write the files its stand-ins read, so it runs off the event loop.
        capabilities = await anyio.to_thread.run_sync(
            build_capabilities, name, CAPABILITIES[name].load, CASES[name].fixture, tmp_path
        )
        scenario = SCENARIOS.get(name, Scenario())
    clock = inject_clock(monkeypatch)
    result = await run_conversation(provider, capabilities, scenario, clock)
    if check is not None:
        check(result)
    check_conversation(name, result, known=KNOWN.get(name, ()), allowed=ALLOWED.get(name))
