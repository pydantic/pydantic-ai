"""The built-in `compaction` plugin, loaded with `collect` and driven through one `chat()` run."""

import asyncio
import io
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from functools import partial
from pathlib import Path

import anyio
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import JsonValue, ValidationError
from rich.console import Console
from termflow.tui.menu import MenuResult

from pydantic_ai import Agent, CompactionRunResult, ModelHTTPError, RunContext, capture_run_messages
from pydantic_ai.capabilities import AbstractCapability, NativeCompaction, ResolveModelId
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestContext
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage, RunUsage
from pydantic_ai.workspaces import WorkspaceRef
from pydantic_ai_harness.compaction import (
    FallbackCompaction,
    RelevanceCompaction,
    SlidingWindowCompaction,
    SummarizingCompaction,
    compact_now,
    estimate_context_tokens,
    estimate_message_tokens,
    resolve_context_window,
)
from pydantic_ai_harness.conversation_search import ConversationSearch, SnapshotHistorySource
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_harness.sub_agents import DelegationTasks
from pydantic_ai_pax import DEFAULT_PLUGINS, Session, chat
from pydantic_ai_pax.builtin_plugins.compaction import (
    CompactionPlugin,
    CompactionSettings,
    CompactionSource,
    build_chain,
)
from pydantic_ai_pax.commands import Command, Commands
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.context_window import saved_context_window
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.plugins import (
    Conversation,
    ConversationChanged,
    LoadedPlugin,
    PluginHost,
    SessionEnd,
    SessionStart,
    TaskInfo,
    Transcript,
    TurnEnd,
    collect,
    load_plugin,
)
from pydantic_ai_pax.plugins.compatibility import AGENT_OWNER, agent_yielded
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.plugins.menus import FieldRow
from pydantic_ai_pax.runtime.session import StockAgent, agent_capabilities, step_store
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.runtime.sessions import PersistencePlugin
from pydantic_ai_pax.ui.menus import dialogs
from pydantic_ai_pax.ui.menus.menu_worker import without_terminal
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.decision_models import (
    NAME,
    BrokenDecisionModel,
    StubDecisionModel,
    decision_host,
    load_prepared,
)
from tests.pax.menu_script import Script, pick, typed
from tests.pax.test_app_edges import inputs


def make_plugin(
    conversation: Transcript | Session[None, str] | None = None, **settings: JsonValue
) -> LoadedPlugin[None]:
    host = PluginHost[None](
        name='compaction', console=Console(file=io.StringIO()), settings=dict(settings), conversation=conversation
    )
    return collect(CompactionPlugin.from_host(host))


def summary_prompt(summary_run: Sequence[ModelMessage]) -> str:
    """The user turn the summariser received, as `capture_run_messages` recorded it."""
    request = summary_run[0]
    assert isinstance(request, ModelRequest)
    [prompt] = request.parts
    assert isinstance(prompt, UserPromptPart) and isinstance(prompt.content, str)
    return prompt.content


REPLY = 'hi, ' + 'here is what I found. ' * 10
"""Long enough that a short summary of it makes the history smaller."""


def two_turns() -> list[ModelMessage]:
    """Two request/response pairs, the second prompt long enough that summarizing it saves tokens."""
    return [
        ModelRequest.user_text_prompt('hello there'),
        ModelResponse(parts=[TextPart(REPLY)]),
        ModelRequest.user_text_prompt('and again'),
        ModelResponse(parts=[TextPart('yo')]),
    ]


@pytest.mark.parametrize(
    'focus',
    [
        '',
        'the auth work',
        'don\'t lose the "auth" notes',
        r'keep C:\work\notes and  the "unfinished section',
        'preserve the decisions\nand the open questions',
    ],
)
async def test_compact_sends_the_history_and_focus_to_the_summariser(focus: str) -> None:
    transcript = Transcript(messages=two_turns(), model=TestModel(custom_output_text='the gist'))
    plugin = make_plugin(transcript, protected_tokens=0)
    plugin.host.status.context_alert = True
    with capture_run_messages() as summary_run:
        notice = await plugin.commands.execute_async(f'/compact {focus}')
    prompt = summary_prompt(summary_run)
    assert (
        f'<message role="user">\nhello there\n</message>\n'
        f'<message role="assistant">\n{REPLY}\n</message>\n'
        '<message role="user">\nand again\n</message>'
    ) in prompt
    if focus:
        assert prompt.endswith(f'Give particular weight to: {focus}')
    else:
        assert 'Give particular weight to:' not in prompt
    assert notice == 'Compacted 4 messages down to 3; about 56 of 60 tokens saved.'
    # The first prompt precedes the summary of everything after it.
    first_request, summary, last_response = transcript.messages
    assert isinstance(summary, ModelRequest) and isinstance(first_request, ModelRequest)
    [request_part] = first_request.parts
    [summary_part] = summary.parts
    assert isinstance(summary_part, CompactionPart) and summary_part.content == 'the gist'
    assert isinstance(request_part, UserPromptPart)
    assert request_part.content == 'hello there', 'harness keeps the first user message verbatim'
    assert isinstance(last_response, ModelResponse)
    assert plugin.host.status.context_alert, 'the colour follows the figure: both wait for the next reading'


async def test_compact_closes_the_model_it_ran_on() -> None:
    """Not a VCR test: a cassette records the request sent, not whether the model was entered and closed."""

    class Counted(TestModel):
        enters = exits = 0

        async def __aenter__(self) -> 'Counted':
            self.enters += 1
            return self

        async def __aexit__(self, *args: object) -> None:
            self.exits += 1

    model = Counted(custom_output_text='the gist')
    await make_plugin(Transcript(messages=two_turns(), model=model), protected_tokens=0).commands.execute_async(
        '/compact'
    )
    assert (model.enters, model.exits) == (1, 1)


async def test_compact_says_when_there_is_nothing_to_do() -> None:
    plugin = make_plugin()
    assert plugin.commands.runs_live('/compact'), 'a long summary must keep the spinner up and stay cancellable'
    assert await plugin.commands.execute_async('/compact') == 'Nothing to compact: the conversation is empty.'
    short = Transcript(messages=[ModelRequest.user_text_prompt('hi')], model='test')
    plugin = make_plugin(short)
    with capture_run_messages() as summary_run:
        notice = await plugin.commands.execute_async('/compact')
    assert notice == 'Nothing to compact: compacting would not make the conversation smaller.' and not summary_run
    with pytest.raises(ValueError, match='Choose a model first'):
        await make_plugin(
            Transcript(messages=[ModelRequest.user_text_prompt('hi')]), protected_tokens=0
        ).commands.execute_async('/compact')


def tool_rounds(rounds: int, return_chars: int) -> list[ModelMessage]:
    """One prompt, then `rounds` tool calls and returns of `return_chars` characters each, then an answer."""
    messages: list[ModelMessage] = [ModelRequest.user_text_prompt('fix the bug ' * 50)]
    for index in range(rounds):
        messages.append(ModelResponse(parts=[ToolCallPart('read', {'n': index}, tool_call_id=f'call{index}')]))
        messages.append(ModelRequest(parts=[ToolReturnPart('read', 'x' * return_chars, tool_call_id=f'call{index}')]))
    messages.append(ModelResponse(parts=[TextPart('done')]))
    return messages


@pytest.mark.parametrize('strategy', ['summarization', 'truncation'])
async def test_compact_shrinks_a_history_just_over_the_protected_tail(strategy: str) -> None:
    """186 messages a little over 50,000 tokens once became 187 with nothing saved; now half is compacted."""
    before = tool_rounds(92, 2160)
    assert len(before) == 186 and sum(estimate_message_tokens(before)) == 50_107
    transcript = Transcript(messages=before, model=TestModel(custom_output_text='the gist'))
    notice = await make_plugin(transcript, strategy=strategy).commands.execute_async('/compact')
    after = transcript.messages
    saved = 50_107 - sum(estimate_message_tokens(after))
    assert len(after) < 100 and 24_000 < saved < 25_053
    assert notice == f'Compacted 186 messages down to {len(after)}; about {saved:,} of 50,107 tokens saved.'


async def test_compact_keeps_the_history_when_the_summary_is_no_smaller() -> None:
    before = two_turns()
    transcript = Transcript(messages=before, model=TestModel(custom_output_text='gist ' * 500))
    with capture_run_messages() as summary_run:
        notice = await make_plugin(transcript, protected_tokens=0).commands.execute_async('/compact')
    assert notice == 'Nothing to compact: compacting would not make the conversation smaller.'
    assert summary_run, 'the summary was written, then discarded'
    assert transcript.messages == before and len(before) == 4


async def test_compact_counts_tokens_the_provider_reported() -> None:
    """Thinking that came back without text is most of this history; the protected tail and report count it."""
    history: list[ModelMessage] = [ModelRequest.user_text_prompt('start')]
    for turn in range(6):
        history.append(
            ModelResponse(
                parts=[ThinkingPart(content='', signature='sig'), TextPart('ok')],
                usage=RequestUsage(input_tokens=100 + 10_000 * turn, output_tokens=9_000),
            )
        )
        history.append(ModelRequest.user_text_prompt(f'next {turn}'))
    transcript = Transcript(messages=history, model=TestModel(custom_output_text='the gist'))
    notice = await make_plugin(transcript, protected_tokens=15_000).commands.execute_async('/compact')
    assert notice == 'Compacted 13 messages down to 6; about 39,998 of 59,002 tokens saved.'
    first, summary, *tail = transcript.messages
    assert isinstance(summary.parts[0], CompactionPart) and first is history[0]
    assert tail == history[-4:], 'at least the last 15,000 reported tokens are kept verbatim'


def cleared_tool_results(input_tokens: int) -> list[ModelMessage]:
    """40 tool results of 10,000 tokens each, cleared per request, so every response reports `input_tokens`."""
    history: list[ModelMessage] = [ModelRequest.user_text_prompt('fix the bug')]
    for index in range(40):
        history.append(
            ModelResponse(
                parts=[ToolCallPart('read', {'n': index}, tool_call_id=f'call{index}')],
                usage=RequestUsage(input_tokens=input_tokens, output_tokens=100),
            )
        )
        history.append(ModelRequest(parts=[ToolReturnPart('read', 'x' * 40_000, tool_call_id=f'call{index}')]))
    history.append(
        ModelResponse(parts=[TextPart('done')], usage=RequestUsage(input_tokens=input_tokens, output_tokens=100))
    )
    return history


async def test_compact_reports_the_context_size_the_status_row_shows() -> None:
    """Summing per-message counts once reported about 1.6M of a 1.1M window while the row showed 473k."""
    history = cleared_tool_results(60_000)
    assert estimate_context_tokens(history) == 60_100 and sum(estimate_message_tokens(history)) > 400_000
    transcript = Transcript(messages=history, model=TestModel(custom_output_text='the gist'))
    notice = await make_plugin(transcript, strategy='truncation').commands.execute_async('/compact')
    assert sum(estimate_message_tokens(transcript.messages)) == 50_602, 'the kept tool results are sent in full'
    assert notice == 'Compacted 82 messages down to 12; about 9,498 of 60,100 tokens saved.'
    # The kept responses still report the context from before; the second total is the history's own size.
    notice = await make_plugin(transcript, strategy='truncation').commands.execute_async('/compact')
    saved = 50_602 - sum(estimate_message_tokens(transcript.messages))
    assert (
        notice == f'Compacted 12 messages down to {len(transcript.messages)}; about {saved:,} of 50,602 tokens saved.'
    )


async def test_compact_claims_no_saving_when_the_kept_tail_outweighs_the_context() -> None:
    transcript = Transcript(messages=cleared_tool_results(30_000), model=TestModel(custom_output_text='the gist'))
    notice = await make_plugin(transcript, strategy='truncation').commands.execute_async('/compact')
    assert notice == 'Compacted 82 messages down to 12.'


async def test_compact_is_traced_with_the_global_agent_instrumentation() -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    Agent.instrument_all(InstrumentationSettings(tracer_provider=provider))
    try:
        transcript = Transcript(messages=two_turns(), model=TestModel(custom_output_text='the gist'))
        await make_plugin(transcript, protected_tokens=0).commands.execute_async('/compact')
    finally:
        Agent.instrument_all(False)
    names = {span.name for span in exporter.get_finished_spans()}
    assert {'compact_messages', 'invoke_agent summarizing_compaction'} <= names


def assert_truncated_without_a_summary(transcript: Transcript) -> None:
    request, response = transcript.messages
    assert isinstance(request, ModelRequest) and isinstance(response, ModelResponse)
    assert all(isinstance(part, UserPromptPart) for part in request.parts), 'no SystemPromptPart summary'


async def test_truncation_strategy_drops_older_messages_without_a_summary() -> None:
    transcript = Transcript(messages=two_turns(), model=TestModel())
    plugin = make_plugin(transcript, strategy='truncation', protected_tokens=0)
    with capture_run_messages() as summary_run:
        notice = await plugin.commands.execute_async('/compact')
    assert notice.startswith('Compacted 4 messages down to 2;') and not summary_run
    assert_truncated_without_a_summary(transcript)


async def test_summariser_failure_falls_back_to_truncation() -> None:
    def refuse(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(status_code=503, model_name='down', body=None)

    transcript = Transcript(messages=two_turns(), model=FunctionModel(refuse))
    plugin = make_plugin(transcript, protected_tokens=0)
    notice = await plugin.commands.execute_async('/compact')
    assert notice.startswith('Compacted 4 messages down to 2;')
    assert_truncated_without_a_summary(transcript)


def summarise_badly(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Answer the conversation, but write only whitespace when asked for a summary, until retries run out."""
    if '<messages>' in str(messages[0]):
        return ModelResponse(parts=[TextPart(' \n')])
    return ModelResponse(parts=[TextPart('reply')])


async def stream_badly(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    [part] = summarise_badly(messages, info).parts
    assert isinstance(part, TextPart)
    yield part.content


async def test_automatic_compaction_truncates_when_the_summary_fails() -> None:
    """#12307: a summary the model gets wrong degrades to truncation instead of ending the turn."""
    session = Session(Agent(FunctionModel(summarise_badly, stream_function=stream_badly)), deps=None)
    plugin = make_plugin(session, context_window=1000, protected_tokens=0)
    session.plugins = plugin.capabilities
    session.replace_messages(
        [
            ModelRequest.user_text_prompt('first'),
            ModelResponse(parts=[TextPart('reply')]),
            ModelRequest.user_text_prompt('old ' * 1000),
            ModelResponse(parts=[TextPart('reply')]),
        ]
    )
    await session.prompt('new')
    assert not any(
        isinstance(part, UserPromptPart) and part.content == 'old ' * 1000
        for message in session.messages
        for part in message.parts
    )
    assert not any(isinstance(part, CompactionPart) for message in session.messages for part in message.parts)


async def test_compact_raises_when_the_summary_fails() -> None:
    """`/compact` shows the summariser's error rather than quietly truncating."""
    before = two_turns()
    transcript = Transcript(messages=before, model=FunctionModel(summarise_badly))
    with pytest.raises(UnexpectedModelBehavior, match='Exceeded maximum output retries'):
        await make_plugin(transcript, protected_tokens=0).commands.execute_async('/compact')
    assert transcript.messages == before


def protected_tails(chain: FallbackCompaction[None]) -> list[int | None]:
    """The `keep_tokens` of each strategy in the chain, in fallback order."""
    tails: list[int | None] = []
    for strategy in chain.fallback_chain:
        assert isinstance(strategy, SummarizingCompaction | SlidingWindowCompaction)
        tails.append(strategy.keep_tokens)
    return tails


@pytest.mark.parametrize(('strategy', 'strategies'), [('summarization', 2), ('truncation', 1)])
def test_threshold_and_protected_tokens_reach_every_strategy(strategy: str, strategies: int) -> None:
    """Unset, the chain compacts at 85% and keeps the last 50,000 tokens; set, it uses the chosen values."""
    default = build_chain(CompactionSettings.model_validate({'strategy': strategy}))
    assert default.max_fraction == 0.85 and protected_tails(default) == [50_000] * strategies
    chosen = build_chain(
        CompactionSettings.model_validate({'strategy': strategy, 'threshold': 0.6, 'protected_tokens': 0})
    )
    assert chosen.max_fraction == 0.6 and protected_tails(chosen) == [0] * strategies
    tokens = build_chain(
        CompactionSettings.model_validate({'strategy': strategy, 'threshold': 0.6, 'threshold_tokens': 120_000})
    )
    assert (tokens.max_tokens, tokens.max_fraction) == (120_000, None), 'a token count replaces the fraction'
    assert default.max_tokens is None


@pytest.mark.parametrize('strategy', ['summarization', 'truncation'])
async def test_threshold_tokens_compacts_and_alerts_at_that_count(strategy: str) -> None:
    """Far below 85% of the window, the token count alone triggers compaction and colours the gauge."""
    session = Session(Agent(TestModel(custom_output_text='gist')), deps=None)
    plugin = make_plugin(session, strategy=strategy, threshold_tokens=500, protected_tokens=0)
    session.plugins = plugin.capabilities
    old = 'old ' * 1000
    session.replace_messages(
        [
            ModelRequest.user_text_prompt('first'),
            ModelResponse(parts=[TextPart('reply')]),
            ModelRequest.user_text_prompt(old),
            ModelResponse(parts=[TextPart('reply')]),
        ]
    )
    await session.prompt('new')
    assert not any(
        isinstance(part, UserPromptPart) and part.content == old
        for message in session.messages
        for part in message.parts
    )
    assert not plugin.host.status.context_alert, 'the compacted request is under the token count'
    cramped = make_plugin(session, strategy=strategy, threshold_tokens=1, protected_tokens=50_000)
    session.plugins = cramped.capabilities
    await session.prompt('again')
    assert cramped.host.status.context_alert, 'the protected tail still exceeds the token count'


async def test_settings_are_validated_on_activation() -> None:
    with pytest.raises(ValidationError):
        make_plugin(threshold=0)
    with pytest.raises(ValidationError):
        make_plugin(strategy='magic')
    with pytest.raises(ValidationError):
        make_plugin(compact_at=0.5)
    with pytest.raises(ValidationError):
        make_plugin(threshold_tokens=0)


@pytest.mark.parametrize('strategy', ['summarization', 'truncation'])
async def test_direct_fallback_capability_compacts_before_gauging(strategy: str) -> None:
    session = Session(Agent(TestModel(custom_output_text='gist')), deps=None)
    plugin = make_plugin(session, strategy=strategy, context_window=1000, protected_tokens=0)
    assert isinstance(plugin.capabilities[0], FallbackCompaction)
    session.plugins = plugin.capabilities
    session.replace_messages(
        [
            ModelRequest.user_text_prompt('first'),
            ModelResponse(parts=[TextPart('reply')]),
            ModelRequest.user_text_prompt('old ' * 1000),
            ModelResponse(parts=[TextPart('reply')]),
        ]
    )
    await session.prompt('new')
    assert not any(
        isinstance(part, UserPromptPart) and part.content == 'old ' * 1000
        for message in session.messages
        for part in message.parts
    )
    assert any(isinstance(part, CompactionPart) for message in session.messages for part in message.parts) == (
        strategy == 'summarization'
    )
    assert not plugin.host.status.context_alert, 'the gauge measures the compacted request'
    assert plugin.host.status.context_tokens is not None and plugin.host.status.context_tokens < 850
    assert plugin.host.status.context_window == 1000
    cramped = make_plugin(session, strategy=strategy, context_window=1, protected_tokens=50_000)
    session.plugins = cramped.capabilities
    await session.prompt('again')
    assert cramped.host.status.context_alert, 'a protected tail can still exceed the threshold'


@pytest.mark.parametrize(
    ('model_window', 'override', 'expected'),
    [(1_000_000, None, 1_000_000), (1_000_000, 200_000, 200_000), (None, None, None)],
)
async def test_gauge_uses_known_window_not_fallback(
    model_window: int | None, override: int | None, expected: int | None
) -> None:
    model = TestModel(profile={'context_window': model_window})
    session = Session(Agent(model), deps=None)
    plugin = make_plugin(session, context_window=override)
    plugin.host.status.context_window = 123
    session.plugins = plugin.capabilities
    await session.prompt('hello')
    assert plugin.host.status.context_window == expected
    assert plugin.host.status.context_tokens is not None


async def test_unloading_clears_the_context_window_and_alert() -> None:
    plugin = make_plugin()
    plugin.host.status.context_alert = True
    plugin.host.status.context_tokens = 123
    plugin.host.status.context_window = 1_000_000
    await plugin.dispatch(SessionEnd(reason='exit'))
    assert not plugin.host.status.context_alert
    assert plugin.host.status.context_window is None
    assert plugin.host.status.context_tokens == 123


@pytest.mark.parametrize('strategy', ['summarization', 'truncation'])
async def test_compact_is_saved_without_another_turn(tmp_path: Path, strategy: str) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    agent = Agent(TestModel(custom_output_text='the gist'))
    session = Session(agent, deps=None, conversations=store, workspace=tmp_path)
    await session.prompt('first')
    await session.prompt('second ' * 20)
    before = session.messages
    plugin = make_plugin(session, strategy=strategy, protected_tokens=0)

    notice = await plugin.commands.execute_async('/compact don\'t lose the "auth" notes')

    assert notice.startswith('Compacted 4 messages down to ')
    assert session.messages != before
    restored = Session(agent, deps=None, conversations=store, workspace=tmp_path)
    await restored.resume(session.summary.id)
    assert restored.messages == session.messages


@pytest.mark.parametrize('strategy', ['summarization', 'truncation'])
async def test_compact_keeps_the_latest_workspace_response(strategy: str) -> None:
    # A `!command` saves a request with no response after it, so the kept tail can be that request alone.
    sandbox = WorkspaceRef(provider='e2b', id='sbx-1')
    workspace_response = ModelResponse(parts=[TextPart('second answer')], workspace_ref=sandbox)
    log = ModelRequest(parts=[UserPromptPart('ran cat log: ' + 'a log line\n' * 2000)])
    history = [
        ModelRequest(parts=[UserPromptPart('first question')]),
        ModelResponse(parts=[TextPart('first answer ' * 500)], workspace_ref=sandbox),
        ModelRequest(parts=[UserPromptPart('second question')]),
        workspace_response,
        log,
    ]
    transcript = Transcript(messages=history, model=TestModel(custom_output_text='the gist'))
    notice = await make_plugin(transcript, strategy=strategy, protected_tokens=0).commands.execute_async('/compact')
    assert notice.startswith('Compacted 5 messages down to ')
    # The next turn finds its sandbox from this response, so it stays.
    assert transcript.messages[-2:] == [workspace_response, log]


async def test_gauge_marks_its_reading_estimated_until_a_response_reports_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first request's reading counts characters and no tool definitions, so it reads `~`."""
    inputs(monkeypatch, ['hi', '/inspect', 'again', '/exit'])
    readings: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        readings.append(shell.status.text())
        yield 'hello'

    shell = create_shell(
        Agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(
            PluginSettings(id='compaction', factory='pydantic_ai_pax.builtin_plugins.compaction', settings={}),
        ),
        project=ProjectSettings(),
    )

    def inspect(args: list[str]) -> str:
        readings.append(shell.status.text())
        return ''

    shell.commands.register(Command(name='inspect', description='Read status', handler=inspect))
    await shell.loader.load_all()
    try:
        await shell.run()
    finally:
        await shell.loader.close('exit')
    during_first, after_first, during_second = (reading.split('context: ')[1].split(' ')[0] for reading in readings)
    assert during_first.startswith('~')
    assert not after_first.startswith('~'), 'the response reported its usage'
    assert not during_second.startswith('~'), 'anchored on the first response'


async def test_gauge_clears_the_estimate_mark_within_a_turn() -> None:
    """After a tool call, the turn's next request is anchored on the first response's usage."""
    estimated: list[bool] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        estimated.append(plugin.host.status.context_estimated)
        if len(messages) == 1:
            yield {0: DeltaToolCall(name='work', json_args='{}')}
        else:
            yield 'done'

    agent = Agent(FunctionModel(stream_function=stream))

    @agent.tool_plain
    def work() -> str:
        return 'worked'

    session = Session(agent, deps=None)
    plugin = make_plugin(session)
    session.plugins = plugin.capabilities
    await session.prompt('hi')
    assert estimated == [True, False]


async def test_shell_loads_the_plugin_and_compacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs(monkeypatch, ['first', 'second ' * 20, '/compact don\'t lose the "auth" notes', '/plugins list', '/exit'])
    output = io.StringIO()
    await chat(
        Agent(TestModel()),
        deps=None,
        console=Console(file=output, width=200),
        settings=Settings(model='test'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(
            PluginSettings(
                id='compaction', factory='pydantic_ai_pax.builtin_plugins.compaction', settings={'protected_tokens': 0}
            ),
        ),
    )
    text = output.getvalue()
    assert 'Compacted 4 messages down to 3' in text
    assert 'compaction' in text and 'pydantic_ai_pax.builtin_plugins.compaction (built-in)' in text


def test_settings_source_shows_validates_saves_and_resets() -> None:
    saved: list[dict[str, JsonValue]] = []
    host = PluginHost[None](
        name='compaction',
        console=Console(file=io.StringIO()),
        settings={'protected_tokens': 0},
        save_settings=saved.append,
    )
    source = CompactionSource(host)
    compact_at, strategy, protected, window, summarizer, background, start, search = source.rows()
    assert [source.current(row) for row in source.rows()] == [
        '85%',
        'summarization',
        '0',
        '(not set)',
        '(not set)',
        'false',
        '0.85',
        'false',
    ]
    assert [row.default for row in source.rows()] == [
        '85%',
        'summarization',
        '50000',
        '(not set)',
        '(not set)',
        'false',
        '0.85',
        'false',
    ]
    assert background.choices == ('true', 'false') and not background.allow_custom
    assert search.choices == ('true', 'false') and not search.allow_custom
    assert source.problem(start, '1') == 'Input should be less than 1'
    assert strategy.choices == ('summarization', 'truncation') and not strategy.allow_custom
    assert source.problem(protected, '2.5') == 'Input should be a valid integer'
    assert source.apply(window, '200000') == 'Saved Context window.'
    assert source.apply(summarizer, 'openai:gpt-5-mini') == 'Saved Summarization model.'
    assert source.apply(strategy, 'truncation') == 'Saved Strategy.'
    assert source.apply(background, 'true') == 'Saved Background compaction.'
    assert source.apply(start, '0.9') == 'Saved Background start.'
    assert source.apply(search, 'true') == 'Saved Search history.'
    assert source.apply(compact_at, '70%') == 'Saved Compact at.'
    assert saved[-1] == {
        'protected_tokens': 0,
        'context_window': 200_000,
        'summarization_model': 'openai:gpt-5-mini',
        'strategy': 'truncation',
        'background_compaction': True,
        'background_start': 0.9,
        'search_history': True,
        'threshold': 0.7,
    }, 'only chosen settings are saved, so later default changes still apply'
    assert source.current(window) == '200000'
    assert source.reset(window) == 'Reset Context window.'
    assert 'context_window' not in saved[-1] and source.current(window) == '(not set)'


def test_compact_at_row_steps_through_shares_or_takes_a_token_count() -> None:
    """The settings menu edits `threshold` and `threshold_tokens` as one row, as `/auto-compact` does."""
    saved: list[dict[str, JsonValue]] = []
    host = PluginHost[None](
        name='compaction', console=Console(file=io.StringIO()), settings={}, save_settings=saved.append
    )
    source = CompactionSource(host)

    def row() -> FieldRow:
        return source.rows()[0]

    assert (row().label, row().default, row().allow_custom) == ('Compact at', '85%', True)
    assert row().choices == ('50%', '60%', '70%', '80%', '85%', '90%')
    assert row().choice_labels == {}, 'no window known yet, so no token counts'
    host.status.context_window = 200_000
    assert row().display('70%') == '70% - about 140k tokens'
    assert row().display('85%') == '85% - about 170k tokens'

    assert source.problem(row(), 'lots') == 'Type a token count such as 150k, or a share of the window such as 70%.'
    assert source.problem(row(), '1.5') == 'Type a whole number of tokens.'
    assert source.problem(row(), '0') == 'Input should be greater than 0'
    assert source.problem(row(), '150%') == 'Type a share above 0% and up to 100%.'
    assert source.problem(row(), '150k') is None
    assert source.problem(row(), '100%') is None, 'the whole window is the highest share'

    assert source.apply(row(), '150k') == 'Saved Compact at.'
    assert saved[-1] == {'threshold_tokens': 150_000}
    assert source.current(row()) == '150k'
    assert row().choices[-1] == '150k', 'a token count is listed, so stepping can return to it'
    assert source.apply(row(), '150500') == 'Saved Compact at.'
    assert source.current(row()) == '150500'
    assert source.apply(row(), '200k') == (
        "Saved Compact at (at or above this model's 200k window, so it will not trigger here)."
    ), 'saved all the same, for a larger model the user may switch to'
    assert saved[-1] == {'threshold_tokens': 200_000}
    for entered, shown in [('2m', '2m'), ('1.5m', '1.5m'), ('1,250,000', '1250k'), ('1,000,500', '1000500')]:
        source.apply(row(), entered)
        assert source.current(row()) == shown, entered
        assert source.problem(row(), shown) is None, 'what the row shows can be typed back'
    assert source.apply(row(), '75%') == 'Saved Compact at.'
    assert saved[-1] == {'threshold': 0.75}, 'a share clears the token count'
    assert row().choices == ('50%', '60%', '70%', '75%', '80%', '85%', '90%'), 'a saved share sits in order'
    assert row().display('75%') == '75% - about 150k tokens'
    assert source.apply(row(), '85%') == 'Saved Compact at.'
    assert saved[-1] == {}, 'the default share is saved as no choice, so a later default still applies'
    source.apply(row(), '150k')
    assert saved[-1] == {'threshold_tokens': 150_000}
    assert source.reset(row()) == 'Reset Compact at.'
    assert saved[-1] == {} and source.current(row()) == '85%'
    assert source.apply(row(), '100%') == 'Saved Compact at.'
    assert saved[-1] == {'threshold': 1}


async def test_configure_outside_a_terminal_explains_how() -> None:
    assert 'from a terminal' in await make_plugin().plugin.configure()


@pytest.mark.parametrize(
    ('script', 'shown', 'saves'),
    [
        (
            Script([pick('compact_at'), MenuResult(cancelled=True)], [pick('50%')], []),
            'Saved Compact at.',
            [{'threshold': 0.5}],
        ),
        (
            Script([pick('protected_tokens'), MenuResult(cancelled=True)], [], [typed('1000')]),
            'Saved Protected tokens.',
            [{'protected_tokens': 1000}],
        ),
        (Script([MenuResult(cancelled=True)], [], []), 'Compaction settings: nothing changed.', []),
    ],
)
async def test_configure_shows_the_settings_menu(
    monkeypatch: pytest.MonkeyPatch, script: Script, shown: str, saves: list[dict[str, JsonValue]]
) -> None:
    saved: list[dict[str, JsonValue]] = []
    host = PluginHost[None](
        name='compaction',
        console=Console(file=io.StringIO(), force_terminal=True),
        settings={},
        save_settings=saved.append,
    )
    plugin = collect(CompactionPlugin.from_host(host)).plugin
    monkeypatch.setattr(dialogs, 'RUNNERS', script.runners)
    assert await plugin.configure() == shown
    assert saved == saves


async def test_configured_settings_rebuild_the_chain_for_the_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Beside the default `coder`, `/plugins configure compaction` reloads it, so the next run binds the new chain."""
    store = SettingsStore(tmp_path / 'settings.db')
    coder, compaction = (
        next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == name) for name in ('coder', 'compaction')
    )
    plugins = PluginLoader[None](
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(coder, compaction),
    )
    try:
        await plugins.load_all()
        assert [entry.state for entry in plugins.entries()] == ['enabled, loaded', 'enabled, loaded']
        before = plugins.entries()[1].loaded
        assert before is not None and isinstance(before.capabilities[0], FallbackCompaction)
        assert before.capabilities[0].max_fraction == 0.85
        assert isinstance(before.plugin, CompactionPlugin) and protected_tails(before.plugin.chain) == [50_000, 50_000]

        async def save() -> str:
            before.host.save_settings(CompactionSettings(threshold=0.6, protected_tokens=1000))
            return 'saved'

        monkeypatch.setattr(before.plugin, 'configure', save)
        assert await plugins.configure('compaction') == 'saved'
        after = plugins.entries()[1].loaded
        assert after is not None and after is not before
        chain = after.capabilities[0]
        assert isinstance(chain, FallbackCompaction) and chain.max_fraction == 0.6
        assert isinstance(after.plugin, CompactionPlugin) and protected_tails(after.plugin.chain) == [1000, 1000]
        assert store.plugins()[0].settings == {'threshold': 0.6, 'protected_tokens': 1000}
    finally:
        await plugins.close('exit')


async def test_auto_compact_sets_the_trigger_for_the_next_turn(tmp_path: Path) -> None:
    """`/auto-compact` saves a token count or a share and reloads the plugin, so the next run uses it."""
    store = SettingsStore(tmp_path / 'settings.db')
    compaction = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'compaction')
    commands = Commands()
    plugins = PluginLoader[None](
        store=store,
        console=Console(file=io.StringIO()),
        commands=commands,
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(compaction,),
    )

    def chain() -> FallbackCompaction[None]:
        loaded = plugins.entries()[0].loaded
        assert loaded is not None and isinstance(loaded.plugin, CompactionPlugin)
        return loaded.plugin.chain

    try:
        await plugins.load_all()
        assert await commands.execute_async('/auto-compact') == (
            'Auto-compaction runs above 85% of the context window. Change it with /auto-compact 70%, 150k or reset, '
            'or in the compaction settings.'
        )
        assert await commands.execute_async('/auto-compact 150k') == 'Auto-compaction now runs above 150,000 tokens.'
        assert (chain().max_tokens, chain().max_fraction) == (150_000, None)
        assert store.plugins()[0].settings == {'threshold_tokens': 150_000}
        assert await commands.execute_async('/auto-compact 150,000') == (
            'Auto-compaction unchanged: it runs above 150,000 tokens.'
        ), 'the same count, written another way'
        assert await commands.execute_async('/auto-compact') == (
            'Auto-compaction runs above 150,000 tokens. Change it with /auto-compact 70%, 150k or reset, '
            'or in the compaction settings.'
        )
        assert await commands.execute_async('/auto-compact 1.5m') == 'Auto-compaction now runs above 1,500,000 tokens.'
        assert await commands.execute_async('/auto-compact 120,000') == 'Auto-compaction now runs above 120,000 tokens.'
        assert await commands.execute_async('/auto-compact 4.1M') == 'Auto-compaction now runs above 4,100,000 tokens.'
        assert await commands.execute_async('/auto-compact 1,500k') == (
            'Auto-compaction now runs above 1,500,000 tokens.'
        )
        assert await commands.execute_async('/auto-compact 70%') == (
            'Auto-compaction now runs above 70% of the context window.'
        )
        assert (chain().max_tokens, chain().max_fraction) == (None, 0.7)
        assert store.plugins()[0].settings == {'threshold': 0.7}
        assert await commands.execute_async('/auto-compact 85%') == (
            'Auto-compaction now runs above 85% of the context window.'
        )
        assert store.plugins()[0].settings == {}, 'the default share is saved as no choice, as reset is'
        assert await commands.execute_async('/auto-compact 85%') == (
            'Auto-compaction unchanged: it runs above 85% of the context window.'
        )
        await commands.execute_async('/auto-compact 70%')
        assert await commands.execute_async('/auto-compact RESET') == (
            'Auto-compaction now runs above 85% of the context window.'
        )
        assert (chain().max_tokens, chain().max_fraction) == (None, 0.85)
        assert store.plugins()[0].settings == {}
    finally:
        await plugins.close('exit')


@pytest.mark.parametrize(
    ('arguments', 'error'),
    [
        ('lots', '/auto-compact lots: Type a token count such as 150k, or a share of the window such as 70%.'),
        ('1,5m', '/auto-compact 1,5m: Type a token count such as 150k, or a share of the window such as 70%.'),
        ('inf', '/auto-compact inf: Type a token count such as 150k, or a share of the window such as 70%.'),
        ('1.5', '/auto-compact 1.5: Type a whole number of tokens.'),
        ('1.0005k', '/auto-compact 1.0005k: Type a whole number of tokens.'),
        ('0', '/auto-compact 0: Input should be greater than 0'),
        ('half%', '/auto-compact half%: Type a token count such as 150k, or a share of the window such as 70%.'),
        ('150%', '/auto-compact 150%: Type a share above 0% and up to 100%.'),
        ('150k 70%', 'Give one value: /auto-compact 150k, /auto-compact 70%, or /auto-compact reset.'),
    ],
)
async def test_auto_compact_rejects_what_is_not_a_trigger(arguments: str, error: str) -> None:
    plugin = make_plugin()
    with pytest.raises(ValueError) as caught:
        await plugin.commands.execute_async(f'/auto-compact {arguments}')
    assert str(caught.value) == error


async def test_auto_compact_needs_a_session_to_save() -> None:
    with pytest.raises(ValueError, match='needs a Pax session'):
        await make_plugin().commands.execute_async('/auto-compact 150k')


def test_auto_compact_completes_its_forms() -> None:
    command = make_plugin().commands.get('auto-compact')
    assert command is not None
    assert list(command.complete([''])) == ['150k', '70%', 'reset']
    assert list(command.complete(['150k', ''])) == []


async def test_auto_compact_alone_opens_the_compaction_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a terminal, bare `/auto-compact` opens `/plugins configure compaction`'s menu; an edit reloads the plugin."""
    store = SettingsStore(tmp_path / 'settings.db')
    compaction = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'compaction')
    commands = Commands()
    plugins = PluginLoader[None](
        store=store,
        console=Console(file=io.StringIO(), force_terminal=True),
        commands=commands,
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(compaction,),
    )

    def chain() -> FallbackCompaction[None]:
        loaded = plugins.entries()[0].loaded
        assert loaded is not None and isinstance(loaded.plugin, CompactionPlugin)
        return loaded.plugin.chain

    try:
        await plugins.load_all()
        script = Script([pick('compact_at'), MenuResult(cancelled=True)], [pick('70%')], [])
        monkeypatch.setattr(dialogs, 'RUNNERS', script.runners)
        assert await commands.execute_async('/auto-compact') == 'Saved Compact at.'
        assert script.opened == ['list', 'choice', 'list']
        assert chain().max_fraction == 0.7 and store.plugins()[0].settings == {'threshold': 0.7}

        monkeypatch.setattr(dialogs, 'RUNNERS', Script([MenuResult(cancelled=True)], [], []).runners)
        assert await commands.execute_async('/auto-compact') == (
            'Auto-compaction unchanged: it runs above 70% of the context window.'
        )
        with without_terminal('/auto-compact'):
            assert await commands.execute_async('/auto-compact') == (
                'Auto-compaction runs above 70% of the context window. Change it with /auto-compact 70%, 150k or '
                'reset, or in the compaction settings.'
            )
    finally:
        await plugins.close('exit')


@pytest.mark.parametrize(
    ('settings', 'background_start'),
    [
        ({}, None),
        ({'background_compaction': True}, 0.85),
        ({'background_compaction': True, 'background_start': 0.7}, 0.7),
        ({'background_compaction': True, 'strategy': 'truncation'}, None),
    ],
)
def test_background_compaction_is_off_unless_chosen(
    settings: dict[str, JsonValue], background_start: float | None
) -> None:
    """Off by default, so the chain compacts only at the threshold, as before; truncation has nothing to write ahead."""
    assert build_chain(CompactionSettings.model_validate(settings)).background_start == background_start


class Summaries:
    """The summary model: the first summary, written in the background, waits for `release`.

    The conversation's replies stream instead.
    """

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.started = asyncio.Event()
        self.calls = 0
        self.written = 0

    async def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.calls += 1
        if self.calls == 1:
            self.started.set()
            await self.release.wait()
        self.written += 1
        return ModelResponse(parts=[TextPart('the gist')])


async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'done'


def above_the_background_start() -> list[ModelMessage]:
    """A first turn whose response reported 7,300 input tokens, above the background start of 7,225."""
    return [
        ModelRequest.user_text_prompt('start'),
        ModelResponse(parts=[TextPart('old ' * 4_000)], usage=RequestUsage(input_tokens=7_300)),
    ]


async def background_session(
    model: Summaries, history: list[ModelMessage] | None = None, protected_tokens: int = 0
) -> tuple[Session[None, str], LoadedPlugin[None]]:
    """A session whose turn ends above the background start (85% of the 8,500-token threshold), below the threshold."""
    session = Session(Agent(FunctionModel(model, stream_function=reply)), deps=None)
    plugin = make_plugin(session, context_window=10_000, protected_tokens=protected_tokens, background_compaction=True)
    session.plugins = plugin.capabilities
    session.replace_messages(history if history is not None else above_the_background_start())
    await session.prompt('next')
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await model.started.wait()
    return session, plugin


async def test_compact_uses_the_background_summary() -> None:
    model = Summaries()
    session, plugin = await background_session(model)
    assert isinstance(plugin.plugin, CompactionPlugin)
    assert session.conversation_id in plugin.plugin.chain.background_conversations
    assert model.written == 0, 'the turn finished while the summary was still being written'
    before = session.messages
    model.release.set()
    notice = await plugin.commands.execute_async('/compact')
    assert notice.startswith('Compacted 4 messages down to ')
    assert model.written == 1, 'the held summary was used, not a second one'
    summaries = [part for message in session.messages for part in message.parts if isinstance(part, CompactionPart)]
    assert [part.content for part in summaries] == ['the gist']
    assert session.messages[-2:] == before[-2:], 'the turn that ran while the summary was written is kept verbatim'
    assert session.conversation_id not in plugin.plugin.chain.background_conversations


async def test_compact_with_a_focus_writes_a_new_summary() -> None:
    model = Summaries()
    session, plugin = await background_session(model)
    assert isinstance(plugin.plugin, CompactionPlugin)
    await plugin.commands.execute_async('/compact keep the auth notes')
    assert model.written == 1, 'the held summary was dropped before it was written; the focused one was written'
    assert session.conversation_id not in plugin.plugin.chain.background_conversations


async def test_compact_ignores_a_background_summary_that_no_longer_applies() -> None:
    """A stale held summary leaves `/compact` capping the protected tail at half the history, as before."""
    model = Summaries()
    history: list[ModelMessage] = [ModelRequest.user_text_prompt('start')]
    for turn in range(5):
        history.append(ModelResponse(parts=[TextPart(f'{turn} ' * 2_000)]))
        history.append(ModelRequest.user_text_prompt(f'question {turn}'))
    history[-2] = replace(history[-2], usage=RequestUsage(input_tokens=7_300))
    history.pop()
    session, plugin = await background_session(model, history, protected_tokens=3_500)
    assert isinstance(plugin.plugin, CompactionPlugin)
    # Rewritten since the summary started, as an edited prompt would be.
    *kept, _, reply_ = session.messages
    session.replace_messages([*kept, ModelRequest.user_text_prompt('edited'), reply_])
    notice = await plugin.commands.execute_async('/compact')
    assert notice.startswith('Compacted 12 messages down to ')
    texts = [part.content for message in session.messages for part in message.parts if isinstance(part, TextPart)]
    assert '1 ' * 2_000 not in texts, 'the 3,500-token tail would keep it; capped at half the history, it goes'
    assert '2 ' * 2_000 in texts
    assert model.written == 1, 'the held summary was cancelled; the capped chain wrote a new one'
    assert session.conversation_id not in plugin.plugin.chain.background_conversations


async def test_leaving_the_conversation_drops_its_background_summary() -> None:
    model = Summaries()
    session, plugin = await background_session(model)
    assert isinstance(plugin.plugin, CompactionPlugin)
    chain = plugin.plugin.chain
    left = session.conversation_id
    await plugin.dispatch(ConversationChanged(conversation_id=left, title='Renamed'))
    assert left in chain.background_conversations, 'a new title is the same conversation'
    await session.clear()
    await plugin.dispatch(ConversationChanged(conversation_id=session.conversation_id, title=None))
    assert left not in chain.background_conversations and model.written == 0


@dataclass
class OneTask:
    """`/tasks` listing a single delegated task."""

    task: TaskInfo

    def listing(self) -> list[TaskInfo]:
        return [self.task]

    def history(self, task_id: str) -> list[ModelMessage]:
        raise NotImplementedError  # pragma: no cover

    async def stop(self, task_id: str) -> None:
        raise NotImplementedError  # pragma: no cover

    def background(self, task_id: str) -> None:
        raise NotImplementedError  # pragma: no cover

    async def resume(self, task_id: str) -> None:
        raise NotImplementedError  # pragma: no cover

    async def prompt(self, task_id: str, text: str) -> None:
        raise NotImplementedError  # pragma: no cover

    def steer(self, task_id: str, text: str) -> bool:
        raise NotImplementedError  # pragma: no cover


async def test_a_finished_task_drops_its_background_summary() -> None:
    """A delegated task runs as a conversation of its own; once it finishes, the next turn's end drops its summary."""
    model = Summaries()
    tasks = OneTask(
        TaskInfo(
            id='task-1',
            parent_id=None,
            agent='general-purpose',
            model=None,
            prompt='next',
            status='running',
            outcome=None,
            started_at=datetime.now(UTC),
            finished_at=None,
            background=True,
            resumable=True,
            activity='thinking',
            usage=RunUsage(),
        )
    )
    host = PluginHost[None](
        name='compaction',
        console=Console(file=io.StringIO()),
        settings={'context_window': 10_000, 'protected_tokens': 0, 'background_compaction': True},
        tasks=lambda: tasks,
    )
    plugin = collect(CompactionPlugin.from_host(host))
    assert isinstance(plugin.plugin, CompactionPlugin)
    chain = plugin.plugin.chain
    task = Agent(FunctionModel(model, stream_function=reply), deps_type=type(None), capabilities=plugin.capabilities)
    await task.run('next', message_history=above_the_background_start(), conversation_id='task-1')
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await model.started.wait()
    await plugin.dispatch(TurnEnd(text='hi', outcome='completed'))
    assert 'task-1' in chain.background_conversations, 'the task still runs'
    tasks.task = replace(tasks.task, status='finished')
    await plugin.dispatch(TurnEnd(text='hi', outcome='completed'))
    assert 'task-1' not in chain.background_conversations and model.written == 0


async def test_unloading_cancels_the_background_summary() -> None:
    model = Summaries()
    session, plugin = await background_session(model)
    assert isinstance(plugin.plugin, CompactionPlugin)
    chain = plugin.plugin.chain
    await plugin.dispatch(SessionEnd(reason='exit'))
    assert session.conversation_id not in chain.background_conversations and model.written == 0


def compaction_loader(store: SettingsStore) -> PluginLoader[None]:
    compaction = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'compaction')
    return PluginLoader[None](
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(compaction,),
    )


async def test_feature_settings_are_tagged_for_older_builds(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'settings.db')
    plugins = compaction_loader(store)
    try:
        await plugins.load_all()
        loaded = plugins.entries()[0].loaded
        assert loaded is not None
        loaded.host.save_settings(
            CompactionSettings(
                background_compaction=True, background_start=0.9, threshold_tokens=150_000, search_history=True
            )
        )
        assert store.plugin_requirements('compaction') == {
            'background_compaction': ['compaction-background'],
            'background_start': ['compaction-background'],
            'threshold_tokens': ['compaction-threshold-tokens'],
            'search_history': ['compaction-search-history'],
        }
    finally:
        await plugins.close('exit')


QUESTION = 'what was the codeword?'


def searches_on_question(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Calls the search tool when asked `QUESTION`, answers with what it returned, and says `ok` otherwise.

    The summariser gets `ok` too, as its summary.
    """
    last = messages[-1]
    assert isinstance(last, ModelRequest)
    if returned := [part for part in last.parts if isinstance(part, ToolReturnPart)]:
        return ModelResponse(parts=[TextPart(returned[0].model_response_str())])
    if any(isinstance(part, UserPromptPart) and part.content == QUESTION for part in last.parts):
        return ModelResponse(parts=[ToolCallPart('search_conversation_history', {'query': 'codeword'})])
    return ModelResponse(parts=[TextPart('ok')])


async def streams_on_question(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
    """`searches_on_question`, streamed, as Pax's turns are."""
    [part] = searches_on_question(messages, info).parts
    if isinstance(part, ToolCallPart):
        yield {0: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str())}
    else:
        assert isinstance(part, TextPart)
        yield part.content


def searching_session(store: SqliteSessionStore, tmp_path: Path, **settings: JsonValue) -> Session[None, str]:
    """A saved session whose turns persist their steps and compact before every request, keeping the newest message.

    `FunctionModel` reports 50 input tokens per streamed request, above the 51-token threshold once a prompt follows.
    """
    session = Session(
        Agent(FunctionModel(searches_on_question, stream_function=streams_on_question)),
        deps=None,
        conversations=store,
        workspace=tmp_path,
    )
    persistence = load_plugin(
        PersistencePlugin,
        PluginHost[None](name='persistence', console=Console(file=io.StringIO()), settings={}, conversation=session),
    )
    compaction = make_plugin(session, context_window=60, protected_tokens=0, **settings)
    session.plugins = [*persistence.capabilities, *compaction.capabilities]
    return session


async def said_then_compacted(session: Session[None, str], codeword: str) -> None:
    """Say `codeword` in the second turn, then have the next turn's compaction drop it; the first prompt is kept."""
    await session.prompt('start')
    await session.prompt(f'The codeword is {codeword}.')
    await session.prompt('next')
    said = [part for message in session.messages for part in message.parts if isinstance(part, UserPromptPart)]
    assert all(codeword not in str(part.content) for part in said), 'compaction dropped the codeword turn'


@pytest.mark.moves_cache_prefix(reason='compaction rewrites the history before every request')
@pytest.mark.parametrize('strategy', ['summarization', 'truncation'])
async def test_search_history_finds_what_compaction_dropped(tmp_path: Path, strategy: str) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    other = searching_session(store, tmp_path, strategy=strategy, search_history=True)
    await other.prompt('The codeword is OSPREY.')
    session = searching_session(store, tmp_path, strategy=strategy, search_history=True)
    await said_then_compacted(session, 'PELICAN')

    result = await session.prompt(QUESTION)

    assert 'PELICAN' in result.output
    assert 'OSPREY' not in result.output, "another session's text never reaches this conversation"


@pytest.mark.moves_cache_prefix(reason='compaction rewrites the history before every request')
async def test_search_history_survives_resume_and_stays_out_of_forks(tmp_path: Path) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    session = searching_session(store, tmp_path, search_history=True)
    await said_then_compacted(session, 'PELICAN')

    forked = searching_session(store, tmp_path, search_history=True)
    await forked.resume(session.summary.id)
    await forked.fork()
    answer = (await forked.prompt(QUESTION)).output
    assert 'PELICAN' not in answer, 'a fork is a conversation of its own, so what its parent compacted stays unsearched'

    restored = searching_session(store, tmp_path, search_history=True)
    await restored.resume(session.summary.id)
    assert 'PELICAN' in (await restored.prompt(QUESTION)).output


def tools_and_instructions(requests: list[tuple[list[str], str | None]]) -> FunctionModel:
    """A streaming model recording each request's tool names and instructions; Pax's turns stream."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        requests.append(([tool.name for tool in info.function_tools], info.instructions))
        yield 'ok'

    return FunctionModel(stream_function=stream)


@pytest.mark.moves_cache_prefix(reason='turning `search_history` on between turns adds its tool')
@pytest.mark.parametrize('saved', [True, False])
async def test_search_history_is_off_unless_chosen_and_needs_saved_sessions(tmp_path: Path, saved: bool) -> None:
    """Off by default, so requests carry no search tool or instructions; without saved sessions nothing is searchable."""
    conversations = SqliteSessionStore(database=tmp_path / 'sessions.db') if saved else None
    requests: list[tuple[list[str], str | None]] = []
    session = Session(Agent(tools_and_instructions(requests)), deps=None, conversations=conversations)
    for settings in ({}, {'search_history': True}):
        plugin = make_plugin(session, **settings)
        session.plugins = plugin.capabilities
        await session.prompt('hi')
    [(default_tools, default_instructions), (chosen_tools, chosen_instructions)] = requests
    assert 'search_conversation_history' not in default_tools
    assert 'search_conversation_history' in chosen_tools if saved else chosen_tools == default_tools
    assert chosen_instructions != default_instructions if saved else chosen_instructions == default_instructions


def test_search_history_needs_a_store_it_can_read_snapshots_from() -> None:
    """Every shipped store implements `list_snapshots`, so this defensive branch cannot be covered by a VCR test."""

    class StepsOnly:
        """A step store without `list_snapshots`, which harness search cannot read."""

    transcript = Transcript()
    transcript.step_store = StepsOnly()  # pyright: ignore[reportAttributeAccessIssue]
    assert len(make_plugin(transcript, search_history=True).capabilities) == 3


@pytest.mark.moves_cache_prefix(reason='disabling coder between turns changes the active toolset')
async def test_search_history_yields_to_coder_session_recall(tmp_path: Path) -> None:
    """With `coder`'s `session_recall` on, `compaction` yields its `ConversationSearch` so turns don't fail."""
    conversations = SqliteSessionStore(database=tmp_path / 'sessions.db')
    requests: list[tuple[list[str], str | None]] = []
    session = Session(Agent(tools_and_instructions(requests)), deps=None, conversations=conversations)
    builtin = tuple(
        plugin.model_copy(update={'settings': {'search_history': True}}) if plugin.id == 'compaction' else plugin
        for plugin in DEFAULT_PLUGINS
        if plugin.id in {'coder', 'compaction'}
    )
    plugins = PluginLoader[None](
        store=SettingsStore(tmp_path / 'settings.db'),
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=session.agent),
        conversation=session,
        workspace=lambda: tmp_path,
        builtin=builtin,
    )

    def searches(capabilities: Sequence[object]) -> list[object]:
        return [cap for cap in capabilities if isinstance(cap, ConversationSearch)]

    try:
        await plugins.load_all()
        by_id = {entry.name: entry.loaded for entry in plugins.entries()}
        assert by_id['coder'] is not None and by_id['compaction'] is not None
        coder_searches = searches(by_id['coder'].capabilities)
        compaction_searches = searches(by_id['compaction'].capabilities)
        assert len(coder_searches) == 1 and len(compaction_searches) == 1

        assert searches(plugins.run_capabilities()) == coder_searches
        source = CompactionSource(by_id['compaction'].host)
        search_row = next(row for row in source.rows() if row.key == 'search_history')
        assert 'inactive while coder provides conversation search' in search_row.description
        assert 'inactive while coder provides conversation search' in source.apply(search_row, 'true')
        session.plugins = plugins.run_capabilities()
        await session.prompt('hi')
        assert 'search_conversation_history' in requests[-1][0]

        await plugins.disable('coder')
        assert searches(plugins.run_capabilities()) == compaction_searches
        search_row = next(row for row in source.rows() if row.key == 'search_history')
        assert 'inactive while' not in search_row.description
        assert source.apply(search_row, 'true') == 'Saved Search history.'
        session.plugins = plugins.run_capabilities()
        await session.prompt('hi again')
        assert 'search_conversation_history' in requests[-1][0]
    finally:
        await plugins.close('exit')


async def test_listing_reports_yielded_to_before_search_history_is_enabled(tmp_path: Path) -> None:
    """`PluginInfo.yielded_to` names the owner even while `search_history` is off, so `/plugins configure` can warn first."""
    conversations = SqliteSessionStore(database=tmp_path / 'sessions.db')
    session = Session(Agent(TestModel()), deps=None, conversations=conversations)
    builtin = tuple(plugin for plugin in DEFAULT_PLUGINS if plugin.id in {'coder', 'compaction'})
    plugins = PluginLoader[None](
        store=SettingsStore(tmp_path / 'settings.db'),
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=session.agent),
        conversation=session,
        workspace=lambda: tmp_path,
        builtin=builtin,
    )
    try:
        await plugins.load_all()
        compaction_info = next(info for info in plugins.listing() if info.name == 'compaction')
        assert compaction_info.yielded_to == 'coder'

        await plugins.disable('coder')
        compaction_info = next(info for info in plugins.listing() if info.name == 'compaction')
        assert compaction_info.yielded_to is None
    finally:
        await plugins.close('exit')


async def test_search_history_yields_to_agent_conversation_search(tmp_path: Path) -> None:
    """When the supplied agent already binds `ConversationSearch`, `compaction` yields to `the agent`."""
    conversations = SqliteSessionStore(database=tmp_path / 'sessions.db')
    requests: list[tuple[list[str], str | None]] = []
    agent_search: ConversationSearch[None] = ConversationSearch(
        SnapshotHistorySource(step_store(conversations)), scope='conversation'
    )
    agent = Agent(tools_and_instructions(requests), deps_type=type(None), capabilities=[agent_search])
    session = Session(agent, deps=None, conversations=conversations)
    compaction = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'compaction').model_copy(
        update={'settings': {'search_history': True}}
    )
    plugins = PluginLoader[None](
        store=SettingsStore(tmp_path / 'settings.db'),
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=agent),
        conversation=session,
        workspace=lambda: tmp_path,
        builtin=(compaction,),
        agent_yields=agent_yielded(agent_capabilities(agent) or ()),
    )
    try:
        await plugins.load_all()
        assert not any(isinstance(cap, ConversationSearch) for cap in plugins.run_capabilities())
        compaction_info = next(info for info in plugins.listing() if info.name == 'compaction')
        assert compaction_info.yielded_to == AGENT_OWNER
        loaded = plugins.entries()[0].loaded
        assert loaded is not None
        source = CompactionSource(loaded.host)
        search_row = next(row for row in source.rows() if row.key == 'search_history')
        assert f'inactive while {AGENT_OWNER} provides conversation search' in search_row.description
        assert f'inactive while {AGENT_OWNER} provides conversation search' in source.apply(search_row, 'true')
        session.plugins = plugins.run_capabilities()
        await session.prompt('hi')
        assert 'search_conversation_history' in requests[-1][0]
    finally:
        await plugins.close('exit')


@pytest.mark.parametrize('decision_model', [None, NAME])
async def test_the_chain_without_a_decision_model_is_unchanged(
    decision_model: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unset, or set to a model with no endpoint, which is said once and leaves compaction as it was."""
    monkeypatch.delenv('SYSTEM_ONE_BASE_URL', raising=False)
    output = io.StringIO()
    console = Console(file=output, width=500)
    plugin_host = decision_host('compaction', decision_model=decision_model, judge=NAME, console=console)
    compaction = (await load_prepared(CompactionPlugin, plugin_host)).plugin
    assert isinstance(compaction, CompactionPlugin)
    assert [type(strategy) for strategy in compaction.chain.fallback_chain] == [
        SummarizingCompaction,
        SlidingWindowCompaction,
    ]
    notice = output.getvalue()
    assert ('Relevance compaction is off' in notice) == (decision_model is not None)
    assert decision_model is None or 'Or set base_url in /model settings system-one:nimble.' in notice


@pytest.mark.parametrize(
    ('strategy', 'chain'),
    [
        ('summarization', [RelevanceCompaction, SummarizingCompaction, SlidingWindowCompaction]),
        ('truncation', [RelevanceCompaction, SlidingWindowCompaction]),
    ],
)
async def test_a_decision_model_puts_relevance_compaction_first(strategy: str, chain: list[type[object]]) -> None:
    judge = StubDecisionModel()
    plugin_host = decision_host(
        'compaction', decision_model=NAME, judge=judge, strategy=strategy, protected_tokens=9000
    )
    compaction = (await load_prepared(CompactionPlugin, plugin_host)).plugin
    assert isinstance(compaction, CompactionPlugin)
    assert [type(strategy) for strategy in compaction.chain.fallback_chain] == chain
    relevance = compaction.chain.fallback_chain[0]
    assert isinstance(relevance, RelevanceCompaction)
    assert relevance.model is judge and relevance.keep_tokens == 9000
    assert (relevance.summarizer is not None) == (strategy == 'summarization')
    assert (relevance.max_fraction, relevance.max_tokens) == (0.85, None)


async def test_relevance_compaction_triggers_at_the_token_count_too() -> None:
    """With `threshold_tokens` set, the judged step aims at the same trigger as the rest of the chain."""
    plugin_host = decision_host('compaction', decision_model=NAME, judge=StubDecisionModel(), threshold_tokens=150_000)
    compaction = (await load_prepared(CompactionPlugin, plugin_host)).plugin
    assert isinstance(compaction, CompactionPlugin)
    relevance = compaction.chain.fallback_chain[0]
    assert isinstance(relevance, RelevanceCompaction)
    assert (relevance.max_fraction, relevance.max_tokens) == (None, 150_000)
    assert (compaction.chain.max_fraction, compaction.chain.max_tokens) == (None, 150_000)


@pytest.mark.parametrize('strategy', ['summarization', 'truncation'])
@pytest.mark.parametrize(
    'error',
    [UnexpectedModelBehavior('Invalid System One answer.'), UsageLimitExceeded('The request_limit of 1 is used up')],
)
@pytest.mark.usefixtures('allow_model_requests')  # The stub decision model sends nothing.
async def test_a_failed_judgment_falls_back_to_the_rest_of_the_chain(strategy: str, error: Exception) -> None:
    judge = BrokenDecisionModel(error)
    settings = CompactionSettings.model_validate(
        {'strategy': strategy, 'threshold': 0.5, 'protected_tokens': 1, 'context_window': 1000}
    )
    before = tool_rounds(6, 400)
    chain = build_chain(settings, judge=judge)
    after = await compact_now(chain, before, model=TestModel(custom_output_text='the gist'))
    assert judge.judged and len(after) < len(before)
    summarized = any(isinstance(part, CompactionPart) for message in after for part in message.parts)
    assert summarized == (strategy == 'summarization')


@pytest.mark.usefixtures('allow_model_requests')  # The stub decision model sends nothing.
async def test_compact_summarizes_without_the_decision_model() -> None:
    """`RelevanceCompaction` keeps a history under its target, so `/compact` leaves it out and still summarizes."""
    judge = BrokenDecisionModel()
    transcript = Transcript(messages=two_turns(), model=TestModel(custom_output_text='the gist'))
    plugin_host = decision_host(
        'compaction', decision_model=NAME, judge=judge, conversation=transcript, protected_tokens=0
    )
    notice = await (await load_prepared(CompactionPlugin, plugin_host)).commands.execute_async('/compact')
    assert not judge.judged and notice is not None and notice.startswith('Compacted 4 messages down to 3')
    assert any(isinstance(part, CompactionPart) for message in transcript.messages for part in message.parts)


async def test_the_saved_context_window_is_each_request_models_profile(tmp_path: Path) -> None:
    """Compaction and the gauge run after it, so they see the saved window over the model's own."""
    store = SettingsStore(tmp_path / 'config.db')
    store.save_model_settings('test', {'context_window': 32_000})
    seen: list[Model] = []

    class Seen(AbstractCapability[None]):
        async def before_model_request(
            self, ctx: RunContext[None], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            seen.append(request_context.model)
            return request_context

    model = TestModel(profile={'context_window': 1_000_000})
    session = Session(Agent(model, deps_type=type(None), capabilities=[Seen()]), deps=None)
    session.saved_context_window = partial(saved_context_window, store)
    plugin = make_plugin(session)
    session.plugins = plugin.capabilities
    await session.prompt('hello')
    assert plugin.host.status.context_window == 32_000
    assert seen[0].profile == {**model.profile, 'context_window': 32_000}
    assert resolve_context_window(seen[0]) == 32_000


async def test_a_chain_selection_compacts_with_its_models_saved_window(tmp_path: Path) -> None:
    """A session runs a chain's models by name, each with the window `/model settings` saved for it."""
    store = SettingsStore(tmp_path / 'config.db')
    store.save_chain(name='pair', models=['test'])
    store.save_model_settings('test', {'context_window': 8_000})
    models = ModelResolver(console=Console(file=io.StringIO()), store=store)
    session = Session(Agent(TestModel()), deps=None)
    session.resolve_model, session.expand_model = models.resolve, models.expand
    session.saved_context_window = partial(saved_context_window, store)
    session.model = 'chain:pair'
    plugin = make_plugin(session)
    session.plugins = plugin.capabilities
    await session.prompt('hello')
    assert plugin.host.status.context_window == 8_000


async def test_a_saved_window_applies_to_the_model_another_resolver_builds(tmp_path: Path) -> None:
    """Saving a window never changes which model serves the request, only the window it is measured against."""
    store = SettingsStore(tmp_path / 'config.db')
    store.save_model_settings('custom:model', {'context_window': 8_000})
    custom = TestModel(custom_output_text='from the custom resolver', profile={'context_window': 4_000})
    agent = Agent(
        TestModel(), capabilities=[ResolveModelId(lambda ctx, model_id: custom if model_id == 'custom:model' else None)]
    )
    session = Session(agent, deps=None)
    session.resolve_model = ModelResolver(console=Console(file=io.StringIO()), store=store).resolve
    session.saved_context_window = partial(saved_context_window, store)
    session.model = 'custom:model'
    plugin = make_plugin(session)
    session.plugins = plugin.capabilities
    await session.prompt('hello')
    assert plugin.host.status.context_window == 8_000
    response = session.messages[-1]
    assert isinstance(response, ModelResponse) and response.text == 'from the custom resolver'


async def test_compaction_records_auxiliary_usage_in_cost_usage_and_footer(tmp_path: Path) -> None:
    """Manual `/compact` (with `/new`/`/resume` persistence), discarded summaries, and truncation record compaction usage."""

    def summary_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart('the gist')],
            model_name='gpt-4o-mini',
            usage=RequestUsage(input_tokens=300, output_tokens=40, cost=Decimal('0.0050')),
        )

    def long_summary_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart('gist ' * 500)],
            model_name='gpt-4o-mini',
            usage=RequestUsage(input_tokens=200, output_tokens=500, cost=Decimal('0.0040')),
        )

    # 1. Manual `/compact` records compaction usage, updates footer cost, and persists across `/resume`.
    store = SettingsStore(tmp_path / 'config.db')
    seeded: list[ModelMessage] = [
        ModelRequest.user_text_prompt('hello there'),
        ModelResponse(
            parts=[TextPart(REPLY)],
            model_name='gpt-4o',
            usage=RequestUsage(input_tokens=100, output_tokens=50, cost=Decimal('0.0100')),
        ),
        ModelRequest.user_text_prompt('and again'),
        ModelResponse(
            parts=[TextPart('yo')],
            model_name='gpt-4o',
            usage=RequestUsage(input_tokens=120, output_tokens=10, cost=Decimal('0.0020')),
        ),
    ]
    shell = create_shell(
        Agent(FunctionModel(summary_model)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=store,
        builtin_plugins=[
            PluginSettings(
                id='compaction',
                factory='pydantic_ai_pax.builtin_plugins.compaction',
                settings={'protected_tokens': 0},
            )
        ],
        project=ProjectSettings(),
        message_history=seeded,
        headless=True,
    )
    await shell.loader.load_all()
    try:
        assert shell.status.cost == Decimal('0.0120')
        notice = await shell.commands.execute_async('/compact')
        assert notice is not None and notice.startswith('Compacted 4 messages down to 3')
        # First response ($0.0100) was compacted away; kept tail ($0.0020) + compaction summary ($0.0050) = $0.0070.
        assert shell.status.cost == Decimal('0.0070')
        cost = await shell.commands.execute_async('/cost')
        assert cost is not None and cost == (
            'Retained history and auxiliary cost $0.0070: 470 tokens (420 in, 50 out) over 2 requests '
            '(compaction 1 request, $0.0050)'
        )
        saved_id = shell.session.conversation_id
        await shell.commands.execute_async('/new')
        assert shell.status.cost is None
        await shell.commands.execute_async(f'/resume {saved_id}')
        assert shell.status.cost == Decimal('0.0070')
        assert await shell.commands.execute_async('/cost') == cost

        # 2. A discarded summary (not smaller) still records its billed summary request.
        transcript = Transcript(messages=two_turns(), model=FunctionModel(long_summary_model))
        plugin = make_plugin(transcript, protected_tokens=0)
        assert (
            await plugin.commands.execute_async('/compact')
            == 'Nothing to compact: compacting would not make the conversation smaller.'
        )
        assert [entry.source for entry in transcript.auxiliary_usage] == ['compaction']
        assert transcript.auxiliary_usage[0].usage.requests == 1
        assert transcript.auxiliary_usage[0].usage.cost == Decimal('0.0040')

        # 3. Truncation strategy makes no model request and records no auxiliary usage.
        trunc_transcript = Transcript(messages=two_turns(), model=FunctionModel(summary_model))
        await make_plugin(trunc_transcript, strategy='truncation', protected_tokens=0).commands.execute_async(
            '/compact'
        )
        assert trunc_transcript.auxiliary_usage == ()
    finally:
        await shell.loader.close('exit')


@pytest.mark.moves_cache_prefix(reason='compaction')
async def test_automatic_and_background_compaction_record_usage_once(tmp_path: Path) -> None:
    """Automatic in-run compaction and background compaction record their summary request once per conversation."""
    summary_calls = 0

    def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal summary_calls
        summary_calls += 1
        return ModelResponse(
            parts=[TextPart('short summary')],
            model_name='gpt-4o-mini',
            usage=RequestUsage(input_tokens=400, output_tokens=20, cost=Decimal('0.0030')),
        )

    store = SettingsStore(tmp_path / 'config.db')
    seeded: list[ModelMessage] = [
        ModelRequest.user_text_prompt('start'),
        ModelResponse(
            parts=[TextPart('old ' * 4_000)],
            model_name='gpt-4o',
            usage=RequestUsage(input_tokens=9_000, output_tokens=50, cost=Decimal('0.0100')),
        ),
    ]
    shell = create_shell(
        Agent(FunctionModel(summarize, stream_function=reply)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=store,
        builtin_plugins=[
            PluginSettings(
                id='compaction',
                factory='pydantic_ai_pax.builtin_plugins.compaction',
                settings={'protected_tokens': 0, 'context_window': 10_000},
            )
        ],
        project=ProjectSettings(),
        message_history=seeded,
        headless=True,
    )
    await shell.loader.load_all()
    try:
        # Running through `_prompt` exercises `_run_prompt`'s live `on_usage_changed` footer update too.
        await shell._prompt('continue')  # pyright: ignore[reportPrivateUsage]
        assert summary_calls == 1
        assert [entry.source for entry in shell.session.auxiliary_usage] == ['compaction']
        assert shell.session.auxiliary_usage[0].usage.requests == 1
        assert shell.session.auxiliary_usage[0].usage.cost == Decimal('0.0030')
        assert shell.status.cost == Decimal('0.0030')
        cost = await shell.commands.execute_async('/cost')
        assert cost is not None and 'compaction 1 request, $0.0030' in cost
    finally:
        await shell.loader.close('exit')

    # Background compaction: recorded once when the background task finishes, not again on take_background_compaction.
    class PricedSummaries(Summaries):
        async def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            response = await super().__call__(messages, info)
            return replace(
                response,
                model_name='gpt-4o-mini',
                usage=RequestUsage(input_tokens=400, output_tokens=20, cost=Decimal('0.0030')),
            )

    bg_model = PricedSummaries()
    bg_store = SettingsStore(tmp_path / 'bg.db')
    bg_shell = create_shell(
        Agent(FunctionModel(bg_model, stream_function=reply)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=bg_store,
        builtin_plugins=[
            PluginSettings(
                id='compaction',
                factory='pydantic_ai_pax.builtin_plugins.compaction',
                settings={
                    'protected_tokens': 0,
                    'context_window': 10_000,
                    'background_compaction': True,
                },
            )
        ],
        project=ProjectSettings(),
        message_history=above_the_background_start(),
        headless=True,
    )
    await bg_shell.loader.load_all()
    try:
        bg_shell.session.plugins = bg_shell.run_plugins()
        await bg_shell.session.prompt('next')
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await bg_model.started.wait()
        bg_model.release.set()
        notice = await bg_shell.commands.execute_async('/compact')
        assert notice is not None and notice.startswith('Compacted 4 messages down to ')
        assert bg_model.written == 1
        assert [entry.source for entry in bg_shell.session.auxiliary_usage] == ['compaction']
        assert bg_shell.session.auxiliary_usage[0].usage.requests == 1
        assert bg_shell.session.auxiliary_usage[0].usage.cost == Decimal('0.0030')
    finally:
        await bg_shell.loader.close('exit')


async def test_relevance_compaction_records_judge_and_summary_usage() -> None:
    """With `run.decision_model` set, `CompactionPlugin` records both judge and summary requests under `compaction`."""
    judge_calls = 0

    def judge_respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal judge_calls
        judge_calls += 1
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, {'needed_verbatim': 0.1, 'still_matters': 0.8})],
            model_name='judge-model',
            usage=RequestUsage(input_tokens=80, output_tokens=10, cost=Decimal('0.0010')),
        )

    def summarize_respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart('reduced summary')],
            model_name='gpt-4o-mini',
            usage=RequestUsage(input_tokens=200, output_tokens=30, cost=Decimal('0.0050')),
        )

    transcript = Transcript()
    plugin_host = decision_host(
        'compaction',
        decision_model=NAME,
        judge=FunctionModel(judge_respond),
        conversation=transcript,
        threshold=0.5,
        protected_tokens=1,
        context_window=1000,
    )
    compaction = (await load_prepared(CompactionPlugin, plugin_host)).plugin
    assert isinstance(compaction, CompactionPlugin)
    await compact_now(
        compaction.chain,
        tool_rounds(4, 400),
        model=FunctionModel(summarize_respond),
        conversation_id=transcript.conversation_id,
    )
    assert judge_calls >= 1
    assert [entry.source for entry in transcript.auxiliary_usage] == ['compaction']
    recorded = transcript.auxiliary_usage[0].usage
    assert recorded.requests == judge_calls + 1
    assert recorded.input_tokens == judge_calls * 80 + 200
    assert recorded.output_tokens == judge_calls * 10 + 30
    assert recorded.cost == Decimal('0.0010') * judge_calls + Decimal('0.0050')


class _NativeCompactingModel(TestModel):
    """Test model supporting on-demand native compaction and recording its request context and lifecycle."""

    def __init__(self, *, summary: str = 'native gist', fail: Exception | None = None) -> None:
        super().__init__(
            profile=ModelProfile(
                context_window=1000,
                supports_compaction_on_demand=True,
                compaction_instructions='replaces_prompt',
            )
        )
        self.summary = summary
        self.fail = fail
        self.enters = 0
        self.exits = 0
        self.compact_contexts: list[ModelRequestContext] = []
        self.compact_instructions: list[str | None] = []

    async def __aenter__(self) -> '_NativeCompactingModel':
        self.enters += 1
        return self

    async def __aexit__(self, *args: object) -> None:
        self.exits += 1

    async def compact_messages(
        self, request_context: ModelRequestContext, *, instructions: str | None = None
    ) -> ModelResponse:
        self.compact_contexts.append(request_context)
        self.compact_instructions.append(instructions)
        if self.fail is not None:
            raise self.fail
        return ModelResponse(
            parts=[CompactionPart(content=self.summary, provider_name='test')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )


async def test_session_compact_history_uses_agent_instructions_tools_settings_and_persists(tmp_path: Path) -> None:
    native_model = _NativeCompactingModel(summary='auth decisions')
    agent = Agent(native_model, instructions='App rules.')

    @agent.tool_plain
    def ping() -> str:
        return 'pong'

    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    session = Session(agent, deps=None, conversations=store, workspace=tmp_path)
    session.instructions = 'User rule.'
    session.model_settings = ModelSettings(temperature=0.2)
    usage_changes = 0

    def on_usage_changed() -> None:
        nonlocal usage_changes
        usage_changes += 1

    session.on_usage_changed = on_usage_changed
    session.replace_messages(two_turns())
    conversation: Conversation = session

    result = await conversation.compact_history(
        focus='keep auth', reason='cache_expiry', capabilities=[NativeCompaction()]
    )

    assert isinstance(result, CompactionRunResult)
    assert len(result.compactions) == 1
    assert result.compactions[0].handler == 'native'
    assert result.compactions[0].reason == 'cache_expiry'
    assert len(native_model.compact_contexts) == 1
    ctx = native_model.compact_contexts[0]
    assert [tool.name for tool in ctx.model_request_parameters.function_tools] == ['ping']
    instructions = '\n'.join(part.content for part in ctx.model_request_parameters.instruction_parts or ())
    assert 'App rules.' in instructions and 'User rule.' in instructions
    assert ctx.model_settings is not None and ctx.model_settings.get('temperature') == 0.2
    assert native_model.compact_instructions == ['keep auth']
    assert session.messages == result.all_messages()
    assert any(isinstance(part, CompactionPart) for message in session.messages for part in message.parts)
    assert usage_changes == 1

    restored = Session(agent, deps=None, conversations=store, workspace=tmp_path)
    await restored.resume(session.conversation_id)
    assert restored.messages == session.messages


async def test_session_compact_history_leaves_history_untouched_when_not_compacted(tmp_path: Path) -> None:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    session = Session(Agent(TestModel()), deps=None, conversations=store, workspace=tmp_path)
    await session.prompt('hello')
    before = session.messages
    before_revision = session.summary.revision
    usage_changes = 0

    def on_usage_changed() -> None:
        nonlocal usage_changes
        usage_changes += 1

    session.on_usage_changed = on_usage_changed

    result = await session.compact_history(capabilities=[NativeCompaction()])

    assert result.compactions == []
    assert result.all_messages() == before
    assert session.messages == before
    assert session.summary.revision == before_revision
    assert usage_changes == 0


async def test_session_compact_history_guards_running_and_resolves_stock_agent_models() -> None:
    started = anyio.Event()
    release = anyio.Event()

    async def hold(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        started.set()
        await release.wait()
        yield 'done'

    busy = Session(Agent(FunctionModel(stream_function=hold)), deps=None)

    async def call_while_running() -> None:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await started.wait()
        try:
            with pytest.raises(RuntimeError, match='Cannot compact a running conversation'):
                await busy.compact_history(capabilities=[NativeCompaction()])
        finally:
            release.set()

    async with anyio.create_task_group() as tg:
        tg.start_soon(busy.prompt, 'wait')
        tg.start_soon(call_while_running)

    resolved = _NativeCompactingModel(summary='stock gist')
    stock = Session(
        StockAgent(None, deps_type=type(None), output_type=str, capabilities=()),
        deps=None,
    )
    stock.model = 'custom:native'
    stock.resolve_model = lambda name: resolved if name == 'custom:native' else name
    stock.instructions = 'Stock rule.'
    stock.saved_context_window = lambda name: 64_000
    stock.model_defaults = lambda name: ModelSettings(max_tokens=256)
    stock.replace_messages(two_turns())

    async with DelegationTasks().opened() as stock.delegations:
        result = await stock.compact_history(capabilities=[NativeCompaction()])
    stock.delegations = None

    assert len(result.compactions) == 1
    assert (resolved.enters, resolved.exits) == (1, 1)
    ctx = resolved.compact_contexts[0]
    assert ctx.model.context_window == 64_000
    assert ctx.model_settings is not None and ctx.model_settings.get('max_tokens') == 256
    instructions = '\n'.join(part.content for part in ctx.model_request_parameters.instruction_parts or ())
    assert instructions.count('Stock rule.') == 1

    failing = _NativeCompactingModel(fail=ModelHTTPError(status_code=503, model_name='down', body=None))
    stock.resolve_model = lambda name: failing if name == 'custom:native' else name
    before_failure = stock.messages
    with pytest.raises(ModelHTTPError):
        await stock.compact_history(capabilities=[NativeCompaction()])
    assert stock.messages == before_failure
    assert not stock.running
    assert (failing.enters, failing.exits) == (1, 1)


async def test_transcript_compact_history_compacts_closes_model_and_skips_commit_on_noop() -> None:
    native_model = _NativeCompactingModel(summary='transcript gist')
    transcript = Transcript(messages=two_turns(), model=native_model, conversation_id='conv-123')
    conversation: Conversation = transcript

    result = await conversation.compact_history(focus='keep db', capabilities=[NativeCompaction()])

    assert isinstance(result, CompactionRunResult)
    assert len(result.compactions) == 1
    assert result.conversation_id == 'conv-123'
    assert native_model.compact_instructions == ['keep db']
    assert (native_model.enters, native_model.exits) == (1, 1)
    assert transcript.messages == result.all_messages()

    before = two_turns()
    plain = Transcript(messages=before, model=TestModel())
    noop = await plain.compact_history(capabilities=[NativeCompaction()])
    assert noop.compactions == []
    assert plain.messages == before
