"""The built-in `compaction` plugin, loaded with `collect` and driven through one `chat()` run."""

import io
from collections.abc import AsyncIterator, Sequence
from functools import partial
from pathlib import Path

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import JsonValue, ValidationError
from rich.console import Console
from termflow.tui.menu import MenuResult

from pydantic_ai import Agent, ModelHTTPError, RunContext, capture_run_messages
from pydantic_ai.capabilities import AbstractCapability, ResolveModelId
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
from pydantic_ai.usage import RequestUsage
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
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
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
    LoadedPlugin,
    PluginHost,
    SessionEnd,
    SessionStart,
    Transcript,
    collect,
)
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.plugins.menus import FieldRow
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.ui.menus import dialogs
from pydantic_ai_pax.ui.menus.menu_worker import without_terminal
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
    compact_at, strategy, protected, window, summarizer = source.rows()
    assert [source.current(row) for row in source.rows()] == ['85%', 'summarization', '0', '(not set)', '(not set)']
    assert [row.default for row in source.rows()] == ['85%', 'summarization', '50000', '(not set)', '(not set)']
    assert strategy.choices == ('summarization', 'truncation') and not strategy.allow_custom
    assert source.problem(protected, '2.5') == 'Input should be a valid integer'
    assert source.apply(window, '200000') == 'Saved Context window.'
    assert source.apply(summarizer, 'openai:gpt-5-mini') == 'Saved Summarization model.'
    assert source.apply(strategy, 'truncation') == 'Saved Strategy.'
    assert source.apply(compact_at, '70%') == 'Saved Compact at.'
    assert saved[-1] == {
        'protected_tokens': 0,
        'context_window': 200_000,
        'summarization_model': 'openai:gpt-5-mini',
        'strategy': 'truncation',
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
        session_start=lambda: SessionStart(agent=Agent(TestModel()), settings=store.load()),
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
        session_start=lambda: SessionStart(agent=Agent(TestModel()), settings=store.load()),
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
        session_start=lambda: SessionStart(agent=Agent(TestModel()), settings=store.load()),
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


async def test_feature_settings_are_tagged_for_older_builds(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'settings.db')
    compaction = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'compaction')
    plugins = PluginLoader[None](
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel()), settings=store.load()),
        builtin=(compaction,),
    )
    try:
        await plugins.load_all()
        loaded = plugins.entries()[0].loaded
        assert loaded is not None
        loaded.host.save_settings(CompactionSettings(threshold_tokens=150_000))
        assert store.plugin_requirements('compaction') == {'threshold_tokens': ['compaction-threshold-tokens']}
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
