"""The built-in `compaction` plugin, loaded with `collect` and driven through one `chat()` run."""

import hashlib
import io
import stat
import sys
import warnings
from collections.abc import AsyncIterable, AsyncIterator, Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from functools import partial
from pathlib import Path
from types import ModuleType

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import JsonValue, ValidationError
from rich.console import Console
from termflow.tui.menu import MenuResult

from pydantic_ai import Agent, ModelHTTPError, RunContext
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    CompactionRequest,
    CompactionResult,
    CompactionThreshold,
    ResolveModelId,
)
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded, UserError
from pydantic_ai.messages import (
    AgentStreamEvent,
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartStartEvent,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestContext
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.usage import RequestUsage, RunUsage
from pydantic_ai.workspaces import WorkspaceRef
from pydantic_ai_harness.compaction import (
    FallbackCompaction,
    InContextCompaction,
    RelevanceCompaction,
    ResetCompaction,
    ResetNoticePart,
    SlidingWindowCompaction,
    SummarizingCompaction,
    compact_now,
    estimate_context_tokens,
    estimate_message_tokens,
    resolve_context_window,
)
from pydantic_ai_harness.conversation_search import ConversationSearch, SnapshotHistorySource
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_harness.work_log import FileWorkLogStore, InMemoryWorkLogStore, WorkLog, WorkLogRecord
from pydantic_ai_pax import DEFAULT_PLUGINS, Session, chat
from pydantic_ai_pax.builtin_plugins.compaction import (
    CompactionPlugin,
    CompactionSettings,
    CompactionSource,
    NativeFirst,
    build_chain,
    build_threshold,
)
from pydantic_ai_pax.builtin_plugins.work_logs import WORK_LOGS, SessionWorkLogStore, delete_work_logs
from pydantic_ai_pax.commands import Command, Commands
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models import claude_code
from pydantic_ai_pax.models.context_window import saved_context_window
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.plugins import (
    ConversationChanged,
    ConversationDeleted,
    LoadedPlugin,
    PluginHost,
    SessionEnd,
    SessionStart,
    TaskInfo,
    TaskProgress,
    Transcript,
    collect,
    load_plugin,
)
from pydantic_ai_pax.plugins.compatibility import AGENT_OWNER, agent_yielded
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.plugins.menus import FieldRow
from pydantic_ai_pax.runtime.session import agent_capabilities, step_store
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.runtime.sessions import PersistencePlugin
from pydantic_ai_pax.ui.menus import dialogs
from pydantic_ai_pax.ui.menus.menu_worker import without_terminal
from tests.function_model_prefix import COMPACTION_REWRITES_HISTORY
from tests.pax.compaction_triggers import compacts_past_share
from tests.pax.decision_models import (
    NAME,
    BrokenDecisionModel,
    StubDecisionModel,
    decision_host,
    http_judge,
    load_prepared,
)
from tests.pax.menu_script import Script, pick, typed
from tests.pax.test_app_edges import inputs
from tests.pax.test_plugin_loader import Catalog


def make_plugin(
    conversation: Transcript | Session[None, str] | None = None,
    settings_database: Path | None = None,
    /,
    **settings: JsonValue,
) -> LoadedPlugin[None]:
    host = PluginHost[None](
        name='compaction',
        console=Console(file=io.StringIO()),
        settings=dict(settings),
        conversation=conversation,
        settings_database=settings_database,
        sessions=None if settings_database is None else Catalog(),
    )
    return collect(CompactionPlugin.from_host(host))


def summariser(text: str) -> tuple[FunctionModel, list[list[ModelMessage]]]:
    """A summary model that answers `text`, and the requests it was sent."""
    requests: list[list[ModelMessage]] = []

    def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        requests.append(messages)
        return ModelResponse(parts=[TextPart(text)])

    return FunctionModel(summarize), requests


def summary_prompt(requests: Sequence[Sequence[ModelMessage]]) -> str:
    """The user turn the summariser received."""
    [summary_run] = requests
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
    model, requests = summariser('the gist')
    transcript = Transcript(messages=two_turns(), model=model)
    plugin = make_plugin(transcript, protected_tokens=0)
    plugin.host.status.context_alert = True
    notice = await plugin.commands.execute_async(f'/compact {focus}')
    prompt = summary_prompt(requests)
    assert (
        '<summary_part role="user" step="0" authority="user">hello there</summary_part>\n'
        f'<summary_part role="assistant" step="1">{REPLY}</summary_part>\n'
        '<summary_part role="user" step="1" authority="user">and again</summary_part>'
    ) in prompt
    if focus:
        assert prompt.endswith(f'Give particular weight to: {focus}')
    else:
        assert 'Give particular weight to:' not in prompt
    assert notice == 'Compacted 4 messages down to 2; about 58 of 60 tokens saved.'
    # The summary carries the first prompt along with everything after it.
    summary, last_response = transcript.messages
    assert isinstance(summary, ModelRequest)
    [summary_part] = summary.parts
    assert isinstance(summary_part, CompactionPart) and summary_part.content == 'the gist'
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
    model, requests = summariser('the gist')
    short = Transcript(messages=[ModelRequest.user_text_prompt('hi')], model=model)
    plugin = make_plugin(short)
    notice = await plugin.commands.execute_async('/compact')
    assert notice == 'Nothing to compact: compacting would not make the conversation smaller.' and not requests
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


@pytest.mark.parametrize('strategy', ['summarization', 'sliding_window'])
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
    model, requests = summariser('gist ' * 500)
    transcript = Transcript(messages=before, model=model)
    notice = await make_plugin(transcript, protected_tokens=0).commands.execute_async('/compact')
    assert notice == 'Nothing to compact: compacting would not make the conversation smaller.'
    assert requests, 'the summary was written, then discarded'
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
    assert notice == 'Compacted 13 messages down to 5; about 39,999 of 59,002 tokens saved.'
    summary, *tail = transcript.messages
    assert isinstance(summary.parts[0], CompactionPart)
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
    notice = await make_plugin(transcript, strategy='sliding_window').commands.execute_async('/compact')
    # The kept tool results are sent in full, after a note of what was left out.
    assert sum(estimate_message_tokens(transcript.messages)) == 50_615
    assert notice == 'Compacted 82 messages down to 13; about 9,485 of 60,100 tokens saved.'
    # The kept responses still report the context from before; the second total is the history's own size:
    # behind the compaction's note, their usage no longer anchors the count.
    notice = await make_plugin(transcript, strategy='sliding_window').commands.execute_async('/compact')
    size = 50_033
    saved = size - sum(estimate_message_tokens(transcript.messages))
    assert (
        notice == f'Compacted 13 messages down to {len(transcript.messages)}; about {saved:,} of {size:,} tokens saved.'
    )


async def test_compact_claims_no_saving_when_the_kept_tail_outweighs_the_context() -> None:
    transcript = Transcript(messages=cleared_tool_results(30_000), model=TestModel(custom_output_text='the gist'))
    notice = await make_plugin(transcript, strategy='sliding_window').commands.execute_async('/compact')
    assert notice == 'Compacted 82 messages down to 13.'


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
    # One span for the chain, as on the release before compaction moved to handlers.
    [compacted] = [span for span in exporter.get_finished_spans() if span.name == 'compact_messages']
    assert compacted.attributes is not None
    assert compacted.attributes['pydantic_ai.compaction.strategy'] == 'fallback'
    assert compacted.attributes['pydantic_ai.compaction.reason'] == 'manual'


def _has_summary(messages: Sequence[ModelMessage]) -> bool:
    """Whether the history holds a summary: a compaction part other than a note of what was left out."""
    return any(
        isinstance(part, CompactionPart) and not (part.content or '').endswith('were left out.')
        for message in messages
        for part in message.parts
    )


def assert_truncated_without_a_summary(transcript: Transcript) -> None:
    note, request, response = transcript.messages
    assert isinstance(note, ModelRequest) and isinstance(request, ModelRequest) and isinstance(response, ModelResponse)
    [note_part] = note.parts
    assert isinstance(note_part, CompactionPart)
    assert note_part.content is not None
    assert note_part.content.endswith('were left out.'), 'a note of what was dropped, not a summary'
    assert all(isinstance(part, UserPromptPart) for part in request.parts)


async def test_sliding_window_strategy_drops_older_messages_without_a_summary() -> None:
    model, requests = summariser('the gist')
    transcript = Transcript(messages=two_turns(), model=model)
    plugin = make_plugin(transcript, strategy='sliding_window', protected_tokens=0)
    notice = await plugin.commands.execute_async('/compact')
    assert notice.startswith('Compacted 4 messages down to 3;') and not requests
    assert_truncated_without_a_summary(transcript)


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_reset_strategy_clears_the_conversation_and_points_at_its_work_log(tmp_path: Path) -> None:
    """Above the trigger, the history is cleared with no summary call, and the notice names the log the plugin keeps.

    The log is a file beside the settings database, so the plugin loaded again with a one-token trigger, as
    `/auto-compact` does, finds the tool call the first turn recorded there with its full result.
    """
    requests: list[list[ModelMessage]] = []

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        requests.append(messages)
        last = messages[-1].parts[-1]
        if isinstance(last, UserPromptPart) and last.content == 'first':
            yield {0: DeltaToolCall(name='read', json_args='{}', tool_call_id='r1')}
        else:
            yield 'done'

    agent = Agent(FunctionModel(stream_function=respond))
    result = 'line ' * 1500

    @agent.tool_plain
    def read() -> str:
        return result

    session = Session(agent, deps=None)
    database = tmp_path / 'config.db'
    session.plugins = make_plugin(session, database, strategy='reset', threshold_tokens=100_000).capabilities
    await session.prompt('first')
    plugin = make_plugin(session, database, strategy='reset', threshold_tokens=1)
    [work_log, threshold, chain, *_] = plugin.capabilities
    assert threshold == CompactionThreshold(tokens=1)
    assert isinstance(work_log, WorkLog) and isinstance(work_log.store, SessionWorkLogStore)
    assert isinstance(work_log.store.files, FileWorkLogStore)
    assert isinstance(chain, FallbackCompaction)
    session.plugins = plugin.capabilities
    await session.prompt('second')

    assert len(requests) == 3, 'the turns only: no summary was asked for'
    [notice] = [part for message in session.messages for part in message.parts if isinstance(part, ResetNoticePart)]
    log = work_log.store.locate(session.conversation_id)
    assert log is not None
    assert (notice.number, notice.work_log, notice.work_log_incomplete) == (1, log, False)
    assert Path(log).parent == tmp_path / 'work-logs'
    assert 'search_work_log' in str(notice.content) and 'read_work_log' in str(notice.content)
    sent = [part for message in requests[2] for part in message.parts]
    assert not any(isinstance(part, ToolReturnPart) for part in sent), 'the model got the cleared history'
    [entry] = [entry for entry in await work_log.store.read(session.conversation_id) if entry['kind'] == 'tool']
    assert (entry['tool_name'], entry['content']) == ('read', result)


async def test_compact_resets_without_a_model_call() -> None:
    """`/compact` runs the reset too, with the log in memory on a host that saves no conversations."""
    model = TestModel()
    transcript = Transcript(messages=tool_rounds(3, 4000), model=model)
    plugin = make_plugin(transcript, strategy='reset')
    assert isinstance(plugin.plugin, CompactionPlugin)
    store = plugin.plugin.work_log.store
    assert isinstance(store, SessionWorkLogStore) and isinstance(store.files, InMemoryWorkLogStore)
    notice = await plugin.commands.execute_async('/compact')
    assert notice.startswith('Compacted 8 messages down to ') and model.last_model_request_parameters is None
    [reset] = [part for message in transcript.messages for part in message.parts if isinstance(part, ResetNoticePart)]
    assert reset.number == 1 and reset.work_log is None, 'a log in memory has no file to name'


def test_reset_strategy_runs_reset_compaction_alone() -> None:
    """No summary to write, so no truncation fallback; it needs the agent's work log."""
    work_log = WorkLog[None](InMemoryWorkLogStore())
    settings = CompactionSettings(strategy='reset', threshold_tokens=1000)
    chain = build_chain(settings, work_log=work_log)
    [reset] = chain.fallback_chain
    assert isinstance(reset, ResetCompaction) and reset.work_log is work_log
    with pytest.raises(ValueError, match='needs the `WorkLog` registered on the agent'):
        build_chain(settings)


STRATEGY_TAGS = {
    'summarization': None,
    'sliding_window': None,
    'reset': frozenset({'compaction-reset'}),
}


@pytest.mark.parametrize(
    ('strategy', 'switched'), [('summarization', 'reset'), ('sliding_window', 'reset'), ('reset', 'summarization')]
)
def test_only_reset_is_tagged_for_older_builds(strategy: str, switched: str) -> None:
    """A build without `reset` drops it and summarizes; `sliding_window` is saved as `truncation`, which every build reads."""
    host = PluginHost[None](name='compaction', console=Console(file=io.StringIO()), settings={'strategy': strategy})
    CompactionPlugin.from_host(host)
    assert host.requirements.get('strategy') == STRATEGY_TAGS[strategy]
    source = CompactionSource(host)
    [row] = [row for row in source.rows() if row.key == 'strategy']
    source.apply(row, switched)
    assert host.requirements.get('strategy') == STRATEGY_TAGS[switched], (
        'tagged as saved, before the plugin loads again'
    )


def test_truncation_loads_as_sliding_window() -> None:
    """`truncation`, the strategy's earlier name, loads as `sliding_window` and saves back as `truncation`.

    Local settings validation: no model request, so no VCR.
    """
    settings = CompactionSettings.model_validate({'strategy': 'truncation'})
    assert settings.strategy == 'sliding_window'
    assert settings.model_dump()['strategy'] == 'truncation', 'saved under the name older builds read'


def work_log_record(key: str) -> WorkLogRecord:
    return WorkLogRecord(
        key=key,
        run_id=None,
        step=1,
        context=0,
        kind='tool',
        tool_name='read',
        tool_call_id=key,
        parent_tool_call_id=None,
        args=None,
        outcome='success',
        content=key,
        chars=len(key),
        timestamp='2026-12-10T00:00:00+00:00',
    )


async def test_a_conversation_change_without_saved_sessions_keeps_the_in_memory_log() -> None:
    """Without saved sessions the work log lives in memory: a conversation change keeps it, with no file to read again.

    Not a VCR test: no model request is made, and a cassette can't show whether the in-memory log is read again.
    """
    loaded = make_plugin(Transcript(messages=[]), strategy='reset')
    assert isinstance(loaded.plugin, CompactionPlugin)
    store = loaded.plugin.work_log.store
    assert isinstance(store, SessionWorkLogStore) and isinstance(store.files, InMemoryWorkLogStore)
    await store.files.append('c', work_log_record('1'))
    await loaded.dispatch(ConversationChanged(conversation_id='c', title=None))
    assert await store.files.append('c', work_log_record('2')) == 2, 'the log in memory is kept, not read again'


async def deleted(loaded: LoadedPlugin[None], event: ConversationDeleted) -> None:
    """Dispatch `event`, then delete the conversation's work logs, as the session does."""
    await loaded.dispatch(event)
    if (database := loaded.plugin.host.settings_database) is not None:
        await delete_work_logs(database.with_name(WORK_LOGS), event.conversation_id)


async def test_work_logs_follow_their_conversations(tmp_path: Path) -> None:
    """A conversation shown again rereads its log, which another session may have written; deleting it deletes it."""
    database = tmp_path / 'config.db'
    here, there = (make_plugin(None, database, strategy='reset') for _ in range(2))
    logs: list[FileWorkLogStore] = []
    for loaded in (here, there):
        assert isinstance(loaded.plugin, CompactionPlugin)
        store = loaded.plugin.work_log.store
        assert isinstance(store, SessionWorkLogStore) and isinstance(store.files, FileWorkLogStore)
        logs.append(store.files)
    mine, theirs = logs
    assert await mine.append('c', work_log_record('1')) == 1
    assert await theirs.append('c', work_log_record('2')) == 2
    await here.dispatch(ConversationChanged(conversation_id='c', title=None))
    assert await mine.append('c', work_log_record('3')) == 3

    # Deleted with its conversation, whatever the strategy, and nothing left to delete is not an error.
    await deleted(make_plugin(None, database), ConversationDeleted(conversation_id='c'))
    assert not Path(mine.locate('c')).exists()
    await deleted(here, ConversationDeleted(conversation_id='c'))
    assert await mine.append('c', work_log_record('4')) == 1
    # A host that saves no conversations has no file to delete.
    await deleted(make_plugin(strategy='reset'), ConversationDeleted(conversation_id='c'))


def reads_then_recalls(reads: list[str], *, tools: list[list[str]] | None = None) -> FunctionModel:
    """A streaming model that calls `read` on the prompts `first`, `middle` and `after`, and `read_work_log` on `recall`.

    It records what each `read_work_log` returned in `reads`, and the names of the tools each request offered in `tools`.
    """

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if tools is not None:
            tools.append([tool.name for tool in info.function_tools])
        last = messages[-1].parts[-1]
        if isinstance(last, UserPromptPart) and last.content in ('first', 'middle', 'after'):
            yield {0: DeltaToolCall(name='read', json_args='{}', tool_call_id=f'read-{last.content}')}
        elif isinstance(last, UserPromptPart) and last.content == 'recall':
            yield {0: DeltaToolCall(name='read_work_log', json_args='{"seq": 1}', tool_call_id='recall')}
        else:
            if isinstance(last, ToolReturnPart) and last.tool_name == 'read_work_log':
                reads.append(last.model_response_str())
            yield 'done'

    return FunctionModel(stream_function=respond)


def reset_session(agent: Agent[None, str], store: SqliteSessionStore, tmp_path: Path) -> Session[None, str]:
    return Session(agent, deps=None, conversations=store, workspace=tmp_path)


def session_work_logs(loaded: LoadedPlugin[None]) -> SessionWorkLogStore:
    assert isinstance(loaded.plugin, CompactionPlugin)
    store = loaded.plugin.work_log.store
    assert isinstance(store, SessionWorkLogStore)
    return store


async def tool_calls_logged(store: SessionWorkLogStore, conversation_id: str) -> list[str | None]:
    return [entry['tool_call_id'] for entry in await store.read(conversation_id) if entry['kind'] == 'tool']


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
@pytest.mark.parametrize('strategy', ['summarization', 'sliding_window'])
async def test_a_reset_conversation_keeps_its_work_log_tools_under_another_strategy(
    tmp_path: Path, strategy: str
) -> None:
    """The reset notice stays in the history and names `search_work_log` and `read_work_log`, so a run of that
    conversation keeps both after the strategy changes, and reads the result the reset cleared.

    A conversation no reset cleared gets neither tool under the other strategy.
    """
    reads: list[str] = []
    tools: list[list[str]] = []
    agent = Agent(reads_then_recalls(reads, tools=tools))
    result = 'line ' * 1500

    @agent.tool_plain
    def read() -> str:
        return result

    database = tmp_path / 'config.db'
    session = Session(agent, deps=None)
    session.plugins = make_plugin(session, database, strategy='reset', threshold_tokens=100_000).capabilities
    await session.prompt('first')
    session.plugins = make_plugin(session, database, strategy='reset', threshold_tokens=1).capabilities
    await session.prompt('second')
    assert any(isinstance(part, ResetNoticePart) for message in session.messages for part in message.parts)

    session.plugins = make_plugin(session, database, strategy=strategy).capabilities
    tools.clear()
    await session.prompt('recall')
    [recalled] = reads
    assert result in recalled
    assert {'search_work_log', 'read_work_log'} <= set(tools[0])

    other = Session(agent, deps=None)
    other.plugins = make_plugin(other, database, strategy=strategy).capabilities
    tools.clear()
    await other.prompt('hello')
    assert tools == [['read']]


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_a_fork_reads_the_work_log_of_the_conversation_it_was_forked_from(tmp_path: Path) -> None:
    """A fork keeps the reset notice that points the model at the log, so its own log starts with its source's.

    The reset keeps the prompts of `middle` and `more` in one message stamped with the run of `more`, so no
    message of the fork names the run of `middle`; its entries are copied all the same. The source runs again
    after the fork; that run is not in the fork's history, so its entries stay out of the fork's log. The log is
    copied as the session shows the fork, so deleting the source before the fork's first run loses nothing.
    Loading the plugin again doesn't copy the log a second time.
    """
    reads: list[str] = []
    agent = Agent(reads_then_recalls(reads))
    result = 'line ' * 1500

    @agent.tool_plain
    def read() -> str:
        return result

    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    database = tmp_path / 'config.db'
    source = reset_session(agent, store, tmp_path)
    source.plugins = make_plugin(source, database, strategy='reset', threshold_tokens=100_000).capabilities
    await source.prompt('first')
    await source.prompt('middle')
    middle = source.messages[-1].run_id
    await source.prompt('more')
    source.plugins = make_plugin(source, database, strategy='reset', threshold_tokens=1).capabilities
    await source.prompt('second')
    assert any(isinstance(part, ResetNoticePart) for message in source.messages for part in message.parts)
    assert all(message.run_id != middle for message in source.messages), 'no kept message names the run of middle'

    fork = reset_session(agent, store, tmp_path)
    await fork.resume(source.summary.id)
    await fork.fork()
    source.plugins = make_plugin(source, database, strategy='reset', threshold_tokens=100_000).capabilities
    await source.prompt('after')
    loaded = make_plugin(fork, database, strategy='reset', threshold_tokens=100_000)
    logs = session_work_logs(loaded)
    await loaded.dispatch(ConversationChanged(conversation_id=fork.conversation_id, title=None))
    await deleted(loaded, ConversationDeleted(conversation_id=source.conversation_id))
    assert await tool_calls_logged(logs, source.conversation_id) == []
    fork.plugins = loaded.capabilities
    await fork.prompt('recall')
    await fork.prompt('thanks')

    [recalled] = reads
    assert result in recalled
    assert await tool_calls_logged(logs, fork.conversation_id) == ['read-first', 'read-middle']
    fork.plugins = make_plugin(fork, database, strategy='reset', threshold_tokens=100_000).capabilities
    await fork.prompt('thanks')
    assert await tool_calls_logged(logs, fork.conversation_id) == ['read-first', 'read-middle']


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_a_delegated_task_keeps_its_work_log_with_its_conversation(tmp_path: Path) -> None:
    """A task runs under its own conversation ID, which no `ConversationDeleted` names, and Pax resumes it from its
    saved history after a restart, so its log is a file in a folder beside the log of the conversation that started
    it, deleted with that conversation.

    The task is known as the conversation's from its start, so a task that first logs once `/tasks` lists another
    conversation's tasks, as after `/new`, is kept there too. A conversation run in the background while another is
    shown, as a `/fork` prompt's copy is, has a log file of its own.
    """
    reads: list[str] = []
    agent = Agent(reads_then_recalls(reads), deps_type=type(None))
    result = 'line ' * 1500

    @agent.tool_plain
    def read() -> str:
        return result

    session = Session(agent, deps=None)
    database = tmp_path / 'config.db'
    task = replace(listed_task(), id='task')
    tasks = OneTask(task)

    def load(threshold_tokens: int) -> LoadedPlugin[None]:
        host = PluginHost[None](
            name='compaction',
            console=Console(file=io.StringIO()),
            settings={'strategy': 'reset', 'threshold_tokens': threshold_tokens},
            conversation=session,
            settings_database=database,
            sessions=Catalog(),
            tasks=lambda: tasks,
        )
        return collect(CompactionPlugin.from_host(host))

    loaded = load(100_000)
    await loaded.dispatch(SessionStart(agent=agent))
    work_logs = tmp_path / 'work-logs'
    assert stat.S_IMODE(work_logs.stat().st_mode) == 0o700
    session.plugins = loaded.capabilities
    await session.prompt('first')
    await loaded.dispatch(TaskProgress(task=task))
    tasks.task = replace(task, id='another')
    first = await agent.run('first', conversation_id='task', capabilities=loaded.capabilities)
    await agent.run('first', conversation_id='background', capabilities=loaded.capabilities)

    logs = session_work_logs(loaded)
    task_log = logs.locate('task')
    assert (
        task_log is not None
        and Path(task_log).parent == work_logs / hashlib.sha256(session.conversation_id.encode()).hexdigest()
    )
    files = {logs.locate(session.conversation_id), logs.locate('background')}
    assert {str(path) for path in work_logs.iterdir() if path.is_file()} == files

    tasks.task = task
    second = await agent.run(
        'second', conversation_id='task', message_history=first.all_messages(), capabilities=load(1).capabilities
    )
    assert any(isinstance(part, ResetNoticePart) for message in second.all_messages() for part in message.parts)
    restarted = load(100_000)
    await agent.run(
        'recall', conversation_id='task', message_history=second.all_messages(), capabilities=restarted.capabilities
    )
    [recalled] = reads
    assert result in recalled

    await deleted(restarted, ConversationDeleted(conversation_id=session.conversation_id))
    assert [str(path) for path in work_logs.iterdir()] == [logs.locate('background')]


def test_work_logs_stay_in_memory_where_no_conversation_is_saved(tmp_path: Path) -> None:
    """`pax acp` has a settings database but saves no conversation, so nothing would delete a log's file."""
    host = PluginHost[None](
        name='compaction',
        console=Console(file=io.StringIO()),
        settings={'strategy': 'reset'},
        settings_database=tmp_path / 'config.db',
    )
    logs = session_work_logs(collect(CompactionPlugin.from_host(host)))
    assert isinstance(logs.files, InMemoryWorkLogStore)


async def test_a_finished_task_leaves_its_work_log_where_it_started(tmp_path: Path) -> None:
    transcript = Transcript(conversation_id='started')
    loaded = make_plugin(transcript, tmp_path / 'config.db', strategy='reset')
    logs = session_work_logs(loaded)
    task = listed_task()
    await loaded.dispatch(TaskProgress(task=task))
    log = logs.locate(task.id)
    assert log is not None and Path(log).parent.name == hashlib.sha256(b'started').hexdigest()
    transcript.conversation_id = 'shown'
    await loaded.dispatch(TaskProgress(task=replace(task, status='finished', outcome='ok')))
    assert logs.locate(task.id) == log


async def test_a_task_outliving_its_conversation_brings_no_deleted_log_back(tmp_path: Path) -> None:
    """A task `/new` left running logs in memory once the conversation that started it is deleted. A new conversation
    that claims an ID, as `--session-id` does, keeps its tasks' logs in files."""
    transcript = Transcript(conversation_id='started')
    loaded = make_plugin(transcript, tmp_path / 'config.db', strategy='reset')
    logs = session_work_logs(loaded)
    tasks = tmp_path / 'work-logs' / hashlib.sha256(b'started').hexdigest()
    await loaded.dispatch(TaskProgress(task=listed_task()))
    await logs.append('task-1', work_log_record('1'))
    assert tasks.is_dir()

    transcript.conversation_id = 'shown'
    await deleted(loaded, ConversationDeleted(conversation_id='started'))
    assert 'started' not in logs._task_stores  # pyright: ignore[reportPrivateUsage]
    await logs.append('task-1', work_log_record('2'))
    assert not tasks.exists()
    assert [entry['key'] for entry in await logs.read('task-1')] == ['2']

    await deleted(loaded, ConversationDeleted(conversation_id='started', reason='reused'))
    await logs.append('task-1', work_log_record('3'))
    assert tasks.is_dir()


async def test_deleting_a_conversation_keeps_nothing_of_its_work_log(tmp_path: Path) -> None:
    """Not a VCR test: it makes no model request, only pins the store's state after a delete."""
    loaded = make_plugin(Transcript(conversation_id='c'), tmp_path / 'config.db', strategy='reset')
    logs = session_work_logs(loaded)
    await logs.append('c', work_log_record('1'))
    await loaded.dispatch(ConversationDeleted(conversation_id='c'))
    kept = (logs._starters, logs._task_stores, logs._checked, logs._deleted)  # pyright: ignore[reportPrivateUsage]
    assert kept == ({}, {}, set(), set())


async def test_deleting_a_conversation_frees_its_work_log_in_memory() -> None:
    """Not a VCR test: it makes no model request, only reads the in-memory log after a delete."""
    loaded = make_plugin(Transcript(conversation_id='c'), strategy='reset')
    logs = session_work_logs(loaded)
    await logs.append('c', work_log_record('1'))
    await loaded.dispatch(ConversationDeleted(conversation_id='c'))
    assert await logs.read('c') == []


async def test_summariser_failure_falls_back_to_truncation() -> None:
    def refuse(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(status_code=503, model_name='down', body=None)

    transcript = Transcript(messages=two_turns(), model=FunctionModel(refuse))
    plugin = make_plugin(transcript, protected_tokens=0)
    notice = await plugin.commands.execute_async('/compact')
    assert notice.startswith('Compacted 4 messages down to 3;')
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
    assert not _has_summary(session.messages)


async def test_compact_raises_when_the_summary_fails() -> None:
    """`/compact` shows the summariser's error rather than quietly truncating."""
    before = two_turns()
    transcript = Transcript(messages=before, model=FunctionModel(summarise_badly))
    with pytest.raises(UnexpectedModelBehavior, match='Exceeded maximum output retries'):
        await make_plugin(transcript, protected_tokens=0).commands.execute_async('/compact')
    assert transcript.messages == before


class NativeModel(FunctionModel):
    """Streams `done`, writes summaries as `the gist`, and compacts on demand while its profile says so."""

    def __init__(self, *, native: bool = True, fail: bool = False, grows: bool = False) -> None:
        super().__init__(
            self._summarize,
            stream_function=self._reply,
            profile=ModelProfile(supports_compaction_on_demand=native, compaction_instructions='replaces_prompt'),
        )
        self.fail = fail
        self.grows = grows
        self.summaries = 0

    def _summarize(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.summaries += 1
        return ModelResponse(parts=[TextPart('the gist')])

    async def _reply(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'done'

    async def compact_messages(
        self, request_context: ModelRequestContext, *, instructions: str | None = None
    ) -> ModelResponse:
        if self.fail:
            raise ModelHTTPError(status_code=503, model_name='native', body=None)
        return ModelResponse(
            parts=[CompactionPart(content='native' * (1000 if self.grows else 1), provider_name='test')]
        )


def compaction_contents(messages: Sequence[ModelMessage]) -> list[str | None]:
    return [part.content for message in messages for part in message.parts if isinstance(part, CompactionPart)]


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
@pytest.mark.parametrize(
    ('model', 'settings', 'contents'),
    [
        pytest.param(NativeModel(), {}, ['native'], id='native'),
        pytest.param(NativeModel(native=False), {}, ['the gist'], id='no-native-model'),
        pytest.param(NativeModel(), {'native': False}, ['the gist'], id='native-off'),
        pytest.param(NativeModel(fail=True), {}, ['the gist'], id='native-fails'),
    ],
)
async def test_automatic_compaction_is_native_first(
    model: NativeModel, settings: dict[str, JsonValue], contents: list[str]
) -> None:
    session = Session(Agent(model), deps=None)
    plugin = make_plugin(session, context_window=1000, protected_tokens=0, **settings)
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
    assert compaction_contents(session.messages) == contents
    assert model.summaries == int(contents == ['the gist'])


class RecordModel(NativeModel):
    """Writes an in-context compaction record when asked for one, `the gist` for any other summary."""

    def __init__(self, *, record: str = '<summary>the record</summary>') -> None:
        super().__init__(native=False)
        self.record = record
        self.records = 0

    def _summarize(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        last = messages[-1]
        if isinstance(last, ModelRequest) and '<summary>' in str(last.parts):
            self.records += 1
            return ModelResponse(parts=[TextPart(self.record)])
        return super()._summarize(messages, info)


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
@pytest.mark.parametrize(
    ('model', 'settings', 'summary', 'records', 'summaries'),
    [
        pytest.param(RecordModel(), {'in_context': True}, 'the record', 1, 0, id='in-context'),
        pytest.param(RecordModel(record='no record'), {'in_context': True}, 'the gist', 1, 1, id='unusable-record'),
        pytest.param(RecordModel(), {}, 'the gist', 0, 1, id='off'),
    ],
)
async def test_in_context_compaction_writes_the_summary_with_the_conversations_model_first(
    model: RecordModel, settings: dict[str, JsonValue], summary: str, records: int, summaries: int
) -> None:
    """With `in_context`, the conversation's model writes the record; an unusable one falls back (#19165)."""
    session = Session(Agent(model), deps=None)
    plugin = make_plugin(session, context_window=1000, protected_tokens=0, **settings)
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
    assert any(summary in (content or '') for content in compaction_contents(session.messages))
    assert (model.records, model.summaries) == (records, summaries)
    # The record request that compacted, or else the summary, counts as `compaction` usage; an unusable record doesn't.
    assert [entry.source for entry in session.auxiliary_usage] == ['compaction']
    assert session.auxiliary_usage[0].usage.requests == 1


def test_in_context_compaction_stays_when_the_summarization_model_is_dropped() -> None:
    """It doesn't use `summarization_model`, so a `claude-agent:` one that couldn't be built leaves it in the chain.

    Not a VCR test: it checks which strategies the chain is built from, before any model request.
    """
    built = build_chain(CompactionSettings(in_context=True, native=False), drop_summarizer=True)
    assert [type(strategy) for strategy in built.fallback_chain] == [InContextCompaction, SlidingWindowCompaction]


def test_relevance_compaction_runs_before_the_in_context_record() -> None:
    """With `run.decision_model` set, relevance compaction comes after native compaction and before the record.

    Not a VCR test: it checks which strategies the chain is built from, before any model request.
    """
    built = build_chain(CompactionSettings(in_context=True), judge=StubDecisionModel())
    assert [type(strategy) for strategy in built.fallback_chain] == [
        NativeFirst,
        RelevanceCompaction,
        InContextCompaction,
        SummarizingCompaction,
        SlidingWindowCompaction,
    ]


@pytest.mark.parametrize(
    ('model', 'command', 'settings', 'contents'),
    [
        pytest.param(NativeModel(), '/compact', {}, ['native'], id='native'),
        pytest.param(NativeModel(native=False), '/compact', {}, ['the gist'], id='no-native-model'),
        pytest.param(NativeModel(), '/compact keep auth', {}, ['the gist'], id='focus'),
        pytest.param(NativeModel(), '/compact', {'native': False}, ['the gist'], id='native-off'),
        pytest.param(NativeModel(), '/compact', {'strategy': 'sliding_window'}, [], id='sliding_window'),
        pytest.param(NativeModel(fail=True), '/compact', {}, ['the gist'], id='native-fails'),
        pytest.param(NativeModel(grows=True), '/compact', {}, ['the gist'], id='native-not-smaller'),
    ],
)
async def test_compact_is_native_first(
    model: NativeModel, command: str, settings: dict[str, JsonValue], contents: list[str]
) -> None:
    transcript = Transcript(messages=two_turns(), model=model)
    notice = await make_plugin(transcript, protected_tokens=0, **settings).commands.execute_async(command)
    assert notice.startswith('Compacted 4 messages down to ')
    kept = compaction_contents(transcript.messages)
    assert [content for content in kept if not (content or '').endswith('were left out.')] == contents
    assert model.summaries == int('the gist' in contents)


@pytest.mark.parametrize(
    'model', [pytest.param('test', id='model-name'), pytest.param(FallbackModel(NativeModel()), id='fallback-model')]
)
async def test_compact_leaves_a_model_not_known_to_compact_to_the_chain(model: Model | str) -> None:
    """A model name, or a `FallbackModel`, which has no profile of its own, is summarized as `NativeCompaction` declines."""
    transcript = Transcript(messages=two_turns(), model=model)
    await make_plugin(transcript, protected_tokens=0).commands.execute_async('/compact')
    contents = compaction_contents(transcript.messages)
    assert contents and 'native' not in contents


@pytest.mark.parametrize(
    ('model', 'contents'),
    [
        pytest.param(NativeModel(), ['native'], id='native'),
        pytest.param(NativeModel(fail=True), ['the gist'], id='native-fails'),
    ],
)
async def test_compact_on_a_session_falls_to_its_explicit_chain(model: NativeModel, contents: list[str]) -> None:
    """The session's agent holds the automatic chain, which would keep 50,000 tokens rather than `/compact`'s half."""
    session = Session(Agent(model), deps=None)
    plugin = make_plugin(session)
    session.plugins = plugin.capabilities
    session.replace_messages(tool_rounds(150, 2160))
    notice = await plugin.commands.execute_async('/compact')
    # The automatic chain would keep 188 messages: the last 50,000 of the 81,601 tokens, not half.
    assert notice.startswith('Compacted 302 messages down to ') and len(session.messages) <= 154
    assert compaction_contents(session.messages) == contents
    assert model.summaries == int(contents == ['the gist'])


async def test_compact_falls_to_the_chain_when_native_compaction_has_nothing_to_compact() -> None:
    transcript = Transcript(messages=[ModelRequest.user_text_prompt('hi')], model=NativeModel())
    notice = await make_plugin(transcript).commands.execute_async('/compact')
    assert notice == 'Nothing to compact: compacting would not make the conversation smaller.'


@pytest.mark.parametrize(
    ('settings', 'explicit', 'chain'),
    [
        ({}, False, [NativeFirst, SummarizingCompaction, SlidingWindowCompaction]),
        ({}, True, [SummarizingCompaction, SlidingWindowCompaction]),
        ({'native': False}, False, [SummarizingCompaction, SlidingWindowCompaction]),
        ({'strategy': 'sliding_window'}, False, [SlidingWindowCompaction]),
        (
            {'in_context': True},
            False,
            [NativeFirst, InContextCompaction, SummarizingCompaction, SlidingWindowCompaction],
        ),
        ({'in_context': True}, True, [SummarizingCompaction, SlidingWindowCompaction]),
        (
            {'in_context': True, 'native': False},
            False,
            [InContextCompaction, SummarizingCompaction, SlidingWindowCompaction],
        ),
        ({'in_context': True, 'strategy': 'sliding_window'}, False, [SlidingWindowCompaction]),
    ],
)
def test_native_compaction_leads_only_the_automatic_summarizing_chain(
    settings: dict[str, JsonValue], explicit: bool, chain: list[type[object]]
) -> None:
    """`/compact` asks the conversation for it instead, so the request reads the conversation's prompt cache."""
    built = build_chain(CompactionSettings.model_validate(settings), explicit=explicit)
    assert [type(strategy) for strategy in built.fallback_chain] == chain


def protected_tails(chain: FallbackCompaction[None]) -> list[int | None]:
    """The `keep_tokens` of each strategy in the chain that keeps a tail, in fallback order."""
    tails: list[int | None] = []
    for strategy in chain.fallback_chain:
        if isinstance(strategy, NativeFirst):  # The provider decides what it keeps.
            continue
        assert isinstance(strategy, SummarizingCompaction | SlidingWindowCompaction)
        tails.append(strategy.keep_tokens)
    return tails


@dataclass
class _RecordCompactionRequests(AbstractCapability[None]):
    """Records the model of each attempt compaction was requested for, and leaves the history to the next handler."""

    models: list[str]

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
        self.models.append(request.conversation_request.model.model_name)
        return None


@pytest.mark.parametrize(
    ('settings', 'window', 'input_tokens', 'compacts'),
    [
        pytest.param({'threshold': 0.7}, None, 135_000, False, id='unknown-window-under-70%-of-200k'),
        pytest.param({'threshold': 0.7}, None, 145_000, True, id='unknown-window-past-70%-of-200k'),
        pytest.param({'threshold': 0.7}, 100_000, 65_000, False, id='known-window-under-70%'),
        pytest.param({'threshold': 0.7}, 100_000, 75_000, True, id='known-window-past-70%'),
        pytest.param(
            {'threshold': 0.7, 'context_window': 400_000}, 100_000, 75_000, False, id='configured-window-wins'
        ),
    ],
)
async def test_threshold_measures_the_window_or_200k(
    settings: dict[str, JsonValue], window: int | None, input_tokens: int, compacts: bool
) -> None:
    """The threshold is of the configured window, else the model's, else 200k for a model that doesn't know its own."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[ToolCallPart('lookup', {})], usage=RequestUsage(input_tokens=input_tokens))
        return ModelResponse(parts=[TextPart('done')])

    recorder = _RecordCompactionRequests([])
    threshold = build_threshold(CompactionSettings.model_validate(settings))
    agent = Agent(
        FunctionModel(respond, model_name='primary', profile=ModelProfile(context_window=window)),
        deps_type=type(None),
        capabilities=[recorder, threshold],
    )

    @agent.tool_plain
    def lookup() -> str:
        return 'found'

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        result = await agent.run('go')

    assert result.output == 'done'
    assert recorder.models == (['primary'] if compacts else [])


@pytest.mark.parametrize(('strategy', 'strategies'), [('summarization', 2), ('sliding_window', 1)])
async def test_threshold_and_protected_tokens_reach_every_strategy(strategy: str, strategies: int) -> None:
    """Unset, it compacts at 85% and keeps the last 50,000 tokens; set, it uses the chosen values."""
    default = CompactionSettings.model_validate({'strategy': strategy})
    assert await compacts_past_share(build_threshold(default), 0.85)
    assert protected_tails(build_chain(default)) == [50_000] * strategies
    chosen = CompactionSettings.model_validate({'strategy': strategy, 'threshold': 0.6, 'protected_tokens': 0})
    assert await compacts_past_share(build_threshold(chosen), 0.6)
    assert protected_tails(build_chain(chosen)) == [0] * strategies
    tokens = CompactionSettings.model_validate({'strategy': strategy, 'threshold': 0.6, 'threshold_tokens': 120_000})
    assert build_threshold(tokens) == CompactionThreshold(tokens=120_000), 'a token count replaces the fraction'


def test_a_declaration_with_retired_background_settings_still_loads() -> None:
    """A declaration saved without requirement tags, or written by hand, can still hold them: they're ignored.

    Not a VCR test: it only validates settings, which makes no model request.
    """
    declared = {'threshold': 0.7, 'background_compaction': True, 'background_start': 0.9}
    settings = CompactionSettings.model_validate(declared)
    assert settings == CompactionSettings(threshold=0.7)
    assert settings.model_dump() == {'threshold': 0.7}


@pytest.mark.parametrize('strategy', ['summarization', 'sliding_window'])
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


@pytest.mark.parametrize('strategy', ['summarization', 'sliding_window'])
async def test_direct_fallback_capability_compacts_before_gauging(strategy: str) -> None:
    session = Session(Agent(TestModel(custom_output_text='gist')), deps=None)
    plugin = make_plugin(session, strategy=strategy, context_window=1000, protected_tokens=0)
    assert any(isinstance(capability, FallbackCompaction) for capability in plugin.capabilities)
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
    assert _has_summary(session.messages) == (strategy == 'summarization')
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


@pytest.mark.parametrize('strategy', ['summarization', 'sliding_window'])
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


@pytest.mark.parametrize('strategy', ['summarization', 'sliding_window'])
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
    kept_response, kept_log = transcript.messages[-2:]
    assert isinstance(kept_response, ModelResponse) and kept_response.workspace_ref == sandbox
    assert (kept_response.parts, kept_log.parts) == (workspace_response.parts, log.parts)


@dataclass
class _AtFirstPart(AbstractCapability[None]):
    """Calls `read` as each response's first part reaches the stream's consumer, where a user sees the status row."""

    read: Callable[[], object]

    async def wrap_run_event_stream(
        self, ctx: RunContext[None], *, stream: AsyncIterable[AgentStreamEvent]
    ) -> AsyncIterable[AgentStreamEvent]:
        first = True
        async for event in stream:
            if first and isinstance(event, PartStartEvent):
                first = False
                self.read()
            yield event


async def test_gauge_marks_its_reading_estimated_until_a_response_reports_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first request's reading counts characters and no tool definitions, so it reads `~`.

    Read as the response starts streaming, where a user sees it: the gauge's reading reaches listeners once the
    request's stream opens, ahead of the model's own events.
    """
    inputs(monkeypatch, ['hi', '/inspect', 'again', '/exit'])
    readings: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'hello'

    shell = create_shell(
        Agent(
            FunctionModel(stream_function=stream),
            deps_type=type(None),
            capabilities=[_AtFirstPart(lambda: readings.append(shell.status.text()))],
        ),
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
    """After a tool call, the turn's next request is anchored on the first response's usage.

    Read as each response starts streaming, where a user sees the gauge.
    """
    estimated: list[bool] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name='work', json_args='{}')}
        else:
            yield 'done'

    agent = Agent(
        FunctionModel(stream_function=stream),
        deps_type=type(None),
        capabilities=[_AtFirstPart(lambda: estimated.append(plugin.host.status.context_estimated))],
    )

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
    assert 'Compacted 4 messages down to 2' in text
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
    compact_at, strategy, protected, window, summarizer, search, native, in_context = source.rows()
    assert [source.current(row) for row in source.rows()] == [
        '85%',
        'summarization',
        '0',
        '(not set)',
        '(not set)',
        'false',
        'true',
        'false',
    ]
    assert [row.default for row in source.rows()] == [
        '85%',
        'summarization',
        '50000',
        '(not set)',
        '(not set)',
        'false',
        'true',
        'false',
    ]
    assert search.choices == ('true', 'false') and not search.allow_custom
    assert native.choices == ('true', 'false') and not native.allow_custom
    assert in_context.choices == ('true', 'false') and not in_context.allow_custom
    assert 'Inactive' not in in_context.description
    assert strategy.choices == ('summarization', 'sliding_window', 'reset') and not strategy.allow_custom
    assert source.problem(protected, '2.5') == 'Input should be a valid integer'
    assert source.apply(window, '200000') == 'Saved Context window.'
    assert source.apply(summarizer, 'openai:gpt-5-mini') == 'Saved Summarization model.'
    assert source.apply(strategy, 'sliding_window') == 'Saved Strategy.'
    assert source.apply(search, 'true') == 'Saved Search history.'
    assert source.apply(native, 'false') == 'Saved Native compaction.'
    assert source.apply(in_context, 'true') == 'Saved In-context compaction.'
    assert source.apply(compact_at, '70%') == 'Saved Compact at.'
    assert saved[-1] == {
        'protected_tokens': 0,
        'context_window': 200_000,
        'summarization_model': 'openai:gpt-5-mini',
        'strategy': 'truncation',
        'search_history': True,
        'native': False,
        'in_context': True,
        'threshold': 0.7,
    }, 'only chosen settings are saved, so later default changes still apply'
    assert source.current(window) == '200000'
    assert source.reset(window) == 'Reset Context window.'
    assert 'context_window' not in saved[-1] and source.current(window) == '(not set)'


@pytest.mark.parametrize('strategy', ['sliding_window', 'reset'])
def test_the_in_context_row_says_it_applies_only_to_summarization(strategy: str) -> None:
    """Not a VCR test: the settings menu row is built from saved settings, with no model request."""
    host = PluginHost[None](name='compaction', console=Console(file=io.StringIO()), settings={'strategy': strategy})
    [row] = [row for row in CompactionSource(host).rows() if row.key == 'in_context']
    assert row.description.endswith('Inactive: it applies only to the summarization strategy.')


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
        assert before is not None and await compacts_past_share(before.capabilities[0], 0.85)
        assert isinstance(before.capabilities[1], FallbackCompaction)
        assert isinstance(before.plugin, CompactionPlugin) and protected_tails(before.plugin.chain) == [50_000, 50_000]

        async def save() -> str:
            before.host.save_settings(CompactionSettings(threshold=0.6, protected_tokens=1000))
            return 'saved'

        monkeypatch.setattr(before.plugin, 'configure', save)
        assert await plugins.configure('compaction') == 'saved'
        after = plugins.entries()[1].loaded
        assert after is not None and after is not before
        assert await compacts_past_share(after.capabilities[0], 0.6)
        assert isinstance(after.capabilities[1], FallbackCompaction)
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

    def threshold() -> AgentCapability[None]:
        loaded = plugins.entries()[0].loaded
        assert loaded is not None
        return loaded.capabilities[0]

    try:
        await plugins.load_all()
        assert await commands.execute_async('/auto-compact') == (
            'Auto-compaction runs above 85% of the context window. Change it with /auto-compact 70%, 150k or reset, '
            'or in the compaction settings.'
        )
        assert await commands.execute_async('/auto-compact 150k') == 'Auto-compaction now runs above 150,000 tokens.'
        assert threshold() == CompactionThreshold(tokens=150_000)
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
        assert await compacts_past_share(threshold(), 0.7)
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
        assert await compacts_past_share(threshold(), 0.85)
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

    def threshold() -> AgentCapability[None]:
        loaded = plugins.entries()[0].loaded
        assert loaded is not None
        return loaded.capabilities[0]

    try:
        await plugins.load_all()
        script = Script([pick('compact_at'), MenuResult(cancelled=True)], [pick('70%')], [])
        monkeypatch.setattr(dialogs, 'RUNNERS', script.runners)
        assert await commands.execute_async('/auto-compact') == 'Saved Compact at.'
        assert script.opened == ['list', 'choice', 'list']
        assert await compacts_past_share(threshold(), 0.7) and store.plugins()[0].settings == {'threshold': 0.7}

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


async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'done'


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


def listed_task() -> TaskInfo:
    """A running background task, `task-1`, as `/tasks` lists it."""
    return TaskInfo(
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
                threshold_tokens=150_000,
                search_history=True,
                native=False,
                in_context=True,
            )
        )
        assert store.plugin_requirements('compaction') == {
            'threshold_tokens': ['compaction-threshold-tokens'],
            'search_history': ['compaction-search-history'],
            'native': ['compaction-native'],
            'in_context': ['compaction-in-context'],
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
@pytest.mark.parametrize('strategy', ['summarization', 'sliding_window'])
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
    assert len(make_plugin(transcript, search_history=True).capabilities) == 5


@pytest.mark.moves_cache_prefix(reason='disabling coder between turns changes the active toolset')
async def test_search_history_yields_to_coder_conversation_search(tmp_path: Path) -> None:
    """With `coder`'s `conversation_search` on, `compaction` yields its `ConversationSearch` so turns don't fail."""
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
        NativeFirst,
        SummarizingCompaction,
        SlidingWindowCompaction,
    ]
    notice = output.getvalue()
    assert ('Relevance compaction is off' in notice) == (decision_model is not None)
    assert decision_model is None or 'Or set base_url in /model settings system-one:nimble.' in notice


@pytest.mark.parametrize(
    ('strategy', 'chain'),
    [
        ('summarization', [NativeFirst, RelevanceCompaction, SummarizingCompaction, SlidingWindowCompaction]),
        ('sliding_window', [RelevanceCompaction, SlidingWindowCompaction]),
    ],
)
async def test_a_decision_model_puts_relevance_compaction_ahead_of_the_strategy(
    strategy: str, chain: list[type[object]]
) -> None:
    """Ahead of the summary or truncation; with `summarization`, behind native compaction, which declines elsewhere."""
    judge = StubDecisionModel()
    plugin_host = decision_host(
        'compaction', decision_model=NAME, judge=judge, strategy=strategy, protected_tokens=9000
    )
    compaction = (await load_prepared(CompactionPlugin, plugin_host)).plugin
    assert isinstance(compaction, CompactionPlugin)
    assert [type(strategy) for strategy in compaction.chain.fallback_chain] == chain
    relevance = compaction.chain.fallback_chain[chain.index(RelevanceCompaction)]
    assert isinstance(relevance, RelevanceCompaction)
    assert relevance.model is judge and relevance.keep_tokens == 9000
    assert (relevance.summarizer is not None) == (strategy == 'summarization')
    assert (relevance.target_fraction, relevance.target_tokens) == (0.425, None), 'half the threshold'


async def test_the_decision_models_client_closes_at_session_end() -> None:
    """Not a VCR test: a cassette records requests, not whether the decision model's client is closed."""
    judge = http_judge()
    loaded = await load_prepared(CompactionPlugin, decision_host('compaction', decision_model=NAME, judge=judge))
    compaction = loaded.plugin
    assert isinstance(compaction, CompactionPlugin)
    assert not judge.client.is_closed
    await loaded.dispatch(SessionEnd(reason='exit'))
    assert judge.client.is_closed


async def test_relevance_compaction_triggers_at_the_token_count_too() -> None:
    """With `threshold_tokens` set, the judged step aims at half that count, which also triggers compaction."""
    plugin_host = decision_host('compaction', decision_model=NAME, judge=StubDecisionModel(), threshold_tokens=150_000)
    loaded = await load_prepared(CompactionPlugin, plugin_host)
    compaction = loaded.plugin
    assert isinstance(compaction, CompactionPlugin)
    relevance = compaction.chain.fallback_chain[1]
    assert isinstance(relevance, RelevanceCompaction)
    assert (relevance.target_fraction, relevance.target_tokens) == (None, 75_000)
    assert loaded.capabilities[0] == CompactionThreshold(tokens=150_000)


async def test_a_decision_model_leaves_the_reset_strategy_alone() -> None:
    """A reset calls no model, so `run.decision_model` adds no judged step ahead of it."""
    plugin_host = decision_host('compaction', decision_model=NAME, judge=StubDecisionModel(), strategy='reset')
    compaction = (await load_prepared(CompactionPlugin, plugin_host)).plugin
    assert isinstance(compaction, CompactionPlugin)
    assert [type(strategy) for strategy in compaction.chain.fallback_chain] == [ResetCompaction]


def summarization_host(
    name: str,
    resolved: Model | str | UserError,
    *,
    calls: list[str],
    console: Console | None = None,
    conversation: Transcript | None = None,
    strategy: str = 'summarization',
) -> PluginHost[None]:
    """A host whose resolver records calls and returns (or raises) `resolved` for the summarization model.

    Not a VCR test: a `claude-agent:` summarizer runs through the Claude Agent SDK's local
    `claude` process, so there is no provider exchange to record.
    """

    async def resolve(model: str) -> Model | str:
        calls.append(model)
        if isinstance(resolved, UserError):
            raise resolved
        return resolved

    return PluginHost[None](
        name='compaction',
        console=console or Console(file=io.StringIO()),
        settings={'summarization_model': name, 'protected_tokens': 0, 'strategy': strategy},
        conversation=conversation,
        setting=lambda key: {'run.decision_model': None}[key],
        resolve_model=resolve,
    )


@pytest.mark.usefixtures('allow_model_requests')  # The sentinel summary model sends nothing.
async def test_a_claude_agent_summarization_model_resolves_for_both_chains() -> None:
    """Not a VCR test: the summarizer is a local stub; a real `claude-agent:` one runs through the
    Claude Agent SDK's local `claude` process, which has no provider exchange to record."""
    sentinel, requests = summariser('the gist')
    calls: list[str] = []
    transcript = Transcript(messages=two_turns(), model=TestModel(custom_output_text='the gist'))
    host = summarization_host('claude-agent:claude-opus-5-5', sentinel, calls=calls, conversation=transcript)
    loaded = await load_prepared(CompactionPlugin, host)
    compaction = loaded.plugin
    assert isinstance(compaction, CompactionPlugin)
    summarizer = next(s for s in compaction.chain.fallback_chain if isinstance(s, SummarizingCompaction))
    assert summarizer.model is sentinel
    assert calls == ['claude-agent:claude-opus-5-5']
    notice = await loaded.commands.execute_async('/compact')
    assert notice is not None and notice.startswith('Compacted 4 messages down to 2')
    assert requests, 'the resolved model wrote the `/compact` summary'
    assert any(
        isinstance(part, CompactionPart) and 'the gist' in (part.content or '')
        for message in transcript.messages
        for part in message.parts
    )


@pytest.mark.parametrize(
    'name',
    [
        'openai:gpt-5-mini',
        'claude-agent@work:claude-opus-5-5',
        'claude-agent@bad profile:claude-opus-5-5',
        'chain:deep',
    ],
)
async def test_other_summarization_names_stay_raw_strings(name: str) -> None:
    """Only a plain `claude-agent:NAME` resolves; every other name keeps today's raw-string path.

    Not a VCR test: no model request is made; the claim is which string reaches the summarizer,
    and a `claude-agent:` summarizer would run through the SDK's local `claude` process anyway.
    """
    calls: list[str] = []
    host = summarization_host(name, TestModel(), calls=calls)
    compaction = (await load_prepared(CompactionPlugin, host)).plugin
    assert isinstance(compaction, CompactionPlugin)
    summarizer = next(s for s in compaction.chain.fallback_chain if isinstance(s, SummarizingCompaction))
    assert summarizer.model == name
    assert calls == []


async def test_a_summarization_model_the_resolver_leaves_as_a_string_stays_a_string() -> None:
    """Not a VCR test: no model request is made; the claim is the string handed to the summarizer."""
    calls: list[str] = []
    host = summarization_host('claude-agent:claude-opus-5-5', 'claude-agent:claude-opus-5-5', calls=calls)
    compaction = (await load_prepared(CompactionPlugin, host)).plugin
    assert isinstance(compaction, CompactionPlugin)
    summarizer = next(s for s in compaction.chain.fallback_chain if isinstance(s, SummarizingCompaction))
    assert summarizer.model == 'claude-agent:claude-opus-5-5'
    assert calls == ['claude-agent:claude-opus-5-5']


async def test_an_unresolvable_claude_agent_summarization_model_drops_the_summarizer() -> None:
    """Not a VCR test: resolution fails before any model request, which is the path under test."""
    output = io.StringIO()
    host = summarization_host(
        'claude-agent:claude-opus-5-5',
        UserError('Claude Code is not installed.'),
        calls=[],
        console=Console(file=output, width=500),
    )
    compaction = (await load_prepared(CompactionPlugin, host)).plugin
    assert isinstance(compaction, CompactionPlugin)
    assert [type(strategy) for strategy in compaction.chain.fallback_chain] == [
        NativeFirst,
        SlidingWindowCompaction,
    ]
    assert 'Summarization is off: Claude Code is not installed.' in output.getvalue()


async def test_a_claude_agent_summarization_model_resolves_through_the_real_resolver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The production resolver builds the summarizer, and its provider carries the resolved `cli_path`.

    Not a VCR test: the Claude Agent SDK starts a local `claude` process, so there is no
    provider exchange to record; the claim is the executable handed to that process.
    """
    captured: dict[str, object] = {}

    class FakeProvider:
        def __init__(self, *, cli_path: object = None) -> None:
            captured['cli_path'] = cli_path

    class FakeModel(TestModel):
        def __init__(self, name: str, *, provider: object = None, settings: object = None) -> None:
            super().__init__()
            captured.update(model_name=name, provider=provider, settings=settings)

    models_mod = ModuleType('pydantic_ai.models.claude_agent')
    vars(models_mod).update(ClaudeAgentModel=FakeModel, ClaudeAgentModelSettings=dict)
    providers_mod = ModuleType('pydantic_ai.providers.claude_agent')
    vars(providers_mod).update(ClaudeAgentProvider=FakeProvider)
    monkeypatch.setitem(sys.modules, 'pydantic_ai.models.claude_agent', models_mod)
    monkeypatch.setitem(sys.modules, 'pydantic_ai.providers.claude_agent', providers_mod)
    monkeypatch.setattr(claude_code, 'claude_command', lambda: ['/trusted/claude'])
    monkeypatch.setattr(claude_code, 'add_sdk_path', lambda: None)
    resolver = ModelResolver(console=Console(file=io.StringIO()))
    host = PluginHost[None](
        name='compaction',
        console=Console(file=io.StringIO()),
        settings={'summarization_model': 'claude-agent:claude-opus-5-5', 'protected_tokens': 0},
        setting=lambda key: {'run.decision_model': None}[key],
        resolve_model=resolver.resolve,
    )
    compaction = (await load_prepared(CompactionPlugin, host)).plugin
    assert isinstance(compaction, CompactionPlugin)
    summarizer = next(s for s in compaction.chain.fallback_chain if isinstance(s, SummarizingCompaction))
    assert isinstance(summarizer.model, FakeModel)
    assert captured['model_name'] == 'claude-opus-5-5'
    assert captured['cli_path'] == '/trusted/claude'


async def test_the_summarization_models_client_closes_at_session_end() -> None:
    """Not a VCR test: a cassette records requests, not whether the summarization model's client is closed."""
    judge = http_judge()
    host = summarization_host('claude-agent:claude-opus-5-5', judge, calls=[])
    loaded = await load_prepared(CompactionPlugin, host)
    assert not judge.client.is_closed
    await loaded.dispatch(SessionEnd(reason='exit'))
    assert judge.client.is_closed


@pytest.mark.usefixtures('allow_model_requests')  # The sliding window calls no model.
async def test_compact_after_a_failed_summarization_resolve_truncates_without_a_summary() -> None:
    """Not a VCR test: with the summarizer dropped, `/compact` truncates locally and calls no model."""
    transcript = Transcript(messages=two_turns(), model=TestModel(custom_output_text='the gist'))
    host = summarization_host(
        'claude-agent:claude-opus-5-5',
        UserError('Claude Code is not installed.'),
        calls=[],
        conversation=transcript,
    )
    loaded = await load_prepared(CompactionPlugin, host)
    notice = await loaded.commands.execute_async('/compact')
    assert notice is not None and notice.startswith('Compacted 4 messages down to')
    assert not _has_summary(transcript.messages)


async def test_a_sliding_window_strategy_never_resolves_the_summarization_model() -> None:
    """Not a VCR test: the claim is that no resolution (and so no model request) happens at all."""
    calls: list[str] = []
    output = io.StringIO()
    host = summarization_host(
        'claude-agent:claude-opus-5-5',
        UserError('Claude Code is not installed.'),
        calls=calls,
        console=Console(file=output, width=500),
        strategy='sliding_window',
    )
    compaction = (await load_prepared(CompactionPlugin, host)).plugin
    assert isinstance(compaction, CompactionPlugin)
    assert [type(strategy) for strategy in compaction.chain.fallback_chain] == [SlidingWindowCompaction]
    assert calls == []
    assert 'Summarization is off' not in output.getvalue()


@pytest.mark.parametrize('strategy', ['summarization', 'sliding_window'])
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
    summarized = _has_summary(after)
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
    assert not judge.judged and notice is not None and notice.startswith('Compacted 4 messages down to 2')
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
        assert notice is not None and notice.startswith('Compacted 4 messages down to 2')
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
        await make_plugin(trunc_transcript, strategy='sliding_window', protected_tokens=0).commands.execute_async(
            '/compact'
        )
        assert trunc_transcript.auxiliary_usage == ()
    finally:
        await shell.loader.close('exit')


@pytest.mark.moves_cache_prefix(reason='compaction')
async def test_automatic_compaction_records_usage_once(tmp_path: Path) -> None:
    """Automatic in-run compaction records its summary request once per conversation."""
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
