"""`/usage`, `/cost`, and the footer cost from retained messages and auxiliary requests."""

import io
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Generic, TypeVar

import anyio
import pytest
from prompt_toolkit.utils import Event
from rich.console import Console

from pydantic_ai import Agent, ModelRequestContext, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    CapabilityInstructionSource,
    CompactionPart,
    CompactionSurvival,
    DataCapabilityPart,
    InstructionDeltaPart,
    InstructionId,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    OperatorSource,
    OperatorText,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RequestUsage, RunUsage
from pydantic_ai_harness.shell import ShellJobFinishedPart
from pydantic_ai_harness.step_persistence.conversations import ConversationSummary, SqliteSessionStore
from pydantic_ai_pax import Session, chat
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import AuxiliaryUsage, Transcript
from pydantic_ai_pax.runtime.auxiliary_usage import AuxiliaryUsageStore, usage_from_messages
from pydantic_ai_pax.ui.rendering.status import Status
from pydantic_ai_pax.ui.rendering.usage_report import cost_line, format_cost, session_usage, starts_turn, usage_command

PromptT = TypeVar('PromptT')


def priced_history() -> list[ModelMessage]:
    """Two turns as core would retain them: a tool round trip, then a plain answer, then an unpriced one."""
    return [
        ModelRequest(parts=[UserPromptPart('first')]),
        ModelResponse(
            parts=[ToolCallPart('shell', {})],
            model_name='gpt-4o',
            usage=RequestUsage(input_tokens=1000, cache_read_tokens=100, output_tokens=50, cost=Decimal('0.0123')),
        ),
        ModelRequest(parts=[ToolReturnPart('shell', 'done', tool_call_id='1')]),
        ModelResponse(
            parts=[TextPart('answer')],
            model_name='gpt-4o',
            usage=RequestUsage(input_tokens=2000, cache_write_tokens=200, output_tokens=100, cost=Decimal('0.00001')),
        ),
        ModelRequest(parts=[UserPromptPart('second')]),
        ModelResponse(parts=[TextPart('cheap')], usage=RequestUsage(input_tokens=10, output_tokens=1)),
        ModelRequest(parts=[UserPromptPart('cancelled before any response')]),
    ]


def test_turns_group_tool_round_trips_and_skip_unpriced_responses() -> None:
    usage = session_usage(priced_history())
    assert [turn.requests for turn in usage.turns] == [2, 1]
    assert usage.turns[0].input_tokens == 3000
    assert usage.turns[0].cost == Decimal('0.01231')
    assert usage.turns[1].cost is None
    assert usage.total.requests == 3
    assert usage.total.cost == Decimal('0.01231')
    assert usage.unpriced == ('unknown',)
    assert cost_line(usage) == (
        'Retained history cost $0.0123: 3,161 tokens (3,010 in, 151 out) over 3 requests.'
        ' No price data for unknown; those responses are not counted in costs.'
    )


def test_prompt_cancelled_before_a_response_is_not_a_turn() -> None:
    usage = session_usage([ModelRequest(parts=[UserPromptPart('cancelled')])])
    assert usage.turns == []
    assert cost_line(usage) == 'No usage yet.'


def test_response_before_any_prompt_starts_a_turn() -> None:
    response = ModelResponse(parts=[TextPart('seeded')], model_name='m', usage=RequestUsage(input_tokens=5))
    usage = session_usage([response])
    assert len(usage.turns) == 1
    assert usage.turns[0].requests == 1
    assert usage.unpriced == ('m',)


def test_unmeasured_response_is_reported_as_a_lower_bound() -> None:
    response = ModelResponse(
        parts=[TextPart('answer')],
        model_name='provider-model',
        usage=RequestUsage(unmeasured_requests=1),
    )
    usage = session_usage([response])
    assert usage.unpriced == ()
    assert usage.total.unmeasured_requests == 1
    assert cost_line(usage) == (
        'Retained history cost unknown: 0 tokens (0 in, 0 out) over 1 request.'
        ' Token and cost totals are lower bounds because 1 response omitted usage information.'
    )


def test_known_cost_with_unmeasured_response_is_a_lower_bound() -> None:
    response = ModelResponse(
        parts=[TextPart('answer')],
        model_name='provider-model',
        usage=RequestUsage(input_tokens=100, cost=Decimal('0.01'), unmeasured_requests=1),
    )
    usage = session_usage([response])
    assert usage.unpriced == ()
    assert usage.total.input_tokens == 100
    assert usage.total.cost == Decimal('0.01')
    assert cost_line(usage) == (
        'Retained history cost $0.0100: 100 tokens (100 in, 0 out) over 1 request.'
        ' Token and cost totals are lower bounds because 1 response omitted usage information.'
    )


def test_usage_command_explains_mixed_measured_and_unmeasured_usage() -> None:
    messages = [
        ModelResponse(
            parts=[TextPart('priced')],
            model_name='priced-model',
            usage=RequestUsage(input_tokens=50, output_tokens=10, cost=Decimal('0.005')),
        ),
        ModelResponse(
            parts=[TextPart('unmeasured')],
            model_name='unmeasured-model',
            usage=RequestUsage(input_tokens=100, unmeasured_requests=1),
        ),
    ]
    output = io.StringIO()
    line = usage_command(messages, console=Console(file=output, width=120))
    assert 'Total' in output.getvalue()
    assert '150' in output.getvalue()
    assert '$0.0050' in output.getvalue()
    assert 'unmeasured-model' not in line
    assert 'No price data' not in line
    assert line.endswith('Token and cost totals are lower bounds because 1 response omitted usage information.')


def test_usage_table_shows_cache_columns_and_sub_cent_costs() -> None:
    output = io.StringIO()
    line = usage_command(priced_history(), console=Console(file=output, width=120))
    table = output.getvalue()
    assert 'Cache read' in table and 'Cache write' in table
    assert '$0.0123' in table
    assert 'unknown' in table
    assert 'Total' in table
    assert '3,010' in table
    assert line.startswith('Retained history cost $0.0123')
    assert format_cost(Decimal('0.00001')) == '<$0.0001'
    assert format_cost(Decimal(0)) == '$0.0000'


def test_empty_session_prints_no_table() -> None:
    output = io.StringIO()
    assert usage_command([], console=Console(file=output)) == 'No usage yet.'
    assert output.getvalue() == ''


async def test_unpriced_test_model_and_clear() -> None:
    session = Session(Agent(TestModel(model_name='no-such-model')), deps=None)
    await session.prompt('one')
    await session.prompt('two')
    usage = session_usage(session.messages)
    assert len(usage.turns) == 2
    assert usage.total.input_tokens > 0 and usage.total.output_tokens > 0
    assert usage.total.cost is None
    assert usage.unpriced == ('no-such-model',)
    output = io.StringIO()
    line = usage_command(session.messages, console=Console(file=output, width=120))
    assert 'Cache' not in output.getvalue()
    assert output.getvalue().count('unknown') == 3
    assert line.startswith('Retained history cost unknown:')
    assert 'over 2 requests' in line
    assert 'No price data for no-such-model' in line
    await session.clear()
    assert cost_line(session_usage(session.messages)) == 'No usage yet.'


def test_footer_hides_cost_without_price_data() -> None:
    status = Status(model='test')
    assert '$' not in status.text()
    status.cost = Decimal('0.0123')
    assert '| $0.0123 |' in status.text()


class Priced(AbstractCapability[None]):
    """Stand in for a provider genai-prices knows: core keeps a cost that is already set."""

    async def after_model_request(
        self, ctx: RunContext[None], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        response.usage.cost = Decimal('0.0123')
        return response


@pytest.mark.parametrize('reset', ['/new', '/clear', ' Clear '])
async def test_shell_commands_and_footer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reset: str) -> None:
    values = ['hello', '/usage', '/cost', reset, '/cost', '/exit']
    footers: list[str] = []

    class Prompt(Generic[PromptT]):
        def __init__(self, **kwargs: object) -> None:
            self.app = self
            self.on_reset: Event[Prompt[PromptT]] = Event(self)
            toolbar = kwargs['bottom_toolbar']
            assert callable(toolbar)
            self.toolbar: Callable[[], object] = toolbar

        async def prompt_async(self, label: str, **kwargs: object) -> str:
            footers.append(str(self.toolbar()))
            return values.pop(0)

    monkeypatch.setattr('pydantic_ai_pax.ui.prompt.terminal.PromptSession', Prompt)
    output = io.StringIO()
    await chat(
        Agent(TestModel(custom_output_text='hi')),
        deps=None,
        plugins=[Priced()],
        console=Console(file=output, width=120),
        store=SettingsStore(tmp_path / 'config.db'),
    )
    text = output.getvalue()
    assert 'Total' in text
    assert text.count('Retained history cost $0.0123: ') == 2
    assert 'No usage yet.' in text
    assert '$' not in footers[0]
    assert all('$0.0123' in footer for footer in footers[1:4])
    assert all('$' not in footer for footer in footers[4:])


def test_auxiliary_usage_in_cost_line_and_usage_table() -> None:
    """Auxiliary usage adds to totals and cache columns and labels each source in `/cost` and `/usage`."""
    messages = [
        ModelRequest(parts=[UserPromptPart('hi')]),
        ModelResponse(
            parts=[TextPart('hello')],
            model_name='gpt-4o',
            usage=RequestUsage(input_tokens=100, output_tokens=20, cost=Decimal('0.0020')),
        ),
    ]
    auxiliary = [
        AuxiliaryUsage(
            source='compaction',
            usage=RunUsage(
                requests=2, input_tokens=1100, cache_read_tokens=200, output_tokens=110, cost=Decimal('0.010')
            ),
        ),
        AuxiliaryUsage(
            source='naming',
            usage=RunUsage(requests=1, input_tokens=80, output_tokens=10),
            unpriced=('local-namer',),
        ),
    ]
    usage = session_usage(messages, auxiliary=auxiliary)
    assert [entry.source for entry in usage.auxiliary] == ['compaction', 'naming']
    assert usage.auxiliary[0].usage.requests == 2
    assert usage.auxiliary[0].usage.cost == Decimal('0.010')
    assert usage.total.requests == 4
    assert usage.total.input_tokens == 1280
    assert usage.total.output_tokens == 140
    assert usage.total.cost == Decimal('0.0120')
    assert usage.unpriced == ('local-namer',)
    output = io.StringIO()
    line = usage_command(messages, auxiliary=auxiliary, console=Console(file=output, width=120))
    table = output.getvalue()
    assert 'Cache read' in table and 'Cache write' in table
    assert 'compaction' in table and 'naming' in table and 'Total' in table
    assert line == (
        'Retained history and auxiliary cost $0.0120: 1,420 tokens (1,280 in, 140 out) over 4 requests '
        '(compaction 2 requests, $0.0100; naming 1 request, unknown). '
        'No price data for local-namer; those responses are not counted in costs.'
    )


def test_auxiliary_only_usage_and_unmeasured_auxiliary() -> None:
    """Auxiliary usage with no retained turns still renders a table and cost line, including lower-bound notes."""
    auxiliary = [
        AuxiliaryUsage(
            source='naming',
            usage=RunUsage(requests=1, input_tokens=40, output_tokens=5, cost=Decimal('0.0005'), unmeasured_requests=1),
        )
    ]
    output = io.StringIO()
    line = usage_command([], auxiliary=auxiliary, console=Console(file=output, width=120))
    table = output.getvalue()
    assert 'naming' in table and 'Total' in table and 'Cache' not in table
    assert line == (
        'Auxiliary cost $0.0005: 45 tokens (40 in, 5 out) over 1 request (naming 1 request, $0.0005). '
        'Token and cost totals are lower bounds because 1 response omitted usage information.'
    )


async def test_auxiliary_usage_store_persistence_filtering_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`AuxiliaryUsageStore` defers DB creation, preserves source order, filters unsaved IDs, and handles locks."""
    db = tmp_path / 'sessions.db'
    store = AuxiliaryUsageStore(database=db)
    assert await store.get('missing') == ()
    await store.delete('missing')
    assert not db.exists()

    # Existing DB without the auxiliary_usage table (e.g. from an older Pax build).
    conversations = SqliteSessionStore(database=db)
    saved = await conversations.save(summary=ConversationSummary(workspace='/w'), messages=[])
    assert await store.get(saved.id) == ()
    await store.delete(saved.id)

    # Unsaved ID is skipped when `only_if_saved=True`.
    assert await store.record('unsaved', 'naming', RunUsage(requests=1, input_tokens=10), only_if_saved=True) is None

    # Missing DB file or missing `conversations` table skips under `only_if_saved=True` without creating the file.
    bare_db = tmp_path / 'bare.db'
    bare_store = AuxiliaryUsageStore(database=bare_db)
    assert await bare_store.record('c1', 'naming', RunUsage(requests=1, input_tokens=10), only_if_saved=True) is None
    assert not bare_db.exists()
    sqlite3.connect(bare_db).close()
    assert await bare_store.record('c1', 'naming', RunUsage(requests=1, input_tokens=10), only_if_saved=True) is None
    # Writing without `only_if_saved` creates the DB file with owner-only permissions.
    fresh_db = tmp_path / 'fresh.db'
    assert await AuxiliaryUsageStore(database=fresh_db).record('c1', 'compaction', RunUsage(requests=1)) is not None
    assert fresh_db.exists()

    first = await store.record(
        saved.id,
        'compaction',
        RunUsage(requests=1, input_tokens=100, output_tokens=20, cost=Decimal('0.0010')),
        unpriced=('m1',),
        only_if_saved=True,
    )
    assert first is not None and first.usage.requests == 1 and first.unpriced == ('m1',)
    second = await store.record(
        saved.id,
        'naming',
        RunUsage(requests=1, input_tokens=30, output_tokens=5, cost=Decimal('0.0002')),
    )
    assert second is not None
    merged = await store.record(
        saved.id,
        'compaction',
        RunUsage(requests=1, input_tokens=50, output_tokens=10, cost=Decimal('0.0020')),
        unpriced=('m1', 'm2'),
    )
    assert merged is not None
    assert merged.usage.requests == 2 and merged.usage.cost == Decimal('0.0030') and merged.unpriced == ('m1', 'm2')
    await store.record('other', 'compaction', RunUsage(requests=1, input_tokens=10))

    loaded = await store.get(saved.id)
    assert [entry.source for entry in loaded] == ['compaction', 'naming']
    assert loaded[0].usage.cost == Decimal('0.0030') and loaded[0].unpriced == ('m1', 'm2')
    assert loaded[1].usage.cost == Decimal('0.0002')

    # Locked SQLite write is skipped instead of raising; non-lock OperationalError propagates.
    class BusyError(sqlite3.OperationalError):
        sqlite_errorcode = sqlite3.SQLITE_BUSY

    busy = BusyError('database is locked')
    other_err = sqlite3.OperationalError('disk I/O error')

    def fail_connect(exc: sqlite3.OperationalError) -> Callable[..., sqlite3.Connection]:
        def connect(*args: object, **kwargs: object) -> sqlite3.Connection:
            raise exc

        return connect

    monkeypatch.setattr(sqlite3, 'connect', fail_connect(busy))
    assert await store.record(saved.id, 'compaction', RunUsage(requests=1)) is None
    monkeypatch.setattr(sqlite3, 'connect', fail_connect(other_err))
    with pytest.raises(sqlite3.OperationalError, match='disk I/O error'):
        await store.record(saved.id, 'compaction', RunUsage(requests=1))
    monkeypatch.undo()

    await store.delete(saved.id)
    assert await store.get(saved.id) == ()
    assert len(await store.get('other')) == 1


def _aux_response(
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cost: Decimal | None = None,
    model_name: str | None = 'gpt-4o-mini',
) -> ModelResponse:
    return ModelResponse(
        parts=[TextPart('ok')],
        model_name=model_name,
        usage=RequestUsage(input_tokens=input_tokens, output_tokens=output_tokens, cost=cost),
    )


async def test_transcript_and_in_memory_session_record_auxiliary_usage() -> None:
    """`usage_from_messages`, `Transcript`, and an in-memory `Session` aggregate auxiliary usage and unpriced models."""
    derived_usage, derived_unpriced = usage_from_messages(
        [
            ModelRequest.user_text_prompt('hi'),
            ModelResponse(parts=[TextPart('a')], model_name='m1', usage=RequestUsage(input_tokens=5)),
            ModelResponse(parts=[TextPart('b')], model_name='m1', usage=RequestUsage(input_tokens=5)),
            ModelResponse(
                parts=[TextPart('c')], model_name='m2', usage=RequestUsage(input_tokens=5, cost=Decimal('0.01'))
            ),
            ModelResponse(parts=[TextPart('d')], model_name=None, usage=RequestUsage(input_tokens=5)),
        ]
    )
    assert derived_usage.requests == 4 and derived_usage.input_tokens == 20 and derived_usage.cost == Decimal('0.01')
    assert derived_unpriced == ('m1', 'unknown')

    transcript = Transcript(conversation_id='t1')
    await transcript.record_usage('compaction', ())
    await transcript.record_usage('compaction', (_aux_response(input_tokens=10),), conversation_id='other')
    assert transcript.auxiliary_usage == ()
    await transcript.record_usage('compaction', (_aux_response(input_tokens=10, output_tokens=2, model_name='u'),))
    await transcript.record_usage(
        'compaction', (_aux_response(input_tokens=20, output_tokens=3, cost=Decimal('0.002')),)
    )
    assert len(transcript.auxiliary_usage) == 1
    assert transcript.auxiliary_usage[0].usage.requests == 2
    assert transcript.auxiliary_usage[0].usage.cost == Decimal('0.002')
    assert transcript.auxiliary_usage[0].unpriced == ('u',)

    memory = Session(Agent(TestModel()), deps=None)
    updates = 0

    def on_change() -> None:
        nonlocal updates
        updates += 1

    memory.on_usage_changed = on_change
    await memory.record_usage('compaction', ())
    await memory.record_usage('compaction', (_aux_response(input_tokens=5),), conversation_id='elsewhere')
    assert memory.auxiliary_usage == () and updates == 0
    await memory.record_usage('compaction', (_aux_response(input_tokens=15, cost=Decimal('0.001')),))
    assert await memory.refresh_auxiliary_usage() == memory.auxiliary_usage
    assert len(memory.auxiliary_usage) == 1 and updates == 1
    await memory.clear('mem-next')
    assert memory.auxiliary_usage == ()


async def test_persisted_session_auxiliary_usage_isolation_fork_resume_and_clear(tmp_path: Path) -> None:
    """Persisted `Session` isolates other conversation IDs, skips unsaved IDs, resets on fork, restores on resume, and clears reused IDs."""
    conv_store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    session = Session(Agent(TestModel()), deps=None, conversations=conv_store, workspace=tmp_path)
    await session.prompt('first')
    saved_id = session.conversation_id
    other = await conv_store.save(summary=ConversationSummary(workspace=str(tmp_path)), messages=[])
    await session.record_usage(
        'compaction',
        (_aux_response(input_tokens=100, output_tokens=10, cost=Decimal('0.005')),),
        conversation_id=other.id,
    )
    await session.record_usage('compaction', (_aux_response(input_tokens=100),), conversation_id='unsaved-task-id')
    assert session.auxiliary_usage == ()
    assert session.auxiliary_store is not None
    assert len(await session.auxiliary_store.get(other.id)) == 1
    assert await session.auxiliary_store.get('unsaved-task-id') == ()

    await session.record_usage('compaction', (_aux_response(input_tokens=50, output_tokens=5, cost=Decimal('0.002')),))
    assert len(session.auxiliary_usage) == 1 and session.auxiliary_usage[0].usage.cost == Decimal('0.002')

    # Fork starts with empty auxiliary usage while the original keeps its persisted rows.
    await session.fork()
    assert session.auxiliary_usage == ()
    await session.resume(saved_id)
    assert len(session.auxiliary_usage) == 1 and session.auxiliary_usage[0].usage.cost == Decimal('0.002')

    # Deleting via clear(conversation_id) removes any stale rows for a reused ID.
    await session.auxiliary_store.record('reused-id', 'naming', RunUsage(requests=1, input_tokens=9))
    await session.clear('reused-id')
    assert await session.auxiliary_store.get('reused-id') == ()


async def test_record_usage_ignores_stale_write_after_conversation_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switching conversations while `record_usage` awaits SQLite does not leak the old entry into the new conversation."""
    conv_store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    session = Session(Agent(TestModel()), deps=None, conversations=conv_store, workspace=tmp_path)
    await session.prompt('first')
    assert session.auxiliary_store is not None
    orig_record = session.auxiliary_store.record
    entered, release = anyio.Event(), anyio.Event()

    async def slow_record(
        conversation_id: str,
        source: str,
        usage: RunUsage,
        *,
        unpriced: Sequence[str] = (),
        only_if_saved: bool = False,
    ) -> AuxiliaryUsage | None:
        entered.set()
        await release.wait()
        return await orig_record(conversation_id, source, usage, unpriced=unpriced, only_if_saved=only_if_saved)

    monkeypatch.setattr(session.auxiliary_store, 'record', slow_record)
    async with anyio.create_task_group() as group:
        group.start_soon(session.record_usage, 'compaction', (_aux_response(input_tokens=10, cost=Decimal('0.001')),))
        await entered.wait()
        await session.clear()
        release.set()
    assert session.auxiliary_usage == ()


async def test_refresh_auxiliary_usage_ignores_stale_read_after_conversation_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switching conversations while `refresh_auxiliary_usage` awaits SQLite does not leak the old rows into the new conversation."""
    conv_store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    session = Session(Agent(TestModel()), deps=None, conversations=conv_store, workspace=tmp_path)
    await session.prompt('first')
    await session.record_usage('compaction', (_aux_response(input_tokens=50, output_tokens=5, cost=Decimal('0.002')),))
    assert session.auxiliary_store is not None
    orig_get = session.auxiliary_store.get
    entered, release = anyio.Event(), anyio.Event()

    async def slow_get(conversation_id: str) -> tuple[AuxiliaryUsage, ...]:
        entered.set()
        await release.wait()
        return await orig_get(conversation_id)

    monkeypatch.setattr(session.auxiliary_store, 'get', slow_get)
    async with anyio.create_task_group() as group:
        group.start_soon(session.refresh_auxiliary_usage)
        await entered.wait()
        await session.clear()
        release.set()
    assert session.auxiliary_usage == ()


@dataclass(kw_only=True)
class _SurvivingNotePart(
    DataCapabilityPart[str],
    namespace='test_usage_report',
    name='surviving_note',
    tag='surviving_note',
    compaction_survival=CompactionSurvival(keep_latest_by=()),
):
    """Test capability part carrying a `compaction_survival` policy."""


@dataclass(kw_only=True)
class _PlainNotePart(
    DataCapabilityPart[str],
    namespace='test_usage_report',
    name='plain_note',
    tag='plain_note',
):
    """Test capability part without a `compaction_survival` policy."""


def test_starts_turn_excludes_core_bookkeeping_but_keeps_woken_turns() -> None:
    """Core bookkeeping requests do not split a turn, while prompts and woken instruction turns start one.

    Not a VCR test: `starts_turn` and `session_usage` inspect retained `ModelRequest` objects without model calls.
    """
    compaction_only = ModelRequest(parts=[SystemPromptPart('sys'), CompactionPart(content='summary')])
    delta_only = ModelRequest(
        parts=[InstructionDeltaPart(id=InstructionId(CapabilityInstructionSource('cap')), content='restated')]
    )
    surviving_only = ModelRequest(parts=[_SurvivingNotePart(content='restated note', source=OperatorSource())])
    plain_note = _PlainNotePart(content='note', source=OperatorSource())
    compaction_with_prompt = ModelRequest(parts=[CompactionPart(content='summary'), UserPromptPart('continue')])
    system_only = ModelRequest(parts=[SystemPromptPart('sys')])
    woken_shell = ModelRequest(
        parts=[
            ShellJobFinishedPart(
                content=OperatorText('Job exited 0.'),
                source=OperatorSource(),
                job_id='j1',
                launch_tool='shell',
                output_path='/tmp/out.log',
                exit_code=0,
            )
        ]
    )

    assert starts_turn(compaction_only) is False
    assert starts_turn(delta_only) is False
    assert starts_turn(surviving_only) is False
    assert starts_turn(compaction_with_prompt) is True
    assert starts_turn(ModelRequest(parts=[plain_note])) is True
    assert starts_turn(ModelRequest(parts=[SystemPromptPart('sys'), plain_note])) is True
    assert starts_turn(system_only) is True
    assert starts_turn(woken_shell) is True

    # End-to-end `session_usage` counts the woken shell job turn as its own turn.
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('start')]),
        ModelResponse(parts=[TextPart('ok')], model_name='m', usage=RequestUsage(input_tokens=10, output_tokens=5)),
        delta_only,
        ModelResponse(
            parts=[TextPart('continued')], model_name='m', usage=RequestUsage(input_tokens=20, output_tokens=3)
        ),
        woken_shell,
        ModelResponse(
            parts=[TextPart('saw job')], model_name='m', usage=RequestUsage(input_tokens=15, output_tokens=4)
        ),
    ]
    usage = session_usage(messages)
    assert [turn.requests for turn in usage.turns] == [2, 1]
