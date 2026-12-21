"""Sub-agent and parent failure reporting, burst collapse, cooldowns, profile delegation, and relaunch model.

Unit and in-process integration tests using scripted models/exceptions with no real provider requests, so no VCR
cassettes are used.
"""

from __future__ import annotations

import argparse
import io
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from rich.console import Console
from rich.text import Text

from pydantic_ai import Agent, ModelRetry
from pydantic_ai.exceptions import (
    ContentFilterError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelContextWindowExceededError,
    ModelFeatureUnsupportedError,
    ModelNotFoundError,
    ModelOverloadedError,
    ModelQuotaExceededError,
    ModelRateLimitError,
)
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_harness.sub_agents import (
    DelegationFinishedEvent,
    DelegationTask,
    DelegationTaskEvent,
    DelegationTasks,
    SubAgent,
    SubAgents,
    TaskControl,
)
from pydantic_ai_harness.sub_agents._errors import (
    classify_model_error,
    error_summary_line,
    extract_retry_after,
    format_reset_duration,
    format_task_error,
)
from pydantic_ai_pax.builtin_plugins.coder import CoderPlugin, CoderSettings
from pydantic_ai_pax.cli.cli import relaunch_argv
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.accounts import Account
from pydantic_ai_pax.plugins import PluginHost, TaskInfo
from pydantic_ai_pax.runtime.model_cooldowns import ModelCooldowns
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.tasks import Tasks, task_row
from pydantic_ai_pax.ui.menus.model_picker import build_model_picker
from pydantic_ai_pax.ui.menus.task_view import Row, _row_lines  # pyright: ignore[reportPrivateUsage]
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.rendering.history import turn_starts


def _quota_error(model_name: str = 'openai-codex:gpt-5.4') -> ModelQuotaExceededError:
    return ModelQuotaExceededError(
        model_name=model_name,
        message='The usage limit has been reached',
        body={
            'type': 'usage_limit_reached',
            'message': 'The usage limit has been reached',
            'resets_in_seconds': 3 * 86400,
        },
    )


async def test_subagent_quota_and_rate_limit_errors_are_actionable_and_visible_in_check_task(tmp_path: Path) -> None:
    """Failed sub-agents report classified reasons and guidance in output, reports, and `check_task`."""

    def fail_quota(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise _quota_error('openai-codex:gpt-5.4')

    async def fail_quota_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise _quota_error('openai-codex:gpt-5.4')
        yield ''  # pragma: no cover

    def fail_rate_limit(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelRateLimitError(
            model_name='claude-code:claude-sonnet-4-6',
            message='Rate limit exceeded',
            body={'type': 'rate_limit_error', 'message': 'Rate limit exceeded'},
            retry_after=45.0,
        )

    async def fail_rate_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise ModelRateLimitError(
            model_name='claude-code:claude-sonnet-4-6',
            message='Rate limit exceeded',
            body={'type': 'rate_limit_error', 'message': 'Rate limit exceeded'},
            retry_after=45.0,
        )
        yield ''  # pragma: no cover

    owner = DelegationTasks(directory=tmp_path / 'tasks')
    child_quota = SubAgent(
        Agent(FunctionModel(fail_quota, stream_function=fail_quota_stream), name='quota_worker'), description='quota'
    )
    child_rate = SubAgent(
        Agent(FunctionModel(fail_rate_limit, stream_function=fail_rate_stream), name='rate_worker'), description='rate'
    )

    step = 0

    def parent_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(tool_name='delegate_task', args={'agent_name': 'quota_worker', 'task': 'a'}),
                    ToolCallPart(tool_name='delegate_task', args={'agent_name': 'rate_worker', 'task': 'b'}),
                ]
            )
        if step == 2:
            quota_id = next(r.id for r in owner.records.values() if r.agent_name == 'quota_worker')
            return ModelResponse(parts=[ToolCallPart(tool_name='check_task', args={'task_id': quota_id})])
        return ModelResponse(parts=[TextPart('done')])

    parent = Agent(
        FunctionModel(parent_fn),
        capabilities=[
            SubAgents(
                agents=[child_quota, child_rate],
                task_control=TaskControl(),
            )
        ],
    )
    async with owner.opened():
        with owner.bind():
            result = await parent.run('go')

    quota_record = next(r for r in owner.records.values() if r.agent_name == 'quota_worker')
    rate_record = next(r for r in owner.records.values() if r.agent_name == 'rate_worker')

    assert 'usage limit reached' in quota_record.output.lower()
    assert '3 days' in quota_record.output.lower()
    assert 'another available model' in quota_record.output.lower()

    assert 'rate limit' in rate_record.output.lower()
    assert '45s' in rate_record.output.lower()

    tool_returns = [
        str(part.content) for msg in result.all_messages() for part in msg.parts if isinstance(part, ToolReturnPart)
    ]
    check_output = tool_returns[-1]
    assert 'usage limit reached' in check_output.lower()
    assert '3 days' in check_output.lower()


def test_task_row_and_task_view_show_one_line_failure_reason() -> None:
    """Transcript failure row and `/tasks` sidebar show the one-line error reason instead of bare `error`."""
    reason = 'Usage limit reached on openai-codex:gpt-5.4 (resets in 3 days).'
    event = DelegationFinishedEvent(
        agent_name='self',
        outcome='failed',
        output=f'{reason}\nAction: Delegate on another model.',
        truncated=False,
        usage=None,
        duration_ms=5000,
        task_id='abcd1234' + '0' * 24,
    )
    row = task_row(event)
    assert row is not None
    assert 'Usage limit reached on openai-codex:gpt-5.4' in row.plain
    assert '/tasks to inspect' in row.plain

    now = datetime.now(UTC)
    record = DelegationTask(
        id='abcd1234' + '0' * 24,
        agent_name='self',
        prompt='research',
        conversation_id='c1',
        status='finished',
        outcome='failed',
        output=f'{reason}\nAction: Delegate on another model.',
        background=True,
    )
    info = TaskInfo(
        id=record.id,
        parent_id=None,
        agent='general-purpose',
        model='openai-codex:gpt-5.4',
        prompt=record.prompt,
        status='finished',
        outcome='failed',
        started_at=now,
        finished_at=now,
        activity='failed',
        usage=RunUsage(),
        background=True,
        backgroundable=False,
        resumable=False,
    )
    _, detail = _row_lines(Row(depth=0, info=info, task=record), selected=True, frame='⠋', width=80)
    assert 'Usage limit reached' in Text.from_ansi(detail).plain


async def test_consecutive_identical_subagent_failures_collapse_into_one_notice() -> None:
    """Six sub-agents failing consecutively with the same error collapse into one updated transcript notice."""
    surface = PromptSurface(output=io.StringIO(), size=lambda: (120, 30))
    console = Console(file=surface, force_terminal=True, color_system='truecolor', width=120)
    tasks = Tasks(console=console, conversation_id=lambda: 'conv-1')
    reason = 'Usage limit reached on openai-codex:gpt-5.4 (resets in 3 days).'
    for idx in range(6):
        tid = f'{idx:08x}' + '0' * 24
        record = DelegationTask(
            id=tid,
            agent_name='self',
            prompt=f'part {idx}',
            conversation_id='conv-1',
            status='finished',
            outcome='failed',
            output=f'{reason}\nAction: Delegate on another model.',
            background=True,
        )
        event = DelegationFinishedEvent(
            agent_name='self',
            outcome='failed',
            output=record.output,
            truncated=False,
            usage=None,
            duration_ms=5000,
            task_id=tid,
        )
        await tasks.deliver(DelegationTaskEvent(task=record, event=event))

    rows = [Text.from_ansi(r).plain for r in surface.transcript.frame(width=120, height=50).rows if r.strip()]
    failure_rows = [r for r in rows if 'Usage limit reached' in r]
    assert len(failure_rows) == 1
    assert '6 sub-agents failed' in failure_rows[0]


def test_relaunch_argv_preserves_switched_model() -> None:
    """`/update` relaunch passes the session's active `/model`, not the stale launch `--model` flag."""
    args = argparse.Namespace(
        web=False,
        port=None,
        token_file=None,
        minimal=False,
        agent=None,
        model='openai-codex:gpt-5.4',
        request_limit=None,
        database=None,
    )
    argv = relaunch_argv(
        args,
        executable='/usr/bin/pax',
        session_id='sess-1',
        model='claude-code@work:claude-opus-5-5',
    )
    idx = argv.index('--model')
    assert argv[idx + 1] == 'claude-code@work:claude-opus-5-5'


async def test_failed_parent_turn_records_model_visible_failure_notice(tmp_path: Path) -> None:
    """When a parent turn fails, the saved history records why so the model sees it on the next turn."""

    async def fail_turn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise _quota_error('openai-codex:gpt-5.4')
        yield ''  # pragma: no cover

    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    agent = Agent(FunctionModel(stream_function=fail_turn))
    session = Session(agent, deps=None, conversations=store, workspace=tmp_path)
    with pytest.raises(ModelQuotaExceededError):
        await session.prompt('analyze repo')

    assert len(turn_starts(session.messages)) == 1
    rendered = '\n'.join(
        str(getattr(part, 'content', '')) for msg in session.messages if hasattr(msg, 'parts') for part in msg.parts
    )
    assert 'usage limit reached' in rendered.lower()
    assert '3 days' in rendered.lower()


def test_error_classifier_covers_all_provider_error_classes() -> None:
    """Every provider error class produces a distinct summary and actionable guidance; non-model errors stay raw."""
    cases = [
        (
            ModelQuotaExceededError('m', 'quota', body={'error': {'resets_at': 2000}}),
            'quota',
            '17 minutes',
        ),
        (ModelContextWindowExceededError('m', 'too long'), 'context_window', 'context window exceeded'),
        (ModelAuthenticationError('m', '401'), 'auth', 'authentication failed'),
        (ModelNotFoundError('m', '404'), 'not_found', 'model not found'),
        (ContentFilterError('blocked'), 'content_filter', 'content filtered'),
        (ModelOverloadedError('m', '529'), 'unavailable', 'temporarily unavailable'),
        (ModelConnectionError('m', 'reset'), 'timeout', 'lost connection'),
        (ModelFeatureUnsupportedError('m', 'thinking', 'bad'), 'unsupported', 'unsupported feature'),
    ]
    for exc, expected_kind, expected_snippet in cases:
        classified = classify_model_error(exc, model_name='test:model', now=1000.0)
        assert classified is not None
        assert classified.kind == expected_kind
        assert expected_snippet in classified.summary.lower()
        assert classified.action

    assert format_task_error(RuntimeError('plain boom')) == 'RuntimeError: plain boom'
    assert extract_retry_after(RuntimeError('not api')) is None
    assert extract_retry_after(ModelQuotaExceededError('m', 'q', body={'resets_in_seconds': True})) is None
    assert format_reset_duration(3600) == '1 hour'
    assert format_reset_duration(7200) == '2 hours'
    assert format_reset_duration(86400) == '1 day'
    assert format_reset_duration(60) == '1 minute'
    assert error_summary_line('  \n' + 'a' * 150, max_len=20).endswith('…')


async def test_quota_cooldowns_surface_in_model_picker_and_delegate_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Quota-exhausted models show cooldown in `/model` and are rejected with `ModelRetry` until reset."""
    now = [1000.0]
    cooldowns = ModelCooldowns(clock=lambda: now[0])
    store = SettingsStore(tmp_path / 'config.db')
    store.add_model(name='openai-codex:gpt-5.4')
    store.add_model(name='claude-code:claude-opus-5-5')

    cooldowns.record_error(None, _quota_error())
    cooldowns.record_error('m', RuntimeError('not quota'))
    cooldowns.record_error('openai-codex:gpt-5.4', _quota_error('openai-codex:gpt-5.4'))
    cooldowns.record_error('short:model', ModelQuotaExceededError('short:model', 'q', body={'resets_in_seconds': 10}))
    assert cooldowns.remaining('openai-codex:gpt-5.4') == pytest.approx(3 * 86400)
    now[0] += 20.0
    assert cooldowns.active().keys() == {'openai-codex:gpt-5.4'}
    cooldowns.clear(None)
    cooldowns.clear('short:model')

    context = CommandContext(
        settings=Settings(model='claude-code:claude-opus-5-5'),
        store=store,
        apply_setting=lambda _k, _s: None,
        cooldowns=cooldowns,
    )
    menu = build_model_picker(context)
    labels = [item.label for item in menu._items]  # pyright: ignore[reportPrivateUsage]
    assert any('openai-codex:gpt-5.4' in label and 'quota exhausted, resets in 3 days' in label for label in labels)

    # Signed-in named profiles expand offered models in `CoderPlugin.prepare()`.
    def _signed_in_accounts(_store: SettingsStore) -> list[Account]:
        return [Account(provider='claude-code', profile='work', label='work', plugin_login=None, signed_in=True)]

    async def _default_model() -> str:
        return 'claude-code:claude-opus-5-5'

    monkeypatch.setattr('pydantic_ai_pax.builtin_plugins.coder.configured_accounts', _signed_in_accounts)
    tasks = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'c1', cooldowns=cooldowns)
    host: PluginHost[None] = PluginHost(
        name='coder',
        settings={},
        console=Console(file=io.StringIO()),
        settings_database=store.path,
        tasks=lambda: tasks,
        default_model=_default_model,
    )
    plugin = CoderPlugin(host, CoderSettings())
    await plugin.prepare()
    offered = plugin._saved_models  # pyright: ignore[reportPrivateUsage]
    assert 'claude-code@work:claude-opus-5-5' in offered

    with pytest.raises(ModelRetry, match='quota exhausted, resets in 3 days'):
        await plugin._resolve_delegate_model(None, 'openai-codex:gpt-5.4')  # type: ignore[arg-type]

    # Once past reset time, cooldown expires automatically.
    now[0] += 3 * 86400 + 1
    assert cooldowns.remaining('openai-codex:gpt-5.4') is None
    assert cooldowns.active() == {}
