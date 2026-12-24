"""`/reload` applies settings saved since the session last applied them, as a restart would.

Not VCR tests: `/config`, `/set` and `/reload` are commands that make no model request, so there is nothing to record.
"""

import io
import json
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

import anyio
import httpx2
import pytest
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.openai_codex import OpenAICodexProvider
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_pax import app, warm_imports
from pydantic_ai_pax.auth import CodexAuth
from pydantic_ai_pax.cli import cli
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings, load_project_settings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime.process import PaxProcess
from pydantic_ai_pax.runtime.session_notices import PROCESS, NewProcessPart
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime
from pydantic_ai_pax.runtime.write_diffs import SqliteWriteDiffs
from tests.pax.function_models import without_working_directory
from tests.pax.test_app_edges import inputs


def _model(shell: SessionRuntime[None, str]) -> object:
    return shell.session.model, shell.session.model_chosen


def _request_limit(shell: SessionRuntime[None, str]) -> object:
    assert shell.session.usage_limits is not None
    return shell.session.usage_limits.request_limit


def _thinking(shell: SessionRuntime[None, str]) -> object:
    return shell.context.settings.thinking


@dataclass(frozen=True, kw_only=True)
class Case:
    id: str
    commands: list[str]
    read: Callable[[SessionRuntime[None, str]], object]
    expected: object
    flag: str | None = None
    """The `--model` flag Pax was launched with."""
    saved: dict[str, str | bool | int] = field(default_factory=dict[str, str | bool | int])
    """Settings saved outside the session, as `pax config set` from a shell saves them."""
    project: dict[str, bool] = field(default_factory=dict[str, bool])
    """What the project file sets, all of it safe display keys, which apply without approval."""
    request_limit: int | None = None
    """A cap the caller passes in `usage_limits` instead of the settings' `run.request_limit`."""
    usage_limits: bool = True
    """Whether the caller passes `usage_limits` at all, as Pax's CLI does and a library caller need not."""


CASES = [
    Case(
        id='config-set-applies',
        commands=['/config set model openai:gpt-5'],
        read=_model,
        expected=('openai:gpt-5', True),
    ),
    Case(
        id='config-reset-applies',
        commands=['/set model openai:gpt-5', '/config reset model'],
        read=_model,
        expected=('openai-codex:gpt-6-astra', False),
    ),
    Case(
        id='saved-request-limit-applies',
        saved={'run.request_limit': 7},
        commands=[],
        read=_request_limit,
        expected=7,
    ),
    Case(
        id='saved-request-limit-applies-without-usage-limits',
        usage_limits=False,
        saved={'run.request_limit': 7},
        commands=[],
        read=_request_limit,
        expected=7,
    ),
    Case(
        id='caller-request-limit-kept',
        request_limit=5,
        commands=['/config set model openai:gpt-5'],
        read=_request_limit,
        expected=5,
    ),
    Case(
        id='launch-flag-beats-saved',
        flag='anthropic:claude-sonnet-4-5',
        saved={'model': 'openai:gpt-5'},
        commands=[],
        read=_model,
        expected=('anthropic:claude-sonnet-4-5', True),
    ),
    Case(
        id='set-over-launch-flag-kept',
        flag='anthropic:claude-sonnet-4-5',
        commands=['/set model openai:gpt-5'],
        read=_model,
        expected=('openai:gpt-5', True),
    ),
    Case(
        id='project-beats-saved',
        project={'display.thinking': True},
        saved={'display.thinking': False},
        commands=[],
        read=_thinking,
        expected=True,
    ),
    Case(
        id='set-over-project-kept',
        project={'display.thinking': True},
        commands=['/set display.thinking false'],
        read=_thinking,
        expected=False,
    ),
]


@pytest.fixture
def rebuilt(monkeypatch: pytest.MonkeyPatch) -> list[SessionRuntime[None, str]]:
    """The sessions `/reload` rebuilds, built in place of reloading Pax's modules."""
    shells: list[SessionRuntime[None, str]] = []

    def rebuild(build: Callable[[], SessionRuntime[None, str]]) -> SessionRuntime[None, str]:
        shells.append(build())
        return shells[-1]

    monkeypatch.setattr(app, 'reload_pax', rebuild)
    return shells


@pytest.mark.parametrize('case', [pytest.param(case, id=case.id) for case in CASES])
async def test_reload_applies_saved_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rebuilt: list[SessionRuntime[None, str]], case: Case
) -> None:
    inputs(monkeypatch, [*case.commands, '/reload', '/exit'])
    store = SettingsStore(tmp_path / 'config.db')
    store.set('model', 'test')
    project = ProjectSettings(overrides={**case.project})
    settings_for = cli._settings_for(store, model=case.flag, request_limit=None)  # pyright: ignore[reportPrivateUsage]
    settings = settings_for(project)
    for key, value in case.saved.items():
        store.set(key, value)
    await app.chat(
        Agent(TestModel()),
        deps=None,
        usage_limits=UsageLimits(request_limit=case.request_limit or settings.request_limit)
        if case.usage_limits
        else None,
        settings=settings,
        settings_for=settings_for,
        console=Console(file=io.StringIO()),
        store=store,
        builtin_plugins=[],
        project=project,
    )
    [shell] = rebuilt
    assert case.read(shell) == case.expected


async def test_reload_keeps_the_settings_a_caller_supplied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rebuilt: list[SessionRuntime[None, str]]
) -> None:
    """Without `settings_for`, Pax does not know what a restart would start with, so `/reload` keeps the session's."""
    inputs(monkeypatch, ['/reload', '/exit'])
    store = SettingsStore(tmp_path / 'config.db')
    store.set('model', 'openai:gpt-5')
    await app.chat(
        Agent(TestModel()),
        deps=None,
        settings=Settings(model='test'),
        console=Console(file=io.StringIO()),
        store=store,
        builtin_plugins=[],
    )
    [shell] = rebuilt
    assert _model(shell) == ('test', True)


async def test_reload_is_not_told_as_a_new_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rebuilt: list[SessionRuntime[None, str]]
) -> None:
    inputs(monkeypatch, ['one', '/reload', 'two', '/exit'])
    await app.chat(
        Agent(TestModel()),
        deps=None,
        console=Console(file=io.StringIO()),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=[],
    )
    [shell] = rebuilt
    requests = [message for message in shell.session.messages if isinstance(message, ModelRequest)]
    assert [(message.metadata or {})[PROCESS] for message in requests] == [shell.process.id] * 2
    assert not any(isinstance(part, NewProcessPart) for message in requests for part in message.parts)


async def test_reload_checks_project_permissions_against_the_saved_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rebuilt: list[SessionRuntime[None, str]]
) -> None:
    """A project `permissions` applied at launch, no wider than the user's mode then, waits for approval once the saved mode narrows."""
    inputs(monkeypatch, ['/permissions read-only', '/config set run.permissions auto', '/reload', '/exit'])
    (tmp_path / '.clai').mkdir()
    (tmp_path / '.clai' / 'settings.json').write_text('{"permissions": "full"}')
    store = SettingsStore(tmp_path / 'config.db')
    store.set('run.permissions', 'full')
    project = load_project_settings(tmp_path, store=store)
    assert project.overrides == {'run.permissions': 'full'}
    settings_for = cli._settings_for(store, model=None, request_limit=None)  # pyright: ignore[reportPrivateUsage]
    await app.chat(
        Agent(TestModel()),
        deps=None,
        settings=settings_for(project),
        settings_for=settings_for,
        console=Console(file=io.StringIO()),
        store=store,
        builtin_plugins=[],
        project=project,
    )
    [shell] = rebuilt
    # As at a restart: the project's `full` is wider than the saved `auto`, so the saved mode applies.
    assert shell.context.settings.permissions == 'auto'
    assert shell.context.project.pending == {'run.permissions': 'full'}


async def test_exit_stops_import_warming_and_reload_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rebuilt: list[SessionRuntime[None, str]]
) -> None:
    """`/exit` stops warming between modules instead of waiting; `/reload` leaves it to finish."""
    warmings: list[warm_imports.Warming] = []
    start = warm_imports.start

    def recorded(modules: Sequence[str] = ()) -> warm_imports.Warming:
        warmings.append(warming := start(()))
        return warming

    monkeypatch.setattr(warm_imports, 'start', recorded)
    stopped_at_reload: list[bool] = []
    rebuild = app.reload_pax

    def reload(build: Callable[[], SessionRuntime[None, str]]) -> SessionRuntime[None, str]:
        [warming] = warmings
        stopped_at_reload.append(warming.stopped.is_set())
        return rebuild(build)

    monkeypatch.setattr(app, 'reload_pax', reload)
    inputs(monkeypatch, ['/reload', '/exit'])
    await app.chat(
        Agent(TestModel()),
        deps=None,
        settings=Settings(model='test'),
        console=Console(file=io.StringIO()),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=[],
    )
    assert stopped_at_reload == [False]
    [warming] = warmings
    assert warming.stopped.is_set()


async def test_a_failed_run_stops_import_warming(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a VCR test: it checks local import warming after the run raises, with no model request."""
    warmings: list[warm_imports.Warming] = []
    start = warm_imports.start

    def recorded(modules: Sequence[str] = ()) -> warm_imports.Warming:
        warmings.append(warming := start(()))
        return warming

    async def broken(self: SessionRuntime[None, str]) -> str:
        raise RuntimeError('broken run')

    monkeypatch.setattr(warm_imports, 'start', recorded)
    monkeypatch.setattr(SessionRuntime, 'run', broken)
    with pytest.raises(RuntimeError, match='broken run'):
        await app.chat(
            Agent(TestModel()),
            deps=None,
            settings=Settings(model='test'),
            console=Console(file=io.StringIO()),
            store=SettingsStore(tmp_path / 'config.db'),
            builtin_plugins=[],
        )
    [warming] = warmings
    assert warming.stopped.is_set()


_ReloadT = TypeVar('_ReloadT')


async def test_chat_closes_codex_providers_on_reload_and_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`chat` keeps providers across a failed `/reload`, closes old ones on a successful `/reload`, and closes active ones on exit.

    Not a VCR test: tests process-boundary cleanup of local HTTP clients without sending model requests.
    """
    monkeypatch.setattr('pydantic_ai.providers._oauth_provider.create_async_httpx2_client', httpx2.AsyncClient)
    store = SettingsStore(tmp_path / 'config.db')
    providers: list[OpenAICodexProvider] = []
    real_open = PaxProcess.open

    @classmethod
    def capturing_open(cls: type[PaxProcess[None]], *args: object, **kwargs: object) -> PaxProcess[None]:
        process = real_open(*args, **kwargs)  # pyright: ignore[reportArgumentType]
        providers.append(
            CodexAuth(Console(file=io.StringIO()), providers=process.codex_providers).account_provider('openai-codex')
        )
        return process

    monkeypatch.setattr(PaxProcess, 'open', capturing_open)
    attempts = 0
    closed_after_failed_reload: list[bool] = []
    closed_after_good_reload: list[bool] = []

    def reload_once_after_failure(build: Callable[[], _ReloadT]) -> _ReloadT:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError('syntax error in edit')
        closed_after_failed_reload.append(providers[0].client.is_closed())
        return build()

    monkeypatch.setattr(app, 'reload_pax', reload_once_after_failure)
    real_start = app._start_session  # pyright: ignore[reportPrivateUsage]

    async def observe_start(shell: SessionRuntime[object, object], **kwargs: object) -> None:
        if len(providers) == 2:
            closed_after_good_reload.append(providers[0].client.is_closed())
            assert not providers[1].client.is_closed()
        await real_start(shell, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(app, '_start_session', observe_start)
    inputs(monkeypatch, ['/reload', '/reload', '/exit'])
    await app.chat(
        Agent(TestModel()),
        deps=None,
        settings=Settings(model='test', session_namer=False),
        store=store,
        console=Console(file=io.StringIO()),
        builtin_plugins=(),
    )
    assert len(providers) == 2
    assert closed_after_failed_reload == [False], 'a failed reload keeps the existing process providers open'
    assert closed_after_good_reload == [True], 'a successful reload closes the abandoned process providers'
    assert providers[0].client.is_closed() and providers[1].client.is_closed()


async def test_reload_keeps_the_write_diffs_of_earlier_turns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A write after `/reload` keeps the diff the reloaded conversation saved before it, live and in its store.

    Not a VCR test: `FunctionModel` drives the turns, with no provider request to record.
    """
    monkeypatch.chdir(tmp_path)
    for name in ('a.py', 'b.py'):
        (tmp_path / name).write_text('old\n', encoding='utf-8')

    async def turns(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        last = without_working_directory(messages[-1:])[0]
        if any(isinstance(part, ToolReturnPart) for part in last.parts):
            yield 'Done.'
            return
        [prompt] = [part.content for part in last.parts if isinstance(part, UserPromptPart)]
        path = str(prompt).split()[-1]
        args = json.dumps({'path': path, 'content': 'new\n'})
        yield {0: DeltaToolCall(name='write_file', json_args=args, tool_call_id=f'w-{path}')}

    rebuilt: list[SessionRuntime[None, str]] = []
    seeded: list[list[str]] = []

    def rebuild(build: Callable[[], SessionRuntime[None, str]]) -> SessionRuntime[None, str]:
        rebuilt.append(build())
        seeded.append(sorted(rebuilt[-1].session.write_diff_entries()))
        return rebuilt[-1]

    monkeypatch.setattr(app, 'reload_pax', rebuild)
    inputs(monkeypatch, ['write a.py', '/reload', 'write b.py', '/exit'])
    await app.chat(
        Agent(FunctionModel(stream_function=turns), capabilities=[FileSystem(root_dir=tmp_path)]),
        deps=None,
        settings=Settings(model=None, permissions='full'),
        console=Console(file=io.StringIO()),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=[],
    )
    assert seeded == [['w-a.py']], 'the reloaded session shows the earlier diff before any new write'
    [shell] = rebuilt
    assert sorted(shell.session.write_diff_entries()) == ['w-a.py', 'w-b.py']
    store = shell.session.conversations
    assert store is not None
    saved = SqliteWriteDiffs(database=store.database, conversation_id=shell.session.summary.id)
    assert sorted(await anyio.to_thread.run_sync(saved.load)) == ['w-a.py', 'w-b.py']
