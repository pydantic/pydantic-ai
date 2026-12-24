"""Headless output, lifecycle, persistence, and CLI validation."""

import io
import json
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from types import ModuleType
from typing import cast

import anyio
import pytest
from pydantic import BaseModel
from rich.console import Console

from pydantic_ai import Agent, TextOutput
from pydantic_ai.agent import AbstractAgent
from pydantic_ai.messages import ModelMessage, ModelRequest, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.openai_codex import OpenAICodexProvider
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.auth import CodexAuth
from pydantic_ai_pax.cli import agent_import, cli, headless
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import Plugin, SessionStart
from pydantic_ai_pax.plugins.process_plugins import handled_session
from pydantic_ai_pax.runtime.permissions import protected_paths
from pydantic_ai_pax.runtime.process import PaxProcess
from pydantic_ai_pax.runtime.workspace_trust import WorkspaceTrust, undecided_notice
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text


def untrusted_notice(store: SettingsStore) -> str:
    """What a headless run in the current directory prints on stderr while you never decided whether to trust it."""
    notice = undecided_notice(WorkspaceTrust.saved(store, Path.cwd()))
    assert notice is not None
    return notice + '\n'


@pytest.mark.parametrize('supplied', [False, True])
async def test_delegation_defaults_are_scoped_to_stock_agents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, supplied: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    model = TestModel(call_tools=[], custom_output_text='done')
    monkeypatch.setattr(headless, 'create_agent', lambda: create_stock_agent(model))
    assert (
        await headless.run_headless(
            text='go',
            settings=Settings(model=None),
            store=SettingsStore(tmp_path / 'config.db'),
            project=ProjectSettings(),
            agent=Agent(model, deps_type=type(None)) if supplied else None,
        )
        == 0
    )
    assert model.last_model_request_parameters is not None
    names = {tool.name for tool in model.last_model_request_parameters.function_tools}
    if supplied:
        assert not names
    else:
        assert {'read_file', 'delegate_task'} <= names


async def test_answer_resume_and_no_ask_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    model = TestModel(call_tools=[], custom_output_text='[literal] ' + 'long ' * 100)
    agent = create_stock_agent(model)
    monkeypatch.setattr(headless, 'create_agent', lambda: agent)
    store = SettingsStore(tmp_path / 'config.db')
    # Even a user override must not activate in headless mode.
    store.save_plugin(PluginSettings(id='ask_user', factory='missing_module:fail'))
    assert (
        await headless.run_headless(
            text='/literal prompt', settings=Settings(model=None), store=store, project=ProjectSettings()
        )
        == 0
    )
    saved = SqliteSessionStore(database=tmp_path / 'sessions.db')
    entries = await saved.listing()
    assert len(entries) == 1
    first = await saved.get(conversation_id=entries[0].id)
    assert first.summary.outcome == 'completed'
    assert (
        await headless.run_headless(
            text='follow up',
            settings=Settings(model=None),
            store=store,
            project=ProjectSettings(),
            resume=entries[0].id,
        )
        == 0
    )
    second = await saved.get(conversation_id=entries[0].id)
    assert len(second.messages) > len(first.messages)
    assert model.last_model_request_parameters is not None
    assert 'ask_user_question' not in [tool.name for tool in model.last_model_request_parameters.function_tools]
    assert store.plugins()[0].enabled
    captured = capsys.readouterr()
    assert model.custom_output_text is not None
    assert captured.out == (model.custom_output_text + '\n') * 2
    assert captured.err == untrusted_notice(store) * 2


@pytest.mark.parametrize(
    ('mode', 'error'),
    [
        ('cancel', 'declined'),
        ('raise', "Plugin 'guard': RuntimeError: guard failed"),
        ('screen', "Plugin 'guard': RuntimeError: User interaction is unavailable in headless mode"),
        ('load', "Plugin 'guard': RuntimeError: load failed"),
        ('model', 'Unknown model: unknown:missing'),
    ],
)
async def test_failure_is_nonzero_and_silent_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], mode: str, error: str
) -> None:
    plugin = tmp_path / 'guard.py'
    plugin.write_text(
        'from pydantic_ai_pax.plugins import Plugin\n'
        'class Guard(Plugin):\n'
        + (
            '    def __init__(self, host, settings):\n        raise RuntimeError("load failed")\n'
            if mode == 'load'
            else '    async def on_turn_start(self, event):\n'
            + {
                'cancel': '        event.cancel("declined")\n',
                'raise': '        raise RuntimeError("guard failed")\n',
                'screen': '        async with self.host.full_screen():\n            pass\n',
                'model': '        pass\n',
            }[mode]
        )
    )
    store = SettingsStore(tmp_path / 'config.db')
    monkeypatch.setattr(headless, 'STOCK_PLUGINS', (PluginSettings(id='guard', factory='guard', path=str(plugin)),))
    assert (
        await headless.run_headless(
            text='hello',
            settings=Settings(model='unknown:missing' if mode == 'model' else 'test'),
            store=store,
            project=ProjectSettings(),
        )
        == 1
    )
    captured = capsys.readouterr()
    assert captured.out == ''
    assert captured.err == f'{untrusted_notice(store)}{error}\n'


async def test_missing_model(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='Choose a model'):
        await headless.run_headless(
            text='hello',
            settings=Settings(model=None),
            store=SettingsStore(tmp_path / 'config.db'),
            project=ProjectSettings(),
        )


@pytest.mark.parametrize(
    'args',
    [
        ['-p'],
        ['-'],
        ['-p', ''],
        ['-p', 'x', '--resume'],
        ['-p', 'x', 'config'],
        ['-p', 'x', 'more'],
        ['x', '-p', 'more'],
        ['-p', 'x', '--', 'more'],
        ['x', '-p', '--', 'more'],
        ['--output-format', 'json'],
        ['--output-format', 'yaml', '-p', 'x'],
    ],
)
def test_cli_invalid_prompt(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> None:
    monkeypatch.setattr('sys.stdin', io.StringIO(' \n'))
    monkeypatch.setattr('sys.argv', ['pax', *args])
    with pytest.raises(SystemExit) as error:
        cli.run()
    assert error.value.code == 2


def test_cli_keeps_a_symlinked_database_folder_as_typed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The store opens the resolved database, and `protected_paths` still spells the folder as typed."""
    (tmp_path / 'real').mkdir()
    (tmp_path / 'link').symlink_to(tmp_path / 'real', target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('sys.argv', ['pax', '--database', 'link/config.db', '-p', 'hello'])
    seen: list[SettingsStore] = []

    async def run_headless(*, store: SettingsStore, **_: object) -> int:
        seen.append(store)
        return 0

    monkeypatch.setattr(headless, 'run_headless', run_headless)
    with pytest.raises(SystemExit):
        cli.run()
    [store] = seen
    assert store.path == tmp_path / 'real' / 'config.db'
    assert tmp_path / 'link' / 'config.db' in store.typed_paths
    assert f'{tmp_path}/link/sessions.db*' in protected_paths(store)


@pytest.mark.parametrize(
    ('handed', 'also_typed'),
    [(None, []), ('other/config.db', []), ('real/config.db', ['real/config.db']), ('not-a-json-list', [])],
)
def test_cli_normalizes_the_typed_database_path_and_ignores_a_stray_handover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, handed: str | None, also_typed: list[str]
) -> None:
    """A `..` in `--database` is dropped; a handed-over path joins the typed one only when it names the opened database.

    A handover that is not a JSON list of paths adds none.
    """
    (tmp_path / 'real').mkdir()
    (tmp_path / 'link').symlink_to(tmp_path / 'real', target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('sys.argv', ['pax', '--database', 'real/../link/config.db', '-p', 'hello'])
    monkeypatch.setenv('PAX_RELAUNCH_DATABASE_AS_TYPED', '')
    monkeypatch.delenv('PAX_RELAUNCH_DATABASE_AS_TYPED')
    if handed is not None:
        handover = '{' if handed == 'not-a-json-list' else json.dumps([str(tmp_path / handed)])
        monkeypatch.setenv('PAX_RELAUNCH_DATABASE_AS_TYPED', handover)
    seen: list[SettingsStore] = []

    async def run_headless(*, store: SettingsStore, **_: object) -> int:
        seen.append(store)
        return 0

    monkeypatch.setattr(headless, 'run_headless', run_headless)
    with pytest.raises(SystemExit):
        cli.run()
    [store] = seen
    assert store.typed_paths == (tmp_path / 'link' / 'config.db', *(tmp_path / name for name in also_typed))


@pytest.mark.parametrize('interrupt', [False, True])
def test_cli_alias_and_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt: bool) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.set('model', 'test')
    monkeypatch.setenv('CLAI_MODEL', 'env:model')
    monkeypatch.setattr('sys.argv', ['pax', '--database', str(store.path), '-m', 'explicit:model', '-p', 'hello'])

    async def run_headless(
        *,
        text: str,
        settings: Settings,
        store: SettingsStore,
        project: ProjectSettings,
        resume: str | None,
        resume_from: str | None,
        agent: object,
        **_: object,
    ) -> int:
        assert agent is None
        assert text == 'hello'
        assert settings.model == 'explicit:model'
        if interrupt:
            raise KeyboardInterrupt
        return 0

    monkeypatch.setattr(headless, 'run_headless', run_headless)
    with pytest.raises(SystemExit) as error:
        cli.run()
    assert error.value.code == (130 if interrupt else 0)
    assert store.load().model == 'test'


async def test_plugins_load_in_registration_order_and_the_run_sees_its_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shipped plugins load in declaration order and the agent run sees its session.

    Offline: it checks local plugin loading and session binding, with no provider request to record.
    """
    log: list[object] = []
    for name in ('zeta', 'alpha'):
        module = ModuleType(f'order_probe_{name}')

        class Probe(Plugin):
            async def on_session_start(self, event: SessionStart, name: str = name) -> None:
                log.append(name)

        Probe.__module__ = module.__name__
        module.__dict__['Probe'] = Probe
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(
        headless,
        'STOCK_PLUGINS',
        tuple(PluginSettings(id=name, factory=f'order_probe_{name}') for name in ('zeta', 'alpha')),
    )

    async def request(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        log.append(handled_session() is not None)
        yield 'done'

    monkeypatch.setattr(headless, 'create_agent', lambda: create_stock_agent(FunctionModel(stream_function=request)))
    assert (
        await headless.run_headless(
            text='hello',
            settings=Settings(model=None),
            store=SettingsStore(tmp_path / 'config.db'),
            project=ProjectSettings(),
        )
        == 0
    )
    assert log == ['zeta', 'alpha', True]


async def test_cancel_saves_history_and_closes_plugins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    started = anyio.Event()

    async def request(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        started.set()
        await anyio.sleep_forever()
        yield 'unreachable'  # pragma: no cover

    model = FunctionModel(stream_function=request)
    agent = Agent(model)
    monkeypatch.setattr(headless, 'create_agent', lambda: agent)
    log = tmp_path / 'lifecycle'
    plugin = tmp_path / 'lifecycle_probe.py'
    plugin.write_text(
        'from pathlib import Path\n'
        'from pydantic_ai_pax.plugins import Plugin\n'
        'def record(text, *, after=False):\n'
        f'    log = Path({str(log)!r})\n'
        "    log.write_text((log.read_text() + ':' if after else '') + text)\n"
        'class Lifecycle(Plugin):\n'
        '    async def on_turn_end(self, event):\n'
        '        record(event.outcome)\n'
        '    async def on_session_end(self, event):\n'
        '        record(event.reason, after=True)\n'
    )
    monkeypatch.setattr(
        headless, 'STOCK_PLUGINS', (PluginSettings(id='lifecycle', factory='lifecycle_probe', path=str(plugin)),)
    )

    async def run() -> None:
        await headless.run_headless(
            text='retain me',
            settings=Settings(model='test'),
            store=SettingsStore(tmp_path / 'config.db'),
            project=ProjectSettings(),
        )

    with agent.override(model=model):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(run)
            with anyio.fail_after(10):
                await started.wait()
            tasks.cancel_scope.cancel()
    assert log.read_text() == 'cancelled:error'
    saved = SqliteSessionStore(database=tmp_path / 'sessions.db')
    entries = await saved.listing()
    assert entries[0].outcome == 'cancelled'
    assert capsys.readouterr().out == ''


class City(BaseModel):
    name: str
    population: int


async def _echo(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    """Answer with the prompt the CLI sent, so a test sees how it was put together."""
    [part] = [part for message in messages if isinstance(message, ModelRequest) for part in message.parts]
    assert isinstance(part, UserPromptPart) and isinstance(part.content, str)
    yield f'echo: {part.content}'


async def _fail(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    raise RuntimeError('model is down')
    # Makes this an async generator.
    yield  # pragma: no cover


class Opaque:
    """An output that JSON can't serialize, so it prints as its `str()`."""

    def __str__(self) -> str:
        return 'opaque'


def _opaque(text: str) -> object:
    """Annotated `object`, since an output function's return type needs a schema and `Opaque` has none."""
    return Opaque()


_AGENTS: dict[str, Agent[None, object]] = {
    'echo': Agent(FunctionModel(stream_function=_echo)),
    'city': Agent(TestModel(), output_type=City),
    'opaque': Agent(FunctionModel(stream_function=_echo), output_type=TextOutput(_opaque)),
    'fail': Agent(FunctionModel(stream_function=_fail)),
}


def _import_agent(name: str) -> agent_import.ImportedAgent:
    return agent_import.ImportedAgent(agent=cast('AbstractAgent[object, object]', _AGENTS[name]))


def run_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *args: str
) -> tuple[int | str | None, str, str]:
    """Run `pax --database ... ARGS` in-process with `-a NAME` naming one of `_AGENTS`; the exit code, stdout, and stderr."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(agent_import, 'import_agent', _import_agent)
    monkeypatch.setattr('sys.argv', ['pax', '--database', str(tmp_path / 'config.db'), *args])
    with pytest.raises(SystemExit) as exited:
        cli.run()
    captured = capsys.readouterr()
    return exited.value.code, captured.out, captured.err


@pytest.mark.parametrize(
    'args',
    [
        ['-a', 'echo', 'what is up'],
        ['-a', 'echo', 'what', 'is', 'up'],
        ['what', 'is', '-a', 'echo', 'up'],
        ['-a', 'echo', '-p', 'what is up'],
        ['-a', 'echo', '--', 'what', 'is', 'up'],
        ['-a', 'echo', 'what', '--', 'is', 'up'],
    ],
)
def test_cli_positional_prompt_runs_like_p(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], args: list[str]
) -> None:
    assert run_cli(tmp_path, monkeypatch, capsys, *args)[:2] == (0, 'echo: what is up\n')


@pytest.mark.parametrize(
    ('args', 'answer'),
    [
        (['-a', 'echo', '--', 'explain', '--version'], 'echo: explain --version\n'),
        (['-a', 'echo', '--', 'review', '--agent=other:agent', '-p', 'x'], 'echo: review --agent=other:agent -p x\n'),
        (['-a', 'echo', '--', '-'], 'echo: -\n'),
        (['-a', 'echo', '-p', '--', '-v', 'flags'], 'echo: -v flags\n'),
    ],
)
def test_cli_words_after_double_dash_are_prompt_text_not_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], args: list[str], answer: str
) -> None:
    """After `--`, words that look like options stay in the prompt, so prompt text can't pick another agent.

    A lone `-` after `--` is prompt text too, not a request to read stdin.
    """
    monkeypatch.setattr('sys.stdin', _Terminal())
    assert run_cli(tmp_path, monkeypatch, capsys, *args)[:2] == (0, answer)


def test_cli_subcommand_is_not_a_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The assertion is that it never runs.
    async def run_headless(**_: object) -> int:  # pragma: no cover
        raise AssertionError('`pax config` ran a prompt')

    monkeypatch.setattr(headless, 'run_headless', run_headless)
    monkeypatch.setattr('sys.argv', ['pax', '--database', str(tmp_path / 'config.db'), 'config', 'get', 'model'])
    cli.run()
    assert capsys.readouterr().out == f'"{Settings().model}"\n'


@pytest.mark.parametrize('first', ['plugin', 'session', 'confg', 'updates'])
def test_cli_near_miss_of_a_subcommand_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], first: str
) -> None:
    code, out, err = run_cli(tmp_path, monkeypatch, capsys, '-a', 'echo', first, 'list')
    assert (code, out) == (2, '')
    assert 'did you mean' in err and 'use -p or put it after --' in err


def test_cli_update_followed_by_words_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run_cli(tmp_path, monkeypatch, capsys, '-a', 'echo', 'update', 'the', 'docs')
    assert (code, out) == (2, '')
    assert ' update` takes no prompt; to send it as a prompt, use -p or put it after --' in err


@pytest.mark.parametrize(
    ('args', 'answer'),
    [
        (['Update', 'the', 'docs'], 'Update the docs'),
        (['configure', 'ruff'], 'configure ruff'),
        (['-p', 'plugin list'], 'plugin list'),
        (['--', 'plugin', 'list'], 'plugin list'),
        (['-p', 'update the docs'], 'update the docs'),
        (['--', 'update', 'the', 'docs'], 'update the docs'),
    ],
)
def test_cli_prompt_that_is_not_a_near_miss_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], args: list[str], answer: str
) -> None:
    monkeypatch.setattr('sys.stdin', _Terminal())
    assert run_cli(tmp_path, monkeypatch, capsys, '-a', 'echo', *args)[:2] == (0, f'echo: {answer}\n')


@pytest.mark.parametrize('args', [['-'], ['-p'], ['-p', '-']])
def test_cli_prompt_from_stdin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], args: list[str]
) -> None:
    monkeypatch.setattr('sys.stdin', io.StringIO('from stdin'))
    assert run_cli(tmp_path, monkeypatch, capsys, '-a', 'echo', *args)[:2] == (0, 'echo: from stdin\n')


class _Terminal(io.StringIO):
    """Stdin attached to a terminal, which a test fails on if it is read."""

    def isatty(self) -> bool:
        return True

    def read(self, size: int | None = -1) -> str:  # pragma: no cover
        raise AssertionError('read the prompt from a terminal')


@pytest.mark.parametrize('args', [['-'], ['-p']])
def test_cli_prompt_from_terminal_stdin_fails_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], args: list[str]
) -> None:
    """With nothing piped in, waiting on stdin would look like a hang."""
    monkeypatch.setattr('sys.stdin', _Terminal())
    code, out, err = run_cli(tmp_path, monkeypatch, capsys, '-a', 'echo', *args)
    assert (code, out) == (2, '')
    assert err.endswith('reads the prompt from stdin; pipe it in or give TEXT\n')


@pytest.mark.parametrize(
    ('args', 'stdin'),
    [(['-p', ' '], ''), ([' '], ''), (['--', ' '], ''), (['-p'], ''), (['-'], ' \n')],
)
def test_cli_empty_prompt_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], args: list[str], stdin: str
) -> None:
    """A blank prompt from `-p`, the positional words, or stdin fails without naming an option the user didn't type."""
    monkeypatch.setattr('sys.stdin', io.StringIO(stdin))
    code, out, err = run_cli(tmp_path, monkeypatch, capsys, '-a', 'echo', *args)
    assert (code, out) == (2, '')
    assert err.endswith('the prompt is empty; give text with -p, after the options, or on stdin\n')


@pytest.mark.parametrize(
    ('args', 'expected'),
    [
        (['-a', 'city', '-p', 'go'], {'name': 'a', 'population': 0}),
        (['-a', 'city', '--output-format', 'text', 'go'], {'name': 'a', 'population': 0}),
        (['-a', 'city', '--output-format', 'json', 'go'], {'output': {'name': 'a', 'population': 0}}),
        (['-a', 'echo', '--output-format', 'json', 'go'], {'output': 'echo: go'}),
        (['-a', 'opaque', 'go'], 'opaque'),
        (['-a', 'opaque', '--output-format', 'json', 'go'], {'output': 'opaque'}),
    ],
)
def test_cli_prints_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
    expected: object,
) -> None:
    code, out, err = run_cli(tmp_path, monkeypatch, capsys, *args)
    assert code == 0, err
    assert out.endswith('\n') and json.loads(out) == expected


def test_cli_failure_goes_to_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run_cli(tmp_path, monkeypatch, capsys, '-a', 'fail', '--output-format', 'json', 'go')
    assert (code, out) == (1, '')
    assert err.endswith('model is down\n')


def test_pax_model_env_prefers_pax_and_falls_back_to_clai(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`PAX_MODEL` wins over `CLAI_MODEL`, and `CLAI_MODEL` still works when `PAX_MODEL` is unset."""
    store = SettingsStore(tmp_path / 'config.db')
    seen: list[str | None] = []

    async def fake_run_headless(*, settings: Settings, **_: object) -> int:
        seen.append(settings.model)
        return 0

    monkeypatch.setattr('pydantic_ai_pax.cli.headless.run_headless', fake_run_headless)
    monkeypatch.setattr('sys.argv', ['pax', '--database', str(store.path), '-p', 'hi'])

    monkeypatch.delenv('PAX_MODEL', raising=False)
    monkeypatch.setenv('CLAI_MODEL', 'legacy:model')
    with pytest.raises(SystemExit) as first:
        cli.run()
    assert first.value.code == 0

    monkeypatch.setenv('PAX_MODEL', 'pax:model')
    with pytest.raises(SystemExit) as second:
        cli.run()
    assert second.value.code == 0

    assert seen == ['legacy:model', 'pax:model']


async def test_run_headless_closes_process_codex_providers_on_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`run_headless` closes its process's cached Codex providers on shutdown.

    Not a VCR test: tests process-exit cleanup of local HTTP clients without sending model requests.
    """
    store = SettingsStore(tmp_path / 'config.db')
    captured: list[OpenAICodexProvider] = []
    real_open = PaxProcess.open

    @classmethod
    def capturing_open(cls: type[PaxProcess[None]], *args: object, **kwargs: object) -> PaxProcess[None]:
        process = real_open(*args, **kwargs)  # pyright: ignore[reportArgumentType]
        captured.append(
            CodexAuth(Console(file=io.StringIO()), providers=process.codex_providers).account_provider('openai-codex')
        )
        return process

    monkeypatch.setattr(PaxProcess, 'open', capturing_open)
    code = await headless.run_headless(
        text='hi',
        settings=Settings(model='test'),
        store=store,
        project=ProjectSettings(),
        agent=Agent(TestModel()),
    )
    assert code == 0
    assert len(captured) == 1 and captured[0].client.is_closed()


@pytest.mark.parametrize('tty', [False, True])
async def test_headless_sanitizes_stdout_only_on_tty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tty: bool
) -> None:
    payload = (
        '10\u202fkm\xa0👨\u200d👩 \x9b \x1b]52;c;cHJvYmU=\x1b\\ \x1b]0;title\x07 \x1b[31mred\x1b[0m \x07 \x1b\n\tkept'
    )
    model = TestModel(call_tools=[], custom_output_text=payload)
    monkeypatch.setattr(sys.stdout, 'isatty', lambda: tty)
    code = await headless.run_headless(
        text='go',
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'config.db'),
        project=ProjectSettings(),
        agent=Agent(model, deps_type=type(None)),
    )
    assert code == 0
    captured = capsys.readouterr()
    if tty:
        assert '\x1b' not in captured.out
        assert '\x07' not in captured.out
        assert captured.out == '10\u202fkm\xa0👨\u200d👩 ' + terminal_text(payload.split(' ', 1)[1]) + '\n'
    else:
        assert captured.out == payload + '\n'


@pytest.mark.parametrize('tty', [False, True])
async def test_headless_sanitizes_stderr_error_only_on_tty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tty: bool
) -> None:
    payload = 'boom \x1b]52;c;a\x1b\\ \x1b[31m \x07 \x1b'

    async def fail(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise RuntimeError(payload)
        yield  # pragma: no cover

    monkeypatch.setattr(sys.stderr, 'isatty', lambda: tty)
    code = await headless.run_headless(
        text='go',
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'config.db'),
        project=ProjectSettings(),
        agent=Agent(FunctionModel(stream_function=fail), deps_type=type(None)),
    )
    assert code == 1
    captured = capsys.readouterr()
    assert captured.out == ''
    if tty:
        assert '\x1b' not in captured.err
        assert '\x07' not in captured.err
        assert terminal_text(payload) in captured.err
    else:
        assert '\x1b]52;c;a\x1b\\' in captured.err
        assert '\x1b[31m' in captured.err


@pytest.mark.parametrize('tty', [False, True])
async def test_headless_json_preserves_unicode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tty: bool
) -> None:
    payload = '10\u202fkm\xa0👨\u200d👩 \x9b'
    monkeypatch.setattr(sys.stdout, 'isatty', lambda: tty)
    code = await headless.run_headless(
        text='go',
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'config.db'),
        project=ProjectSettings(),
        agent=Agent(TestModel(call_tools=[], custom_output_text=payload), deps_type=type(None)),
        output_format='json',
    )
    assert code == 0
    out = capsys.readouterr().out
    if tty:
        assert '\x9b' not in out
    else:
        assert '\x9b' in out
    assert json.loads(out) == {'output': payload}
