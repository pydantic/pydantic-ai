"""`pax --agent`: resolution, deps, spec files, CLI wiring, and the session-only plugin switch-off."""

import gc
import importlib
import inspect
import io
import sys
import warnings
from pathlib import Path
from types import ModuleType

import pytest
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.agent import AbstractAgent
from pydantic_ai.models.test import TestModel
from pydantic_ai_pax import chat
from pydantic_ai_pax.app import DEFAULT_PLUGINS
from pydantic_ai_pax.cli import cli, headless
from pydantic_ai_pax.cli.agent_import import import_agent
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime import session_runtime
from pydantic_ai_pax.runtime.session_runtime import create_shell
from tests.pax.cli_runner import CliRunner

_MODULE = 'clai_agent_flag_fixture'


@pytest.fixture
def fixture_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An importable module in the launch directory, removed from `sys.modules` afterwards."""
    (tmp_path / f'{_MODULE}.py').write_text(
        'from dataclasses import dataclass\n'
        'from typing import Any, Callable, Optional\n'
        'from pydantic import BaseModel\n'
        'from pydantic_ai import Agent, RunContext\n'
        'from pydantic_ai.models.test import TestModel\n'
        'agent = Agent(TestModel())\n'
        'modelless = Agent(None)\n'
        'number = 42\n'
        'nothing = None\n'
        '@dataclass\n'
        'class Deps:\n'
        '    api_key: str\n'
        'deps_agent = Agent(TestModel(), deps_type=Deps)\n'
        '@deps_agent.tool\n'
        'def read_key(ctx: RunContext[Deps]) -> str:\n'
        "    return f'key is {ctx.deps.api_key}'\n"
        'def with_deps():\n'
        "    return deps_agent, Deps(api_key='secret')\n"
        'optional_deps_agent = Agent(TestModel(), deps_type=Deps | None)\n'
        'none_deps_agent = Agent(TestModel(), deps_type=None)\n'
        'object_deps_agent = Agent(TestModel(), deps_type=object)\n'
        'any_deps_agent = Agent(TestModel(), deps_type=Any)\n'
        'listed_deps_agent = Agent(TestModel(), deps_type=list[Deps])\n'
        'callback_deps_agent = Agent(TestModel(), deps_type=Callable[[str], None])\n'
        'either_deps_agent = Agent(TestModel(), deps_type=int | str)\n'
        'typing_optional_deps_agent = Agent(TestModel(), deps_type=Optional[Deps])\n'
        'def deps_agent_without_deps():\n'
        '    return deps_agent, None\n'
        'def deps_agent_alone():\n'
        '    return deps_agent\n'
        'def make_agent():\n'
        "    return Agent(TestModel(custom_output_text='built by factory'))\n"
        'def make_number():\n'
        '    return 42\n'
        'def make_number_pair():\n'
        '    return 42, None\n'
        'def make_triple():\n'
        '    return agent, None, None\n'
        'def make_without_key():\n'
        "    return {}['API_KEY']\n"
        'def make_with_name(name):\n'
        '    return agent\n'
        'async def make_async():\n'
        '    return agent\n'
        'tool_agent = Agent(TestModel())\n'
        '@tool_agent.tool_plain\n'
        'def shout(word: str) -> str:\n'
        "    return f'tool says {word.upper()}'\n"
        'class Answer(BaseModel):\n'
        '    city: str\n'
        "structured_agent = Agent(TestModel(custom_output_args={'city': 'Utrecht'}), output_type=Answer)\n"
    )
    (tmp_path / 'clai_agent_flag_broken.py').write_text('import clai_agent_flag_missing_dependency\n')
    (tmp_path / 'empty.yml').write_text('', encoding='utf-8')
    (tmp_path / 'needs_deps.yml').write_text(
        'model: test\ndeps_schema:\n  type: object\n  properties:\n    user_name:\n      type: string\n'
        '  required: [user_name]\n',
        encoding='utf-8',
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'path', [path for path in sys.path if path != str(tmp_path)])
    for name in (_MODULE, 'clai_agent_flag_broken'):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return tmp_path


def test_import_agent_resolves_instance_from_launch_directory(fixture_module: Path) -> None:
    imported = import_agent(f'{_MODULE}:agent')
    assert isinstance(imported.agent, Agent)
    assert imported.deps is None
    assert imported.spec_model is None
    assert sys.path[-1] == str(fixture_module)
    # A second resolution does not add the launch directory again.
    assert import_agent(f'{_MODULE}:agent').agent is imported.agent
    assert sys.path.count(str(fixture_module)) == 1


def test_import_agent_leaves_sys_path_alone_for_an_importable_module(
    fixture_module: Path, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A launch directory module must not replace a package the agent imports after resolution."""
    installed = tmp_path_factory.mktemp('installed')
    (installed / 'clai_agent_flag_installed.py').write_text(
        'from pydantic_ai import Agent\nfrom pydantic_ai.models.test import TestModel\nagent = Agent(TestModel())\n'
    )
    monkeypatch.setattr(sys, 'path', [str(installed), *sys.path])
    monkeypatch.delitem(sys.modules, 'clai_agent_flag_installed', raising=False)

    assert isinstance(import_agent('clai_agent_flag_installed:agent').agent, Agent)
    assert str(fixture_module) not in sys.path


def package_modules_at_import(monkeypatch: pytest.MonkeyPatch, module_name: str) -> list[list[str]]:
    """Record, at each `importlib.import_module` call, which modules of `module_name`'s top-level package are loaded."""
    top_level = module_name.partition('.')[0]
    recorded: list[list[str]] = []
    import_module = importlib.import_module

    def record_and_import(name: str, package: str | None = None) -> ModuleType:
        recorded.append(sorted(loaded for loaded in sys.modules if loaded.partition('.')[0] == top_level))
        return import_module(name, package)

    monkeypatch.setattr(importlib, 'import_module', record_and_import)
    return recorded


@pytest.mark.parametrize('installed_package', [True, False], ids=['regular-package', 'namespace-directory'])
def test_import_agent_reports_a_launch_directory_target_named_like_an_installed_package_as_missing(
    fixture_module: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
    installed_package: bool,
) -> None:
    """Only the top-level name is looked up, and without importing it, so the installed package hides the target."""
    installed = tmp_path_factory.mktemp('installed')
    (installed / 'clai_agent_flag_installed_package').mkdir()
    if installed_package:
        (installed / 'clai_agent_flag_installed_package' / '__init__.py').write_text('')
    (fixture_module / 'clai_agent_flag_installed_package').mkdir()
    (fixture_module / 'clai_agent_flag_installed_package' / '__init__.py').write_text('')
    (fixture_module / 'clai_agent_flag_installed_package' / 'agents.py').write_text(
        'from pydantic_ai import Agent\nfrom pydantic_ai.models.test import TestModel\nagent = Agent(TestModel())\n'
    )
    monkeypatch.setattr(sys, 'path', [str(installed), *sys.path])
    for name in ('clai_agent_flag_installed_package', 'clai_agent_flag_installed_package.agents'):
        monkeypatch.delitem(sys.modules, name, raising=False)
    loaded_before_import = package_modules_at_import(monkeypatch, 'clai_agent_flag_installed_package.agents')

    with pytest.raises(ImportError, match=r"module 'clai_agent_flag_installed_package\.agents' not found"):
        import_agent('clai_agent_flag_installed_package.agents:agent')
    assert loaded_before_import == [[]]
    assert str(fixture_module) not in sys.path


@pytest.mark.parametrize(
    ('path', 'error', 'message'),
    [
        ('no_colon', ValueError, 'expects MODULE:ATTR'),
        (f'{_MODULE}:', ValueError, 'expects MODULE:ATTR'),
        ('clai_agent_flag_absent.sub:agent', ImportError, "module 'clai_agent_flag_absent.sub' not found"),
        (f'{_MODULE}:missing', AttributeError, "has no attribute 'missing'"),
        (f'{_MODULE}:Agent', TypeError, "'Agent' is a class"),
        (f'{_MODULE}:number', TypeError, 'got int'),
        (f'{_MODULE}:nothing', TypeError, 'got NoneType'),
        (
            f'{_MODULE}:make_number',
            TypeError,
            r"expected 'make_number' to return an Agent or an \(agent, deps\) tuple, got int",
        ),
        (f'{_MODULE}:make_triple', TypeError, 'got tuple'),
        (
            f'{_MODULE}:make_number_pair',
            TypeError,
            r"expected 'make_number_pair' to return an Agent or an \(agent, deps\) tuple, got tuple",
        ),
        (
            f'{_MODULE}:make_without_key',
            ValueError,
            rf'^--agent {_MODULE}:make_without_key: make_without_key\(\) raised KeyError$',
        ),
        (
            f'{_MODULE}:make_with_name',
            TypeError,
            r"make_with_name\(\) must take no arguments \(missing a required argument: 'name'\)",
        ),
        (f'{_MODULE}:make_async', TypeError, "'make_async' is async; the factory must be a synchronous function"),
        (f'{_MODULE}:deps_agent', TypeError, 'the agent needs deps of type Deps'),
        (f'{_MODULE}:deps_agent_alone', TypeError, 'the agent needs deps of type Deps'),
        (
            f'{_MODULE}:deps_agent_without_deps',
            TypeError,
            r'deps_agent_without_deps\(\) returned deps=None, but the agent needs deps of type Deps$',
        ),
        (f'{_MODULE}:listed_deps_agent', TypeError, r'the agent needs deps of type list\[.*Deps\]'),
        (f'{_MODULE}:callback_deps_agent', TypeError, r'the agent needs deps of type typing.Callable'),
        (f'{_MODULE}:either_deps_agent', TypeError, r'the agent needs deps of type int \| str'),
        ('clai_agent_flag_broken:agent', ModuleNotFoundError, 'clai_agent_flag_missing_dependency'),
    ],
)
@pytest.mark.usefixtures('fixture_module')
def test_import_agent_errors(path: str, error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        import_agent(path)


def test_import_agent_factory_with_type_checking_only_return_hint(fixture_module: Path) -> None:
    # Below 3.14 an unquoted hint is evaluated at definition time, so it has to be a string there.
    future = '' if sys.version_info >= (3, 14) else 'from __future__ import annotations\n'
    (fixture_module / 'clai_agent_flag_lazy.py').write_text(
        future + 'from typing import TYPE_CHECKING\n'
        'from pydantic_ai import Agent\n'
        'from pydantic_ai.models.test import TestModel\n'
        'if TYPE_CHECKING:\n'
        '    from pydantic_ai.agent import AbstractAgent\n'
        'def make_agent() -> AbstractAgent:\n'
        '    return Agent(TestModel())\n'
    )

    assert isinstance(import_agent('clai_agent_flag_lazy:make_agent').agent, Agent)


@pytest.mark.usefixtures('fixture_module')
def test_import_agent_keeps_the_factory_error_as_the_cause() -> None:
    with pytest.raises(ValueError) as error:
        import_agent(f'{_MODULE}:make_without_key')
    assert isinstance(error.value.__cause__, KeyError)


@pytest.mark.usefixtures('fixture_module')
def test_import_agent_closes_an_async_factory_coroutine() -> None:
    """An `async def` factory gets a clear error, not also a "coroutine was never awaited" warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(TypeError, match='must be a synchronous function'):
            import_agent(f'{_MODULE}:make_async')
        gc.collect()
    assert [str(warning.message) for warning in caught] == []


@pytest.mark.parametrize(
    'attr',
    ['none_deps_agent', 'optional_deps_agent', 'typing_optional_deps_agent', 'object_deps_agent', 'any_deps_agent'],
)
@pytest.mark.usefixtures('fixture_module')
def test_import_agent_accepts_an_agent_whose_deps_may_be_none(attr: str) -> None:
    imported = import_agent(f'{_MODULE}:{attr}')
    assert isinstance(imported.agent, Agent)
    assert imported.deps is None
    assert imported.spec_model is None


@pytest.mark.parametrize(
    'args',
    [
        ['--agent', 'no_colon'],
        ['-a', f'{_MODULE}:number'],
        ['-a', f'{_MODULE}:make_without_key'],
        ['-a', 'missing.yml'],
        ['-a', 'empty.yml'],
        ['-a', 'needs_deps.yml'],
        ['--agent', f'{_MODULE}:agent', 'config'],
    ],
)
@pytest.mark.usefixtures('fixture_module')
def test_cli_rejects_bad_agent(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> None:
    monkeypatch.setattr('sys.argv', ['pax', '--database', 'config.db', *args])
    with pytest.raises(SystemExit) as error:
        cli.run()
    assert error.value.code == 2


@pytest.mark.parametrize(
    ('attr', 'cli_model', 'expected'),
    [('agent', None, None), ('agent', 'explicit:model', 'explicit:model'), ('modelless', None, 'saved:model')],
)
def test_cli_chats_with_agent_and_no_plugins(
    fixture_module: Path, monkeypatch: pytest.MonkeyPatch, attr: str, cli_model: str | None, expected: str | None
) -> None:
    store = SettingsStore(fixture_module / 'config.db')
    store.set('model', 'saved:model')
    monkeypatch.delenv('CLAI_MODEL', raising=False)
    model_args = ['-m', cli_model] if cli_model else []
    monkeypatch.setattr('sys.argv', ['pax', '--database', str(store.path), '--agent', f'{_MODULE}:{attr}', *model_args])
    seen: list[tuple[AbstractAgent[None, object], Settings | None, bool]] = []

    async def chat(
        agent: AbstractAgent[None, object], *, settings: Settings | None, load_plugins: bool, **_: object
    ) -> None:
        seen.append((agent, settings, load_plugins))

    monkeypatch.setattr('pydantic_ai_pax.app.chat', chat)
    cli.run()
    [(agent, settings, load_plugins)] = seen
    assert agent is getattr(sys.modules[_MODULE], attr)
    assert settings is not None and settings.model == expected
    assert not load_plugins
    assert store.load().model == 'saved:model'


def test_agent_model_window_needs_no_profile_lookup(
    fixture_module: Path, run_cli: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The agent's own `Model` knows its window, so its name is never looked up as a provider's model."""
    looked_up: list[str] = []
    monkeypatch.delenv('CLAI_MODEL', raising=False)
    monkeypatch.setattr(session_runtime, 'infer_model_profile', looked_up.append)
    result = run_cli('--database', str(fixture_module / 'config.db'), '--agent', f'{_MODULE}:agent')
    assert result.returncode == 0, result.stderr
    assert looked_up == []


class TestCodeMode:
    @pytest.fixture
    def native_tools(self) -> None:
        """The shipped code mode default, not the suite's code-mode-off stand-in."""

    def test_agent_launch_starts_with_code_mode_off(
        self, fixture_module: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = SettingsStore(fixture_module / 'config.db')
        store.set('run.speculative_code_mode', True)
        monkeypatch.setattr('sys.argv', ['pax', '--database', str(store.path), '-a', f'{_MODULE}:agent'])
        seen: list[Settings] = []

        async def chat(_agent: object, *, settings: Settings, **_: object) -> None:
            seen.append(settings)

        monkeypatch.setattr('pydantic_ai_pax.app.chat', chat)
        cli.run()
        [settings] = seen
        assert not settings.code_mode and not settings.speculative_code_mode
        assert store.load().speculative_code_mode

    def test_default_launch_keeps_code_mode_on(self, tmp_path: Path) -> None:
        store = SettingsStore(tmp_path / 'config.db')
        settings = cli._settings_for(store, model=None, request_limit=None)(ProjectSettings())  # pyright: ignore[reportPrivateUsage]
        assert settings.code_mode


def test_cli_prompt_passes_agent_to_headless(fixture_module: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('sys.argv', ['pax', '--database', 'config.db', '--agent', f'{_MODULE}:agent', '-p', 'hi'])
    seen: list[AbstractAgent[None, object] | None] = []

    async def run_headless(*, agent: AbstractAgent[None, object] | None, **_: object) -> int:
        seen.append(agent)
        return 0

    monkeypatch.setattr(headless, 'run_headless', run_headless)
    with pytest.raises(SystemExit) as error:
        cli.run()
    assert error.value.code == 0
    assert seen == [sys.modules[_MODULE].agent]


@pytest.mark.usefixtures('fixture_module')
def test_cli_web_runs_factory_agent_with_deps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('sys.argv', ['pax', '--database', 'config.db', '-a', f'{_MODULE}:with_deps', '--web'])
    seen: list[tuple[object, object]] = []

    async def run_web(*, agent: object, deps: object, **_: object) -> None:
        seen.append((agent, deps))

    monkeypatch.setattr('pydantic_ai_pax.cli.web.run_web', run_web)
    cli.run()
    module = sys.modules[_MODULE]
    assert seen == [(module.deps_agent, module.Deps(api_key='secret'))]


@pytest.mark.parametrize(
    ('mode', 'target', 'flags'),
    [
        ('chat', 'pydantic_ai_pax.app.chat', []),
        ('headless', 'pydantic_ai_pax.cli.headless.run_headless', ['-p', 'hi']),
        ('web', 'pydantic_ai_pax.cli.web.run_web', ['--web']),
    ],
)
def test_agent_folder_is_where_the_agent_was_imported_before_pax_moves(
    fixture_module: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    target: str,
    flags: list[str],
) -> None:
    """`--resume` changes directory after `--agent` is imported; the folder Pax compares with is the import's."""
    moved = tmp_path_factory.mktemp('moved')

    def enter(*_: object, **__: object) -> None:
        monkeypatch.chdir(moved)

    monkeypatch.setattr(cli, '_enter_launch_directory', enter)
    monkeypatch.setattr(
        'sys.argv', ['pax', '--database', str(fixture_module / 'config.db'), '-a', f'{_MODULE}:agent', *flags]
    )
    seen: list[Path | None] = []

    async def launch(*_: object, agent_folder: Path | None, **__: object) -> int:
        seen.append(agent_folder)
        return 0

    monkeypatch.setattr(target, launch)
    try:
        cli.run()
    except SystemExit as error:
        assert error.code == 0, mode
    assert seen == [fixture_module.resolve()]


def _plugin_sources(tmp_path: Path) -> tuple[SettingsStore, ProjectSettings]:
    """A saved user plugin, a drop-in file, and a project plugin that all fail loudly if loaded."""
    store = SettingsStore(tmp_path / 'config.db')
    store.save_plugin(PluginSettings(id='saved', factory='clai_agent_flag_missing_plugin'))
    store.plugins_dir.mkdir(parents=True, exist_ok=True)
    (store.plugins_dir / 'dropin.py').write_text('raise RuntimeError("loaded")\n')
    project = ProjectSettings(plugins=(PluginSettings(id='project', factory='clai_agent_flag_missing_project'),))
    return store, project


@pytest.mark.parametrize('load_plugins', [True, False])
async def test_create_shell_skips_every_plugin_source(tmp_path: Path, load_plugins: bool) -> None:
    store, project = _plugin_sources(tmp_path)
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        settings=None,
        project=project,
        console=Console(file=io.StringIO()),
        store=store,
        builtin_plugins=DEFAULT_PLUGINS,
        load_plugins=load_plugins,
    )
    names = {entry.name for entry in shell.loader.entries()}
    if load_plugins:
        # Unchanged default: built-ins, saved, drop-in, and project declarations are all listed.
        assert {plugin.id for plugin in DEFAULT_PLUGINS} | {'saved', 'dropin', 'project'} <= names
        return
    assert names == set()
    await shell.loader.load_all()
    assert shell.loader.capabilities() == []
    reply = await shell.commands.execute_async('/plugins add extra some_module')
    assert reply == 'Plugins are off for this session; saved plugin settings are unchanged.'
    assert [plugin.id for plugin in store.plugins()] == ['saved']


async def test_headless_agent_loads_no_plugins(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store, project = _plugin_sources(tmp_path)
    agent = Agent(TestModel(custom_output_text='custom answer'))
    assert (
        await headless.run_headless(text='hi', settings=Settings(model=None), store=store, project=project, agent=agent)
        == 0
    )
    assert capsys.readouterr().out == 'custom answer\n'


@pytest.mark.parametrize('prompt_args', [[], ['-p', 'hi']], ids=['terminal', 'prompt'])
def test_cli_refuses_deps_agent_without_deps_before_any_request(
    fixture_module: Path, run_cli: CliRunner, prompt_args: list[str]
) -> None:
    """A required `deps_type` fails at launch, not as an `AttributeError` on `None` at the first tool call."""
    result = run_cli('--database', str(fixture_module / 'config.db'), '--agent', f'{_MODULE}:deps_agent', *prompt_args)
    assert result.returncode == 2
    assert (
        f'--agent {_MODULE}:deps_agent: the agent needs deps of type Deps; point --agent at a zero-argument '
        'function that returns (agent, deps) instead'
    ) in result.stderr
    assert 'key is' not in result.stdout


@pytest.mark.parametrize(
    ('attr', 'answer'),
    [
        ('with_deps', '{"read_key":"key is secret"}'),
        ('make_agent', 'built by factory'),
        ('tool_agent', '{"shout":"tool says A"}'),
        ('structured_agent', '{"city":"Utrecht"}'),
    ],
)
def test_cli_prompt_runs_agent(fixture_module: Path, run_cli: CliRunner, attr: str, answer: str) -> None:
    """A factory's deps reach the agent's tools; plain factories, own tools and structured output all run."""
    result = run_cli('--database', str(fixture_module / 'config.db'), '--agent', f'{_MODULE}:{attr}', '-p', 'hi')
    assert result.returncode == 0, result.stderr
    assert result.stdout == f'{answer}\n'


def test_cli_terminal_runs_factory_agent_with_deps(fixture_module: Path, run_cli: CliRunner) -> None:
    result = run_cli(
        '--database', str(fixture_module / 'config.db'), '--agent', f'{_MODULE}:with_deps', input='hi\n/exit\n'
    )
    assert result.returncode == 0, result.stderr
    assert 'key is secret' in result.stdout


@pytest.mark.parametrize(
    ('name', 'text', 'extra_args'),
    [
        ('agent.yml', 'model: test\ninstructions: Answer briefly.\n', ()),
        ('agent.yaml', 'model: test\n', ()),
        ('agent.json', '{"model": "test"}', ()),
        ('provider.yml', 'model: anthropic:claude-sonnet-4-6\n', ('-m', 'test')),
        ('nomodel.yml', 'instructions: Answer briefly.\n', ('-m', 'test')),
        (
            'optional_deps.yml',
            'model: test\ndeps_schema:\n  type: object\n  properties:\n    user_name:\n      type: string\n',
            (),
        ),
    ],
)
def test_cli_prompt_runs_an_agent_spec_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run_cli: CliRunner,
    name: str,
    text: str,
    extra_args: tuple[str, ...],
) -> None:
    """`--agent` takes a YAML or JSON agent spec, as `clai --agent` does, deferring provider model checks."""
    monkeypatch.delenv('ANTHROPIC_API_KEY', raising=False)
    monkeypatch.delenv('CLAI_MODEL', raising=False)
    (tmp_path / name).write_text(text, encoding='utf-8')
    result = run_cli('--database', str(tmp_path / 'config.db'), '--agent', name, *extra_args, '-p', 'hi', cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout == 'success (no tool calls)\n'


def test_cli_terminal_opens_provider_spec_without_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_cli: CliRunner
) -> None:
    """A spec naming a real provider model opens Pax without that provider's env key, so `-m`/`/keys`/`/login` apply."""
    monkeypatch.delenv('ANTHROPIC_API_KEY', raising=False)
    monkeypatch.delenv('CLAI_MODEL', raising=False)
    (tmp_path / 'provider.yml').write_text('model: anthropic:claude-sonnet-4-6\n', encoding='utf-8')
    result = run_cli('--database', str(tmp_path / 'config.db'), '--agent', 'provider.yml', cwd=tmp_path)
    assert result.returncode == 0, result.stderr


def test_import_agent_defers_model_check_for_spec_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A spec naming a real provider model loads without its API key and returns its model name for Pax's resolver."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('ANTHROPIC_API_KEY', raising=False)
    (tmp_path / 'provider.yml').write_text('model: anthropic:claude-sonnet-4-6\n', encoding='utf-8')
    imported = import_agent('provider.yml')
    assert imported.agent.model is None
    assert imported.spec_model == 'anthropic:claude-sonnet-4-6'


@pytest.mark.parametrize(
    ('name', 'text', 'error', 'message'),
    [
        ('missing.yml', None, FileNotFoundError, r'^--agent missing\.yml: no such agent spec file$'),
        ('broken.yml', 'model: [test\n', ValueError, r'^--agent broken\.yml: not a valid agent spec: '),
        (
            'empty.yml',
            '',
            ValueError,
            r'^--agent empty\.yml: not a valid agent spec: Agent spec must parse to an object',
        ),
        (
            'array.json',
            '[]',
            ValueError,
            r'^--agent array\.json: not a valid agent spec: Agent spec must parse to an object',
        ),
        (
            'typed.json',
            '{"model": 3}',
            ValueError,
            r'^--agent typed\.json: not a valid agent spec: 2 validation errors for AgentSpec\nmodel\.str\n',
        ),
        (
            'unknown.yaml',
            'model: test\ncapabilities:\n  - NoSuchCapability\n',
            ValueError,
            r"^--agent unknown\.yaml: not a valid agent spec: Capability 'NoSuchCapability'",
        ),
        (
            'needs_deps.yml',
            'model: test\ndeps_schema:\n  type: object\n  properties:\n    user_name:\n      type: string\n'
            '  required: [user_name]\n',
            TypeError,
            r'^--agent needs_deps\.yml: the agent needs deps \(user_name\); '
            r'pass deps from Python with chat\(agent, deps=\.\.\.\) instead$',
        ),
        (
            'model_spec.yml',
            'model:\n  name: openai-chat:qwen/qwen3\n  provider:\n    OpenAICompatible:\n'
            '      name: my-service\n      base_url: https://example.com/v1\n      api_key: {env: MY_UNSET_API_KEY}\n',
            TypeError,
            r'^--agent model_spec\.yml: a model with a configured provider is not supported yet; ',
        ),
    ],
)
def test_import_agent_reports_a_bad_spec_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, text: str | None, error: type[Exception], message: str
) -> None:
    monkeypatch.chdir(tmp_path)
    if text is not None:
        (tmp_path / name).write_text(text, encoding='utf-8')
    with pytest.raises(error, match=message):
        import_agent(name)


async def test_agent_to_cli_opens_pax_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    """`Agent.to_cli()` calls Pax's real `chat` signature."""
    calls: list[inspect.BoundArguments] = []

    async def recorded(*args: object, **kwargs: object) -> None:
        calls.append(inspect.signature(chat).bind(*args, **kwargs))

    monkeypatch.setattr('pydantic_ai_pax.chat', recorded)
    agent = Agent(TestModel())
    await agent.to_cli()
    assert [call.arguments for call in calls] == [
        {
            'agent': agent,
            'deps': None,
            'usage_limits': None,
            'settings': Settings(model=None, code_mode=False, session_namer=False),
            'load_plugins': False,
        }
    ]
