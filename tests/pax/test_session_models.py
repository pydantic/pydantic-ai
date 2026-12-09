"""The models a Pax session resolves: built once, reused each turn, and closed when retired or the session ends.

Not VCR tests: a cassette records the requests sent, not how many models were entered or closed.
"""

import io
from pathlib import Path

import pytest
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.sub_agents import DelegationTask, DelegationTasks
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.api_keys import save_key
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.plugins import ModelProvider
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.session_runtime import create_shell


class _EnteredModel(TestModel):
    entries = 0

    async def __aenter__(self) -> '_EnteredModel':
        self.entries += 1
        return self

    async def __aexit__(self, *args: object) -> None:
        self.entries -= 1


class _FailingClose(_EnteredModel):
    async def __aexit__(self, *args: object) -> None:
        await super().__aexit__(*args)
        raise RuntimeError('provider cleanup failed')


class _Builder:
    def __init__(self, failing: str = '') -> None:
        self.built: list[_EnteredModel] = []
        self.failing = failing

    def __call__(self, name: str) -> _EnteredModel:
        self.built.append(
            (_FailingClose if name == self.failing else _EnteredModel)(call_tools=[], custom_output_text=name)
        )
        return self.built[-1]

    @property
    def entries(self) -> list[int]:
        return [model.entries for model in self.built]


def _session(build: _Builder) -> Session[None, str]:
    session = Session(create_stock_agent(TestModel()), deps=None)
    session.resolve_model = build
    session.model = 'a:x'
    return session


def _shell(tmp_path: Path, build: _Builder):
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    shell.session.resolve_model = build
    return shell


async def test_session_reuses_and_closes_the_models_it_resolves() -> None:
    """One model per selected name, entered once; a switch, a new resolver or a revision retires it."""
    build, revision = _Builder(), [0]
    session = _session(build)

    async def models_revision() -> int:
        return revision[0]

    session.models_revision = models_revision
    assert (await session.prompt('hello')).output == 'a:x'
    assert (await session.prompt('hello')).output == 'a:x'
    assert build.entries == [1]

    session.model = 'a:y'
    assert (await session.prompt('hello')).output == 'a:y'
    assert build.entries == [0, 1]

    revision[0] += 1
    await session.prompt('hello')
    assert build.entries == [0, 0, 1]

    other = _Builder()
    session.resolve_model = other
    await session.prompt('hello')
    assert (build.entries, other.entries) == ([0, 0, 0], [1])

    await session.close_models()
    assert other.entries == [0]


async def test_models_retired_while_a_task_runs_close_once_none_does() -> None:
    build = _Builder()
    session = _session(build)
    async with DelegationTasks().opened() as session.delegations:
        await session.prompt('hello')
        session.model = 'a:y'
        await session.prompt('hello')
        assert build.entries == [0, 1]  # No task was running, so nothing could still use the first.

        session.delegations.records['task'] = DelegationTask(
            id='task', agent_name='worker', prompt='hello', conversation_id='another'
        )
        session.model = 'a:x'
        await session.prompt('hello')
        assert build.entries == [0, 1, 1]  # The task may still run on the second.

        del session.delegations.records['task']
        await session.prompt('hello')
        assert build.entries == [0, 0, 1]
    await session.close_models()
    assert build.entries == [0, 0, 0]


async def test_a_retired_model_failing_to_close_fails_neither_the_turn_nor_the_others(
    caplog: pytest.LogCaptureFixture,
) -> None:
    build = _Builder(failing='a:y')
    session = _session(build)
    async with DelegationTasks().opened() as session.delegations:
        await session.prompt('hello')
        session.delegations.records['task'] = DelegationTask(
            id='task', agent_name='worker', prompt='hello', conversation_id='another'
        )
        for model in ('a:y', 'a:z'):
            session.model = model
            await session.prompt('hello')
        del session.delegations.records['task']
        assert (await session.prompt('hello')).output == 'a:z'
        assert build.entries == [0, 0, 1]
    assert 'Could not close a retired model' in caplog.text
    await session.close_models()


async def test_plugin_models_are_built_each_turn_and_closed_after_it() -> None:
    """A plugin's provider may read a rotated token, so its model is built per turn, as it was before caching."""
    build = _Builder()
    session = _session(build)
    session.models_per_run = lambda name: name == 'a:x'
    await session.prompt('hello')
    await session.prompt('hello')
    assert build.entries == [0, 1]
    await session.close_models()
    assert build.entries == [0, 0]


async def test_plugins_settings_keys_and_environment_rebuild_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = _Builder()
    session = _session(build)
    store = SettingsStore(tmp_path / 'config.db')
    resolver = ModelResolver(console=Console(file=io.StringIO()), store=store)
    session.models_revision = resolver.revision
    await session.prompt('hello')
    await session.prompt('hello')
    assert build.entries == [1]

    save_key(name='KEY', value='old')
    await session.prompt('hello')
    save_key(name='KEY', value='rotated')
    await session.prompt('hello')
    assert build.entries == [0, 0, 1]

    # Another process saving to the same database.
    SettingsStore(store.path).save_model_settings('a:x', {'base_url': 'https://elsewhere'})
    await session.prompt('hello')
    monkeypatch.setenv('KEY', 'from-environment')
    await session.prompt('hello')
    assert build.entries == [0, 0, 0, 0, 1]

    # A CA bundle edited in place.
    (bundle := tmp_path / 'ca.pem').write_text('old')
    monkeypatch.setenv('SSL_CERT_FILE', str(bundle))
    await session.prompt('hello')
    bundle.write_text('one CA fewer')
    await session.prompt('hello')
    assert build.entries == [0, 0, 0, 0, 0, 0, 1]

    # A plugin reload replacing a provider, and `/set` changing a setting.
    resolver.plugins = lambda: {'a': ModelProvider(prefix='a', resolve=build)}
    assert (resolver.from_plugin('a@work:x'), resolver.from_plugin('b:x'), resolver.from_plugin('x')) == (
        True,
        False,
        False,
    )
    await session.prompt('hello')
    resolver.settings = lambda: Settings(model='a:x')
    await session.prompt('hello')
    assert build.entries == [0, 0, 0, 0, 0, 0, 0, 0, 1]


async def test_shell_close_closes_the_session_models(tmp_path: Path) -> None:
    build = _Builder()
    shell = _shell(tmp_path, build)
    shell.session.model = 'a:x'
    await shell.session.prompt('hello')
    assert build.entries == [1]
    await shell.close('exit')
    assert build.entries == [0]


async def test_a_fork_closes_its_models_after_its_turn(tmp_path: Path) -> None:
    build = _Builder()
    shell = _shell(tmp_path, build)
    await shell.commands.execute_async('/fork @a:x hello')
    (record,) = shell.forks.records
    await record.task
    assert record.status == 'done'
    assert build.entries == [0]
    await shell.close('exit')
