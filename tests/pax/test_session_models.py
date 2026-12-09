"""The models a Pax session resolves: entered for one turn and closed when it, or the tasks it delegated, end.

Not VCR tests: a cassette records the requests sent, not how many models were entered or closed.
"""

import io
from pathlib import Path

import pytest
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.capabilities import Capability
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.sub_agents import DelegationTask, DelegationTasks
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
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
        self.call_tools: list[str] = []

    def __call__(self, name: str) -> _EnteredModel:
        self.built.append(
            (_FailingClose if name == self.failing else _EnteredModel)(
                call_tools=self.call_tools, custom_output_text=name
            )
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


async def test_each_turn_closes_the_models_it_resolved() -> None:
    """Built afresh per turn, so a sign-in or setting changed since the last one applies."""
    build = _Builder()
    session = _session(build)
    assert (await session.prompt('hello')).output == 'a:x'
    assert build.entries == [0]
    session.model = 'a:y'
    assert (await session.prompt('hello')).output == 'a:y'
    assert build.entries == [0, 0]


async def test_a_turn_shares_its_model_with_what_it_delegates() -> None:
    """A delegated task resolving the session's model mid-turn gets the turn's, not another client."""
    build = _Builder()
    session = _session(build)
    build.call_tools = ['delegate']
    seen: list[object] = []

    async def delegate() -> str:
        seen.append(await session._resolve_model_id(None, 'a:x'))  # pyright: ignore[reportPrivateUsage,reportArgumentType]
        return 'done'

    session.plugins = (Capability(tools=[delegate]),)
    await session.prompt('hello')
    assert seen == build.built
    assert build.entries == [0]


async def test_a_request_outside_a_turn_owns_its_model_across_a_turn_end() -> None:
    """`/compact` and naming enter the model `resolved_model` builds, so a turn ending meanwhile can't close it."""
    build = _Builder()
    session = _session(build)
    model = await session.resolved_model()
    assert isinstance(model, _EnteredModel)
    async with model:
        await session.prompt('hello')
        assert build.entries == [1, 0]
    assert build.entries == [0, 0]


async def test_models_of_a_turn_whose_task_runs_close_once_none_does() -> None:
    build = _Builder()
    session = _session(build)
    async with DelegationTasks().opened() as session.delegations:
        session.delegations.records['task'] = DelegationTask(
            id='task', agent_name='worker', prompt='hello', conversation_id='another'
        )
        await session.prompt('hello')
        assert build.entries == [1]  # The task may still run on it.

        del session.delegations.records['task']
        await session.prompt('hello')
        assert build.entries == [0, 0]

        session.delegations.records['task'] = DelegationTask(
            id='task', agent_name='worker', prompt='hello', conversation_id='another'
        )
        await session.prompt('hello')
    await session.close_models()
    assert build.entries == [0, 0, 0]


async def test_a_model_failing_to_close_fails_neither_the_turn_nor_the_others(
    caplog: pytest.LogCaptureFixture,
) -> None:
    build = _Builder(failing='a:y')
    session = _session(build)
    async with DelegationTasks().opened() as session.delegations:
        session.delegations.records['task'] = DelegationTask(
            id='task', agent_name='worker', prompt='hello', conversation_id='another'
        )
        for model in ('a:y', 'a:z'):
            session.model = model
            await session.prompt('hello')
        del session.delegations.records['task']
        assert (await session.prompt('hello')).output == 'a:z'
        assert build.entries == [0, 0, 0]
    assert 'Could not close a retired model' in caplog.text


async def test_shell_close_closes_the_session_models(tmp_path: Path) -> None:
    build = _Builder()
    shell = _shell(tmp_path, build)
    shell.session.model = 'a:x'
    async with DelegationTasks().opened() as shell.session.delegations:
        shell.session.delegations.records['task'] = DelegationTask(
            id='task', agent_name='worker', prompt='hello', conversation_id='another'
        )
        await shell.session.prompt('hello')
        assert build.entries == [1]  # The task may still run on it.
        del shell.session.delegations.records['task']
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
