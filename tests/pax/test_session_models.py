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
    enters = exits = 0

    @property
    def entries(self) -> int:
        return self.enters - self.exits

    async def __aenter__(self) -> '_EnteredModel':
        self.enters += 1
        return self

    async def __aexit__(self, *args: object) -> None:
        self.exits += 1


class _FailingClose(_EnteredModel):
    async def __aexit__(self, *args: object) -> None:
        await super().__aexit__(*args)
        raise RuntimeError('provider cleanup failed')


class _Builder:
    def __init__(self, failing: str = '') -> None:
        self.built: list[_EnteredModel] = []
        self.failing = failing
        self.call_tools: list[str] = []
        self.text = True

    def __call__(self, name: str) -> _EnteredModel:
        self.built.append(
            (_FailingClose if name == self.failing else _EnteredModel)(
                call_tools=self.call_tools, custom_output_text=name if self.text else None
            )
        )
        return self.built[-1]

    @property
    def entries(self) -> list[int]:
        return [model.entries for model in self.built]

    @property
    def closed(self) -> list[bool]:
        """Whether each model was entered and then closed, once."""
        return [model.enters == model.exits == 1 for model in self.built]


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
    assert build.closed == [True]
    assert (await session.prompt('hello')).output == 'a:x'
    assert build.closed == [True, True]


async def test_a_turn_shares_its_model_with_what_it_delegates() -> None:
    """A run started mid-turn on the session's model, as a delegated task's is, gets the turn's, not another client."""
    build = _Builder()
    session = _session(build)
    build.call_tools = ['delegate']

    async def delegate() -> str:
        build.call_tools.clear()
        assert build.entries == [1]
        return (await session.agent.run('task', model='a:x', deps=None)).output

    session.plugins = (Capability(tools=[delegate]),)
    await session.prompt('hello')
    assert build.closed == [True]


async def test_a_request_outside_a_turn_owns_its_model_across_a_turn_end() -> None:
    build = _Builder()
    session = _session(build)
    model = await session.resolved_model()
    assert isinstance(model, _EnteredModel)
    async with model:
        await session.prompt('hello')
        assert build.entries == [1, 0]
    assert build.closed == [True, True]


async def test_session_naming_closes_the_model_it_ran_on(tmp_path: Path) -> None:
    build = _Builder()
    build.text = False  # Naming asks for structured output.
    shell = _shell(tmp_path, build)
    shell.session.model = 'a:x'
    await shell.sessions.generate('Fix tests')
    shell.sessions.context.set_setting(['sessions.naming_model', 'a:n'])
    await shell.sessions.generate('Fix tests')
    assert build.closed == [True, True]
    await shell.close('exit')


async def test_a_task_prompt_closes_its_models_when_it_settles() -> None:
    build = _Builder()
    session = _session(build)
    async with DelegationTasks().opened() as session.delegations:
        with pytest.raises(ValueError):
            await session.prompt_task(agent_name='self', task_id='a' * 32, text='hello')
    assert build.closed == [True]


async def test_a_task_keeps_only_the_models_of_turns_it_could_run_on() -> None:
    build = _Builder()
    session = _session(build)
    async with DelegationTasks().opened() as session.delegations:
        session.delegations.records['task'] = DelegationTask(
            id='task', agent_name='worker', prompt='hello', conversation_id='another'
        )
        for _ in range(3):
            await session.prompt('hello')
        assert build.entries == [1, 0, 0]  # Turns after the task started close theirs.
        del session.delegations.records['task']
        await session.prompt('hello')
    assert build.closed == [True] * 4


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
        assert build.closed == [True, True]

        session.delegations.records['task'] = DelegationTask(
            id='task', agent_name='worker', prompt='hello', conversation_id='another'
        )
        await session.prompt('hello')
    await session.close_models()
    assert build.closed == [True] * 3


async def test_a_task_keeps_a_model_it_falls_back_to_until_it_settles(monkeypatch: pytest.MonkeyPatch) -> None:
    build = _Builder()
    session = _session(build)
    async with DelegationTasks().opened() as session.delegations:
        session.delegations.records['task'] = DelegationTask(
            id='task', agent_name='worker', prompt='hello', conversation_id='another'
        )
        await session.prompt('hello')
        # The task, started in the earlier turn, falls back to `b:y` once that turn has ended.
        with monkeypatch.context() as patch:
            patch.setattr(DelegationTasks, 'child_id', staticmethod(lambda: 'task'))
            assert await session._session_model('b:y') is build.built[-1]  # pyright: ignore[reportPrivateUsage]
        await session.prompt('hello')
        assert build.entries == [1, 1, 1]  # `b:y` went on turn 2's stack.

        del session.delegations.records['task']
        await session.prompt('hello')
    assert build.closed == [True] * 4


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
        assert build.closed == [True] * 3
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
    assert build.closed == [True]


async def test_a_fork_closes_its_models_after_its_turn(tmp_path: Path) -> None:
    build = _Builder()
    shell = _shell(tmp_path, build)
    await shell.commands.execute_async('/fork @a:x hello')
    (record,) = shell.forks.records
    await record.task
    assert record.status == 'done'
    assert build.closed == [True]
    await shell.close('exit')
