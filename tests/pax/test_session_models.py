"""The models a Pax session resolves: entered for one turn and closed when it, or the tasks it delegated, end.

Not VCR tests: a cassette records the requests sent, not how many models were entered or closed.
"""

import io
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Self

import anyio
import anyio.lowlevel
import pytest
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.capabilities import Capability
from pydantic_ai.exceptions import ModelHTTPError, ModelQuotaExceededError
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.sub_agents import DelegationTask, DelegationTasks, SubAgents, TaskControl
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime import session_runtime
from pydantic_ai_pax.runtime.model_cooldowns import ModelCooldowns
from pydantic_ai_pax.runtime.process import PaxProcess
from pydantic_ai_pax.runtime.prompt_overrides import PromptOverrides
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.session_runtime import create_shell
from tests.harness.sub_agents._sent import sent_texts


class _Entered:
    enters = exits = 0

    @property
    def entries(self) -> int:
        return self.enters - self.exits

    async def __aenter__(self) -> Self:
        self.enters += 1
        return self

    async def __aexit__(self, *args: object) -> None:
        self.exits += 1


class _EnteredModel(_Entered, TestModel):
    pass


class _EnteredFunction(_Entered, FunctionModel):
    pass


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


def _shell(tmp_path: Path, build: _Builder, process: PaxProcess[None] | None = None):
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=None if process else SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        process=process,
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


async def test_naming_and_compact_leave_the_agents_own_model_open(tmp_path: Path) -> None:
    """With no model chosen they run on the agent's own, which a run or task may be using, so never close it."""
    own = _EnteredModel()
    shell = create_shell(
        Agent(own),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(
            PluginSettings(
                id='compaction', factory='pydantic_ai_pax.builtin_plugins.compaction', settings={'protected_tokens': 0}
            ),
        ),
        project=ProjectSettings(),
        headless=True,
    )
    await shell.loader.load_all()
    await shell.session.prompt('hello')
    await shell.session.prompt('again')
    await shell.sessions.generate('Fix tests')
    assert own.enters == 0
    await shell.commands.execute_async('/compact')
    assert own.enters == 0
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


async def test_a_fallback_answer_keeps_the_exhausted_models_cooldown() -> None:
    """A turn the selection's fallback answers leaves the exhausted model in cooldown, and ends the answering one's."""

    def exhausted() -> ModelQuotaExceededError:
        return ModelQuotaExceededError('a:x', 'usage limit reached', body={'resets_in_seconds': 3600})

    async def failing(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise exhausted()
        yield ''  # pragma: no cover

    async def answering(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'done'

    async def build(name: str) -> FunctionModel:
        return FunctionModel(stream_function=failing if name == 'a:x' else answering, model_name=name)

    cooldowns = ModelCooldowns(clock=lambda: 1_000.0)
    cooldowns.record_error('a:x', exhausted())
    cooldowns.record_error('b:y', exhausted())
    session = Session(create_stock_agent(TestModel()), deps=None)
    session.resolve_model, session.expand_model, session.model = build, lambda _: ['a:x', 'b:y'], 'a:x'
    session.model_cooldowns = cooldowns
    result = await session.prompt('go')
    await session.close_models()
    assert result.output == 'done'
    assert cooldowns.active() == {'a:x': 3600.0}


async def test_a_task_keeps_a_model_it_falls_back_to_until_it_settles() -> None:
    """A task from an earlier turn keeps the model it falls back to until it settles, though a turn ends mid-resolve."""
    failing, resolving, release, fell_back, finishing = (anyio.Event() for _ in range(5))
    built: list[tuple[str, _EnteredFunction]] = []

    async def fallback(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        fell_back.set()
        await finishing.wait()
        yield 'child done'

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        # The child's task arrives as the delegating agent's message, which `sent_texts` unwraps.
        prompts = sent_texts(messages[-1:])
        if 'child' in prompts:
            await failing.wait()
            raise ModelHTTPError(503, 'a:x')
        if 'start' in prompts:
            args = '{"agent_name": "self", "task": "child", "background": true}'
            yield {0: DeltaToolCall(name='delegate_task', json_args=args, tool_call_id='delegate')}
            return
        if 'again' in prompts:
            failing.set()
            await resolving.wait()
        yield 'done'

    async def build(name: str) -> _EnteredFunction:
        if name == 'b:y':
            resolving.set()
            await release.wait()
        built.append((name, _EnteredFunction(stream_function=fallback if name == 'b:y' else stream, model_name=name)))
        return built[-1][1]

    session = Session(create_stock_agent(TestModel()), deps=None)
    session.resolve_model, session.expand_model, session.model = build, lambda _: ['a:x', 'b:y'], 'a:x'
    session.plugins = (SubAgents[None](include_self=True, agent_folders=None, task_control=TaskControl()),)
    async with DelegationTasks().opened() as session.delegations:
        await session.prompt('start')
        async with anyio.create_task_group() as turn:
            turn.start_soon(session.prompt, 'again')
            # The task falls back during turn 2, which ends while `b:y` still resolves.
            await resolving.wait()
            while session.running:
                await anyio.lowlevel.checkpoint()
            release.set()
        await fell_back.wait()
        await session.prompt('later')
        fell_back_to = next(model for name, model in built if name == 'b:y')
        assert fell_back_to.exits == 0

        finishing.set()
        await session.delegations.wait_children(None)
        await session.prompt('later')
        assert fell_back_to.enters == fell_back_to.exits
    await session.close_models()
    assert all(model.enters == model.exits for _, model in built)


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
        shell.process.tasks.started['task'] = shell.tasks
        await shell.session.prompt('hello')
        assert build.entries == [1]  # The task may still run on it.
        del shell.session.delegations.records['task']
    await shell.close('exit')
    assert build.closed == [True]


async def test_closing_the_models_finishes_though_its_caller_is_cancelled() -> None:
    build = _Builder()
    session = _session(build)
    async with DelegationTasks().opened() as session.delegations:
        session.delegations.records['task'] = DelegationTask(
            id='task', agent_name='worker', prompt='hello', conversation_id='another'
        )
        await session.prompt('hello')
        del session.delegations.records['task']
    with anyio.CancelScope() as scope:
        scope.cancel()
        await session.close_models()
    assert build.closed == [True]


async def test_a_task_another_session_runs_keeps_none_of_this_sessions_models(tmp_path: Path) -> None:
    """Sessions of one process, as in `pax --web`, share the task owner: only their own tasks hold their models."""
    build = _Builder()
    shell = _shell(tmp_path, build)
    other = _shell(tmp_path, _Builder(), process=shell.process)
    shell.session.model = 'a:x'
    router = shell.process.tasks
    async with (
        router.opened(view=shell.tasks) as shell.session.delegations,
        router.opened(view=other.tasks) as other.session.delegations,
    ):
        task = 'b' * 32
        router.owner.records[task] = DelegationTask(
            id=task, agent_name='worker', prompt='hello', conversation_id=other.session.summary.id
        )
        router.started[task] = other.tasks
        await shell.session.prompt('hello')
        assert build.closed == [True]
        del router.owner.records[task]
    await other.close('exit')
    await shell.close('exit')


async def test_a_fork_refuses_an_inline_effort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def with_effort(text: str, **kwargs: object) -> PromptOverrides:
        return PromptOverrides(text='', model='a:x', effort_key='effort', effort='high')

    monkeypatch.setattr(session_runtime, 'parse_prompt_overrides', with_effort)
    shell = _shell(tmp_path, _Builder())
    with pytest.raises(ValueError, match=r'^/fork takes no \+EFFORT'):
        await shell.commands.execute_async('/fork $a:x+high hello')
    assert shell.forks.records == ()
    await shell.close('exit')


async def test_a_fork_closes_its_models_after_its_turn(tmp_path: Path) -> None:
    build = _Builder()
    shell = _shell(tmp_path, build)
    await shell.commands.execute_async('/fork $a:x hello')
    (record,) = shell.forks.records
    await record.task
    assert (record.status, record.model) == ('done', 'a:x')
    assert build.closed == [True, True], (
        'the `$a:x` word is probed and closed, as in a prompt, then the fork closes its own'
    )
    await shell.close('exit')
