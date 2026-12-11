"""Shell jobs are detached work on the run's `ctx.in_flight`."""

import os
import signal
from dataclasses import replace
from pathlib import Path

import anyio
import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace, on_event
from pydantic_ai.in_flight import InFlightRegistry, InFlightWorkEvent
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai_harness.shell import CommandBackgroundedEvent, CommandStartedEvent, Shell, ShellToolset
from pydantic_ai_harness.shell._jobs import Job
from tests._timeouts import READINESS_WAIT_TIMEOUT

from .._tool_calls import scripted_model
from ._context import run_context

pytestmark = [pytest.mark.skipif(os.name == 'nt', reason='POSIX shell commands and process groups')]


def _toolset() -> ShellToolset[None]:
    return ShellToolset(
        allowed_commands=[],
        denied_commands=[],
        denied_operators=[],
        default_timeout=10.0,
        max_output_chars=50_000,
        persist_cwd=False,
        allow_interactive=False,
    )


def _ctx(cwd: Path, registry: InFlightRegistry) -> RunContext[None]:
    return replace(run_context(cwd), _in_flight=registry)


def _command_id(result: str) -> str:
    return result.split('ID: ')[1].strip()


def _live(registry: InFlightRegistry) -> list[tuple[str, str]]:
    return [(work.id, work.on_end) for work in registry.live(kind='shell_job')]


async def _exited(toolset: ShellToolset[None], ctx: RunContext[None], command_id: str) -> None:
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        # real-wait: a real subprocess exits without setting an event
        while '[status: finished]' not in await toolset.check_command(ctx, command_id):
            await anyio.sleep(0.01)


class Seen(AbstractCapability[None]):
    def __init__(self) -> None:
        self.events: list[tuple[str, str, str]] = []

    @on_event(InFlightWorkEvent)
    async def observe(self, ctx: RunContext[None], event: InFlightWorkEvent) -> None:
        self.events.extend((event.phase, work.kind, work.on_end) for work in event.work)


async def test_start_command_registers_detached_work(tmp_path: Path) -> None:
    registry = InFlightRegistry([])
    ctx = replace(run_context(tmp_path), _in_flight=registry, run_id='run', tool_call_id='call')
    toolset = _toolset()
    launches = tmp_path / 'launches.txt'
    command = f'echo launched >> {launches}; sleep 300'
    command_id = _command_id(await toolset.start_command(ctx, command))
    try:
        assert _live(registry) == [(command_id, 'detach')]
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            # real-wait: a real subprocess writes the file without setting an event
            while not launches.exists():
                await anyio.sleep(0.01)
        # A retried call attaches to the job it launched before, which is listed once.
        assert _command_id(await toolset.start_command(ctx, command)) == command_id
        assert _live(registry) == [(command_id, 'detach')]
    finally:
        await toolset.stop_command(ctx, command_id)
    assert launches.read_text().splitlines() == ['launched']


async def test_run_ends_without_waiting_for_a_background_command(tmp_path: Path) -> None:
    seen = Seen()
    agent = Agent(
        scripted_model([('start_command', {'command': 'sleep 300'})]),
        deps_type=type(None),
        capabilities=[LocalWorkspace(tmp_path), Shell[None](denied_commands=[]), seen],
    )
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):  # real-wait: bounds a run that must not wait for a sleeping command
        result = await agent.run('go')
    # Detached work is listed when it starts, and the run does not wait for it.
    assert seen.events == [('started', 'shell_job', 'detach')]
    returns = [
        str(part.content)
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]
    # The run ended without cancelling the job: a later run still finds it running, and can stop it.
    ctx = _ctx(tmp_path, InFlightRegistry([]))
    toolset = _toolset()
    command_id = _command_id(returns[0])
    try:
        assert (await toolset.check_command(ctx, command_id)).endswith('[status: running]')
    finally:
        assert '[stopped]' in await toolset.stop_command(ctx, command_id)


async def test_check_command_settles_an_exited_command(tmp_path: Path) -> None:
    registry = InFlightRegistry([])
    ctx = _ctx(tmp_path, registry)
    toolset = _toolset()
    command_id = _command_id(await toolset.start_command(ctx, 'true'))
    await _exited(toolset, ctx, command_id)
    assert _live(registry) == []
    await toolset.stop_command(ctx, command_id)


async def test_check_command_settles_only_the_exited_command(tmp_path: Path) -> None:
    registry = InFlightRegistry([])
    ctx = _ctx(tmp_path, registry)
    toolset = _toolset()
    running = _command_id(await toolset.start_command(ctx, 'sleep 300'))
    exited = _command_id(await toolset.start_command(ctx, 'true'))
    try:
        await _exited(toolset, ctx, exited)
        assert _live(registry) == [(running, 'detach')]
    finally:
        await toolset.stop_command(ctx, running)
        await toolset.stop_command(ctx, exited)


async def test_check_command_leaves_a_running_command_live(tmp_path: Path) -> None:
    registry = InFlightRegistry([])
    ctx = _ctx(tmp_path, registry)
    toolset = _toolset()
    command_id = _command_id(await toolset.start_command(ctx, 'sleep 300'))
    try:
        assert (await toolset.check_command(ctx, command_id)).endswith('[status: running]')
        assert _live(registry) == [(command_id, 'detach')]
    finally:
        await toolset.stop_command(ctx, command_id)


async def test_stop_command_settles(tmp_path: Path) -> None:
    registry = InFlightRegistry([])
    ctx = _ctx(tmp_path, registry)
    toolset = _toolset()
    command_id = _command_id(await toolset.start_command(ctx, 'sleep 300'))
    await toolset.stop_command(ctx, command_id)
    assert _live(registry) == []


async def test_a_later_run_stops_a_command_an_earlier_run_listed(tmp_path: Path) -> None:
    first = InFlightRegistry([])
    toolset = _toolset()
    command_id = _command_id(await toolset.start_command(_ctx(tmp_path, first), 'sleep 300'))
    second = InFlightRegistry([])
    ctx = _ctx(tmp_path, second)
    assert (await toolset.check_command(ctx, command_id)).endswith('[status: running]')
    assert 'stopped' in await toolset.stop_command(ctx, command_id)
    # The later run settles nothing on its own list, and leaves the earlier run's listing alone.
    assert _live(second) == []
    assert _live(first) == [(command_id, 'detach')]


@pytest.mark.parametrize(
    ('command', 'mode', 'expected'),
    [
        ('true', 'foreground', [('started', 'shell_job', 'detach'), ('settled', 'shell_job', 'detach')]),
        ('sleep 300', 'background', [('started', 'shell_job', 'detach')]),
    ],
)
async def test_persistent_shell_lists_a_job_until_it_exits(
    tmp_path: Path, command: str, mode: str, expected: list[tuple[str, str, str]]
) -> None:
    seen = Seen()
    agent = Agent(
        scripted_model([('shell', {'command': command, 'mode': mode})]),
        deps_type=type(None),
        capabilities=[LocalWorkspace(tmp_path), Shell[None](denied_commands=[], tools=['shell']), seen],
    )
    result = await agent.run('go')
    output = next(
        str(part.content)
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    )
    try:
        # A foreground call that sees the job exit settles it; a background job stays listed, and the run ends anyway.
        assert seen.events == expected
    finally:
        if mode == 'background':
            # The group from the result's `kill -- -<pgid>` handle: without `setsid` (macOS) the supervisor is not
            # its leader, and signalling only the supervisor would leave the command running.
            os.killpg(int(output.split('kill -- -')[1].split('`')[0]), signal.SIGTERM)


async def test_a_foreground_command_that_exits_during_the_last_wait_is_settled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read_status = Job.read_status
    polls: list[bool] = []

    async def exits_during_the_first_sleep(job: Job) -> tuple[str | None, int | None]:
        # The first read reports the job running, but it has exited by the end of the sleep that follows.
        if not polls:
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                # real-wait: a real subprocess exits without setting an event
                while (await read_status(job))[1] is None:
                    await anyio.sleep(0.01)
            polls.append(True)
            return None, None
        polled = await read_status(job)
        polls.append(polled[1] is None)
        return polled

    monkeypatch.setattr(Job, 'read_status', exits_during_the_first_sleep)
    seen = Seen()
    agent = Agent(
        scripted_model([('shell', {'command': 'true', 'timeout': 0.01})]),
        deps_type=type(None),
        capabilities=[LocalWorkspace(tmp_path), Shell[None](denied_commands=[], tools=['shell']), seen],
    )
    await agent.run('go')
    # The wait's one poll and the result's status read: settling adds no read of its own.
    assert polls == [True, False]
    assert seen.events == [('started', 'shell_job', 'detach'), ('settled', 'shell_job', 'detach')]


async def test_a_context_without_a_registry_tracks_nothing(tmp_path: Path) -> None:
    toolset = _toolset()
    ctx = run_context(tmp_path)
    command_id = _command_id(await toolset.start_command(ctx, 'true'))
    await _exited(toolset, ctx, command_id)
    assert '[status: finished]' in await toolset.check_command(ctx, command_id)
    assert '[stopped]' in await toolset.stop_command(ctx, command_id)


async def test_a_failed_persistent_call_settles_the_job_it_stopped(tmp_path: Path) -> None:
    registries: list[InFlightRegistry] = []

    class Failing(Seen):
        @on_event(CommandStartedEvent)
        async def fail(self, ctx: RunContext[None], event: CommandStartedEvent) -> None:
            registries.append(ctx.in_flight)
            assert _live(ctx.in_flight) != []
            raise RuntimeError('boom')

    seen = Failing()
    agent = Agent(
        scripted_model([('shell', {'command': 'sleep 300', 'mode': 'background'})]),
        deps_type=type(None),
        capabilities=[LocalWorkspace(tmp_path), Shell[None](denied_commands=[], tools=['shell']), seen],
    )
    with pytest.raises(RuntimeError, match='boom'):
        await agent.run('go')
    # The call could not hand back its handles, so it stopped the job and no longer lists it.
    assert _live(registries[0]) == []


async def test_a_cancelled_backgrounded_emit_stops_the_launched_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registries: list[InFlightRegistry] = []
    emit = RunContext.emit

    async def cancelled_emit(self: RunContext[None], event: object) -> object:
        if isinstance(event, CommandBackgroundedEvent):
            registries.append(self.in_flight)
            assert _live(self.in_flight) != []
            raise anyio.get_cancelled_exc_class()('cancelled at emit')
        return await emit(self, event)  # pyright: ignore[reportPrivateUsage]

    monkeypatch.setattr(RunContext, 'emit', cancelled_emit)
    agent = Agent(
        scripted_model([('shell', {'command': 'sleep 300', 'mode': 'background'})]),
        deps_type=type(None),
        capabilities=[LocalWorkspace(tmp_path), Shell[None](denied_commands=[], tools=['shell'])],
    )
    with pytest.raises(anyio.get_cancelled_exc_class()):
        await agent.run('go')
    # Cancellation at the emit cannot return the handles, so the covered cleanup stops and settles the job.
    assert _live(registries[0]) == []


async def test_a_cancelled_start_command_emit_stops_the_launched_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registries: list[InFlightRegistry] = []
    emit = RunContext.emit

    async def cancelled_emit(self: RunContext[None], event: object) -> object:
        if isinstance(event, CommandBackgroundedEvent):
            registries.append(self.in_flight)
            assert _live(self.in_flight) != []
            raise anyio.get_cancelled_exc_class()('cancelled at emit')
        return await emit(self, event)  # pyright: ignore[reportPrivateUsage]

    monkeypatch.setattr(RunContext, 'emit', cancelled_emit)
    agent = Agent(
        scripted_model([('start_command', {'command': 'sleep 300'})]),
        deps_type=type(None),
        capabilities=[LocalWorkspace(tmp_path), Shell[None](denied_commands=[], tools=['start_command'])],
    )
    with pytest.raises(anyio.get_cancelled_exc_class()):
        await agent.run('go')
    assert _live(registries[0]) == []
