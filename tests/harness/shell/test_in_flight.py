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
from pydantic_ai_harness.shell import CommandStartedEvent, Shell
from pydantic_ai_harness.shell._jobs import track_job
from pydantic_ai_harness.shell._toolset import ShellToolset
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
    toolset = _toolset()
    command_id = _command_id(await toolset.start_command(_ctx(tmp_path, registry), 'sleep 300'))
    try:
        assert _live(registry) == [(command_id, 'detach')]
        # A retried call names the job it launched before, which is listed once.
        track_job(_ctx(tmp_path, registry), command_id, 'sleep 300')
        assert _live(registry) == [(command_id, 'detach')]
    finally:
        await toolset.stop_command(_ctx(tmp_path, registry), command_id)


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
    registry = InFlightRegistry([])
    toolset = _toolset()
    await toolset.stop_command(_ctx(tmp_path, registry), _command_id(returns[0]))


async def test_check_command_settles_an_exited_command(tmp_path: Path) -> None:
    registry = InFlightRegistry([])
    ctx = _ctx(tmp_path, registry)
    toolset = _toolset()
    command_id = _command_id(await toolset.start_command(ctx, 'true'))
    await _exited(toolset, ctx, command_id)
    assert _live(registry) == []
    await toolset.stop_command(ctx, command_id)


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
    assert _live(second) == []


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
    # A foreground call that sees the job exit settles it; a background job stays listed, and the run ends anyway.
    assert seen.events == expected
    if mode == 'background':
        output = next(
            str(part.content)
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        )
        os.kill(int(output.split('PID: ')[1].split()[0]), signal.SIGTERM)


async def test_a_context_without_a_registry_tracks_nothing(tmp_path: Path) -> None:
    toolset = _toolset()
    ctx = run_context(tmp_path)
    command_id = _command_id(await toolset.start_command(ctx, 'true'))
    await _exited(toolset, ctx, command_id)
    await toolset.stop_command(ctx, command_id)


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
