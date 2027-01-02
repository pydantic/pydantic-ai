"""Tests for `SSHWorkspaceBackend` and the `SSHWorkspace` capability, against a fake `ssh` that runs commands locally."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import anyio
import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import (
    CommandResult,
    ReadOnlyWorkspace,
    Workspace,
    WorkspaceCommand,
    WorkspaceOutputLimitError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness.bubblewrap_sandbox import BubblewrappedWorkspace
from pydantic_ai_harness.shell import Shell
from pydantic_ai_harness.ssh_workspace import SSHWorkspace, SSHWorkspaceBackend, _backend as ssh_backend
from pydantic_ai_harness.ssh_workspace._backend import _STOP  # pyright: ignore[reportPrivateUsage]

from .._fake_remote_tools import FakeRemoteTools, install_fake_remote_tools
from .._tool_calls import call_tool

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(os.name != 'posix', reason='`SSHWorkspaceBackend` runs `ssh` as a POSIX subprocess'),
]


@pytest.fixture
def tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeRemoteTools:
    return install_fake_remote_tools(tmp_path, monkeypatch)


@pytest.fixture
def skip_time(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    """Moves the clock the backend reads forward, so a test uses up a timeout without waiting it out."""
    clock = ssh_backend.anyio.current_time
    skipped: list[float] = []
    monkeypatch.setattr(ssh_backend.anyio, 'current_time', lambda: clock() + sum(skipped))
    return skipped.append


async def test_commands_and_files_reach_the_remote_working_dir(tools: FakeRemoteTools, tmp_path: Path) -> None:
    backend = SSHWorkspaceBackend('dev@box', working_dir=str(tmp_path), ssh_args=['-p', '2222'])
    workspace = Workspace(backend)

    await workspace.write_text('notes.txt', 'hello')
    result = await workspace.run('cat notes.txt; printf oops >&2; exit 3', shell=True)

    assert (result.exit_code, result.stdout, result.stderr) == (3, 'hello', 'oops')
    assert (tmp_path / 'notes.txt').read_text() == 'hello'
    assert backend.ref == WorkspaceRef(provider='ssh', id=f'dev@box:{tmp_path}')
    assert tools.ssh_options[:5] == ['-T', '-o', 'BatchMode=yes', '-p', '2222']


async def test_working_dir_defaults_to_the_login_directory(tools: FakeRemoteTools) -> None:
    (tools.home / '-project').mkdir()
    default = SSHWorkspaceBackend('box')
    relative = SSHWorkspaceBackend('box', working_dir='-project/')

    assert default.ref == WorkspaceRef(provider='ssh', id='box')
    assert await default.working_dir() == str(tools.home.resolve())
    assert relative.ref == WorkspaceRef(provider='ssh', id='box:-project')
    assert await relative.working_dir() == str((tools.home / '-project').resolve())


async def test_env_layers_the_call_over_the_backend(tools: FakeRemoteTools) -> None:
    backend = SSHWorkspaceBackend('box', env={'A': 'backend', 'B': "it's $HOME"})

    result = await backend.run(['sh', '-c', 'printf "%s|%s" "$A" "$B"'], env={'A': 'call'})

    assert result.stdout == "call|it's $HOME"
    with pytest.raises(ValueError, match='invalid environment variable name'):
        await backend.run(['true'], env={'NOT-A-NAME': 'x'})


@pytest.mark.parametrize('size', [10, 40_000], ids=['short', 'over-one-chunk'])
async def test_env_values_stay_off_the_local_command_line(
    tools: FakeRemoteTools, monkeypatch: pytest.MonkeyPatch, size: int
) -> None:
    """Every local user can read a process's arguments (`ps`), so the values reach the feeder in its environment."""
    backend = SSHWorkspaceBackend('box', env={'TOKEN': 'backend-secret'})
    runner = backend._runner  # pyright: ignore[reportPrivateUsage]
    run = runner.run
    argvs: list[str] = []

    async def recording_run(
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        argvs.append(command if isinstance(command, str) else ' '.join(command))
        return await run(command, shell=shell, env=env, timeout=timeout)

    monkeypatch.setattr(runner, 'run', recording_run)
    key = 'call-secret-' + 'k' * size

    result = await backend.run(
        ['sh', '-c', 'printf "%s|%s|%s" "$TOKEN" "${#KEY}" "$(env | grep -c __PYDANTIC)"'], env={'KEY': key}
    )

    assert result.stdout == f'backend-secret|{len(key)}|0'
    assert argvs
    assert not any('secret' in argv for argv in argvs)
    assert not any('__PYDANTIC' in command for command in tools.ssh_commands)


async def test_a_remote_exit_255_is_a_result_not_a_connection_failure(tools: FakeRemoteTools) -> None:
    assert (await SSHWorkspaceBackend('box').run(['sh', '-c', 'exit 255'])).exit_code == 255


async def test_an_unreachable_host_is_unavailable(tools: FakeRemoteTools) -> None:
    with pytest.raises(WorkspaceUnavailableError, match='is unavailable: ssh: connect to host unreachable'):
        await SSHWorkspaceBackend('unreachable').run(['true'])


async def test_a_dropped_connection_is_unavailable(tools: FakeRemoteTools, tmp_path: Path) -> None:
    backend = SSHWorkspaceBackend('dropped', working_dir=str(tmp_path))

    with pytest.raises(WorkspaceUnavailableError, match='the connection was lost during the command'):
        await backend.working_dir()


async def test_a_missing_working_dir_is_unavailable(tools: FakeRemoteTools, tmp_path: Path) -> None:
    with pytest.raises(WorkspaceUnavailableError, match=r'is unavailable: .*missing'):
        await SSHWorkspaceBackend('box', working_dir=str(tmp_path / 'missing')).working_dir()


async def test_timeouts_and_output_limits_keep_only_the_commands_stderr(tools: FakeRemoteTools) -> None:
    backend = SSHWorkspaceBackend('held')
    # Connect first: the first command also resolves the working directory within its timeout.
    await backend.working_dir()

    # Each command leaves a background child holding its output, so it has finished, and the wrapper has
    # reported its status on stderr, before the timeout or the output limit.
    with pytest.raises(WorkspaceTimeoutError) as timeout:
        await backend.run('printf partial >&2; sleep 30 &', shell=True, timeout=0.5)
    with pytest.raises(WorkspaceOutputLimitError, match='SSH workspace output exceeded') as limit:
        await backend.run('printf big >&2; head -c 11000000 /dev/zero &', shell=True)

    assert timeout.value.stderr == 'partial'
    assert limit.value.stderr == 'big'


async def test_stopping_a_command_kills_its_process_group_on_the_host(tools: FakeRemoteTools) -> None:
    """Killing the local `ssh` leaves the remote command running, so a second connection stops it."""
    tag = '__pydantic_ai_ssh_job_0123456789abcdef'
    # Stands in for the remote command: its own session, with the tag on its command line and a child without it.
    remote = subprocess.Popen(['sh', '-c', f': {tag}; sleep 60; :'], start_new_session=True)
    bystander = subprocess.Popen(['sh', '-c', ': __pydantic_ai_ssh_job_other; sleep 60; :'], start_new_session=True)
    try:
        await SSHWorkspaceBackend('box')._stop(tag)  # pyright: ignore[reportPrivateUsage]

        # `wait` in a thread can't be cancelled, so it carries its own deadline.
        assert await anyio.to_thread.run_sync(remote.wait, 10) != 0
        assert bystander.poll() is None
    finally:
        remote.kill()
        bystander.kill()
        remote.wait()
        bystander.wait()


async def test_stopping_a_command_does_not_run_helpers_planted_on_the_login_path(
    tools: FakeRemoteTools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stop runs on the host, outside any sandbox, so a `PATH` entry the command could write isn't used."""
    impostor = tmp_path / 'bin'
    impostor.mkdir()
    ran = tmp_path / 'ran'
    for name in ('ps', 'tr', 'grep', 'awk', 'sort', 'sleep'):
        planted = impostor / name
        planted.write_text(f'#!/bin/sh\ntouch {ran}\n')
        planted.chmod(0o755)
    tag = '__pydantic_ai_ssh_job_00112233aabbccdd'
    remote = subprocess.Popen(['sh', '-c', f': {tag}; sleep 60; :'], start_new_session=True)
    # After the fake `ssh`, so it still runs, but ahead of the system directories on the "remote" login `PATH`.
    monkeypatch.setenv('PATH', f'{tools.bin_dir}{os.pathsep}{impostor}{os.pathsep}{os.environ["PATH"]}')
    try:
        await SSHWorkspaceBackend('box')._stop(tag)  # pyright: ignore[reportPrivateUsage]

        assert await anyio.to_thread.run_sync(remote.wait, 10) != 0
        assert not ran.exists()
    finally:
        remote.kill()
        remote.wait()


@pytest.mark.parametrize('shell', [path for name in ('dash', 'bash', 'sh') if (path := shutil.which(name))])
async def test_the_stop_script_works_in_every_posix_shell(shell: str) -> None:
    """Remote hosts run it with their own `sh`, which is dash on Debian and Ubuntu."""
    tag = '__pydantic_ai_ssh_job_fedcba9876543210'
    remote = subprocess.Popen([shell, '-c', f': {tag}; sleep 60; :'], start_new_session=True)
    try:
        await anyio.run_process([shell, '-c', _STOP, shell, tag])

        assert await anyio.to_thread.run_sync(remote.wait, 10) != 0
    finally:
        remote.kill()
        remote.wait()


async def test_a_login_banner_stays_out_of_the_output(tools: FakeRemoteTools) -> None:
    backend = SSHWorkspaceBackend('chatty')

    result = await backend.run(['sh', '-c', 'printf out; printf err >&2'])

    assert await backend.working_dir() == str(tools.home.resolve())
    assert (result.stdout, result.stderr) == ('out', 'err')


async def test_resolving_the_working_dir_counts_against_the_first_timeout(
    tools: FakeRemoteTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The stop after the timeout reaches a host that stalls too (for 30 seconds), so it gives up
    # after its grace period, shortened here from 2 seconds. The bound only has to tell that from the stall.
    monkeypatch.setattr(ssh_backend, '_STOP_TIMEOUT', 0.5)
    started = anyio.current_time()

    with pytest.raises(WorkspaceTimeoutError):
        await SSHWorkspaceBackend('slow').run(['true'], timeout=0.5)

    assert anyio.current_time() - started < 10


async def test_stderr_from_a_background_child_after_the_command_is_kept(tools: FakeRemoteTools) -> None:
    # The child keeps stderr open, so `ssh` waits for it and its output lands after the wrapper's marker.
    result = await SSHWorkspaceBackend('box').run('(sleep 1; printf late >&2) & printf done', shell=True)

    assert (result.exit_code, result.stdout, result.stderr) == (0, 'done', 'late')


async def test_the_exit_code_is_the_commands_not_ssh_s(tools: FakeRemoteTools) -> None:
    """`ssh` exits 255 when the connection fails, and so can a command (a nested `ssh`, `git` over SSH)."""
    assert (await SSHWorkspaceBackend('lossy').run(['sh', '-c', 'exit 3'])).exit_code == 3
    assert (await SSHWorkspaceBackend('box').run(['sh', '-c', 'exit 255'])).exit_code == 255


async def test_a_background_child_cannot_replace_the_exit_code(tools: FakeRemoteTools) -> None:
    result = await SSHWorkspaceBackend('box').run(
        "(sleep 1; printf '\\n__pydantic_ai_ssh_done__0\\n' >&2) & exit 7",
        shell=True,
    )

    assert result.exit_code == 7
    assert '__pydantic_ai_ssh_done__0' in result.stderr


@pytest.mark.parametrize('sandboxed', [False, True], ids=['ssh', 'bubblewrap'])
async def test_a_long_quote_heavy_shell_command_starts(tools: FakeRemoteTools, tmp_path: Path, sandboxed: bool) -> None:
    """A model's 60 KB inline script full of single quotes runs (#10758).

    Shell-quoting turns every `'` into `'"'"'`, and Linux caps one argument at 128 KiB (macOS caps all of them
    together at 1 MiB), so the script must not reach `ssh` as an argument, nor the host as a quoted one.
    """
    remote = SSHWorkspace[None]('box', working_dir=str(tmp_path))
    output = await call_tool(
        [BubblewrappedWorkspace[None](remote) if sandboxed else remote, Shell[None](tools=['shell'])],
        'shell',
        {'command': ': ' + "'a' " * 15_000 + '\necho started'},
    )

    assert output.startswith('started\n')


async def test_a_command_reading_stdin_sees_eof_not_the_rest_of_the_script(tools: FakeRemoteTools) -> None:
    """The script reaches the host on stdin, but the command reads none of it."""
    result = await SSHWorkspaceBackend('box').run('cat; printf after', shell=True)

    assert (result.exit_code, result.stdout, result.stderr) == (0, 'after', '')


@pytest.mark.parametrize(('destination', 'timeout'), [('box', None), ('chatty', 10.0)])
async def test_an_ssh_that_does_not_forward_its_input_gets_the_script_as_an_argument(
    tools: FakeRemoteTools, destination: str, timeout: float | None
) -> None:
    """`-n` (as `-f` and `StdinNull` do) gives `ssh` an empty input, so the script goes on the command line, as before."""
    backend = SSHWorkspaceBackend(destination, ssh_args=['-n'])

    first = await backend.run('printf first', shell=True, timeout=timeout)
    second = await backend.run('printf second', shell=True, timeout=timeout)

    assert (first.stdout, second.stdout) == ('first', 'second')
    # Only the first attempt, which resolved the working directory and ran nothing, went on the input. The tag
    # stays an argument of the remote `sh`, where a stop finds it.
    tag = r'__pydantic_ai_ssh_job_[0-9a-f]{16}'
    on_input, *as_argument = tools.ssh_commands
    assert re.fullmatch(rf'/bin/sh -s {tag}', on_input)
    assert len(as_argument) == 3
    assert all(re.fullmatch(rf"/bin/sh -c '.*' {tag}", command, re.DOTALL) for command in as_argument)


async def test_concurrent_first_commands_over_an_ssh_that_does_not_forward_its_input_all_run(
    tools: FakeRemoteTools,
) -> None:
    """Each falls back on its own: one finding out first doesn't make the others' empty attempts look like failures."""
    backend = SSHWorkspaceBackend('box', ssh_args=['-n'])
    outputs: list[str] = []

    async def run(text: str) -> None:
        outputs.append((await backend.run(f'printf {text}', shell=True)).stdout)

    async with anyio.create_task_group() as group:
        for text in ('a', 'b', 'c'):
            group.start_soon(run, text)

    assert sorted(outputs) == ['a', 'b', 'c']


async def test_a_timeout_used_up_by_the_input_attempt_never_starts_the_command(
    tools: FakeRemoteTools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skip_time: Callable[[float], None]
) -> None:
    backend = SSHWorkspaceBackend('box', working_dir=str(tmp_path), ssh_args=['-n'])
    runner = backend._runner  # pyright: ignore[reportPrivateUsage]
    run = runner.run

    async def slow_run(*args: Any, **kwargs: Any) -> CommandResult:
        result = await run(*args, **kwargs)
        skip_time(10)
        return result

    monkeypatch.setattr(runner, 'run', slow_run)

    with pytest.raises(
        WorkspaceTimeoutError, match=r'^command timed out after 5s while connecting and was not started$'
    ):
        await backend.run(['touch', 'started'], timeout=5)
    assert not (tmp_path / 'started').exists()
    # No second connection was wasted on the command, and the next one goes straight to the argument form.
    assert len(tools.ssh_commands) == 1
    assert (await backend.run('printf ok', shell=True)).stdout == 'ok'
    assert [command.startswith('/bin/sh -c ') for command in tools.ssh_commands] == [False, True, True]


async def test_a_login_that_runs_nothing_and_exits_0_is_unavailable(tools: FakeRemoteTools) -> None:
    """As before stdin carried the script: a host whose login ignores the command (a `ForceCommand`) runs none."""
    with pytest.raises(
        WorkspaceUnavailableError, match=r'^SSH workspace ignoring is unavailable: `ssh` exited with code 0$'
    ):
        await SSHWorkspaceBackend('ignoring').working_dir()


async def test_a_timeout_used_up_while_connecting_never_starts_the_command(
    tools: FakeRemoteTools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skip_time: Callable[[float], None]
) -> None:
    backend = SSHWorkspaceBackend('box', working_dir=str(tmp_path))

    async def slow_resolve(*, timeout: float | None) -> str:
        skip_time(0.3)
        return str(tmp_path)

    monkeypatch.setattr(backend, '_resolve_working_dir', slow_resolve)

    with pytest.raises(WorkspaceTimeoutError, match='while connecting and was not started'):
        await backend.run(['touch', 'started'], timeout=0.2)
    assert not (tmp_path / 'started').exists()


async def test_an_empty_argv_is_rejected(tools: FakeRemoteTools) -> None:
    with pytest.raises(ValueError, match='command must not be empty'):
        await SSHWorkspaceBackend('box').run([])


async def test_a_timeout_is_raised_about_on_time(tools: FakeRemoteTools) -> None:
    """Stopping the remote command costs one round trip, not a 2-second grace period."""
    backend = SSHWorkspaceBackend('box')
    await backend.working_dir()
    started = anyio.current_time()

    with pytest.raises(WorkspaceTimeoutError):
        await backend.run(['sleep', '30'], timeout=0.5)

    # About 0.6s here. The fake runs the command locally, so the timeout's kill already ends it and the stop finds
    # nothing to kill. Waiting out a 2-second grace (the stop's timeout, the reap, a held pipe) takes 2.5s or more.
    assert anyio.current_time() - started < 2.4


async def test_the_capability_attaches_by_ref_only_to_its_own_host(tools: FakeRemoteTools, tmp_path: Path) -> None:
    capability = SSHWorkspace('box', working_dir=str(tmp_path))
    backend = capability.backend(WorkspaceRef(provider='ssh', id=f'box:{tmp_path}'))

    assert (await backend.run(['pwd'])).stdout == f'{tmp_path.resolve()}\n'
    with pytest.raises(ValueError, match='is not this SSH workspace'):
        capability.backend(WorkspaceRef(provider='ssh', id='elsewhere:/srv'))


async def test_invalid_configuration_fails_at_construction(tools: FakeRemoteTools) -> None:
    with pytest.raises(ValueError, match='destination must be a host'):
        SSHWorkspaceBackend('-oProxyCommand=evil')
    with pytest.raises(ValueError, match='invalid environment variable name'):
        SSHWorkspaceBackend('box', env={'A=B': 'x'})
    with pytest.raises(TypeError, match='ssh_args must be a sequence'):
        SSHWorkspaceBackend('box', ssh_args='-p 2222')
    with pytest.raises(ValueError, match='destination must be a host'):
        SSHWorkspace('')


def test_defer_loading_is_refused() -> None:
    with pytest.raises(
        UserError,
        match=r'^`SSHWorkspace` does not support `defer_loading=True`: '
        r'the workspace is selected before deferred capabilities load\.$',
    ):
        SSHWorkspace('box', defer_loading=True)


async def test_capability_gives_tools_the_remote_workspace(tools: FakeRemoteTools, tmp_path: Path) -> None:
    agent = Agent(TestModel(call_tools=['probe']), capabilities=[SSHWorkspace('box', working_dir=str(tmp_path))])

    @agent.tool
    async def probe(ctx: RunContext[object]) -> str:
        await ctx.workspace.write_text('probe.txt', 'remote')
        return (await ctx.workspace.run(['cat', 'probe.txt'])).stdout

    result = await agent.run('go')

    assert result.output == '{"probe":"remote"}'
    assert isinstance(result.workspace.backend, SSHWorkspaceBackend)
    assert result.workspace.ref == WorkspaceRef(provider='ssh', id=f'box:{tmp_path}')


async def test_capability_declines_a_ref_for_another_host(tools: FakeRemoteTools) -> None:
    agent = Agent(TestModel(), capabilities=[SSHWorkspace('box')])

    with pytest.raises(UserError, match="none of the agent's workspace capabilities recognized it"):
        await agent.run('go', workspace=WorkspaceRef(provider='ssh', id='elsewhere'))
    assert (await agent.run('go', workspace=WorkspaceRef(provider='ssh', id='box'))).workspace.ref == WorkspaceRef(
        provider='ssh', id='box'
    )


async def test_a_repeated_ssh_workspace_resolves_to_the_later_one(tools: FakeRemoteTools) -> None:
    agent = Agent(TestModel(), capabilities=[SSHWorkspace('first'), SSHWorkspace('second')])

    assert (await agent.run('go')).workspace.ref == WorkspaceRef(provider='ssh', id='second')


async def test_agent_spec_builds_a_read_only_ssh_workspace(tools: FakeRemoteTools) -> None:
    agent = Agent.from_spec(
        {'model': 'test', 'capabilities': [{'SSHWorkspace': {'destination': 'box', 'read_only': True}}]},
        custom_capability_types=[SSHWorkspace],
    )

    result = await agent.run('go')

    assert isinstance(result.workspace, ReadOnlyWorkspace)
    assert await result.workspace.working_dir() == str(tools.home.resolve())


async def test_authority_reaches_the_runs_workspace(tools: FakeRemoteTools, tmp_path: Path) -> None:
    capability = SSHWorkspace('box', working_dir=str(tmp_path), read_only=True, authority={'.': 'none', 'docs': 'user'})
    agent = Agent(TestModel(call_tools=['probe']), capabilities=[capability])

    @agent.tool
    async def probe(ctx: RunContext[object]) -> str:
        return f'{await ctx.workspace.authority_of("AGENTS.md")} {await ctx.workspace.authority_of("docs/a.md")}'

    result = await agent.run('go')

    assert result.output == '{"probe":"none user"}'
    assert result.workspace.authority == 'none'
    assert result.workspace.read_only
    # The ref is the host's, so a later run attaches to it as before.
    assert result.workspace.ref == WorkspaceRef(provider='ssh', id=f'box:{tmp_path}')


def test_a_home_relative_path_authority_fails_at_construction(tools: FakeRemoteTools) -> None:
    with pytest.raises(UserError, match='`~` is not expanded'):
        SSHWorkspace('box', authority={'~/.config/app': 'operator'})
