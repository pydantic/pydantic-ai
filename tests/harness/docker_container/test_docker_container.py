"""Tests for `DockerContainerBackend` and the `DockerContainer` capability, against a fake `docker` that runs commands locally."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

import anyio
import pytest
from pydantic import JsonValue, ValidationError

from pydantic_ai import Agent, RunContext
from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import (
    LocalWorkspaceBackend,
    WorkspaceError,
    WorkspaceOutputLimitError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness.docker_container import DockerContainer, DockerContainerBackend
from pydantic_ai_harness.docker_container._backend import _WRAPPER  # pyright: ignore[reportPrivateUsage]
from pydantic_ai_harness.resource_ledger import (
    HoldsResources,
    InMemoryResourceLedger,
    ReleaseReport,
    ResourceEntry,
    ResourceEntryClosedError,
    ResourceLedgerError,
    ResourceOwner,
    release_owner_resources,
    sweep_abandoned_resources,
)
from tests._timeouts import READINESS_WAIT_TIMEOUT

from ._fake_docker import FakeDocker, install_fake_docker

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(os.name != 'posix', reason='`DockerContainerBackend` runs `docker` as a POSIX subprocess'),
]


@pytest.fixture
def docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeDocker:
    return install_fake_docker(tmp_path, monkeypatch)


@pytest.fixture
def container_dir(tmp_path: Path) -> Path:
    path = tmp_path / 'container'
    path.mkdir()
    return path


async def test_first_use_runs_docker_run_with_the_configured_options(docker: FakeDocker, container_dir: Path) -> None:
    backend = DockerContainerBackend(
        image='python:3.13-slim',
        working_dir=str(container_dir),
        allow_internet_access=False,
        docker_args=['--memory', '2g'],
    )

    await backend.working_dir()

    assert backend.ref is not None
    assert docker.calls[0] == (
        f'run --detach --init --network none --pids-limit 2048 --memory 2g --name {backend.ref.id} '
        '--label ai.pydantic.workspace=true --tmpfs /run/pydantic-ai --entrypoint sh '
        '-- python:3.13-slim -c while :; do sleep 86400; done'
    )


async def test_a_calls_env_goes_on_top_of_the_backends(docker: FakeDocker, container_dir: Path) -> None:
    backend = DockerContainerBackend(
        image='image', working_dir=str(container_dir), env={'A': 'backend', 'B': "it's $HOME"}
    )

    result = await backend.run(['sh', '-c', 'printf "%s|%s" "$A" "$B"'], env={'A': 'call'})

    assert result.stdout == "call|it's $HOME"


async def test_env_values_stay_off_the_docker_command_line(docker: FakeDocker, container_dir: Path) -> None:
    """Every local user can read a process's arguments (`ps`), so the values travel in `docker`'s environment."""
    backend = DockerContainerBackend(image='image', working_dir=str(container_dir), env={'TOKEN': 'backend-secret'})

    result = await backend.run(
        ['sh', '-c', 'printf "%s|%s|%s" "$TOKEN" "$KEY" "${__PYDANTIC_AI_DOCKER_ENV_0-unset}"'],
        env={'KEY': 'call-secret'},
    )

    assert result.stdout == 'backend-secret|call-secret|unset'
    assert not any('secret' in call for call in docker.calls)


async def test_a_name_the_shell_keeps_read_only_reaches_the_command(docker: FakeDocker, container_dir: Path) -> None:
    """The values go through `env`, not shell assignments, which bash refuses for its read-only `UID`."""
    backend = DockerContainerBackend(image='image', working_dir=str(container_dir))

    result = await backend.run(['sh', '-c', 'env | grep -E "^(UID|__PYDANTIC)" | sort'], env={'UID': '1000'})

    assert (result.exit_code, result.stdout) == (0, 'UID=1000\n')
    # CI's `/bin/sh` is dash, which would take an assignment to `UID` too: check the name is never assigned.
    [call] = [call for call in docker.calls if call.startswith('exec ') and '--env' in call]
    assert 'UID=$__pydantic_ai_value_0' in call
    assert 'UID=$__PYDANTIC' not in call


async def test_new_containers_keep_dockers_default_network(docker: FakeDocker, container_dir: Path) -> None:
    backend = DockerContainerBackend(image='image', working_dir=str(container_dir))

    await backend.working_dir()

    assert '--network' not in docker.calls[0]


async def test_a_container_that_failed_to_start_keeps_its_ref(docker: FakeDocker, container_dir: Path) -> None:
    backend = DockerContainerBackend(image='unstartable-image', working_dir=str(container_dir))
    with pytest.raises(WorkspaceUnavailableError, match='port is already allocated'):
        await backend.working_dir()

    assert backend.ref is not None and docker.containers() == [backend.ref.id]


async def test_a_create_that_made_no_container_leaves_no_ref_and_is_retried(
    docker: FakeDocker, container_dir: Path
) -> None:
    backend = DockerContainerBackend(image='flaky-image', working_dir=str(container_dir))
    with pytest.raises(WorkspaceUnavailableError, match=r'could not create a container from flaky-image: .*TLS'):
        await backend.working_dir()
    assert backend.ref is None

    await backend.working_dir()

    assert backend.ref is not None and docker.containers() == [backend.ref.id]


async def test_a_cancelled_create_is_retried_under_the_same_name(docker: FakeDocker, container_dir: Path) -> None:
    backend = DockerContainerBackend(image='image', working_dir=str(container_dir), docker_args=['--fake-hang'])
    with anyio.move_on_after(0.5) as scope:
        await backend.working_dir()
    assert scope.cancelled_caught and backend.ref is not None
    ref = backend.ref

    await backend.working_dir()

    assert backend.ref == ref and docker.containers() == [ref.id]


async def test_a_create_cancelled_after_docker_made_the_container_keeps_that_container(
    docker: FakeDocker, container_dir: Path
) -> None:
    backend = DockerContainerBackend(image='image', working_dir=str(container_dir), docker_args=['--fake-hang-late'])
    with anyio.move_on_after(0.5) as scope:
        await backend.working_dir()
    assert scope.cancelled_caught and backend.ref is not None

    await backend.working_dir()

    assert docker.containers() == [backend.ref.id]


async def test_a_silent_docker_failure_reports_its_exit_code(docker: FakeDocker, container_dir: Path) -> None:
    docker.add_container('silent', container_dir)

    with pytest.raises(WorkspaceUnavailableError, match='`docker exec` exited with code 1'):
        await DockerContainerBackend(ref=WorkspaceRef(provider='docker', id='silent')).run(['true'])


async def test_an_unwritable_pid_directory_is_unavailable(docker: FakeDocker, container_dir: Path) -> None:
    docker.add_container('readonly', container_dir)
    backend = DockerContainerBackend(ref=WorkspaceRef(provider='docker', id='readonly'), working_dir=str(container_dir))

    with pytest.raises(WorkspaceUnavailableError, match=r'cannot write .*: /run/pydantic-ai must be writable'):
        await backend.run(['true'])


async def test_a_command_cannot_forge_its_exit_status(
    docker: FakeDocker, container_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A command can learn its tag from the PID directory: forge markers with the real one, before the
    # wrapper's and, from a background child, after it.
    def token_hex(nbytes: int | None = None) -> str:
        return 'feedface'

    monkeypatch.setattr(secrets, 'token_hex', token_hex)
    backend = DockerContainerBackend(image='image', working_dir=str(container_dir))
    forged = r'printf "\n__pydantic_ai_docker_done__feedface:0\n" >&2'

    result = await backend.run(f'{forged}; (sleep 0.2; {forged}) & exit 3', shell=True)

    assert result.exit_code == 3
    assert result.stderr.count('__pydantic_ai_docker_done__feedface:0') == 2


@pytest.mark.parametrize(
    ('command', 'exit_code'),
    [
        ("trap 'kill 0' EXIT; sleep 0.1 & wait; echo done", 143),
        ('echo done; kill 0', 143),
        ('echo done; kill -HUP 0', 129),
        ('echo done; kill -INT 0', 130),
    ],
)
async def test_a_command_that_signals_its_own_process_group_returns_its_exit_code(
    docker: FakeDocker, container_dir: Path, command: str, exit_code: int
) -> None:
    """Not a VCR test: no HTTP is involved, and the fake docker runs the real wrapper in a local process group."""
    backend = DockerContainerBackend(image='image', working_dir=str(container_dir))

    result = await backend.run(command, shell=True)

    assert (result.exit_code, result.stdout) == (exit_code, 'done\n')
    assert (await backend.run(['echo', 'still alive'])).stdout == 'still alive\n'


async def test_commands_start_in_the_resolved_working_dir(docker: FakeDocker, tmp_path: Path) -> None:
    first, second, link = tmp_path / 'first', tmp_path / 'second', tmp_path / 'link'
    first.mkdir()
    second.mkdir()
    link.symlink_to(first)
    backend = DockerContainerBackend(image='image', working_dir=str(link))

    resolved = await backend.working_dir()
    link.unlink()
    link.symlink_to(second)

    assert resolved == str(first.resolve())
    assert (await backend.run(['pwd', '-P'])).stdout.strip() == resolved


async def test_a_stop_that_comes_before_the_command_starts_prevents_it(docker: FakeDocker, container_dir: Path) -> None:
    backend = DockerContainerBackend(image='image', working_dir=str(container_dir))
    await backend.working_dir()
    tag = secrets.token_hex(8)
    assert backend.ref is not None

    await backend._stop(tag)  # pyright: ignore[reportPrivateUsage]
    wrapped = ['sh', '-c', _WRAPPER, 'sh', tag, 'touch', 'started']
    result = await LocalWorkspaceBackend(str(container_dir)).run(['docker', 'exec', backend.ref.id, *wrapped])

    assert result.exit_code == 143
    assert not (container_dir / 'started').exists()
    assert not [path for path in docker.tmp_files(backend.ref.id) if tag in path.name]


async def test_a_timeout_is_stopped_even_when_the_configured_working_dir_is_gone(
    docker: FakeDocker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The stop runs in a shielded scope bounded by this grace; a stalled runner must not cut it short before it
    # removes the PID file.
    monkeypatch.setattr('pydantic_ai_harness.docker_container._backend._STOP_TIMEOUT', READINESS_WAIT_TIMEOUT)
    target, link = tmp_path / 'target', tmp_path / 'link'
    target.mkdir()
    link.symlink_to(target)
    backend = DockerContainerBackend(image='image', working_dir=str(link))
    await backend.working_dir()
    link.unlink()
    assert backend.ref is not None

    with pytest.raises(WorkspaceTimeoutError):
        await backend.run(['sleep', '30'], timeout=0.5)

    # The stop removes the command's PID file: it ran, although the container's own working dir is gone.
    assert docker.pid_files(backend.ref.id) == set()


async def test_a_running_commands_pid_file_survives_other_commands(docker: FakeDocker, container_dir: Path) -> None:
    backend = DockerContainerBackend(image='image', working_dir=str(container_dir))
    await backend.working_dir()
    assert backend.ref is not None
    before = docker.pid_files(backend.ref.id)

    async with anyio.create_task_group() as tg:
        tg.start_soon(backend.run, ['sleep', '30'])
        with anyio.fail_after(10):
            while not (running := docker.pid_files(backend.ref.id) - before):
                await anyio.sleep(0.05)
        await backend.run(['true'])

        assert all(path.exists() for path in running)
        tg.cancel_scope.cancel()


async def test_finished_commands_pid_files_are_removed_by_the_next_command(
    docker: FakeDocker, container_dir: Path
) -> None:
    backend = DockerContainerBackend(image='image', working_dir=str(container_dir))
    await backend.run(['true'])
    assert backend.ref is not None
    before = docker.pid_files(backend.ref.id)

    await backend.run(['true'])

    assert before and not before & docker.pid_files(backend.ref.id)


async def test_output_over_the_limit_stops_the_command(docker: FakeDocker, container_dir: Path) -> None:
    backend = DockerContainerBackend(image='image', working_dir=str(container_dir))
    await backend.working_dir()
    assert backend.ref is not None

    with pytest.raises(WorkspaceOutputLimitError, match='Docker workspace output exceeded'):
        await backend.run('cat /dev/zero', shell=True)

    # Only the stop removes the command's PID file.
    assert docker.pid_files(backend.ref.id) == set()


async def test_cancelling_a_command_stops_it_in_the_container(
    docker: FakeDocker, container_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The stop runs in a shielded scope bounded by this grace; a stalled runner must not cut it short before it
    # removes the PID file.
    monkeypatch.setattr('pydantic_ai_harness.docker_container._backend._STOP_TIMEOUT', READINESS_WAIT_TIMEOUT)
    backend = DockerContainerBackend(image='image', working_dir=str(container_dir))
    await backend.working_dir()
    assert backend.ref is not None
    before = docker.pid_files(backend.ref.id)
    running: set[Path] = set()

    async with anyio.create_task_group() as tg:
        tg.start_soon(backend.run, ['sleep', '30'])
        with anyio.fail_after(10):
            while not (running := docker.pid_files(backend.ref.id) - before):
                await anyio.sleep(0.05)
        tg.cancel_scope.cancel()

    # Only the stop removes the command's PID file.
    assert not running & docker.pid_files(backend.ref.id)


async def test_a_timeout_keeps_the_commands_own_output(docker: FakeDocker, container_dir: Path) -> None:
    backend = DockerContainerBackend(image='image', working_dir=str(container_dir))

    with pytest.raises(WorkspaceTimeoutError) as caught:
        await backend.run('echo out; echo err >&2; sleep 30', shell=True, timeout=1)

    assert (caught.value.stdout, caught.value.stderr) == ('out\n', 'err\n')


async def test_a_calls_env_is_validated_before_anything_runs(docker: FakeDocker) -> None:
    with pytest.raises(ValueError, match="invalid environment variable name: 'A-B'"):
        await DockerContainerBackend(image='image').run(['true'], env={'A-B': 'x'})
    # The names that carry values to the container are reserved, so a call's own can't collide with them.
    with pytest.raises(ValueError, match='are reserved'):
        await DockerContainerBackend(image='image').run(['true'], env={'__PYDANTIC_AI_DOCKER_ENV_0': 'x'})

    assert docker.calls == []


async def test_a_stalled_stop_still_raises_the_timeout(docker: FakeDocker, container_dir: Path) -> None:
    docker.add_container('box', container_dir)
    docker.hang_stops('box')
    backend = DockerContainerBackend(ref=WorkspaceRef(provider='docker', id='box'), working_dir=str(container_dir))

    with anyio.fail_after(10), pytest.raises(WorkspaceTimeoutError):
        await backend.run(['sleep', '30'], timeout=0.5)


@pytest.mark.parametrize(
    ('kwargs', 'error', 'match'),
    [
        ({}, ValueError, 'pass exactly one of'),
        ({'image': 'x', 'ref': WorkspaceRef(provider='docker', id='c')}, ValueError, 'pass exactly one of'),
        ({'ref': WorkspaceRef(provider='e2b', id='c')}, ValueError, "unsupported workspace provider 'e2b'"),
        ({'image': '--privileged'}, ValueError, 'image must be an image reference'),
        ({'image': 'x', 'working_dir': 'relative'}, ValueError, 'working_dir must be an absolute path'),
        ({'image': 'x', 'docker_args': '--memory 2g'}, TypeError, 'docker_args must be a sequence'),
        ({'image': 'x', 'env': {'NOT-A-NAME': 'x'}}, ValueError, 'invalid environment variable name'),
    ],
)
def test_invalid_configuration_is_rejected_at_construction(
    kwargs: dict[str, object], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        DockerContainerBackend(**kwargs)  # pyright: ignore[reportArgumentType]


async def test_capability_supplies_the_run_workspace(docker: FakeDocker, container_dir: Path) -> None:
    agent = Agent(
        TestModel(call_tools=['probe']), capabilities=[DockerContainer(image='image', working_dir=str(container_dir))]
    )

    @agent.tool
    async def probe(ctx: RunContext[object]) -> str:
        await ctx.workspace.write_text('probe.txt', 'contained')
        return (await ctx.workspace.run(['cat', 'probe.txt'])).stdout

    result = await agent.run('go')

    assert result.output == '{"probe":"contained"}'
    assert result.workspace.ref is not None and docker.containers() == [result.workspace.ref.id]


async def test_authority_reaches_the_runs_workspace(docker: FakeDocker, container_dir: Path) -> None:
    container = DockerContainer(image='image', working_dir=str(container_dir), authority='none')
    agent = Agent(TestModel(call_tools=['probe']), capabilities=[container])

    @agent.tool
    async def probe(ctx: RunContext[object]) -> str:
        return await ctx.workspace.authority_of('AGENTS.md')

    result = await agent.run('go')

    assert result.output == '{"probe":"none"}'
    assert result.workspace.ref is not None and docker.containers() == [result.workspace.ref.id]


async def test_destroying_a_removed_container_is_fine(docker: FakeDocker) -> None:
    await DockerContainer().destroy(WorkspaceRef(provider='docker', id='gone'))


async def test_a_capability_without_an_image_leaves_new_runs_to_other_workspaces(
    docker: FakeDocker, tmp_path: Path
) -> None:
    agent = Agent(TestModel(), capabilities=[DockerContainer(), LocalWorkspace(str(tmp_path))])

    result = await agent.run('go')

    assert isinstance(result.workspace.backend, LocalWorkspaceBackend) and docker.containers() == []


def test_env_is_kept_out_of_the_repr() -> None:
    assert 'hunter2' not in repr(DockerContainer(image='image', env={'TOKEN': 'hunter2'}))


async def test_the_docker_client_gets_only_the_variables_that_select_a_daemon(
    docker: FakeDocker, container_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('DOCKER_HOST', 'unix:///run/other.sock')
    monkeypatch.setenv('UNRELATED_TOKEN', 'hunter2')

    await DockerContainerBackend(image='image', working_dir=str(container_dir)).working_dir()

    client_env = docker.client_env()
    assert 'DOCKER_HOST=unix:///run/other.sock' in client_env and 'hunter2' not in client_env


async def test_the_cli_is_the_one_on_path_when_the_capability_was_created(
    docker: FakeDocker, container_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docker.add_container('box', container_dir)
    container = DockerContainer(working_dir=str(container_dir))
    later = tmp_path / 'later-bin'
    later.mkdir()
    (later / 'docker').write_text('#!/bin/sh\nexit 99\n')
    (later / 'docker').chmod(0o755)
    monkeypatch.setenv('PATH', f'{later}{os.pathsep}{os.environ["PATH"]}')

    assert await container.backend(WorkspaceRef(provider='docker', id='box')).working_dir() == str(
        container_dir.resolve()
    )


async def test_destroy_uses_the_configured_executable(docker: FakeDocker, container_dir: Path) -> None:
    docker.add_container('box', container_dir)
    container = DockerContainer(executable='podman')
    (docker.bin_dir / 'docker').unlink()

    await container.destroy(WorkspaceRef(provider='docker', id='box'))

    assert docker.containers() == []


async def test_a_working_dir_that_cannot_be_created_is_an_error(docker: FakeDocker, container_dir: Path) -> None:
    (container_dir / 'file').touch()
    backend = DockerContainerBackend(image='image', working_dir=str(container_dir / 'file' / 'workspace'))

    with pytest.raises(WorkspaceError, match=r'could not create or enter the working directory.*Not a directory'):
        await backend.working_dir()


async def test_attaching_creates_a_working_dir_the_container_lacks(docker: FakeDocker, container_dir: Path) -> None:
    docker.add_container('box', container_dir)
    missing = container_dir / 'missing'

    working_dir = (
        await DockerContainer(working_dir=str(missing)).backend(WorkspaceRef(provider='docker', id='box')).working_dir()
    )

    assert working_dir == str(missing.resolve())


async def test_without_a_working_dir_commands_start_in_the_images_own(docker: FakeDocker) -> None:
    backend = DockerContainerBackend(image='image', working_dir=None)

    assert await backend.working_dir() == str(docker.image_workdir.resolve())
    assert '--workdir' not in docker.calls[0]


async def test_capability_attaches_to_its_own_refs_only() -> None:
    agent = Agent(TestModel(), capabilities=[DockerContainer()])
    ref = WorkspaceRef(provider='docker', id='earlier')

    assert (await agent.run('go', workspace=ref)).workspace.ref == ref
    with pytest.raises(UserError, match="none of the agent's workspace capabilities recognized it"):
        await agent.run('go', workspace=WorkspaceRef(provider='e2b', id='earlier'))


async def test_destroy_refuses_another_providers_ref() -> None:
    with pytest.raises(ValueError, match="unsupported workspace provider 'e2b'"):
        await DockerContainer().destroy(WorkspaceRef(provider='e2b', id='earlier'))


async def test_attaching_starts_a_stopped_container_but_not_a_running_one(
    docker: FakeDocker, container_dir: Path
) -> None:
    docker.add_container('stopped', container_dir)
    ref = WorkspaceRef(provider='docker', id='stopped')

    container = DockerContainer(working_dir=str(container_dir))
    await container.backend(ref).working_dir()
    await container.backend(ref).working_dir()

    assert [call for call in docker.calls if call.startswith('start')] == ['start -- stopped']


async def test_containers_it_did_not_create_are_refused(docker: FakeDocker, container_dir: Path) -> None:
    docker.add_container('database', container_dir, labeled=False)
    ref = WorkspaceRef(provider='docker', id='database')

    with pytest.raises(WorkspaceUnavailableError, match='database was not created by `DockerContainer`'):
        await DockerContainer().backend(ref).run(['true'])
    with pytest.raises(WorkspaceError, match='database was not created by `DockerContainer`'):
        await DockerContainer().destroy(ref)
    assert docker.containers() == ['database']
    assert not any(call.startswith(('start', 'exec', 'rm')) for call in docker.calls)


async def test_a_container_that_cannot_be_inspected_is_refused(docker: FakeDocker, container_dir: Path) -> None:
    docker.add_container('uninspectable', container_dir)
    ref = WorkspaceRef(provider='docker', id='uninspectable')

    with pytest.raises(WorkspaceUnavailableError, match='could not inspect container uninspectable: permission denied'):
        await DockerContainer().backend(ref).working_dir()
    with pytest.raises(WorkspaceError, match='could not inspect container uninspectable'):
        await DockerContainer().destroy(ref)


async def test_a_container_that_fails_to_start_is_unavailable(docker: FakeDocker, container_dir: Path) -> None:
    docker.add_container('broken', container_dir)

    with pytest.raises(
        WorkspaceUnavailableError, match='broken is unavailable: Error response from daemon: port is already allocated'
    ):
        await DockerContainer().backend(WorkspaceRef(provider='docker', id='broken')).working_dir()


async def test_a_failed_removal_raises(docker: FakeDocker, container_dir: Path) -> None:
    docker.add_container('stuck', container_dir)

    with pytest.raises(WorkspaceError, match=r'(?s)could not remove container stuck: .*removal already in progress'):
        await DockerContainer().destroy(WorkspaceRef(provider='docker', id='stuck'))


@pytest.mark.parametrize(
    ('kwargs', 'match'),
    [
        ({'working_dir': 'relative'}, 'working_dir must be an absolute POSIX path'),
        ({'defer_loading': True}, 'does not support `defer_loading=True`'),
    ],
)
def test_invalid_capability_configuration_is_rejected_at_construction(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(UserError, match=match):
        DockerContainer(**kwargs)  # pyright: ignore[reportArgumentType]


# --- Resource ledger ---------------------------------------------------------------------------


class _FailingDockerLedger(InMemoryResourceLedger):
    def __init__(self) -> None:
        super().__init__()
        self.open_error: Exception | None = None
        self.attach_error: Exception | None = None

    async def open(self, key: str, *, provider: str, owner: ResourceOwner, data: JsonValue) -> None:
        if self.open_error is not None:
            error = self.open_error
            self.open_error = None
            raise error
        await super().open(key, provider=provider, owner=owner, data=data)

    async def attach(self, key: str, data: JsonValue, *, resource_id: str | None = None) -> None:
        if self.attach_error is not None:
            error = self.attach_error
            self.attach_error = None
            raise error
        await super().attach(key, data, resource_id=resource_id)


def test_docker_resource_ledger_validation_and_spec() -> None:
    cap = DockerContainer()
    assert isinstance(cap, HoldsResources)
    assert cap.provider == 'docker'
    assert DockerContainer(ledger=InMemoryResourceLedger()) == DockerContainer()

    with pytest.raises(UserError, match='`resource_owner` requires `ledger`'):
        DockerContainer(resource_owner=lambda ctx: ResourceOwner('run', ctx.run_id or 'x'))

    with pytest.raises(UserError, match='spec cannot set `ledger`'):
        DockerContainer.from_spec(ledger=InMemoryResourceLedger())

    with pytest.raises(ValueError, match='pass `owner` with `ledger` when creating'):
        DockerContainerBackend(image='alpine:3.21', ledger=InMemoryResourceLedger())

    with pytest.raises(ValueError, match='`owner` requires `ledger`'):
        DockerContainerBackend(image='alpine:3.21', owner=ResourceOwner('conversation', 'c-1'))

    # Resuming by `ref` accepts `ledger` without `owner` (outside a run).
    resumed_backend = DockerContainerBackend(
        ref=WorkspaceRef(provider='docker', id='c-existing'),
        ledger=InMemoryResourceLedger(),
    )
    assert resumed_backend.ref == WorkspaceRef(provider='docker', id='c-existing')

    definitions = AgentSpec.model_json_schema_with_capabilities([DockerContainer])['$defs']
    props = definitions['spec_params_DockerContainer']['properties']
    assert 'ledger' not in props
    assert 'resource_owner' not in props
    assert 'image' in props
    assert DockerContainer.from_spec(image='alpine:3.21', allow_internet_access=False) == DockerContainer(
        image='alpine:3.21', allow_internet_access=False
    )


async def test_docker_ledger_failed_open_leaves_no_ref_and_skips_run(docker: FakeDocker, container_dir: Path) -> None:
    ledger = _FailingDockerLedger()
    ledger.open_error = OSError('ledger unavailable')
    backend = DockerContainerBackend(
        image='alpine:3.21',
        working_dir=str(container_dir),
        ledger=ledger,
        owner=ResourceOwner('conversation', 'conv-1'),
    )

    with pytest.raises(ResourceLedgerError, match='ledger unavailable'):
        await backend.working_dir()

    assert backend.ref is None
    assert docker.containers() == []
    assert not any(call.startswith('run ') for call in docker.calls)
    assert await ledger.entries() == ()


async def test_docker_ledger_failed_attach_is_repeated_on_next_call(docker: FakeDocker, container_dir: Path) -> None:
    ledger = _FailingDockerLedger()
    ledger.attach_error = RuntimeError('attach transient')
    owner = ResourceOwner('conversation', 'conv-1')
    backend = DockerContainerBackend(
        image='alpine:3.21',
        working_dir=str(container_dir),
        ledger=ledger,
        owner=owner,
    )

    with pytest.raises(ResourceLedgerError, match='attach transient'):
        await backend.working_dir()

    assert backend.ref is not None
    [unattached] = await ledger.entries(owner=owner)
    assert unattached.key == backend.ref.id
    assert unattached.attached is False
    assert unattached.data == {'name': backend.ref.id, 'daemon_id': 'docker:fake-daemon-1'}

    # The next call reuses the created container (`_start`) and completes `attach`.
    await backend.working_dir()
    [attached] = await ledger.entries(owner=owner)
    assert attached.attached is True
    assert attached.data == {'name': backend.ref.id, 'daemon_id': 'docker:fake-daemon-1'}
    assert len(docker.containers()) == 1


async def test_docker_ledger_early_close_removes_container_and_stays_permanently_unavailable(
    docker: FakeDocker, container_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If an entry is closed before `attach`, Docker removes the container and refuses all further work (including
    concurrent callers) so a deleted owner never gets a replacement container."""
    ledger = _FailingDockerLedger()
    ledger.attach_error = ResourceEntryClosedError('entry closed')
    owner = ResourceOwner('conversation', 'conv-1')
    backend = DockerContainerBackend(
        image='alpine:3.21',
        working_dir=str(container_dir),
        ledger=ledger,
        owner=owner,
    )

    with pytest.raises(WorkspaceUnavailableError, match='container was removed'):
        await backend.working_dir()

    assert backend.ref is None
    assert docker.containers() == []

    # Subsequent call on the rejected backend MUST stay unavailable and NEVER create a replacement container!
    with pytest.raises(WorkspaceUnavailableError, match='ledger entry was closed'):
        await backend.working_dir()
    assert backend.ref is None
    assert docker.containers() == []

    # When early-close removal itself fails, `backend.ref` stays set AND the next call refuses all work
    # and retries removal rather than attaching to the untracked container!
    stuck_ledger = _FailingDockerLedger()
    stuck_ledger.attach_error = ResourceEntryClosedError('entry closed')
    backend2 = DockerContainerBackend(
        image='alpine:3.21',
        working_dir=str(container_dir),
        ledger=stuck_ledger,
        owner=owner,
    )
    import pydantic_ai_harness.docker_container._backend as docker_backend_mod

    orig_remove = docker_backend_mod.remove_container
    fail_remove = True

    async def flaky_remove(*args: object, **kwargs: object) -> object:
        if fail_remove:
            raise WorkspaceError('daemon busy')
        return await orig_remove(*args, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(docker_backend_mod, 'remove_container', flaky_remove)
    with pytest.raises(WorkspaceUnavailableError, match=r'automatic removal failed.*`backend\.ref` still holds'):
        await backend2.working_dir()
    assert backend2.ref is not None
    leaked_id = backend2.ref.id

    # Second call MUST refuse work while removal still fails:
    with pytest.raises(WorkspaceUnavailableError, match='removal still failed'):
        await backend2.working_dir()
    assert backend2.ref == WorkspaceRef(provider='docker', id=leaked_id)

    # Once removal succeeds, `backend2.ref` is cleared and container is gone!
    fail_remove = False
    with pytest.raises(WorkspaceUnavailableError, match='has now been removed'):
        await backend2.working_dir()
    assert backend2.ref is None
    assert leaked_id not in docker.containers()


async def test_docker_ledger_failed_create_leaves_entry_for_abandoned_sweep(
    docker: FakeDocker, container_dir: Path
) -> None:
    """A failed `docker run` leaves its unattached entry for `sweep_abandoned_resources` past grace."""
    from datetime import UTC, datetime, timedelta

    ledger = InMemoryResourceLedger()
    owner = ResourceOwner('conversation', 'conv-1')
    backend = DockerContainerBackend(
        image='flaky-image',
        working_dir=str(container_dir),
        ledger=ledger,
        owner=owner,
    )

    with pytest.raises(WorkspaceUnavailableError, match='could not create'):
        await backend.working_dir()

    assert backend.ref is None
    [unattached] = await ledger.entries()
    assert unattached.attached is False

    # Past the grace period, `sweep_abandoned_resources` closes it as `expired`.
    cap = DockerContainer(image='alpine:3.21', working_dir=str(container_dir))
    future = datetime.now(UTC) + timedelta(hours=2)
    report = await sweep_abandoned_resources(ledger, [cap], now=lambda: future)
    assert report == ReleaseReport(expired=(unattached.key,))
    assert await ledger.entries() == ()


async def test_docker_ledger_supports_native_podman_and_podman_compat_info(
    docker: FakeDocker, container_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Native Podman, Podman Docker-compat (`docker version`), remote URL credential stripping, and version failure."""
    # Native Podman `podman info --format '{{json .}}'` has no top-level `ID`.
    (docker.bin_dir / 'info-json').write_text(
        '{"host":{"hostname":"pod-host"},"store":{"graphRoot":"/var/lib/containers/storage"}}\n'
    )
    ledger = InMemoryResourceLedger()
    cap = DockerContainer(image='alpine:3.21', working_dir=str(container_dir), ledger=ledger)
    agent = Agent(TestModel(), capabilities=[cap])
    res = await agent.run('go', conversation_id='conv-podman')
    await res.workspace.working_dir()
    [entry] = await ledger.entries()
    assert isinstance(entry.data, dict)
    daemon_id = entry.data['daemon_id']
    assert isinstance(daemon_id, str)
    assert daemon_id.startswith('podman:') and daemon_id.endswith(':pod-host:/var/lib/containers/storage')

    # Realistic Podman Docker-compat `info` has NO `Components` and only a version number in `ServerVersion`,
    # plus a brand-new random UUID in `ID` on every call; detection comes from `docker version`!
    # Also verify `DOCKER_HOST=unix:///run/podman/podman.sock` matches native Podman on the same machine!
    (docker.bin_dir / 'info-json').write_text(
        '{"ID":"fresh-random-uuid-1234","Name":"pod-host","DockerRootDir":"/var/lib/containers/storage",'
        '"ServerVersion":"5.3.0"}\n'
    )
    (docker.bin_dir / 'version-json').write_text(
        '{"Server":{"Platform":{"Name":"linux/amd64/ubuntu-24.04"},"Components":[{"Name":"Podman Engine","Version":"5.3.0"}]}}\n'
    )
    with monkeypatch.context() as patch:
        patch.setenv('DOCKER_HOST', 'unix:///run/podman/podman.sock')
        report = await release_owner_resources(ledger, [cap], owner=ResourceOwner('conversation', 'conv-podman'))
    assert report == ReleaseReport(released=(entry.key,))
    assert docker.containers() == []

    # Remote Podman URL strips credentials (`user:secret@`) so secrets never enter ledger data.
    with monkeypatch.context() as patch:
        patch.setenv('CONTAINER_HOST', 'ssh://alice:supersecret@pod.example:2222/run/podman/podman.sock')
        remote_ledger = InMemoryResourceLedger()
        remote_backend = DockerContainerBackend(
            image='alpine:3.21',
            working_dir=str(container_dir),
            ledger=remote_ledger,
            owner=ResourceOwner('conversation', 'conv-remote'),
        )
        await remote_backend.working_dir()
    [remote_entry] = await remote_ledger.entries()
    assert isinstance(remote_entry.data, dict)
    assert remote_entry.data['daemon_id'] == (
        'podman:ssh://pod.example:2222/run/podman/podman.sock:pod-host:/var/lib/containers/storage'
    )
    assert 'supersecret' not in str(remote_entry.data)

    # If `docker version` returns invalid JSON, fail clearly instead of falling back to Podman's random UUID!
    (docker.bin_dir / 'version-json').write_text('not-json\n')
    bad_ver_backend = DockerContainerBackend(
        image='alpine:3.21',
        working_dir=str(container_dir),
        ledger=InMemoryResourceLedger(),
        owner=ResourceOwner('conversation', 'conv-bad-ver'),
    )
    with pytest.raises(WorkspaceUnavailableError, match='version'):
        await bad_ver_backend.working_dir()

    # Detected Podman without `Name`/`DockerRootDir` must fail clearly instead of falling back to random `ID`!
    (docker.bin_dir / 'info-json').write_text('{"ID":"ephemeral-uuid","ServerVersion":"5.3.0"}\n')
    (docker.bin_dir / 'version-json').write_text(
        '{"Server":{"Components":[{"Name":"Podman Engine","Version":"5.3.0"}]}}\n'
    )
    missing_fields_backend = DockerContainerBackend(
        image='alpine:3.21',
        working_dir=str(container_dir),
        ledger=InMemoryResourceLedger(),
        owner=ResourceOwner('conversation', 'conv-missing'),
    )
    with pytest.raises(WorkspaceUnavailableError, match='stable daemon identity'):
        await missing_fields_backend.working_dir()

    # Malformed remote URL port raises `WorkspaceUnavailableError` without leaking credentials!
    (docker.bin_dir / 'info-json').write_text(
        '{"host":{"hostname":"pod-host"},"store":{"graphRoot":"/var/lib/containers/storage"}}\n'
    )
    with monkeypatch.context() as patch:
        patch.setenv('CONTAINER_HOST', 'ssh://alice:topsecret@pod.example:notaport/run/podman.sock')
        bad_url_backend = DockerContainerBackend(
            image='alpine:3.21',
            working_dir=str(container_dir),
            ledger=InMemoryResourceLedger(),
            owner=ResourceOwner('conversation', 'conv-bad-url'),
        )
        with pytest.raises(WorkspaceUnavailableError, match='invalid port') as exc_info:
            await bad_url_backend.working_dir()
        assert 'topsecret' not in str(exc_info.value)

    # `docker info` failing (`daemon-down`) raises `WorkspaceUnavailableError`.
    (docker.bin_dir / 'daemon-down').write_text('1\n')
    down_backend = DockerContainerBackend(
        image='alpine:3.21',
        working_dir=str(container_dir),
        ledger=InMemoryResourceLedger(),
        owner=ResourceOwner('conversation', 'conv-down'),
    )
    with pytest.raises(WorkspaceUnavailableError, match='could not identify container daemon'):
        await down_backend.working_dir()
    (docker.bin_dir / 'daemon-down').unlink()

    # Wrong provider passed to `DockerContainer.release` raises `ValueError`.
    from datetime import UTC, datetime

    with pytest.raises(ValueError, match='unsupported resource provider'):
        await cap.release(
            ResourceEntry(
                key='k',
                provider='modal',
                owner=ResourceOwner('conversation', 'c'),
                data={'name': 'x', 'daemon_id': 'd'},
                opened_at=datetime(2026, 1, 1, tzinfo=UTC),
            )
        )


async def test_docker_cross_owner_resume_reconciles_unattached_entry_and_blocks_releasing_before_start(
    docker: FakeDocker, container_dir: Path
) -> None:
    """Resuming by `ref` under a DIFFERENT owner (bare `workspace=ref`, forked conversation, run-scoped owner)
    completes attachment so sweeps never kill it; resuming a `releasing` entry fails BEFORE calling `docker start`."""
    from datetime import UTC, datetime, timedelta

    for mode in ('bare', 'fork', 'run-scoped'):
        ledger = _FailingDockerLedger()
        ledger.attach_error = RuntimeError('attach transient on run 1')
        owner1 = ResourceOwner('run' if mode == 'run-scoped' else 'conversation', f'{mode}-orig')
        backend1 = DockerContainerBackend(
            image='alpine:3.21',
            working_dir=str(container_dir),
            ledger=ledger,
            owner=owner1,
        )
        with pytest.raises(ResourceLedgerError, match='attach transient on run 1'):
            await backend1.working_dir()
        assert backend1.ref is not None
        [entry] = await ledger.entries(owner=owner1)
        assert entry.attached is False

        if mode == 'run-scoped':
            cap = DockerContainer(
                image='alpine:3.21',
                working_dir=str(container_dir),
                ledger=ledger,
                resource_owner=lambda ctx: ResourceOwner('run', ctx.run_id or 'other'),
            )
            agent = Agent(TestModel(), capabilities=[cap])
            res2 = await agent.run('continue', run_id='run-2', workspace=backend1.ref)
        elif mode == 'fork':
            # Real fork: pass prior run's message_history with conversation_id='new'.
            cap = DockerContainer(image='alpine:3.21', working_dir=str(container_dir), ledger=ledger)
            agent = Agent(TestModel(), capabilities=[cap])
            res_seed = await agent.run('seed', conversation_id='conv-seed', workspace=backend1.ref)
            res2 = await agent.run(
                'forked',
                message_history=res_seed.all_messages(),
                conversation_id='new',
            )
        else:
            cap = DockerContainer(image='alpine:3.21', working_dir=str(container_dir), ledger=ledger)
            agent = Agent(TestModel(), capabilities=[cap])
            res2 = await agent.run('bare resume', workspace=backend1.ref)

        await res2.workspace.working_dir()
        [reconciled] = await ledger.entries(owner=owner1)
        assert reconciled.attached is True
        assert reconciled.owner == owner1

        future = datetime.now(UTC) + timedelta(hours=2)
        sweep = await sweep_abandoned_resources(ledger, [cap], now=lambda: future)
        assert sweep == ReleaseReport()
        assert backend1.ref.id in docker.containers()

    # Claiming the entry (`releasing=True`) refuses resume BEFORE calling `docker start` on a stopped container!
    (docker.bin_dir / 'containers' / f'{backend1.ref.id}.running').unlink()
    claimed = await ledger.claim_for_release(reconciled.key, expected_revision=reconciled.revision)
    assert claimed is not None
    calls_before = len(docker.calls)
    resumed_claimed = DockerContainerBackend(
        ref=backend1.ref,
        working_dir=str(container_dir),
        ledger=ledger,
        owner=ResourceOwner('conversation', 'other-owner'),
    )
    with pytest.raises(WorkspaceUnavailableError, match='claimed for release'):
        await resumed_claimed.working_dir()
    assert not any(call.startswith('start ') for call in docker.calls[calls_before:])


async def test_docker_ledger_cancelled_create_reopens_closed_entry_on_retry(
    docker: FakeDocker, container_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = InMemoryResourceLedger()
    owner = ResourceOwner('conversation', 'conv-1')
    backend = DockerContainerBackend(
        image='alpine:3.21',
        working_dir=str(container_dir),
        ledger=ledger,
        owner=owner,
    )
    run_started = anyio.Event()
    orig_run = backend._runner.run  # pyright: ignore[reportPrivateUsage]
    block_first_run = True

    async def gated_run(command: object, *args: object, **kwargs: object) -> object:
        nonlocal block_first_run
        if block_first_run and isinstance(command, list) and command[1:2] == ['run']:
            block_first_run = False
            run_started.set()
            await anyio.sleep_forever()
        return await orig_run(command, *args, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(backend._runner, 'run', gated_run)  # pyright: ignore[reportPrivateUsage]
    async with anyio.create_task_group() as group:

        async def _run_create() -> None:
            await backend.working_dir()

        group.start_soon(_run_create)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await run_started.wait()
        group.cancel_scope.cancel()
    assert backend.ref is not None
    first_name = backend.ref.id
    # Simulate a sweeper closing the unattached entry before the retry runs.
    await ledger.close(first_name)
    assert await ledger.entries() == ()

    # Retrying re-opens the ledger entry before creating the container, then attaches it.
    await backend.working_dir()
    [entry] = await ledger.entries(owner=owner)
    assert entry.key == first_name
    assert entry.attached is True


async def test_docker_capability_ledger_release_and_daemon_mismatch(docker: FakeDocker, container_dir: Path) -> None:
    from datetime import UTC, datetime

    ledger = InMemoryResourceLedger()
    cap = DockerContainer(image='alpine:3.21', working_dir=str(container_dir), ledger=ledger)
    agent = Agent(TestModel(), capabilities=[cap])

    res1 = await agent.run('go', conversation_id='conv-docker')
    await res1.workspace.working_dir()

    [entry] = await ledger.entries(owner=ResourceOwner('conversation', 'conv-docker'))
    assert entry.provider == 'docker'
    assert entry.attached is True
    assert res1.workspace.ref is not None
    assert entry.data == {'name': res1.workspace.ref.id, 'daemon_id': 'docker:fake-daemon-1'}
    assert docker.containers() == [res1.workspace.ref.id]

    # Reattaching by ref does not open another ledger entry.
    res2 = await agent.run('again', conversation_id='conv-docker', workspace=res1.workspace.ref)
    await res2.workspace.working_dir()
    assert len(await ledger.entries()) == 1

    # Releasing from a DIFFERENT Docker daemon collects `WorkspaceError` in `report.failed` and leaves entry open!
    (docker.bin_dir / 'daemon-id').write_text('other-host-daemon\n')
    failed_report = await release_owner_resources(ledger, [cap], owner=ResourceOwner('conversation', 'conv-docker'))
    assert len(failed_report.failed) == 1
    assert isinstance(failed_report.failed[0].error, WorkspaceError)
    assert 'docker:fake-daemon-1' in str(failed_report.failed[0].error)
    assert 'docker:other-host-daemon' in str(failed_report.failed[0].error)
    assert len(await ledger.entries()) == 1
    assert docker.containers() == [res1.workspace.ref.id]

    # Back on the matching daemon, `release_owner_resources` removes the container and closes the entry.
    (docker.bin_dir / 'daemon-id').write_text('fake-daemon-1\n')
    report = await release_owner_resources(ledger, [cap], owner=ResourceOwner('conversation', 'conv-docker'))
    assert report == ReleaseReport(released=(entry.key,))
    assert docker.containers() == []
    assert await ledger.entries() == ()

    # Releasing an already-missing container returns `'not_found'`.
    assert await cap.release(entry) == 'not_found'

    with pytest.raises(ValidationError):
        await cap.release(
            ResourceEntry(
                key='k',
                provider='docker',
                owner=ResourceOwner('conversation', 'c'),
                data={'bad': 1},
                opened_at=datetime(2026, 1, 1, tzinfo=UTC),
            )
        )


async def test_docker_destroy_closes_ledger_and_backend_forwards_ledger(
    docker: FakeDocker, container_dir: Path
) -> None:
    ledger = _FailingDockerLedger()
    cap = DockerContainer(image='alpine:3.21', working_dir=str(container_dir), ledger=ledger)
    agent = Agent(TestModel(), capabilities=[cap])

    # Normal create + `destroy(ref)` on a DIFFERENT daemon raises `WorkspaceError` and preserves the ledger entry!
    res = await agent.run('go', conversation_id='conv-destroy')
    await res.workspace.working_dir()
    ref = res.workspace.ref
    assert ref is not None
    [entry] = await ledger.entries()
    assert entry.resource_id == ref.id

    (docker.bin_dir / 'daemon-id').write_text('other-host-daemon\n')
    with pytest.raises(WorkspaceError, match='docker:fake-daemon-1'):
        await cap.destroy(ref)
    [still_open] = await ledger.entries()
    assert still_open.key == entry.key and still_open.releasing is False
    assert docker.containers() == [ref.id]

    # On the matching daemon, `destroy(ref)` removes the container and closes the ledger entry.
    (docker.bin_dir / 'daemon-id').write_text('fake-daemon-1\n')
    await cap.destroy(ref)
    assert docker.containers() == []
    assert await ledger.entries() == ()

    # Destroying again (entry absent) is a quiet no-op.
    await cap.destroy(ref)

    # Per-run callable `self.ledger` raises `UserError` on `backend()` / `destroy()` unless `ledger=` is passed.
    callable_cap: DockerContainer[None] = DockerContainer(image='alpine:3.21', ledger=lambda _ctx: ledger)
    with pytest.raises(UserError, match='explicit `ledger=`'):
        callable_cap.backend(ref)
    with pytest.raises(UserError, match='explicit `ledger=`'):
        await callable_cap.destroy(ref)

    # `backend(ref)` forwards static `self.ledger` without requiring `owner`, reconciling unattached entries
    # and refusing entries claimed for release.
    ledger.attach_error = RuntimeError('attach failed')
    owner = ResourceOwner('conversation', 'conv-outside-run')
    b1 = DockerContainerBackend(image='alpine:3.21', working_dir=str(container_dir), ledger=ledger, owner=owner)
    with pytest.raises(ResourceLedgerError):
        await b1.working_dir()
    assert b1.ref is not None
    [unattached] = await ledger.entries(owner=owner)
    assert unattached.attached is False

    outside = cap.backend(b1.ref)
    await outside.working_dir()
    [reconciled] = await ledger.entries(owner=owner)
    assert reconciled.attached is True and reconciled.resource_id == b1.ref.id

    # Explicit `ledger=` override on `destroy(ref, ledger=...)` closes entry on a plain `DockerContainer()`.
    await DockerContainer().destroy(b1.ref, ledger=ledger)
    assert await ledger.entries() == ()

    # Destroying an unattached Docker entry whose container does not exist YET leaves the claimed entry open
    # so if the daemon creates the container after `destroy()`, `sweep_abandoned_resources` still removes it!
    from datetime import UTC, datetime, timedelta

    late_name = 'pydantic-ai-late-create'
    await ledger.open(
        late_name,
        provider='docker',
        owner=ResourceOwner('conversation', 'conv-late'),
        data={'name': late_name, 'daemon_id': 'docker:fake-daemon-1'},
    )
    await cap.destroy(WorkspaceRef(provider='docker', id=late_name))
    [still_tracked] = await ledger.entries()
    assert still_tracked.key == late_name and still_tracked.releasing is True

    # Simulate the daemon finishing creation of `late_name` AFTER `destroy()` returned!
    (docker.bin_dir / 'containers').mkdir(exist_ok=True)
    (docker.bin_dir / 'containers' / late_name).write_text(str(container_dir))
    (docker.bin_dir / 'containers' / f'{late_name}.labeled').write_text('')
    (docker.bin_dir / 'containers' / f'{late_name}.running').write_text('')
    sweep = await sweep_abandoned_resources(ledger, [cap], now=lambda: datetime.now(UTC) + timedelta(hours=2))
    assert sweep == ReleaseReport(released=(late_name,))
    assert late_name not in docker.containers()
    assert await ledger.entries() == ()

    # Concurrent `attach` during `destroy()` daemon verification retries `claim_for_release` instead of returning
    # silently while the container keeps running; exhausted contention raises `ResourceLedgerError`!
    class _RacyDestroyDockerLedger(InMemoryResourceLedger):
        def __init__(self) -> None:
            super().__init__()
            self.raced = False
            self.always_contend = False

        async def claim_for_release(self, key: str, *, expected_revision: str) -> str | None:
            if self.always_contend:
                return None
            if not self.raced:
                self.raced = True
                # Simulate the creating worker attaching concurrently before our claim lands.
                await self.attach(key, {'name': key, 'daemon_id': 'docker:fake-daemon-1'}, resource_id=key)
                return None
            return await super().claim_for_release(key, expected_revision=expected_revision)

    racy_ledger = _RacyDestroyDockerLedger()
    racy_cap = DockerContainer(image='alpine:3.21', working_dir=str(container_dir), ledger=racy_ledger)
    racy_backend = DockerContainerBackend(
        image='alpine:3.21',
        working_dir=str(container_dir),
        ledger=racy_ledger,
        owner=ResourceOwner('conversation', 'conv-racy-destroy'),
    )
    await racy_backend.working_dir()
    assert racy_backend.ref is not None
    await racy_cap.destroy(racy_backend.ref)
    assert racy_backend.ref.id not in docker.containers()
    assert await racy_ledger.entries() == ()

    # Exhausted claim retries raise `ResourceLedgerError` instead of reporting success.
    racy_ledger.always_contend = True
    await racy_ledger.open(
        'contended-box',
        provider='docker',
        owner=ResourceOwner('conversation', 'conv-cont'),
        data={'name': 'contended-box', 'daemon_id': 'docker:fake-daemon-1'},
    )
    with pytest.raises(ResourceLedgerError, match='concurrent updates'):
        await racy_cap.destroy(WorkspaceRef(provider='docker', id='contended-box'))


async def test_docker_daemon_identity_remove_and_ledger_error_branches(
    docker: FakeDocker, container_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover daemon identity parsing, Podman host anchor, `remove_container` error paths, and ledger errors."""
    from pydantic_ai.workspaces import CommandResult
    from pydantic_ai_harness.docker_container._backend import (
        _daemon_id,  # pyright: ignore[reportPrivateUsage]
        _local_machine_id,  # pyright: ignore[reportPrivateUsage]
        _parse_daemon_identity,  # pyright: ignore[reportPrivateUsage]
        _podman_host_anchor,  # pyright: ignore[reportPrivateUsage]
        _version_is_podman,  # pyright: ignore[reportPrivateUsage]
        remove_container,
    )
    from pydantic_ai_harness.resource_ledger import ResourceEntryClosedError, ResourceKeyConflictError

    # 1. `_local_machine_id` covers both machine-id present, empty, and OSError fallback.
    calls = iter(['', 'linux-machine-id\n'])

    def _fake_read_text(_self: Path, **_kw: object) -> str:
        return next(calls)

    def _fail_read_text(_self: Path, **_kw: object) -> str:
        raise OSError('no file')

    monkeypatch.setattr(Path, 'read_text', _fake_read_text)
    assert _local_machine_id() == 'linux-machine-id'
    monkeypatch.setattr(Path, 'read_text', _fail_read_text)
    assert len(_local_machine_id()) == 12
    monkeypatch.undo()

    # 2. `_podman_host_anchor` handles remote URLs (stripping userinfo), missing port, invalid port, and local sockets.
    with monkeypatch.context() as patch:
        patch.delenv('CONTAINER_HOST', raising=False)
        patch.setenv('DOCKER_HOST', 'ssh://secret:pass@remote.example.com:2222/run/podman.sock')
        assert _podman_host_anchor(WorkspaceError) == 'ssh://remote.example.com:2222/run/podman.sock'
        patch.setenv('DOCKER_HOST', 'ssh://remote.example.com/run/podman.sock')
        assert _podman_host_anchor(WorkspaceError) == 'ssh://remote.example.com/run/podman.sock'
        patch.setenv('DOCKER_HOST', 'tcp://remote.example.com:999999')
        with pytest.raises(WorkspaceError, match='invalid port'):
            _podman_host_anchor(WorkspaceError)

    # 3. `_version_is_podman` & `_parse_daemon_identity` cover Podman Platform, Components, missing Name/Root, and empty info.
    assert _version_is_podman(None) is False
    assert _version_is_podman({'Server': 'not-a-dict'}) is False
    assert _version_is_podman({'Server': {}}) is False
    assert _version_is_podman({'Server': {'Platform': {'Name': 'Podman Engine'}}}) is True
    assert _version_is_podman({'Server': {'Components': ['skip', {'Name': 'Other'}, {'Name': 'Podman API'}]}}) is True
    assert _version_is_podman({'Server': {'Components': [{'Name': 'Engine'}]}}) is False
    assert _parse_daemon_identity({'store': {}, 'host': {}}) is None
    assert _parse_daemon_identity({'ID': 'ephemeral'}, version={'Server': {'Platform': {'Name': 'Podman'}}}) is None
    assert _parse_daemon_identity({}) is None

    # 4. `_daemon_id` handles non-zero exit, invalid JSON, non-dict JSON on both `info` and `version`, and empty identity.
    class _StubRunner:
        def __init__(self, responses: list[CommandResult]) -> None:
            self._responses = iter(responses)

        async def run(self, _cmd: object) -> CommandResult:
            return next(self._responses)

    for bad_responses, match in [
        ([CommandResult(exit_code=1, stdout='', stderr='boom')], 'could not identify container daemon'),
        ([CommandResult(exit_code=0, stdout='{bad', stderr='')], 'could not parse'),
        ([CommandResult(exit_code=0, stdout='[]', stderr='')], 'stable daemon identity'),
        (
            [
                CommandResult(exit_code=0, stdout='{"ID": "d1"}', stderr=''),
                CommandResult(exit_code=1, stdout='', stderr='ver fail'),
            ],
            'version',
        ),
        (
            [
                CommandResult(exit_code=0, stdout='{"ID": "d1"}', stderr=''),
                CommandResult(exit_code=0, stdout='{bad', stderr=''),
            ],
            'version',
        ),
        (
            [
                CommandResult(exit_code=0, stdout='{"ID": "d1"}', stderr=''),
                CommandResult(exit_code=0, stdout='[]', stderr=''),
            ],
            'version',
        ),
        ([CommandResult(exit_code=0, stdout='{}', stderr='')], 'stable daemon identity'),
    ]:
        with pytest.raises(WorkspaceError, match=match):
            await _daemon_id(_StubRunner(bad_responses), 'docker', WorkspaceError)  # pyright: ignore[reportArgumentType]

    # 5. `remove_container` maps `docker rm` missing race to `'not_found'` and other errors to `WorkspaceError`.
    missing_rm = _StubRunner(
        [
            CommandResult(exit_code=0, stdout='true true\n', stderr=''),
            CommandResult(exit_code=1, stdout='', stderr='Error: No such container: box-1'),
        ]
    )
    with monkeypatch.context() as patch:
        patch.setattr('pydantic_ai_harness.docker_container._backend._runner', lambda: missing_rm)
        assert await remove_container('box-1') == 'not_found'
    err_rm = _StubRunner(
        [
            CommandResult(exit_code=0, stdout='true true\n', stderr=''),
            CommandResult(exit_code=1, stdout='', stderr='permission denied'),
        ]
    )
    with monkeypatch.context() as patch:
        patch.setattr('pydantic_ai_harness.docker_container._backend._runner', lambda: err_rm)
        with pytest.raises(WorkspaceError, match='permission denied'):
            await remove_container('box-1')

    # 6. `_check_resumed_not_releasing`, `_reconcile_resumed_ledger`, and `_create` ledger error mappings.
    class _ErrorDockerLedger(_FailingDockerLedger):
        def __init__(self) -> None:
            super().__init__()
            self.get_error: Exception | None = None

        async def get(self, key: str) -> ResourceEntry | None:
            if self.get_error is not None:
                raise self.get_error
            return await super().get(key)

    err_ledger = _ErrorDockerLedger()
    owner = ResourceOwner('conversation', 'err-docker')
    b_live = DockerContainerBackend(image='alpine:3.21', working_dir=str(container_dir))
    await b_live.working_dir()
    assert b_live.ref is not None
    await err_ledger.open(b_live.ref.id, provider='docker', owner=owner, data={'name': b_live.ref.id})

    err_ledger.get_error = RuntimeError('get db down')
    with pytest.raises(ResourceLedgerError, match='get db down'):
        await DockerContainerBackend(ref=b_live.ref, working_dir=str(container_dir), ledger=err_ledger).working_dir()
    err_ledger.get_error = None

    resumed_err_backend = DockerContainerBackend(ref=b_live.ref, working_dir=str(container_dir), ledger=err_ledger)
    err_ledger.attach_error = RuntimeError('attach db blip')
    with pytest.raises(ResourceLedgerError, match='attach db blip'):
        await resumed_err_backend.working_dir()
    # Second call reuses `_daemon_id_cache` and hits `ResourceEntryClosedError` -> `WorkspaceUnavailableError`.
    err_ledger.attach_error = ResourceEntryClosedError('closed mid-resume')
    with pytest.raises(WorkspaceUnavailableError, match='was closed'):
        await resumed_err_backend.working_dir()
    err_ledger.attach_error = None

    err_ledger.open_error = ResourceKeyConflictError('duplicate key')
    with pytest.raises(ResourceKeyConflictError, match='duplicate key'):
        await DockerContainerBackend(
            image='alpine:3.21', working_dir=str(container_dir), ledger=err_ledger, owner=owner
        ).working_dir()
    err_ledger.open_error = ResourceEntryClosedError('already claimed')
    with pytest.raises(WorkspaceUnavailableError, match='claimed for release'):
        await DockerContainerBackend(
            image='alpine:3.21', working_dir=str(container_dir), ledger=err_ledger, owner=owner
        ).working_dir()
