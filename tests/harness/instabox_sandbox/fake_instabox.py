"""Controllable fake for the `instabox-sdk` (0.5.16) boundary.

Uses the real `instabox` dataclasses and exception classes so `isinstance` and attribute checks in
`InstaboxSandboxBackend` run against the exact SDK types.

Commands run as real host subprocesses under `host_root` in their own process group (`start_new_session=True`),
returning as soon as the direct process exits even if a background child holds stdout/stderr open.
File operations mirror InstaBox's server file routes (`PUT /v1/machines/{id}/files` and
`GET /v1/machines/{id}/files/content`), including symlink following, `not_a_file` on directories and FIFOs,
`parent_not_dir` when an ancestor is a regular file, and `permission_denied` on unreadable/unwritable files.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import signal
import stat
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from instabox import (
    DEFAULT_TEMPLATE,
    APIConnectionError,
    APIError,
    AuthenticationError,
    ConflictError,
    ErrorInfo,
    ExecResult,
    FileEntry,
    FileWritten,
    InstaboxError,
    Machine,
    MachineSpec,
    NotFoundError,
    Operation,
    PermissionDeniedError,
)

# Output written after process exit is drained briefly, then dropped (mirroring boxd/guest behavior).
_DRAIN_GRACE = 0.05
_SAFE_HOST_ENV_KEYS = ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LC_CTYPE', 'TMPDIR')


def _not_found(machine_id: str) -> NotFoundError:
    return NotFoundError(f'sandbox {machine_id!r} not found', code='not_found', status=404)


def _not_running(machine: FakeMachine) -> ConflictError:
    return ConflictError(
        f'sandbox {machine.id} is {machine.state}, not running',
        code='machine_not_running',
        status=409,
    )


def _start_stdin_thread(
    proc: subprocess.Popen[bytes], stdin: str | bytes | bytearray | memoryview | None
) -> threading.Thread | None:
    if stdin is None or proc.stdin is None:
        return None
    raw_stdin = stdin.encode('utf-8') if isinstance(stdin, str) else bytes(stdin)

    def _write_stdin(pipe: Any, data: bytes) -> None:
        with suppress(BrokenPipeError, OSError):
            if data:
                pipe.write(data)
            pipe.close()

    thread = threading.Thread(target=_write_stdin, args=(proc.stdin, raw_stdin), daemon=True)
    thread.start()
    return thread


def _base_env() -> dict[str, str]:
    env = {key: value for key in _SAFE_HOST_ENV_KEYS if (value := os.environ.get(key)) is not None}
    env.setdefault('PATH', '/usr/local/bin:/usr/bin:/bin')
    return env


@dataclass
class FakeMachine:
    id: str
    name: str
    state: str = 'running'
    ready: bool = True
    template_id: str = DEFAULT_TEMPLATE
    snapshot_id: str = ''
    vcpus: int = 2
    mem_mib: int = 4096
    persistent_disk_gib: int = 20
    org_id: str = 'org_test'
    metadata: dict[str, str] = field(default_factory=dict[str, str])
    last_error: ErrorInfo | None = None
    create_kwargs: dict[str, Any] = field(default_factory=dict[str, Any])
    operation_id: str | None = None
    resumes: int = 0
    processes: list[subprocess.Popen[bytes]] = field(default_factory=list[subprocess.Popen[bytes]])

    def record(self) -> Machine:
        return Machine(
            id=self.id,
            name=self.name,
            state=self.state,
            desired_state='running' if self.state == 'running' else self.state,
            template_id=self.template_id,
            template_version='latest',
            spec=MachineSpec(
                vcpus=self.vcpus,
                mem_mib=self.mem_mib,
                persistent_disk_gib=self.persistent_disk_gib,
            ),
            ready=self.ready,
            metadata=dict(self.metadata),
            org_id=self.org_id,
            operation_id=self.operation_id,
            last_error=self.last_error,
            created_at='2026-12-01T00:00:00Z',
            raw={'id': self.id, 'name': self.name, 'state': self.state},
            snapshot_id=self.snapshot_id,
            guest_user='instabox',
        )


def _read_pipe(pipe: Any, target: bytearray) -> None:
    try:
        while chunk := pipe.read(65536):
            target.extend(chunk)
    except ValueError:  # pragma: lax no cover - closed pipe
        pass


class FakeMachines:
    def __init__(self, owner: FakeInstabox) -> None:
        self._owner = owner

    def create(
        self,
        name: str | None = None,
        *,
        template: str | None = None,
        snapshot_id: str | None = None,
        vcpus: int | None = None,
        mem_mib: int | None = None,
        persistent_disk_gib: int | None = None,
        metadata: Mapping[str, str] | None = None,
        org_id: str | None = None,
        auto_suspend_after_seconds: int | None = None,
        archive_seconds: int | None = None,
        delete_after_seconds: int | None = None,
        desired_state: str | None = None,
        fail_fast: bool = False,
        accept_minimum_lease: bool = False,
        model: str | None = None,
        gpu: str | None = None,
        queue: bool = False,
        queue_max_wait_seconds: int | None = None,
        wait: bool = True,
        timeout: float = 600,
        idempotency_key: str | None = None,
    ) -> Machine:
        del archive_seconds, desired_state, fail_fast, accept_minimum_lease, model, queue, queue_max_wait_seconds
        del timeout
        owner = self._owner
        owner.check_call()
        owner.create_names.append(name)
        if owner.create_gate is not None:
            owner.create_gate.wait()
        if owner.create_errors:
            raise owner.create_errors.pop(0)
        if idempotency_key and idempotency_key in owner.idempotency_machines:
            return owner.idempotency_machines[idempotency_key].record()
        if name and any(m.name == name and m.state != 'deleted' for m in owner.machines.values()):
            raise ConflictError(f'sandbox name {name!r} already exists', code='already_exists', status=409)
        if snapshot_id is not None and owner.snapshots is not None and snapshot_id not in owner.snapshots:
            raise NotFoundError(f'snapshot {snapshot_id!r} not found', code='not_found', status=404)
        kwargs: dict[str, Any] = {
            'template': template,
            'snapshot_id': snapshot_id,
            'vcpus': vcpus,
            'mem_mib': mem_mib,
            'persistent_disk_gib': persistent_disk_gib,
            'metadata': dict(metadata) if metadata is not None else None,
            'org_id': org_id,
            'auto_suspend_after_seconds': auto_suspend_after_seconds,
            'delete_after_seconds': delete_after_seconds,
            'gpu': gpu,
        }
        machine = owner.add(
            name=name,
            state='running' if wait else 'creating',
            ready=wait,
            template_id=template or DEFAULT_TEMPLATE,
            snapshot_id=snapshot_id or '',
            vcpus=vcpus or 2,
            mem_mib=mem_mib or 4096,
            persistent_disk_gib=persistent_disk_gib or 20,
            org_id=org_id or 'org_test',
            metadata=dict(metadata) if metadata is not None else {},
            create_kwargs=kwargs,
            operation_id=None if wait else f'op_create_{len(owner.machines) + 1}',
        )
        if idempotency_key:
            owner.idempotency_machines[idempotency_key] = machine
        return machine.record()

    def wait_ready(self, machine_id: str, *, timeout: float = 300) -> Machine:
        del timeout
        owner = self._owner
        owner.check_call()
        if owner.wait_ready_errors:
            raise owner.wait_ready_errors.pop(0)
        machine = owner.find(machine_id)
        if machine.state in ('deleted', 'deleting', 'error'):
            raise APIError(f'sandbox is {machine.state}', code=f'machine_{machine.state}')
        machine.state = 'running'
        machine.ready = True
        machine.operation_id = None
        return machine.record()

    def get(self, machine_id: str) -> Machine:
        owner = self._owner
        owner.check_call()
        if owner.get_errors:
            raise owner.get_errors.pop(0)
        machine = owner.find(machine_id)
        if machine.state == 'deleted' and owner.hide_deleted:
            raise _not_found(machine_id)
        return machine.record()

    def ensure_running(
        self,
        machine_id: str,
        *,
        accept_minimum_lease: bool = False,
        timeout: float = 600,
    ) -> Machine:
        del accept_minimum_lease
        owner = self._owner
        owner.ensure_running_timeouts.append(timeout)
        owner.check_call()
        if owner.ensure_running_gate is not None:
            owner.ensure_running_gate.wait()
        if owner.ensure_running_errors:
            raise owner.ensure_running_errors.pop(0)
        machine = owner.find(machine_id)
        if machine.state in ('deleted', 'deleting'):
            raise _not_found(machine_id)
        if machine.state == 'error':
            raise APIError('sandbox is in error state', code='machine_error', status=409)
        if not (machine.state == 'running' and machine.ready):
            machine.state = 'running'
            machine.ready = True
            machine.resumes += 1
        return machine.record()

    def delete(
        self,
        machine_id: str,
        *,
        confirm: str | None = None,
        now: bool = False,
        wait: bool = True,
        timeout: float = 600,
        idempotency_key: str | None = None,
    ) -> Operation:
        del now, wait, timeout, idempotency_key
        owner = self._owner
        owner.check_call()
        if owner.delete_errors:
            raise owner.delete_errors.pop(0)
        machine = owner.find(machine_id)
        if machine.state == 'deleted':
            raise _not_found(machine_id)
        expected_confirm = machine_id if confirm is None else confirm
        if expected_confirm not in (machine.id, machine.name):
            raise ConflictError(
                'confirm must match machine id or name',
                code='delete_confirmation_required',
                status=409,
            )
        owner.delete_confirms.append((machine.id, confirm))
        machine.state = 'deleted'
        machine.ready = False
        for proc in machine.processes:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
        return Operation(
            id=f'op_del_{machine.id}',
            machine_id=machine.id,
            type='delete',
            state='succeeded',
            phase='done',
            error=None,
            machine=None,
            raw={'id': f'op_del_{machine.id}', 'machineId': machine.id, 'state': 'succeeded'},
        )

    def exec(
        self,
        machine_id: str,
        command: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        stdin: str | bytes | bytearray | memoryview | None = None,
        timeout: int = 60,
    ) -> ExecResult:
        owner = self._owner
        owner.check_call()
        if owner.exec_errors:
            raise owner.exec_errors.pop(0)
        machine = owner.find(machine_id)
        if machine.state == 'deleted':
            raise _not_found(machine_id)
        if machine.state in ('stopped', 'suspended') or not machine.ready:
            raise _not_running(machine)
        if machine.state in ('deleting', 'error'):
            raise APIError(f'sandbox is {machine.state}', code=f'machine_{machine.state}', status=409)
        owner.exec_calls.append((machine.id, command, cwd, dict(env) if env else None, timeout))
        if owner.force_exec_result is not None:
            return owner.force_exec_result

        argv: list[str]
        if isinstance(command, str):
            argv = ['bash', '-lc', command]
        else:
            argv = list(command)

        proc_env = _base_env()
        if env:
            proc_env.update(env)

        proc = subprocess.Popen(
            argv,
            cwd=cwd or (str(owner.host_root) if owner.host_root is not None else None),
            env=proc_env,
            stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            start_new_session=True,
        )
        machine.processes.append(proc)
        if machine.state == 'deleted':  # pragma: lax no cover - race with concurrent delete
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)

        stdout_buf = bytearray()
        stderr_buf = bytearray()
        out_thread = threading.Thread(target=_read_pipe, args=(proc.stdout, stdout_buf), daemon=True)
        err_thread = threading.Thread(target=_read_pipe, args=(proc.stderr, stderr_buf), daemon=True)
        out_thread.start()
        err_thread.start()
        in_thread = _start_stdin_thread(proc, stdin)

        timed_out = False
        sig_name = ''
        try:
            returncode = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            sig_name = 'SIGKILL'
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            returncode = 124
            with suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=2)

        for thread in (in_thread, out_thread, err_thread):
            if thread is not None:
                thread.join(timeout=_DRAIN_GRACE)

        if machine.state in ('deleted', 'deleting', 'error'):
            raise APIConnectionError(f'lost connection to sandbox {machine.id}: sandbox was {machine.state}')

        if not timed_out and returncode < 0:
            sig_num = -returncode
            try:
                sig_name = signal.Signals(sig_num).name
            except ValueError:  # pragma: no cover
                sig_name = str(sig_num)
            returncode = 128 + sig_num

        stdout_text = stdout_buf.decode('utf-8', errors='replace')
        stderr_text = stderr_buf.decode('utf-8', errors='replace')
        return ExecResult(
            stdout=stdout_text,
            stderr=stderr_text,
            exit_code=returncode,
            timed_out=timed_out,
            truncated=owner.truncate_output,
            signal=sig_name,
        )


class FakeFiles:
    def __init__(self, owner: FakeInstabox) -> None:
        self._owner = owner

    def _resolve(self, path: str) -> str:
        if os.path.isabs(path):
            return path
        assert self._owner.host_root is not None
        return str(self._owner.host_root / path)

    def _check_running(self, machine_id: str) -> FakeMachine:
        owner = self._owner
        owner.check_call()
        machine = owner.find(machine_id)
        if machine.state == 'deleted':
            raise _not_found(machine_id)
        if machine.state in ('stopped', 'suspended') or not machine.ready:
            raise _not_running(machine)
        return machine

    def read_bytes(
        self,
        machine_id: str,
        path: str,
        *,
        max_bytes: int | None = None,
        timeout: float = 300,
    ) -> bytes:
        del timeout
        owner = self._owner
        if owner.file_read_errors:
            raise owner.file_read_errors.pop(0)
        self._check_running(machine_id)
        resolved = self._resolve(path)
        owner.file_reads.append(resolved)
        try:
            st = os.stat(resolved)
        except FileNotFoundError as error:
            raise NotFoundError(f'{path} does not exist', code='not_found', status=404) from error
        except NotADirectoryError as error:
            raise NotFoundError(f'{path} does not exist', code='not_found', status=404) from error
        except PermissionError as error:
            raise PermissionDeniedError(
                f'permission denied reading {path}', code='permission_denied', status=403
            ) from error
        if not stat.S_ISREG(st.st_mode):
            raise ConflictError(f'{path} is a directory or not a regular file', code='not_a_file', status=409)
        if max_bytes is not None and st.st_size > max_bytes:
            raise APIError(
                f'{path} is larger than the {max_bytes}-byte limit (max_bytes) of files.read',
                code='file_too_large',
            )
        try:
            with open(resolved, 'rb') as file:
                return file.read()
        except PermissionError as error:
            raise PermissionDeniedError(
                f'permission denied reading {path}', code='permission_denied', status=403
            ) from error

    def write(
        self,
        machine_id: str,
        path: str,
        data: str | bytes | bytearray | memoryview,
        *,
        mode: str | None = None,
        parents: bool = True,
        timeout: float = 300,
    ) -> FileWritten:
        del timeout
        owner = self._owner
        if owner.file_write_errors:
            raise owner.file_write_errors.pop(0)
        self._check_running(machine_id)
        resolved = self._resolve(path)
        owner.file_writes.append(resolved)
        raw = data.encode('utf-8') if isinstance(data, str) else bytes(data)

        # Follow symlink to target, matching InstaBox's `guestWritePrepScript`.
        target = os.path.realpath(resolved) if os.path.islink(resolved) else resolved
        if os.path.exists(target) and not os.path.isfile(target):
            raise ConflictError(f'{path} is a directory or not a regular file', code='not_a_file', status=409)

        parent = os.path.dirname(target)
        if parent and not os.path.isdir(parent):
            if os.path.exists(parent):
                raise ConflictError(f'{parent} is not a directory', code='not_a_file', status=409)
            if not parents:
                raise NotFoundError(f'directory {parent} does not exist', code='missing_parent', status=404)
            try:
                os.makedirs(parent, exist_ok=True)
            except NotADirectoryError as error:
                raise ConflictError(f'{parent} is not a directory', code='not_a_file', status=409) from error
            except PermissionError as error:
                raise PermissionDeniedError(
                    f'permission denied writing {path}', code='permission_denied', status=403
                ) from error

        created = not os.path.exists(target)
        try:
            with open(target, 'wb') as file:
                file.write(raw)
        except IsADirectoryError as error:
            raise ConflictError(
                f'{path} is a directory or not a regular file', code='not_a_file', status=409
            ) from error
        except NotADirectoryError as error:
            raise ConflictError(f'{parent} is not a directory', code='not_a_file', status=409) from error
        except PermissionError as error:
            raise PermissionDeniedError(
                f'permission denied writing {path}', code='permission_denied', status=403
            ) from error

        if mode:
            os.chmod(target, int(mode, 8))

        return FileWritten(
            path=target,
            size=len(raw),
            sha256=hashlib.sha256(raw).hexdigest(),
            mode=mode or '0644',
            created=created,
        )

    def list(self, machine_id: str, path: str) -> list[FileEntry]:
        self._check_running(machine_id)
        resolved = self._resolve(path)
        if not os.path.isdir(resolved):
            raise InstaboxError(f'not a directory: {path}')
        entries: list[FileEntry] = []
        for name in sorted(os.listdir(resolved)):
            full = os.path.join(resolved, name)
            st = os.lstat(full)
            kind = 'dir' if stat.S_ISDIR(st.st_mode) else ('symlink' if stat.S_ISLNK(st.st_mode) else 'file')
            entries.append(
                FileEntry(
                    name=name,
                    type=kind,
                    size=st.st_size,
                    mode=oct(stat.S_IMODE(st.st_mode)),
                    mod_time='',
                    target=os.readlink(full) if kind == 'symlink' else '',
                )
            )
        return entries

    def exists(self, machine_id: str, path: str) -> bool:
        self._check_running(machine_id)
        return os.path.exists(self._resolve(path))

    def remove(self, machine_id: str, path: str) -> None:
        self._check_running(machine_id)
        resolved = self._resolve(path)
        if os.path.isdir(resolved) and not os.path.islink(resolved):
            shutil.rmtree(resolved)
        elif os.path.lexists(resolved):
            os.unlink(resolved)


class FakeOperations:
    def __init__(self, owner: FakeInstabox) -> None:
        self._owner = owner

    def wait(self, operation_id: str, *, timeout: float = 600) -> Operation:
        del timeout
        owner = self._owner
        owner.check_call()
        if owner.operation_wait_errors:
            raise owner.operation_wait_errors.pop(0)
        return Operation(
            id=operation_id,
            machine_id='',
            type='create',
            state='succeeded',
            phase='done',
            error=None,
            machine=None,
            raw={'id': operation_id, 'state': 'succeeded'},
        )


class FakeClient:
    """`instabox.Client`, opened from the environment or passed in."""

    def __init__(self, owner: FakeInstabox, *, api_key: str | None = None) -> None:
        self._owner = owner
        self._api_key = api_key
        self.machines = FakeMachines(owner)
        self.operations = FakeOperations(owner)
        self.files = FakeFiles(owner)
        self.closes = 0

    @property
    def closed(self) -> bool:
        return self.closes > 0

    def close(self) -> None:
        self.closes += 1
        if self._owner.close_error is not None:
            raise self._owner.close_error


class FakeInstabox:
    """The fake SDK's control surface: sandboxes, clients, calls, and injected failures."""

    def __init__(self) -> None:
        self.machines: dict[str, FakeMachine] = {}
        self.idempotency_machines: dict[str, FakeMachine] = {}
        self.clients: list[FakeClient] = []
        self.snapshots: set[str] | None = None
        self.host_root: Path | None = None
        self.create_names: list[str | None] = []
        self.delete_confirms: list[tuple[str, str | None]] = []
        self.exec_calls: list[tuple[str, str | Sequence[str], str | None, dict[str, str] | None, int]] = []
        self.file_reads: list[str] = []
        self.file_writes: list[str] = []
        self.missing_api_key = False
        self.reject_credentials = False
        self.hide_deleted = True
        self.truncate_output = False
        self.force_exec_result: ExecResult | None = None
        self.create_errors: list[Exception] = []
        self.operation_wait_errors: list[Exception] = []
        self.wait_ready_errors: list[Exception] = []
        self.get_errors: list[Exception] = []
        self.ensure_running_errors: list[Exception] = []
        self.ensure_running_timeouts: list[float] = []
        self.ensure_running_gate: threading.Event | None = None
        self.delete_errors: list[Exception] = []
        self.exec_errors: list[Exception] = []
        self.file_read_errors: list[Exception] = []
        self.file_write_errors: list[Exception] = []
        self.close_error: Exception | None = None
        self.create_gate: threading.Event | None = None

    def client(self, api_key: str | None = None, *, base_url: str | None = None, timeout: float = 30.0) -> FakeClient:
        del base_url, timeout
        if self.missing_api_key:
            raise AuthenticationError('no API key: pass api_key or set INSTABOX_API_KEY', code='missing_api_key')
        client = FakeClient(self, api_key=api_key)
        self.clients.append(client)
        return client

    def add(
        self,
        *,
        name: str | None = None,
        state: str = 'running',
        ready: bool | None = None,
        template_id: str = DEFAULT_TEMPLATE,
        snapshot_id: str = '',
        vcpus: int = 2,
        mem_mib: int = 4096,
        persistent_disk_gib: int = 20,
        org_id: str = 'org_test',
        metadata: dict[str, str] | None = None,
        last_error: ErrorInfo | None = None,
        create_kwargs: dict[str, Any] | None = None,
        operation_id: str | None = None,
    ) -> FakeMachine:
        machine_id = f'm_{len(self.machines) + 1}'
        machine = FakeMachine(
            id=machine_id,
            name=name or machine_id,
            state=state,
            ready=(state == 'running') if ready is None else ready,
            template_id=template_id,
            snapshot_id=snapshot_id,
            vcpus=vcpus,
            mem_mib=mem_mib,
            persistent_disk_gib=persistent_disk_gib,
            org_id=org_id,
            metadata=metadata or {},
            last_error=last_error,
            create_kwargs=create_kwargs or {},
            operation_id=operation_id,
        )
        self.machines[machine_id] = machine
        return machine

    def find(self, machine_id: str) -> FakeMachine:
        for machine in self.machines.values():
            if machine_id in (machine.id, machine.name):
                return machine
        raise _not_found(machine_id)

    def check_call(self) -> None:
        if self.reject_credentials:
            raise AuthenticationError('invalid or expired API key', code='unauthenticated', status=401)

    @property
    def only(self) -> FakeMachine:
        (machine,) = self.machines.values()
        return machine

    def reap(self) -> None:
        """Kill any subprocess left running after a test ends."""
        deadline = time.monotonic() + 5.0
        for machine in self.machines.values():
            for proc in machine.processes:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                remaining = max(0.05, deadline - time.monotonic())
                with suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=remaining)
                for pipe in (proc.stdin, proc.stdout, proc.stderr):
                    if pipe is not None:
                        with suppress(OSError):
                            pipe.close()
