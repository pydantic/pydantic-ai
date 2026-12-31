"""Private helpers shared by workspace provider backends."""

from __future__ import annotations

import asyncio
import hashlib
import math
import posixpath
import re
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from typing import TypeVar
from uuid import uuid4

import anyio

from pydantic_ai._run_context import get_current_run_context
from pydantic_ai._telemetry import open_core_span
from pydantic_ai.durable_exec._workspace import workspace_create_token
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import Authority
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceCommand, WorkspaceRef, WorkspaceTimeoutError
from pydantic_ai.workspaces._authority_paths import with_path_authority
from pydantic_ai_harness.resource_ledger import (
    ResourceEntry,
    ResourceLedger,
    ResourceLedgerError,
    ResourceOwner,
)

# Optional, not a dependency: it used to arrive only transitively, and AnyIO dropped it in 4.12.
try:
    import sniffio as _sniffio
except ModuleNotFoundError:  # pragma: no cover - exercised by the clean-import test in a subprocess
    _sniffio = None

_T = TypeVar('_T')


def safe_credential_reason(error: Exception) -> str:
    """Classify a provider credential rejection without copying its possibly secret-bearing text."""
    message = str(error).lower()
    # Provider errors can embed the rejected token; emit only fixed labels.
    if 'malformed' in message or 'invalid format' in message:
        return 'API key is malformed'
    if 'expired' in message:
        return 'Credential expired'
    if 'missing' in message or 'not configured' in message:
        return 'Credential missing'
    return 'Credentials rejected'


def running_on_asyncio() -> bool:
    """Whether the caller runs on asyncio rather than Trio.

    Inspired by AnyIO's private `current_async_library`. With `sniffio` installed, ask it: Trio records itself
    there, so the answer holds even for Trio guest mode on an asyncio loop. Without it, Trio cannot be running,
    because Trio depends on `sniffio`, so a running asyncio loop means asyncio. If Trio ever drops `sniffio`,
    only guest mode would be misread, as AnyIO would misread it too.
    """
    if _sniffio is None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return False
        return True
    try:
        return _sniffio.current_async_library() == 'asyncio'
    except _sniffio.AsyncLibraryNotFoundError:
        return False


def require_asyncio(message: str) -> None:
    """Raise `UserError` with `message` unless the caller runs on asyncio."""
    if not running_on_asyncio():
        raise UserError(message)


def reject_defer_loading(owner: str, defer_loading: bool) -> None:
    """Raise `UserError` if the workspace capability `owner` is set to load deferred.

    Core picks the run's workspace from the always-on capabilities only.
    """
    if defer_loading:
        raise UserError(
            f'`{owner}` does not support `defer_loading=True`: '
            'the workspace is selected before deferred capabilities load.'
        )


def check_provider(ref: WorkspaceRef, provider: str) -> None:
    """Raise `ValueError` unless `ref` names a workspace of `provider`."""
    if ref.provider != provider:
        raise ValueError(f'unsupported workspace provider {ref.provider!r}; expected {provider!r}')


@contextmanager
def lifecycle_span(backend: WorkspaceBackend, provider: str, *, attach: bool) -> Generator[None]:
    """Trace the backend creating its environment, or attaching to the one its `ref` names, as `workspace create` or `workspace attach`.

    Opened on the run making the call, like the `workspace {operation}` span of the call that needed the
    environment, which it nests under. A backend wraps all of its startup in it (building its client, creating or
    reconnecting, making `working_dir`), so its duration is the whole startup cost and the rest of the call's
    span is the operation itself. Outside a run, such as on `result.workspace` after it, it records nothing; under Temporal, a call on
    `result.workspace` runs in an activity on the saved run context, so it is recorded there.
    The id is read from `backend.ref` at the end, so the block should end once the backend has recorded its ref.
    """
    run = get_current_run_context()
    if run is None:
        yield
        return
    with open_core_span(run, 'workspace attach' if attach else 'workspace create') as span:
        try:
            yield
        finally:
            if span.is_recording():
                span.set_attribute('pydantic_ai.workspace.provider', provider)
                if (ref := backend.ref) is not None:
                    span.set_attribute('pydantic_ai.workspace.id', ref.id)


def new_create_name() -> str:
    """The name for a sandbox a backend is about to create: `pydantic-ai-` and 32 hex digits.

    Inside a durable `ensure` whose engine draws a replay-stable token, the name is derived from it, so a
    retry of that `ensure`, in another worker included, finds the sandbox an earlier attempt created
    instead of creating a second one. The token is hashed so the name fits the providers' name rules.
    Anywhere else the name is random.
    """
    if (token := workspace_create_token()) is None:
        return f'pydantic-ai-{uuid4().hex}'
    return f'pydantic-ai-{hashlib.sha256(token.encode()).hexdigest()[:32]}'


# asyncio holds only weak references to tasks, so a detached stop needs a strong one until it ends.
_pending_stops: set[asyncio.Task[None]] = set()
# Extra wait past the stop grace so a stop cut off at the deadline can finish its cleanup.
_STOP_SETTLE = 0.5


async def stop_shielded(stop: Callable[[], Awaitable[object]], *, grace: float = 2.0) -> None:
    """Attempt to stop a command under cancellation without cancelling its shared sandbox."""

    async def best_effort_stop() -> None:
        try:
            await stop()
        except Exception:
            # Preserve the command timeout/cancellation if a provider's stop request fails.
            pass

    if running_on_asyncio():

        async def bounded_stop() -> None:
            with anyio.move_on_after(grace, shield=True):
                await best_effort_stop()

        # asyncio-only on purpose: a native task.cancel() bypasses AnyIO shields and would cancel an
        # AnyIO task-group child with its caller, and AnyIO has no detached task. This child owns
        # its own grace even if a second cancel interrupts the caller waiting for it.
        child = asyncio.create_task(bounded_stop())
        _pending_stops.add(child)
        child.add_done_callback(_pending_stops.discard)
        # The child already bounds itself by `grace`; the margin lets its cleanup (e.g. a
        # provider's "may still be running" log) finish before we return, instead of racing it.
        try:
            with anyio.move_on_after(grace + _STOP_SETTLE, shield=True):
                await asyncio.shield(child)
        except asyncio.CancelledError:
            # A native cancel thrown into this wait takes as `__context__` the exception each frame the
            # throw resumes is handling, here the cancellation that started this stop. AnyIO cancel scopes
            # follow `__context__` and would claim it as their own. Re-raised from a step that resumed
            # normally, it keeps no such context. The shield stops the caller's cancelled scope from
            # cancelling every checkpoint; a repeated native cancel folds into this one.
            with anyio.CancelScope(shield=True):
                while True:
                    try:
                        await asyncio.sleep(0)  # noqa: TID251  (not converted to anyio yet)
                    except asyncio.CancelledError:
                        continue
                    break
            raise
    else:
        with anyio.move_on_after(grace, shield=True):
            async with anyio.create_task_group() as group:
                group.start_soon(best_effort_stop)


@asynccontextmanager
async def command_deadline(
    timeout: float | None,
    *,
    stop: Callable[[], Awaitable[object]],
    output: Callable[[], tuple[str, str]] = lambda: ('', ''),
    grace: float = 2.0,
) -> AsyncGenerator[None, None]:
    """Bound only the command phase, after sandbox acquisition.

    On timeout or cancellation, stop the command within `grace` seconds.
    """
    with anyio.move_on_after(timeout) as scope:
        try:
            yield
        except BaseException:
            await stop_shielded(stop, grace=grace)
            raise
    if scope.cancelled_caught:
        stdout, stderr = output()
        raise WorkspaceTimeoutError(f'Command timed out after {timeout:g} seconds', stdout=stdout, stderr=stderr)


async def run_to_completion(call: Callable[[], Awaitable[_T]]) -> _T:
    """Await `call` in a task of its own and see it finish even if the caller is cancelled meanwhile.

    For work whose outcome must be recorded, such as a created Sprite or a closed client: the
    caller's cancellation is re-raised only once `call` has finished, and nothing outlives this
    await. `call` must be bounded; the caller waits for it.
    """
    # AnyIO has no detached task: keep this native task alive and referenced until its result is recorded.
    task = asyncio.ensure_future(call())
    # Preserve the native cancellation to re-raise after the provider call finishes.
    cancelled: asyncio.CancelledError | None = None
    # The AnyIO shield holds off cancel scopes, but native `Task.cancel()` can still interrupt the
    # caller. `asyncio.wait` does not propagate that cancellation to the independent provider task.
    with anyio.CancelScope(shield=True):
        while not task.done():
            try:
                await asyncio.wait([task])
            except asyncio.CancelledError as error:
                cancelled = error
    if cancelled is not None:
        task.exception()  # Retrieve a provider failure before the native cancellation takes precedence.
        raise cancelled
    return task.result()


def absolute_path(name: str, value: str | None) -> str | None:
    """Validate an absolute POSIX path without changing symlink traversal."""
    if value is None:
        return None
    if not posixpath.isabs(value):
        raise ValueError(f'{name} must be an absolute workspace path or None, got {value!r}.')
    return value


def command_argv(command: WorkspaceCommand, shell: bool) -> list[str]:
    """The argv that runs `command`, with the same `shell` rules as core's local backend.

    A shell string runs under `/bin/sh -c`; an argv sequence runs as given. An empty argv is
    refused: a provider that quotes it with `shlex.join` would get `''`, which a shell runs as a
    successful no-op.
    """
    if isinstance(command, str):
        if not shell:
            raise TypeError('a string command requires shell=True; pass an argv sequence otherwise')
        return ['/bin/sh', '-c', command]
    if isinstance(command, bytes):
        raise TypeError('a bytes command is not supported; pass a string or argv sequence')
    if shell:
        raise TypeError('an argv sequence cannot be combined with shell=True; pass a single command string')
    if not command:
        raise TypeError('an argv sequence needs at least the program to run')
    for argument in command:
        if type(argument) is not str:
            raise TypeError('argv elements must be strings')
        if '\x00' in argument:
            raise ValueError('argv elements must not contain NUL bytes')
    return list(command)


# Run as `sh -c EXEC_SCRIPT sh <argv>` by providers whose exec API leaves stdin open or reports a
# program it cannot start as an error. `sh` resolves the program on `PATH` and exits 127 when it is
# missing and 126 when it cannot run, as the protocol asks; `exec` keeps the argv literal and
# replaces the shell with the program, with stdin at EOF. BusyBox and bash read a program named like
# `-c` as an option of `exec`, and dash's `exec` takes no `--`, so such a name is resolved to its
# path first. The command's `env` is the shell's own environment, and assigning a variable the
# environment has changes what the program inherits, so the script assigns none on the usual path
# and only a reserved name for a program named like an option.
EXEC_SCRIPT = """case $1 in
-*/*) PYDANTIC_AI_HARNESS_PROGRAM=./$1 ;;
-*) PYDANTIC_AI_HARNESS_PROGRAM=$(command -v -- "$1") || { printf 'sh: %s: not found\\n' "$1" >&2; exit 127; } ;;
*) exec "$@" </dev/null ;;
esac
shift
exec "$PYDANTIC_AI_HARNESS_PROGRAM" "$@" </dev/null"""


def check_env_types(env: Mapping[str, str] | None) -> None:
    """Raise `TypeError` unless `env` is `None` or maps strings to strings."""
    if env is not None and any(type(key) is not str or type(value) is not str for key, value in env.items()):
        raise TypeError('env keys and values must be strings')


def check_env(env: Mapping[str, str] | None) -> None:
    """Raise unless `env` maps non-empty names without `=` or NUL to strings without NUL.

    A local VM engine passes them on as C strings, which would cut a value short at a NUL.
    """
    if env is None:
        return
    check_env_types(env)
    if any(not key or '=' in key or '\0' in key or '\0' in value for key, value in env.items()):
        raise ValueError('env keys must be non-empty without `=` or NUL, and values must not contain NUL')


_ENV_NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')


def check_env_names(env: Mapping[str, str], *, reserved_prefix: str) -> None:
    """Raise `ValueError` unless each name in `env` is a shell identifier that doesn't start with `reserved_prefix`.

    A backend that carries values under names of its own reserves their prefix, so a caller's name can't collide.
    """
    for name in env:
        if not _ENV_NAME.fullmatch(name):
            raise ValueError(f'invalid environment variable name: {name!r}')
        if name.startswith(reserved_prefix):
            raise ValueError(f'environment variable names starting with {reserved_prefix!r} are reserved: {name!r}')


_FIND_ENV = '__pydantic_ai_env=/usr/bin/env; [ -x "$__pydantic_ai_env" ] || __pydantic_ai_env=env; '
"""Picks the absolute `env`, falling back to the one on `PATH`."""


def env_setting_script(names: Sequence[str], carried: Sequence[str]) -> str:
    """A `sh -c` script that runs `"$@"` with each of `names` set to what the matching `carried` variable holds.

    The values reach the command through `env`, not shell assignments: a shell refuses to assign a name it keeps
    read-only, such as `UID` in bash, and a non-interactive POSIX shell exits on that. The carried variables are unset
    first, so the command doesn't see them. `env` is the absolute one when there is one, so a `PATH` that leaves it
    out, as a minimal image's can, still finds it.
    """
    copies = ''.join(
        f'__pydantic_ai_value_{index}=${carried_name}; unset {carried_name}; '
        for index, carried_name in enumerate(carried)
    )
    settings = ' '.join(f'"{name}=$__pydantic_ai_value_{index}"' for index, name in enumerate(names))
    return f'{copies}{_FIND_ENV}exec "$__pydantic_ai_env" {settings} "$@"'


def check_working_dir(value: str | None) -> None:
    """Raise `UserError` unless a provider's `working_dir` is an absolute POSIX path or `None`."""
    if value is not None and not posixpath.isabs(value):
        raise UserError(f'working_dir must be an absolute POSIX path or None, got {value!r}.')


def workspace_authority(
    owner: str,
    authority: Authority | Mapping[str, Authority],
    path_authority: Mapping[str, Authority] | None,
    *,
    stacklevel: int = 3,
) -> Authority | dict[str, Authority]:
    """A workspace capability's `authority`, with its deprecated `path_authority` merged in, warning if it's passed.

    Raises `UserError` for a path starting with `~`, which a sandbox or remote host doesn't expand. `AuthorityWorkspace`
    refuses it too, but only when the run builds the workspace; this fails where it's written. `stacklevel` counts from
    the caller, by default a dataclass's `__post_init__`.
    """
    authority = with_path_authority(authority, path_authority, owner=owner, stacklevel=stacklevel + 1)
    for path in () if isinstance(authority, str) else authority:
        if path.startswith('~'):
            raise UserError(
                f'`authority` paths are paths on the sandbox or host, so `~` is not expanded: got {path!r}. '
                'Pass an absolute path, or one relative to the working directory.'
            )
    return authority


def check_integer(name: str, value: int | None, *, minimum: int = 1, optional: bool = False) -> None:
    """Raise `UserError` unless `value` is an integer of at least `minimum`, or `None` when `optional`.

    `bool` is rejected: it is an `int` subclass, but `True` is never a meant count.
    """
    if (type(value) is int and value >= minimum) or (value is None and optional):
        return
    raise UserError(f'{name} must be an integer of at least {minimum}{" or None" if optional else ""}, got {value!r}.')


def check_timeout(timeout: float | None) -> None:
    """Raise `ValueError` unless a command `timeout` is a positive finite number or `None`, as core's backends do."""
    if timeout is not None and (not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError(f'timeout must be a positive finite number or None, got {timeout!r}.')


def resource_scope(
    ctx: RunContext[AgentDepsT],
    ledger: ResourceLedger | Callable[[RunContext[AgentDepsT]], ResourceLedger | None] | None,
    resource_owner: Callable[[RunContext[AgentDepsT]], ResourceOwner] | None,
) -> tuple[ResourceLedger | None, ResourceOwner | None]:
    """Resolve a workspace capability's `ledger` and `resource_owner` for `ctx` without performing I/O.

    Defaults the owner to `ResourceOwner('conversation', ctx.conversation_id)`. Note that `get_workspace`
    may be called more than once per run (for example when rebuilding a backend on its ref), so factories
    passed to `ledger` and `resource_owner` should be cheap and side-effect-free.
    """
    if ledger is None:
        return None, None
    if isinstance(ledger, ResourceLedger):
        resolved_ledger: ResourceLedger | None = ledger
    elif callable(ledger):
        resolved_ledger = ledger(ctx)
        if resolved_ledger is not None and not isinstance(resolved_ledger, ResourceLedger):
            raise TypeError(
                f'`ledger` factory must return a ResourceLedger or None, got {type(resolved_ledger).__name__}.'
            )
    else:
        raise TypeError(f'`ledger` must be a ResourceLedger, a callable, or None, got {type(ledger).__name__}.')
    if resolved_ledger is None:
        return None, None
    if resource_owner is not None:
        owner = resource_owner(ctx)
        if not isinstance(owner, ResourceOwner):
            raise TypeError(f'`resource_owner` factory must return a ResourceOwner, got {type(owner).__name__}.')
        return resolved_ledger, owner
    if ctx.conversation_id is not None:
        return resolved_ledger, ResourceOwner('conversation', ctx.conversation_id)
    raise UserError(
        'A `ResourceLedger` requires `ctx.conversation_id` or an explicit `resource_owner` so conversation '
        'cleanup can find the recorded entries.'
    )


_UNVERIFIED = object()
_MAX_DESTROY_CLAIM_RETRIES = 8


async def claim_for_destroy(
    ledger: ResourceLedger,
    lookup: Callable[[], Awaitable[ResourceEntry | None]],
    verify: Callable[[ResourceEntry], Awaitable[None]],
) -> tuple[ResourceEntry, str] | None:
    """Verify target account/daemon and claim the matching ledger entry, retrying on concurrent revision bumps.

    Returns `(entry, claimed_revision)`, or `None` if no matching entry exists (caller falls through to
    direct provider removal). Raises `ResourceLedgerError` if retries are exhausted so `destroy()` never
    silently reports success while the resource keeps running.
    """
    verified_data: object = _UNVERIFIED
    for _ in range(_MAX_DESTROY_CLAIM_RETRIES):
        entry = await lookup()
        if entry is None:
            return None
        if verified_data is _UNVERIFIED or entry.data != verified_data:
            await verify(entry)
            verified_data = entry.data
        claimed_rev = await ledger.claim_for_release(entry.key, expected_revision=entry.revision)
        if claimed_rev is not None:
            return entry, claimed_rev
    raise ResourceLedgerError('Could not claim resource ledger entry for destroy after concurrent updates.')
