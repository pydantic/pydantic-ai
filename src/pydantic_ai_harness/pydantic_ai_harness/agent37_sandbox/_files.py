"""File operations for an Agent37 instance, which has no file API that works on every template."""

from __future__ import annotations

import base64
import os
import posixpath
import shlex
from collections.abc import Awaitable, Callable
from functools import partial
from uuid import uuid4

import anyio

from pydantic_ai.workspaces import CommandResult, SupportsCommands, WorkspaceUnavailableError
from pydantic_ai.workspaces.workspace import (
    _SHELL_CHECK_PARENTS,  # pyright: ignore[reportPrivateUsage]
    _SHELL_CLEANUP_TIMEOUT,  # pyright: ignore[reportPrivateUsage]
    _SHELL_EXIT_IS_DIRECTORY,  # pyright: ignore[reportPrivateUsage]
    _SHELL_EXIT_NOT_REGULAR,  # pyright: ignore[reportPrivateUsage]
    _SHELL_EXIT_PERMISSION,  # pyright: ignore[reportPrivateUsage]
    _shell_check_size,  # pyright: ignore[reportPrivateUsage]
    _ShellFilesystem,  # pyright: ignore[reportPrivateUsage]
)

from ._api import CommandNotStartedError

# The shell fallback sends up to this much in two commands, so staging pieces would not be faster.
_SMALL_WRITE = 96 * 1024
# Agent37 caps an exec request body at 1 MB (https://www.agent37.com/docs/agents-api/exec). A piece is 917,504
# characters of base64. Pieces of this size ran live on a default (gVisor) instance on 2026-12-26, and a
# 900,000-byte command on a VM instance.
_PIECE_SIZE = 672 * 1024
# An instance runs up to 48 commands at a time and refuses more with a 503: leave most of them to the caller.
_PARALLEL_PIECES = 8
# Seconds to wait before sending a refused command again. Agent37 can refuse for up to a minute after an instance
# changes hosts, besides while other commands hold all of its slots.
_REFUSED_DELAYS = (0.5, 1, 2, 4, 8, 16, 32)


class Agent37Files(_ShellFilesystem):
    """The shell filesystem, with large writes sent as pieces in parallel."""

    def __init__(self, backend: SupportsCommands, execute: Callable[[str], Awaitable[CommandResult]]) -> None:
        super().__init__(backend)
        self._execute = execute

    async def write_bytes(self, path: str, data: bytes) -> None:
        if len(data) <= _SMALL_WRITE:
            return await super().write_bytes(path, data)
        destination = await self.realpath(path)
        parent = shlex.quote(posixpath.dirname(destination))
        target = shlex.quote(destination)
        # Beside the target, so that the final `mv` is a rename on one filesystem.
        staging_path = posixpath.join(posixpath.dirname(destination), f'.pydantic-ai-{uuid4().hex}.tmp')
        staging = shlex.quote(staging_path)
        check_target = (
            f'if test -d {target}; then exit {_SHELL_EXIT_IS_DIRECTORY}; fi; '
            f'if test -e {target}; then test -f {target} || exit {_SHELL_EXIT_NOT_REGULAR}; '
            f'test -w {target} || exit {_SHELL_EXIT_PERMISSION}; fi; '
        )
        try:
            await self._run(
                f'parent={parent}; {_SHELL_CHECK_PARENTS}'
                f'test -w {parent} || ! test -e {parent} || exit {_SHELL_EXIT_PERMISSION}; '
                f'{check_target}mkdir -p {parent} && mkdir {staging}',
                path,
            )
            await self._send_pieces(staging_path, path, data)
            # The joined file starts as a copy of the target to keep its mode bits. Its name starts with a dot, so
            # `*` lists only the pieces, in the order of their zero-padded names.
            await self._run(
                f'{check_target}cd {staging} && if test -f {target}; then cp {target} .joined; fi && '
                # `cat` joins whichever pieces are there, so a lost one shows only in the size.
                f'cat ./* > .joined && {_shell_check_size(".joined", len(data))} && '
                f'mv -f .joined {target}; status=$?; cd / && rm -rf {staging}; exit $status',
                path,
            )
        except BaseException:
            # A piece whose request was cut off may still be on its way. Renaming the directory first leaves it
            # nowhere to write, so it can neither outlive the cleanup nor make `rm` find the directory not empty.
            # The timeout cuts the resends of a refused cleanup short: a cancelled caller must not wait a minute, so
            # an instance that refuses commands for longer keeps the directory.
            removed = shlex.quote(f'{staging_path}.removed')
            with anyio.move_on_after(_SHELL_CLEANUP_TIMEOUT, shield=True):
                try:
                    await self._start(
                        lambda: self._backend.run(f'mv {staging} {removed} && rm -rf {removed}', shell=True)
                    )
                except Exception:
                    pass  # Best effort: the write's own error matters more.
            raise

    async def _run(self, command: str, path: str) -> None:
        await self._raise_for_error(await self._start(lambda: self._backend.run(command, shell=True)), path)

    async def _send_pieces(self, staging_path: str, path: str, data: bytes) -> None:
        pieces = iter(range(0, len(data), _PIECE_SIZE))
        view = memoryview(data)
        # Pieces skip the backend's `run`, which would escape a path's undecodable bytes for the JSON request.
        encoded_staging = base64.b64encode(os.fsencode(staging_path)).decode()

        async def send() -> None:
            # The senders share one iterator, so only the pieces in flight are held encoded.
            for start in pieces:
                encoded = base64.b64encode(view[start : start + _PIECE_SIZE]).decode()
                command = (
                    f'staging=$(printf %s {encoded_staging} | base64 -d); '
                    f'base64 -d > "$staging"/{start // _PIECE_SIZE:08} <<\'EOF\'\n{encoded}\nEOF\n'
                )
                await self._raise_for_error(await self._start(partial(self._execute, command)), path)

        try:
            async with anyio.create_task_group() as senders:
                for _ in range(_PARALLEL_PIECES):
                    senders.start_soon(send)
        except ExceptionGroup as group:
            # A dead instance can fail several pieces at once, and a backend must raise `WorkspaceUnavailableError`
            # itself for one, not a group. The group stays attached as the cause.
            # A `BaseExceptionGroup` passes through: it can hold an interrupt, which a workspace error must not replace.
            raise (group.subgroup(WorkspaceUnavailableError) or group).exceptions[0] from group

    async def _start(self, command: Callable[[], Awaitable[CommandResult]]) -> CommandResult:
        for delay in _REFUSED_DELAYS:
            try:
                return await command()
            except CommandNotStartedError:
                await anyio.sleep(delay)
        return await command()
