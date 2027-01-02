"""Agent37's control and exec API contracts, checked against the public docs on 2026-12-26.

Recheck create idempotency and lifecycle at https://www.agent37.com/docs/agents-api/instances/create
and the exec host, authentication, output cap, timeout and the 409 and 503 refusals at https://www.agent37.com/docs/agents-api/exec.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from contextlib import AsyncExitStack, suppress
from typing import Literal

import anyio
import httpx2
from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypedDict

from pydantic_ai.workspaces import (
    CommandResult,
    WorkspaceAccessError,
    WorkspaceError,
    WorkspaceOutputLimitError,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)

_CONTROL_URL = 'https://api.agent37.com/v1/instances'
_EXEC_URL = 'https://sandbox.agent37.app/v1/instances'
_CONTROL_TIMEOUT = 180.0
_EXEC_TIMEOUT = 915.0  # Agent37 waits up to 900 seconds before returning a 504.
_OUTPUT_LIMIT = 512 * 1024
_RESPONSE_LIMIT = 12 * _OUTPUT_LIMIT + 4096  # Two output streams, each with up to 6 JSON bytes per byte of output.


class CommandNotStartedError(WorkspaceError):
    """Agent37 refused to start a command for now, so sending it again is safe."""


class Instance(TypedDict):
    id: str
    status: str


class _ExecResult(TypedDict):
    exit_code: int
    stdout: str
    stderr: str
    truncated: bool


class _Deleted(TypedDict):
    id: str
    deleted: Literal[True]


_INSTANCE_ID = re.compile(r'[A-Za-z0-9_-]+')
# Our runner passes JSON as one Linux argv element (MAX_ARG_STRLEN, 128 KiB on 4 KiB pages).
# Bound the whole launch, leaving ~5 KiB of headroom. Agent37 accepted this size live on 2026-12-17.
_COMMAND_LIMIT = 126_000

_INSTANCE = TypeAdapter(Instance)
_EXEC_RESULT = TypeAdapter(_ExecResult)
_DELETED = TypeAdapter(_Deleted)


def check_instance_id(value: str) -> None:
    """A ref supplies one literal segment of a URL on a fixed Agent37 host."""
    if not _INSTANCE_ID.fullmatch(value):
        raise ValueError('Invalid Agent37 instance ID')


def check_command_size(command: str) -> None:
    """Bound the launch before provisioning a paid instance."""
    if len(command.encode()) > _COMMAND_LIMIT:
        raise ValueError('Command and environment exceed the Agent37 exec argument limit')


class Agent37API:
    """Send control and execution requests with the authentication each host expects."""

    def __init__(self, api_key: str | None, http_client: httpx2.AsyncClient | None) -> None:
        self._api_key = api_key
        self._client = http_client

    async def _request(
        self,
        method: str,
        url: str,
        *,
        timeout: float,
        exec_api: bool = False,
        key: str | None = None,
        body: Mapping[str, object] | None = None,
    ) -> bytes | None:
        api_key = self._api_key if self._api_key is not None else os.environ.get('AGENT37_API_KEY')
        if not api_key:
            raise WorkspaceAccessError('Set `AGENT37_API_KEY` or pass `api_key=` to use an Agent37 sandbox.')
        headers = {'X-Agent37-Key': api_key} if exec_api else {'Authorization': f'Bearer {api_key}'}
        if key is not None:
            headers['Idempotency-Key'] = key
        stack = AsyncExitStack()
        try:
            client = self._client
            if client is None:
                client = await stack.enter_async_context(httpx2.AsyncClient())
            with anyio.fail_after(timeout):
                response = await stack.enter_async_context(
                    client.stream(
                        method,
                        url,
                        headers=headers,
                        json=body,
                        follow_redirects=False,
                        auth=None,
                        timeout=httpx2.Timeout(timeout, connect=10.0),
                    )
                )
                status = response.status_code
                if status == 404:
                    return None
                if status in (401, 403):
                    raise WorkspaceAccessError('Agent37 rejected the API key or its access to this instance.')
                if status == 402:
                    raise WorkspaceUnavailableError('Agent37 requires a funded workspace.')
                if exec_api and status == 504:
                    raise WorkspaceTimeoutError('Agent37 timed out waiting for the command. It may still be running.')
                if exec_api and status in (409, 503):
                    raise CommandNotStartedError('Agent37 did not start the command. Try again in a moment.')
                response.raise_for_status()
                return await self._read_body(response)
        finally:
            with anyio.CancelScope(shield=True):
                await stack.aclose()

    async def _read_body(self, response: httpx2.Response) -> bytes:
        content = bytearray()
        was_open = not response.is_closed
        try:
            async for chunk in response.aiter_bytes():
                content.extend(chunk)
                if len(content) > _RESPONSE_LIMIT:
                    raise WorkspaceError('Agent37 returned an oversized response.')
        except BaseException:
            # An interrupted HTTPX2 iterator close can leave the stream open after setting the response's closed flag.
            # https://github.com/pydantic/httpx2/issues/1326
            if was_open and response.is_closed and isinstance(response.stream, httpx2.AsyncByteStream):
                with anyio.CancelScope(shield=True), suppress(Exception):
                    await response.stream.aclose()
            raise
        return bytes(content)

    async def _control_request(
        self,
        method: str,
        url: str,
        *,
        key: str | None = None,
        body: Mapping[str, object] | None = None,
    ) -> bytes | None:
        try:
            return await self._request(method, url, timeout=_CONTROL_TIMEOUT, key=key, body=body)
        except (TimeoutError, httpx2.TimeoutException):
            raise WorkspaceTimeoutError('The Agent37 control request timed out.') from None
        except (httpx2.RequestError, httpx2.HTTPStatusError):
            raise WorkspaceError('The Agent37 control request failed.') from None

    async def instance(
        self, *, id: str | None = None, key: str | None = None, body: Mapping[str, object] | None = None
    ) -> Instance:
        """Create or inspect an instance. A failed lookup never creates a replacement."""
        if id is None:
            response = await self._control_request('POST', _CONTROL_URL, key=key, body=body)
        else:
            response = await self._control_request('GET', f'{_CONTROL_URL}/{id}')
        if response is None:
            raise WorkspaceUnavailableError('Agent37 instance or endpoint was not found.')
        try:
            instance = _INSTANCE.validate_json(response, strict=True)
            check_instance_id(instance['id'])
            if id is not None and instance['id'] != id:
                raise ValueError('Agent37 returned a different instance ID')
        except (ValidationError, ValueError):
            raise WorkspaceError('Agent37 returned an invalid instance response.') from None
        return instance

    async def destroy(self, id: str) -> None:
        """Delete an instance, accepting the API's repeat-delete 404."""
        check_instance_id(id)
        response = await self._control_request('DELETE', f'{_CONTROL_URL}/{id}')
        if response is not None:
            try:
                deleted = _DELETED.validate_json(response, strict=True)
                if deleted['id'] != id:
                    raise ValueError('Agent37 returned a different instance ID')
            except (ValidationError, ValueError):
                raise WorkspaceError('Agent37 did not confirm deletion of the instance.') from None

    async def execute(self, id: str, command: str, *, name: str, timeout: float = _EXEC_TIMEOUT) -> CommandResult:
        """Send a single exec request and validate both stream completeness and the exit code."""
        try:
            response = await self._request(
                'POST',
                f'{_EXEC_URL}/{id}/exec',
                timeout=timeout,
                exec_api=True,
                body={'command': command, 'name': name},
            )
        except WorkspaceTimeoutError:
            raise
        except (TimeoutError, httpx2.TimeoutException):
            raise WorkspaceTimeoutError(
                'The Agent37 exec request timed out. The command may still be running.'
            ) from None
        except (httpx2.RequestError, httpx2.HTTPStatusError):
            raise WorkspaceError('The Agent37 exec request failed. The command may still be running.') from None
        if response is None:
            raise WorkspaceUnavailableError('Agent37 instance was not found.')
        try:
            result = _EXEC_RESULT.validate_json(response, strict=True)
        except ValidationError:
            raise WorkspaceError(
                'Agent37 returned an invalid command result. The command may still be running.'
            ) from None
        if result['truncated']:
            raise WorkspaceOutputLimitError(
                'Agent37 truncated command output at 512 KB per stream. Redirect output to a file.',
                limit=_OUTPUT_LIMIT,
                stdout=result['stdout'],
                stderr=result['stderr'],
            )
        return CommandResult(exit_code=result['exit_code'], stdout=result['stdout'], stderr=result['stderr'])
