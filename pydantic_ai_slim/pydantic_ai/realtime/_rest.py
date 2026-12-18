"""Shared REST preflight, override-merging, and workspace tool reconciliation helpers for hosted realtime agents."""

from __future__ import annotations as _annotations

import json
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar, cast

import httpx2

from .. import _model_errors
from .._http import legacy_httpx
from ..exceptions import ModelHTTPError
from ..tools import ToolDefinition
from .model import RealtimeError

if TYPE_CHECKING:
    import httpx

_T = TypeVar('_T')
_ToolT = TypeVar('_ToolT')

# REST preflight transport failures, mapped to `RealtimeError` so a preflight that cannot reach the API
# surfaces like any other failed connect rather than leaking an HTTP-client exception.
REST_TRANSPORT_ERRORS: tuple[type[Exception], ...] = (
    (httpx2.HTTPError,) if legacy_httpx is None else (httpx2.HTTPError, legacy_httpx.HTTPError)
)
# Non-ASCII characters in bearer headers raise `UnicodeEncodeError` inside `httpx`/`httpx2` before an
# `HTTPError` is built; include it when redacting so raw header values never escape.
REDACTED_REST_TRANSPORT_ERRORS: tuple[type[Exception], ...] = (*REST_TRANSPORT_ERRORS, UnicodeEncodeError)


@contextmanager
def map_rest_errors(model_name: str, provider_label: str) -> Generator[None]:
    """Map REST transport failures to [`RealtimeError`][pydantic_ai.realtime.RealtimeError]."""
    try:
        yield
    except REST_TRANSPORT_ERRORS as e:
        raise RealtimeError(model_name=model_name, message=f'Could not reach the {provider_label} API: {e}') from e


async def call_redacted_rest(model_name: str, provider_label: str, make_request: Callable[[], Awaitable[_T]]) -> _T:
    """Execute an async REST request and map failures to a redacted [`RealtimeError`][pydantic_ai.realtime.RealtimeError].

    Catches [`REDACTED_REST_TRANSPORT_ERRORS`][pydantic_ai.realtime._rest.REDACTED_REST_TRANSPORT_ERRORS]
    and raises outside the `except` block (and outside any `with` handler frame) so both `__cause__` and
    `__context__` are `None` and raw exception text (e.g. invalid bearer headers) cannot leak.
    """
    try:
        return await make_request()
    except REDACTED_REST_TRANSPORT_ERRORS as e:
        error_type = type(e).__name__
    raise RealtimeError(
        model_name=model_name,
        message=f'Could not reach the {provider_label} API ({error_type}).',
    ) from None


def http_status_error(
    model_name: str, status_code: int, body: str | None, headers: Mapping[str, str]
) -> ModelHTTPError:
    """Build a [`ModelHTTPError`][pydantic_ai.exceptions.ModelHTTPError] in the category its HTTP status implies."""
    return ModelHTTPError.for_category(
        _model_errors.http_status_category(status_code, body),
        status_code=status_code,
        model_name=model_name,
        body=body,
        headers=headers,
    )


def raise_for_status(response: httpx.Response | httpx2.Response, model_name: str) -> None:
    """Raise a [`ModelHTTPError`][pydantic_ai.exceptions.ModelHTTPError] on a non-2xx REST response."""
    if not response.is_success:
        raise http_status_error(model_name, response.status_code, response.text.strip() or None, response.headers)


def loads_obj(raw: str | bytes) -> dict[str, Any]:
    """Decode a JSON object frame from `str` or UTF-8 `bytes`."""
    text = raw.decode('utf-8') if isinstance(raw, bytes) else raw
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f'expected a JSON object frame, got {type(data).__name__}')
    return cast('dict[str, Any]', data)


def set_override(overrides: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    """Set a nested key path inside `overrides`, creating intermediate dicts as needed."""
    node = overrides
    for key in path[:-1]:
        node = cast('dict[str, Any]', node.setdefault(key, {}))
    node[path[-1]] = value


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> None:
    """Recursively merge `override` into `base` without mutating nested dicts shared with callers."""
    for key, value in override.items():
        existing = base.get(key)
        if isinstance(value, dict) and isinstance(existing, dict):
            merged = dict(cast('dict[str, Any]', existing))
            deep_merge(merged, cast('dict[str, Any]', value))
            base[key] = merged
        else:
            base[key] = value


@dataclass(frozen=True)
class RemoteClientTool:
    """Provider-agnostic view of a remote hosted agent's client tool for mismatch checks."""

    name: str
    description: str | None = None
    parameters: dict[str, Any] | None = None
    expects_response: bool | None = None


def tool_mismatches(
    local: Sequence[ToolDefinition],
    remote: Sequence[RemoteClientTool],
    *,
    prepare_local: Callable[[dict[str, Any]], dict[str, Any]],
    schemas_match: Callable[[dict[str, Any], dict[str, Any]], bool],
) -> list[str]:
    """Describe every difference between the session's tools and the remote agent's client tools."""
    mismatches: list[str] = []
    remote_by_name = {tool.name: tool for tool in remote if tool.name}
    local_by_name = {tool.name: tool for tool in local}
    for name in sorted(set(local_by_name) - set(remote_by_name)):
        mismatches.append(f'tool {name!r} is not configured on the agent')
    for name in sorted(set(remote_by_name) - set(local_by_name)):
        mismatches.append(f'agent client tool {name!r} is not defined by this agent run')
    for name in sorted(set(local_by_name) & set(remote_by_name)):
        local_tool, remote_tool = local_by_name[name], remote_by_name[name]
        if (local_tool.description or '') != (remote_tool.description or ''):
            mismatches.append(f'tool {name!r} differs in description')
        if not schemas_match(prepare_local(local_tool.parameters_json_schema), remote_tool.parameters or {}):
            mismatches.append(f'tool {name!r} differs in parameters schema')
        if remote_tool.expects_response is False:
            mismatches.append(
                f'agent client tool {name!r} has `expects_response` disabled, '
                'but Pydantic AI tools always return a result'
            )
    return mismatches


def partition_workspace_tools(
    attached_ids: Sequence[str],
    workspace_tools: Mapping[str, _ToolT],
    *,
    is_client: Callable[[_ToolT], bool],
    tool_name: Callable[[_ToolT], str | None],
) -> tuple[list[str], dict[str, str], dict[str, list[_ToolT]]]:
    """Split attached tool ids and list unattached workspace client tools for hosted-agent tool sync.

    Returns `(preserved_ids, attached_client_ids, adoptable)`:

    - `preserved_ids`: server-side (webhook/MCP/system) tools owned by the provider, plus any
      attached id absent from `workspace_tools` (which cannot be classified, so keeping it avoids
      accidentally detaching a server-side tool). Callers seed the re-pointed `tool_ids` with
      `preserved_ids`; any attached client tool the run no longer defines lands in neither bucket
      and is detached by the re-point.
    - `attached_client_ids`: name-to-id mapping of attached client tools so a differing tool can be
      updated in place.
    - `adoptable`: unattached workspace client tools grouped by name. A sync that fails between
      creating a tool and re-pointing the agent leaves the tool unattached; adopting an exact match
      on retry avoids piling up duplicates. Callers must still perform a dependents check before
      adopting, because "not attached to this agent" does not mean "orphaned": adopting another
      agent's tool would let a later sync's `PATCH` rewrite it under that agent.
    """
    preserved_ids: list[str] = []
    attached_client_ids: dict[str, str] = {}
    for tool_id in attached_ids:
        summary = workspace_tools.get(tool_id)
        if summary is None or not is_client(summary):
            preserved_ids.append(tool_id)
        elif name := tool_name(summary):
            attached_client_ids[name] = tool_id

    attached_set = set(attached_ids)
    adoptable: dict[str, list[_ToolT]] = {}
    for tool_id, summary in workspace_tools.items():
        if tool_id not in attached_set and is_client(summary) and (name := tool_name(summary)):
            adoptable.setdefault(name, []).append(summary)
    return preserved_ids, attached_client_ids, adoptable
