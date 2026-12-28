"""Protocol-independent helpers shared by the ACP v1 and v2 adapters."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import cast

import acp
from acp import schema

from pydantic_ai import DeferredToolRequests, ToolDenied, UsageLimitExceeded
from pydantic_ai._deferred import GATE_NAMESPACE_KEY, GATE_TOOL_KEY
from pydantic_ai.agent import AbstractAgent
from pydantic_ai.exceptions import ContentFilterError
from pydantic_ai.messages import FinishReason, ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models import Model
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.toolsets import AbstractToolset, AgentToolset, FunctionToolset
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.experimental.acp._permission import PermissionPolicy, ToolCallPermission
from pydantic_ai_harness.experimental.acp._serialize import MAX_RAW_FIELD_CHARS, chunk_text, jsonable
from pydantic_ai_harness.experimental.acp._session import ACPSessionConfig
from pydantic_ai_harness.experimental.acp._store import SessionStore, StoredSession

# Version advertised to the client when the caller does not supply one.
DEFAULT_VERSION = '0.1.0'
MODEL_CONFIG_ID = 'model'
# Maximum JSON-escaped byte length for a tool-call title (keeps notifications well below the
# client's stdio read buffer even for multi-line heredocs or large search patterns).
_MAX_TITLE_BYTES = 200
_TITLE_ELLIPSIS = '...'

_logger = logging.getLogger(__name__)


def bound_title(text: str) -> str | None:
    """Collapse a tool-call title to one line and cap its JSON-escaped byte length."""
    lines = text.strip().splitlines()
    if not lines:
        return None
    first = lines[0]
    chunk = next(chunk_text(first, budget=_MAX_TITLE_BYTES - len(_TITLE_ELLIPSIS)))
    if len(chunk) < len(first) or len(lines) > 1:
        return f'{chunk}{_TITLE_ELLIPSIS}'
    return first


def raw_input(call: ToolCallPart) -> object:
    """Canonicalize JSON-string tool arguments to a dict so clients receive structured `raw_input`."""
    if isinstance(call.args, str):
        try:
            return call.args_as_dict(raise_if_invalid=True)
        except (ValueError, AssertionError):
            return call.args
    return call.args


def _bounded_json(value: object, *, budget: int) -> tuple[str, bool]:
    """Pretty-print `value` as JSON, stopping once the output exceeds `budget`."""
    parts: list[str] = []
    size = 0
    for chunk in json.JSONEncoder(indent=2).iterencode(value):
        parts.append(chunk)
        size += len(chunk)
        if size > budget:
            return ''.join(parts), True
    return ''.join(parts), False


def output_text(raw_output: object) -> str | None:
    """Render a tool result as bounded text for ACP `content` or fallback `terminal_output`."""
    if raw_output is None:
        return None
    if isinstance(raw_output, str):
        if not raw_output:
            return None
        chunk = next(chunk_text(raw_output, budget=MAX_RAW_FIELD_CHARS))
        if len(chunk) < len(raw_output):
            return f'{chunk}\n... (truncated, {len(raw_output)} chars total)'
        return raw_output
    text, truncated = _bounded_json(jsonable(raw_output), budget=MAX_RAW_FIELD_CHARS)
    chunk = next(chunk_text(text, budget=MAX_RAW_FIELD_CHARS))
    if truncated or len(chunk) < len(text):
        return f'{chunk}\n... (truncated)'
    return text


class TurnCancelled(Exception):
    """Raised internally to unwind a turn the client cancelled mid-flight (e.g. via a permission dialog)."""


def finish_reason_to_stop_reason(finish_reason: FinishReason | None) -> schema.StopReason:
    """Map the model's terminal `finish_reason` to the ACP stop reason for a completed turn.

    Only `length` and `content_filter` carry a distinct ACP meaning; every other reason (a normal
    stop, a final tool call, an unknown/missing reason) is reported as a plain `end_turn`.
    Cancellation is handled by the caller and never reaches here.
    """
    if finish_reason == 'length':
        return 'max_tokens'
    if finish_reason == 'content_filter':
        return 'refusal'
    return 'end_turn'


USAGE_LIMIT_STOP_REASONS: dict[str, schema.StopReason] = {
    'request_limit': 'max_turn_requests',
    'tool_calls_limit': 'max_turn_requests',
    'input_tokens_limit': 'max_tokens',
    'output_tokens_limit': 'max_tokens',
    'total_tokens_limit': 'max_tokens',
    'per_request_input_tokens_limit': 'max_tokens',
    # ACP has no budget stop reason; a cost ceiling bounds how much work the turn may do.
    'cost_limit': 'max_turn_requests',
}
"""The ACP stop reason for each `UsageLimits` field, keyed by the field name its exception names."""

_USAGE_LIMIT_NAME = re.compile(rf'\b({"|".join(USAGE_LIMIT_STOP_REASONS)})\b')


def usage_limit_stop_reason(exc: UsageLimitExceeded) -> schema.StopReason:
    """Map a run's exceeded usage limit to the ACP stop reason ending the turn.

    Token limits report `max_tokens`; the request, tool-call, and cost limits report
    `max_turn_requests`. The exception carries no structured detail, so this finds the exceeded
    `UsageLimits` field named in its message, matched as a whole identifier so
    `input_tokens_limit` is not confused with `per_request_input_tokens_limit`. A message naming no
    known field (a custom subclass such as a spend budget) falls back to `max_turn_requests`.
    """
    match = _USAGE_LIMIT_NAME.search(str(exc))
    return USAGE_LIMIT_STOP_REASONS[match.group(1)] if match else 'max_turn_requests'


def committable_history(messages: list[ModelMessage], ran_calls: set[str]) -> list[ModelMessage]:
    """The history a turn ended by a usage limit commits: everything up to what actually happened.

    Trailing messages are dropped, from the end, while they record nothing that took effect:

    - a response whose tool calls never started (`tool_calls_limit` stops a batch before it runs);
      committing it would also make the next prompt fail with "unprocessed tool calls";
    - a request with no tool results, which the model never saw: a prompt refused before it was
      sent (for example by `input_tokens_limit`), or the empty request a stopped batch leaves.
      Resending it on the next turn would hit the same limit again.

    A request interrupted while its calls were running is kept, so the next run marks those
    calls as interrupted rather than pretending they never ran. `ran_calls` holds the ids of the
    calls this turn started.
    """
    committed = list(messages)
    while committed:
        last = committed[-1]
        if isinstance(last, ModelResponse):
            if last.tool_calls and not any(call.tool_call_id in ran_calls for call in last.tool_calls):
                committed.pop()
                continue
            break
        if any(isinstance(part, ToolReturnPart) for part in last.parts):
            break
        if (
            last.state == 'interrupted'
            and len(committed) > 1
            and isinstance(previous := committed[-2], ModelResponse)
            and any(call.tool_call_id in ran_calls for call in previous.tool_calls)
        ):
            break
        committed.pop()
    return committed


def add_interrupted_pass_usage(
    usage: RunUsage, captured: Sequence[ModelMessage], history: Sequence[ModelMessage]
) -> None:
    """Add to `usage` the responses an interrupted pass received: those of a run `history` does not yet hold."""
    earlier_runs = {message.run_id for message in history}
    for message in captured:
        if isinstance(message, ModelResponse) and message.run_id not in earlier_runs:
            usage.incr(message.usage)


def apply_interrupted_turn(
    exc: UsageLimitExceeded | ContentFilterError,
    usage: RunUsage,
    captured: list[ModelMessage],
    history: list[ModelMessage],
    ran_calls: set[str],
) -> tuple[list[ModelMessage], schema.StopReason]:
    """Fold an interrupted pass's usage and committable history into the turn and map its stop reason.

    A `ContentFilterError` answers `refusal` and commits what a usage limit at the same point commits, without
    the refused response: the tools that ran stay, and a prompt or tool call the turn never got past is rolled
    back, so the refused content is not resent on the next turn.
    """
    stop_reason = 'refusal' if isinstance(exc, ContentFilterError) else usage_limit_stop_reason(exc)
    if not captured:
        return history, stop_reason
    add_interrupted_pass_usage(usage, captured, history)
    if not isinstance(exc, ContentFilterError):
        return committable_history(captured, ran_calls), stop_reason
    # Only a refused response this pass produced is dropped: the graph appends it before raising, while
    # `RaiseContentFilterError` and a raise before the request is built leave `captured` ending in a
    # request or in an earlier turn's response.
    last = captured[-1]
    earlier_runs = {message.run_id for message in history}
    refused = isinstance(last, ModelResponse) and last.finish_reason == 'content_filter'
    trimmed = captured[:-1] if refused and last.run_id not in earlier_runs else captured
    return committable_history(trimmed, ran_calls), stop_reason


def session_not_found(session_id: str, *, reason: str | None = None) -> acp.RequestError:
    """Build ACP's `-32002 Resource not found` error for an unknown session.

    `acp.RequestError.resource_not_found` keys its payload under `uri`, whereas ACP's error
    table expects `sessionId`.
    """
    data: dict[str, object] = {'sessionId': session_id}
    if reason is not None:
        data['reason'] = reason
    return acp.RequestError(-32002, 'Resource not found', data)


def reject_unconfigured_mcp_servers(mcp_servers: Sequence[object] | None) -> None:
    """Raise `invalid_params` when a client offers MCP servers but no `session_config` is installed."""
    if mcp_servers:
        raise acp.RequestError.invalid_params(
            {
                'reason': 'this agent does not connect MCP servers; provide a session_config '
                'that turns mcp_servers into toolsets to use them',
                'mcp_server_count': len(mcp_servers),
            }
        )


def validate_external_tool_calls(requests: DeferredToolRequests) -> None:
    """Reject deferred external tool calls, which neither ACP adapter supports."""
    if requests.calls:
        names = sorted({call.tool_name for call in requests.calls})
        raise acp.RequestError.internal_error(
            {'reason': 'external tool execution is not supported by the ACP adapter', 'tools': names}
        )


def static_toolsets(
    agent: AbstractAgent[AgentDepsT, object], config: ACPSessionConfig[AgentDepsT]
) -> list[AbstractToolset[AgentDepsT]]:
    """The toolsets visible without a live run context: agent, session, and statically-contributed.

    A session capability is asked for its toolset the same way; the callable arm of the
    `AgentToolset` it may return builds one per run, which needs a run context, so only a
    toolset counts here.
    """
    toolsets: list[AbstractToolset[AgentDepsT]] = [*agent.toolsets, *(config.toolsets or [])]
    for capability in config.capabilities or ():
        contributed: AgentToolset[AgentDepsT] | None = capability.get_toolset()
        if isinstance(contributed, AbstractToolset):
            toolsets.append(cast(AbstractToolset[AgentDepsT], contributed))
    return toolsets


def scan_approval_names(
    agent: AbstractAgent[AgentDepsT, object], config: ACPSessionConfig[AgentDepsT]
) -> tuple[frozenset[str], frozenset[str]]:
    """Split the statically visible tools into those that require approval and those that don't.

    Only `FunctionToolset`-held tools expose `requires_approval` without a live run context, so
    tools from other toolsets appear in neither set.
    """
    approval: set[str] = set()
    non_approval: set[str] = set()
    for toolset in static_toolsets(agent, config):
        if isinstance(toolset, FunctionToolset):
            for name, tool in toolset.tools.items():
                (approval if tool.requires_approval else non_approval).add(name)
    return frozenset(approval), frozenset(non_approval)


def resolve_run_model(model_id: str | None, resolver: Callable[[str], Model | str] | None) -> Model | str | None:
    """Map an advertised model id to the per-run override, applying `resolver` if set.

    `None` (no advertised models) is passed through so the run uses the agent's own model.
    """
    if model_id is None or resolver is None:
        return model_id
    return resolver(model_id)


def needs_pending_downgrade(
    announced_status: Mapping[str, str], known_non_approval_names: frozenset[str], call: ToolCallPart
) -> bool:
    """Whether a tool call announced `in_progress` paused before running and should be corrected to `pending`."""
    return announced_status.get(call.tool_call_id) == 'in_progress' and call.tool_name not in known_non_approval_names


def approval_scope(policy: PermissionPolicy, call: ToolCallPart, requests: DeferredToolRequests) -> Hashable:
    """Keep remembered decisions separate for identical calls offered through different gate tools."""
    metadata = requests.metadata.get(call.tool_call_id, {})
    scope = policy(
        ToolCallPermission(tool_name=call.tool_name, tool_call_id=call.tool_call_id, args=call.args_as_dict())
    )
    return metadata.get(GATE_NAMESPACE_KEY), metadata.get(GATE_TOOL_KEY), scope


def cached_approval_decision(
    scope: Hashable, *, always_allow: set[Hashable], always_reject: set[Hashable]
) -> bool | ToolDenied | None:
    """Return a remembered allow/reject decision for `scope`, or `None` if the client must be asked."""
    if scope in always_allow:
        return True
    if scope in always_reject:
        return ToolDenied('Rejected by the client.')
    return None


def apply_permission_option(
    option_id: str,
    scope: Hashable,
    *,
    always_allow: set[Hashable],
    always_reject: set[Hashable],
    remember: bool = True,
) -> bool | ToolDenied:
    """Record any `*_always` permission option on the session and translate `option_id` to a run decision."""
    if remember:
        if option_id == 'allow_always':
            always_allow.add(scope)
        elif option_id == 'reject_always':
            always_reject.add(scope)
    if option_id in ('allow_once', 'allow_always'):
        return True
    return ToolDenied('Rejected by the client.')


async def load_stored_session(store: SessionStore, session_id: str) -> StoredSession | None:
    """Load `session_id` from `store`, translating read/deserialization errors into ACP `internal_error`."""
    try:
        return await store.load(session_id)
    except Exception as exc:
        raise acp.RequestError.internal_error(
            {'session_id': session_id, 'reason': 'stored session could not be read'}
        ) from exc


async def persist_stored_session(
    store: SessionStore | None, session_id: str, stored: StoredSession, *, label: str
) -> None:
    """Save `stored` to `store` if configured, logging and swallowing durability failures."""
    if store is None:
        return
    try:
        await store.save(session_id, stored)
    except Exception:
        _logger.exception('failed to persist %s %s; durable state is now behind', label, session_id)
