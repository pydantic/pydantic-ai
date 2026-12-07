"""Ordered tool-call / tool-return pair matching for compaction strategies."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple, TypeAlias, TypeGuard

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    RetryPromptPart,  # pyright: ignore[reportDeprecated]  # TODO(v3): remove RetryPromptPart
    ToolCallPart,
    ToolReturnPart,
)

PartPosition: TypeAlias = tuple[int, int]
"""A part's `(message index, part index)` in a message history."""


class _OpenCall(NamedTuple):
    """A tool call waiting for its return, and where it sits in the history."""

    position: PartPosition
    call: ToolCallPart


_OpenCalls: TypeAlias = dict[str, deque[_OpenCall]]
"""The calls waiting for a return, by tool call ID, oldest first."""


@dataclass(frozen=True)
class ToolPair:
    """A matched tool call and its return, with the order the return appeared.

    The part positions -- `(message index, part index)` -- identify the exact parts that were paired.
    A `tool_call_id` can't: providers are only required to make an id unique within one response, so a
    later turn reusing an id (a local OpenAI-compatible server numbering calls `call_0` per request,
    say) would otherwise select the new turn's part too.
    """

    tool_call_id: str
    tool_name: str
    call_part: ToolCallPart
    return_part: ToolReturnPart
    order: int
    call_position: PartPosition
    return_position: PartPosition


def is_tool_reply(
    part: ModelRequestPart,
) -> TypeGuard[ToolReturnPart | RetryPromptPart]:  # pyright: ignore[reportDeprecated]
    """Whether *part* answers a tool call, so it is sent paired with that call."""
    # TODO(v3): remove RetryPromptPart; a caller-passed history can still hold one
    return isinstance(part, ToolReturnPart) or (
        isinstance(part, RetryPromptPart)  # pyright: ignore[reportDeprecated]
        and part.tool_name is not None
    )


def iter_tool_pairs(messages: Sequence[ModelMessage]) -> list[ToolPair]:
    """Return matched tool-call / tool-return pairs in return-appearance order.

    Matching is an ordered walk: a return answers the oldest call it can, so the calls of one response
    pair with its returns in order, and a call is never answered by a return that precedes it. A return
    is dropped when no call precedes it, and a call when no return answers it before a later response
    reuses its id.

    A retried return (`outcome='retried'`) isn't a result: it tells the model to make the call again. It
    still answers its call -- the retry re-issues it -- so its call is consumed without emitting a pair.
    The retried return is never cleared before the model sees the correction, doesn't count toward
    `ClearToolResults.keep_pairs`, and doesn't supersede an earlier successful read. Leaving the call
    queued instead would mis-pair a later turn's return -- one reusing the id -- with the stale call.
    A legacy `RetryPromptPart` that names a tool settles its call the same way, for the same reason.
    """
    open_calls: _OpenCalls = {}
    pairs: list[ToolPair] = []
    for message_index, message in enumerate(messages):
        if isinstance(message, ModelResponse):
            _queue_calls(message, message_index, open_calls)
        else:
            _settle_returns(message, message_index, open_calls, pairs)
    return pairs


def _queue_calls(
    response: ModelResponse,
    message_index: int,
    open_calls: _OpenCalls,
) -> None:
    """Queue *response*'s calls by ID, oldest first, so a later return answers them in order.

    A call is answered before the next response, so one still queued when *response* reuses its ID was
    never answered (a run interrupted before its tools ran, say) and is dropped rather than left to pair
    with this response's return.
    """
    for part_index, part in enumerate(response.parts):
        if isinstance(part, ToolCallPart) and part.tool_call_id:
            pending = open_calls.setdefault(part.tool_call_id, deque())
            if pending and pending[0].position[0] != message_index:
                pending.clear()
            pending.append(_OpenCall((message_index, part_index), part))


def _settle_returns(
    request: ModelRequest,
    message_index: int,
    open_calls: _OpenCalls,
    pairs: list[ToolPair],
) -> None:
    """Answer the oldest open call of each reply in *request*, pairing it unless it was a retry."""
    for part_index, part in enumerate(request.parts):
        if not is_tool_reply(part):
            continue
        pending = open_calls.get(part.tool_call_id)
        if not pending:
            continue
        call_position, call = pending.popleft()
        # A legacy `RetryPromptPart` settles its call the way a retried return does: it re-issues the
        # call rather than answering it, so the call is consumed instead of waiting for a later turn
        # that reuses the id to pair with it.
        if isinstance(part, RetryPromptPart) or part.outcome == 'retried':  # pyright: ignore[reportDeprecated]
            continue
        pairs.append(
            ToolPair(
                part.tool_call_id,
                call.tool_name,
                call,
                part,
                len(pairs),
                call_position,
                (message_index, part_index),
            )
        )
