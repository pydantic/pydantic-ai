"""Persistent reasoning, an experimental Responses API beta.

The `reasoning.experimental.persistent` block, the hosted `clock` tool and the four timing item types are from
https://developers.openai.com/api/docs/guides/persistent-reasoning.
"""

from __future__ import annotations as _annotations

from typing import Any, cast

from openai.types import responses
from openai.types.shared_params import Reasoning

from ..._utils import is_str_dict
from ...messages import NativeToolCallPart, NativeToolReturnPart, ThinkingPart

_TIMING_TYPES = {'reasoning_deadline', 'current_time_reminder', 'clock_call', 'clock_call_output'}


def persistent_reasoning(deadline: str) -> Reasoning:
    return cast(Reasoning, {'experimental': {'persistent': {'deadline': deadline}}})


def add_clock(tools: list[responses.ToolParam]) -> None:
    """Add the hosted clock, which a persistent turn reads the time from."""
    # A restricted `tool_choice` leaves the clock out: the API rejects it in `allowed_tools`, and the turn still gets
    # the time from a `current_time_reminder`. `test_persistent_reasoning_restricted_tool_choice` and
    # `test_openai_rejects_clock_in_allowed_tools` pin both.
    tools.append({'type': 'clock'})


def timing_part(
    item: responses.ResponseOutputItem, provider: str
) -> ThinkingPart | NativeToolCallPart | NativeToolReturnPart | None:
    """The part a timing item is kept on, with the item as OpenAI sent it under `provider_details['timing_item']`."""
    # The SDK can construct an unknown item as a ResponseOutputMessage. Dispatch by wire type first.
    kind = str(item.type)
    if kind not in _TIMING_TYPES:
        return None
    # `exclude_unset` keeps only the fields on the wire, not the defaults of the class the SDK picked.
    data = item.model_dump(mode='json', exclude_unset=True, warnings=False)
    details = {'timing_item': data}
    if kind == 'clock_call':
        return NativeToolCallPart(
            'clock', {}, tool_call_id=data['call_id'], id=item.id, provider_name=provider, provider_details=details
        )
    if kind == 'clock_call_output':
        return NativeToolReturnPart(
            'clock', data['output'], tool_call_id=data['call_id'], provider_name=provider, provider_details=details
        )
    return ThinkingPart('', id=item.id, provider_name=provider, provider_details=details)


def timing_input(details: dict[str, Any] | None) -> responses.ResponseInputItemParam | None:
    data = (details or {}).get('timing_item')
    if is_str_dict(data) and data.get('type') in _TIMING_TYPES:
        return cast(responses.ResponseInputItemParam, data)
    return None
