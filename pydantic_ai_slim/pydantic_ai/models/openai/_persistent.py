"""Persistent reasoning beta items not yet typed by openai-python 3.50."""

from __future__ import annotations as _annotations

from typing import Any, cast

from openai.types import responses
from openai.types.shared_params import Reasoning

from ..._utils import is_str_dict
from ...exceptions import UserError
from ...messages import NativeToolCallPart, NativeToolReturnPart, ThinkingPart
from ._settings import OpenAIResponsesModelSettings

_TIMING_TYPES = {'reasoning_deadline', 'current_time_reminder', 'clock_call', 'clock_call_output'}


def persistent_reasoning() -> Reasoning:
    return cast(Reasoning, {'experimental': {'persistent': {'deadline': '24h'}}})


def add_clock(settings: OpenAIResponsesModelSettings, tools: list[responses.ToolParam]) -> None:
    deadline: str | None = settings.get('openai_reasoning_deadline')
    if deadline is None:
        return
    if str(deadline) != '24h':
        raise UserError("`openai_reasoning_deadline` only supports '24h'.")
    for key in ('openai_reasoning_effort', 'openai_reasoning_mode', 'openai_conversation_id', 'openai_truncation'):
        if settings.get(key) is not None:
            raise UserError(f'`openai_reasoning_deadline` cannot be combined with `{key}`.')
    if settings.get('openai_send_reasoning_ids') is False:
        raise UserError('Persistent reasoning requires `openai_send_reasoning_ids` for history replay.')
    if not any(str(tool['type']) == 'clock' for tool in tools):
        tools.append(cast(responses.ToolParam, {'type': 'clock'}))


def timing_part(
    item: responses.ResponseOutputItem, provider: str
) -> ThinkingPart | NativeToolCallPart | NativeToolReturnPart | None:
    # The SDK can construct an unknown item as a ResponseOutputMessage. Dispatch by wire type first.
    kind = str(item.type)
    if kind not in _TIMING_TYPES:
        return None
    data = item.model_dump(mode='json', exclude_unset=True, warnings=False)
    details = {'timing_item': data}
    if kind == 'clock_call':
        return NativeToolCallPart(
            'clock', {}, tool_call_id=data['call_id'], id=item.id, provider_name=provider, provider_details=details
        )
    if kind == 'clock_call_output':
        return NativeToolReturnPart(
            'clock',
            data['output'],
            tool_call_id=data['call_id'],
            provider_name=provider,
            provider_details=details,
        )
    return ThinkingPart('', id=item.id, provider_name=provider, provider_details=details)


def timing_input(details: dict[str, Any] | None) -> responses.ResponseInputItemParam | None:
    data = (details or {}).get('timing_item')
    if is_str_dict(data) and data.get('type') in _TIMING_TYPES:
        return cast(responses.ResponseInputItemParam, data)
    return None
