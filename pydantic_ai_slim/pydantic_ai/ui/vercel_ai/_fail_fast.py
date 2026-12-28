"""Request validation that stops at the first invalid item of each client-supplied list.

A message part is also validated against the one model its tag picks. The undiscriminated `UIMessagePart`
union reports every member's errors for each invalid part.
"""

from typing import TYPE_CHECKING, Annotated, Union, get_args

from pydantic import Discriminator, Field, Tag, TypeAdapter

from ..._utils import is_list, is_str_dict
from .._fail_fast import fail_fast_model, is_json_value, restore_class
from .request_types import (
    BaseUIPart,
    DataUIPart,
    RegenerateMessage,
    RequestData,
    SubmitMessage,
    UIMessage,
    UIMessagePart,
)


def _implied_tool_state(part: dict[str, object]) -> str:
    """The state of a tool part that leaves `state` out, which its other fields decide."""
    if 'errorText' in part or 'error_text' in part:
        return 'output-error'
    if not part.keys().isdisjoint(('output', 'preliminary', 'resultProviderMetadata', 'result_provider_metadata')):
        return 'output-available'
    return 'input-streaming'


def _implied_part_type(part: dict[str, object]) -> str:
    """The `type` of a part that leaves it out, which only the models with a default `type` allow."""
    if 'toolName' in part or 'tool_name' in part:
        return 'dynamic-tool'
    if 'text' in part:
        return 'reasoning' if 'id' in part else 'text'
    if 'sourceId' in part or 'source_id' in part:
        return 'source-url' if 'url' in part else 'source-document'
    if 'url' in part:
        return 'file'
    return 'step-start'


def _member_tag(model: type[BaseUIPart]) -> str:
    if model is DataUIPart:
        return 'data'
    if 'tool_call_id' in model.model_fields:
        family = 'dynamic-tool' if 'tool_name' in model.model_fields else 'tool'
        return f'{family}:{model.model_fields["state"].default}'
    return f'{model.model_fields["type"].default}'


def _part_tag(value: object) -> str | None:
    """The tag of the one `UIMessagePart` model a part of a request is validated against."""
    if not is_str_dict(value):
        return None
    kind = value['type'] if 'type' in value else _implied_part_type(value)
    if not isinstance(kind, str):
        return None
    if kind.startswith('data-'):
        return 'data'
    if kind == 'dynamic-tool' or kind.startswith('tool-'):
        family = 'dynamic-tool' if kind == 'dynamic-tool' else 'tool'
        state = value['state'] if 'state' in value else _implied_tool_state(value)
        return f'{family}:{state}' if isinstance(state, str) else family
    return kind


if TYPE_CHECKING:
    _TaggedUIMessagePart = UIMessagePart
else:
    _TaggedUIMessagePart = Annotated[
        Union[tuple(Annotated[model, Tag(_member_tag(model))] for model in get_args(UIMessagePart))],  # noqa: UP007
        Discriminator(_part_tag),
    ]

_FailFastUIMessage = fail_fast_model(UIMessage, {'parts': list[_TaggedUIMessagePart]})
if TYPE_CHECKING:
    _Message = UIMessage
else:
    _Message = _FailFastUIMessage
_PUBLIC_REQUESTS = {
    fail_fast_model(public, {'messages': list[_Message]}): public for public in (SubmitMessage, RegenerateMessage)
}
if TYPE_CHECKING:
    _FailFastRequestData = RequestData
else:
    _FailFastRequestData = Annotated[Union[tuple(_PUBLIC_REQUESTS)], Discriminator('trigger')]  # noqa: UP007

_request_data_ta: TypeAdapter[RequestData] = TypeAdapter(_FailFastRequestData)
_messages_ta: TypeAdapter[list[UIMessage]] = TypeAdapter(Annotated[list[_Message], Field(fail_fast=True)])
_plain_messages_ta: TypeAdapter[list[UIMessage]] = TypeAdapter(list[UIMessage])


def _restore_public_classes(messages: list[UIMessage]) -> None:
    for message in messages:
        restore_class(message, UIMessage)


def validate_request_json(body: bytes) -> RequestData:
    """Validate a request body as `RequestData`, failing fast on each list."""
    request = _request_data_ta.validate_json(body)
    _restore_public_classes(request.messages)
    restore_class(request, _PUBLIC_REQUESTS[type(request)])
    return request


def validate_messages(value: object) -> list[UIMessage]:
    """Validate the messages nested in a history, which a client sent or Python code built."""
    if not (is_list(value) and is_json_value(value)):
        return _plain_messages_ta.validate_python(value)
    messages = _messages_ta.validate_python(value)
    _restore_public_classes(messages)
    return messages
