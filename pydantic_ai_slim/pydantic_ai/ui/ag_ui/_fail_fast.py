"""`RunAgentInput` validation that stops at the first invalid item of each client-supplied list."""

from typing import TYPE_CHECKING, Annotated, Union, get_args

from ag_ui.core import AssistantMessage, Message, RunAgentInput, ToolMessage, UserMessage
from pydantic import BaseModel, Field, TypeAdapter

from ..._utils import is_list
from .._fail_fast import fail_fast_model, is_json_value, restore_class

_message_union, _discriminator = get_args(Message)
_PUBLIC_MESSAGES: dict[type[BaseModel], type[BaseModel]] = {
    fail_fast_model(public): public for public in (UserMessage, ToolMessage, AssistantMessage)
}
_substitutes = {public: private for private, public in _PUBLIC_MESSAGES.items()}
if TYPE_CHECKING:
    _Message = Message
else:
    _Message = Annotated[
        Union[tuple(_substitutes.get(member, member) for member in get_args(_message_union))],  # noqa: UP007
        _discriminator,
    ]
_FailFastRunAgentInput = fail_fast_model(RunAgentInput, {'messages': list[_Message]})


_messages_ta: TypeAdapter[list[Message]] = TypeAdapter(Annotated[list[_Message], Field(fail_fast=True)])
_plain_messages_ta: TypeAdapter[list[Message]] = TypeAdapter(list[Message])


def _restore_public_classes(messages: list[Message]) -> None:
    for message in messages:
        if public := _PUBLIC_MESSAGES.get(type(message)):
            restore_class(message, public)


def _as_public(run_input: RunAgentInput) -> RunAgentInput:
    _restore_public_classes(run_input.messages)
    restore_class(run_input, RunAgentInput)
    return run_input


def validate_messages(value: object) -> list[Message]:
    """Validate the messages nested in a history, which a client sent or Python code built."""
    if not (is_list(value) and is_json_value(value)):
        return _plain_messages_ta.validate_python(value)
    messages = _messages_ta.validate_python(value)
    _restore_public_classes(messages)
    return messages


def validate_run_input_json(body: bytes) -> RunAgentInput:
    """`RunAgentInput.model_validate_json`, failing fast on each list."""
    return _as_public(_FailFastRunAgentInput.model_validate_json(body))


def validate_run_input(payload: object) -> RunAgentInput:
    """`RunAgentInput.model_validate`, failing fast on each list."""
    return _as_public(_FailFastRunAgentInput.model_validate(payload))
