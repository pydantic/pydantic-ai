"""`RunAgentInput` validation that stops at the first invalid item of each client-supplied list.

Without this, an invalid request body costs one error per invalid item, all of them built in memory.
Pydantic only reads `fail_fast` from the field that declares a list, so the models that declare one are
subclassed, with the same names and fields.
"""

from collections.abc import Mapping
from types import UnionType
from typing import TYPE_CHECKING, Annotated, TypeVar, Union, get_args, get_origin

from ag_ui.core import AssistantMessage, Message, RunAgentInput, ToolMessage, UserMessage
from pydantic import BaseModel, Field, TypeAdapter, create_model

from ..._utils import is_list

_ModelT = TypeVar('_ModelT', bound=BaseModel)


def _stop_at_first_error(annotation: object) -> object:
    origin = get_origin(annotation)
    if origin is list:
        return Annotated[annotation, Field(fail_fast=True)]
    if origin is Union or origin is UnionType:
        return Union[tuple(_stop_at_first_error(arg) for arg in get_args(annotation))]  # noqa: UP007
    return annotation


def _fail_fast_model(model: type[_ModelT], annotations: Mapping[str, object] | None = None) -> type[_ModelT]:
    # Derived from the installed fields: which ones hold a list, and which are required, depends on the
    # `ag-ui-protocol` version.
    fields: dict[str, tuple[object, object]] = {}
    for name, field in model.model_fields.items():
        annotation = (annotations or {}).get(name, field.annotation)
        if (fail_fast := _stop_at_first_error(annotation)) != field.annotation:
            fields[name] = (fail_fast, field)
    # `create_model` takes field definitions as keyword arguments, which only a computed `**` can't type.
    return create_model(model.__name__, __base__=model, **fields)  # pyright: ignore[reportCallIssue, reportArgumentType, reportUnknownVariableType]


_message_union, _discriminator = get_args(Message)
_PUBLIC_MESSAGES: dict[type[BaseModel], type[BaseModel]] = {
    _fail_fast_model(public): public for public in (UserMessage, ToolMessage, AssistantMessage)
}
_substitutes = {public: private for private, public in _PUBLIC_MESSAGES.items()}
if TYPE_CHECKING:
    _Message = Message
else:
    _Message = Annotated[
        Union[tuple(_substitutes.get(member, member) for member in get_args(_message_union))],  # noqa: UP007
        _discriminator,
    ]
_FailFastRunAgentInput = _fail_fast_model(RunAgentInput, {'messages': list[_Message]})


_messages_ta: TypeAdapter[list[Message]] = TypeAdapter(Annotated[list[_Message], Field(fail_fast=True)])
_message_instances_ta: TypeAdapter[list[Message]] = TypeAdapter(Annotated[list[Message], Field(fail_fast=True)])


def _restore_public_classes(messages: list[Message]) -> None:
    # The subclasses add no fields, so swapping the class back is exact. Left in place, a message would
    # compare unequal to the same message built with the public class.
    for message in messages:
        if public := _PUBLIC_MESSAGES.get(type(message)):
            object.__setattr__(message, '__class__', public)


def _as_public(run_input: RunAgentInput) -> RunAgentInput:
    _restore_public_classes(run_input.messages)
    object.__setattr__(run_input, '__class__', RunAgentInput)
    return run_input


def validate_messages(value: object) -> list[Message]:
    """Validate a list of messages, failing fast on each list."""
    # The subclasses reject an instance of the public class they derive from, which only Python code can pass.
    if is_list(value) and any(isinstance(item, BaseModel) for item in value):
        return _message_instances_ta.validate_python(value)
    messages = _messages_ta.validate_python(value)
    _restore_public_classes(messages)
    return messages


def validate_run_input_json(body: bytes) -> RunAgentInput:
    """`RunAgentInput.model_validate_json`, failing fast on each list."""
    return _as_public(_FailFastRunAgentInput.model_validate_json(body))


def validate_run_input(payload: object) -> RunAgentInput:
    """`RunAgentInput.model_validate`, failing fast on each list."""
    return _as_public(_FailFastRunAgentInput.model_validate(payload))
