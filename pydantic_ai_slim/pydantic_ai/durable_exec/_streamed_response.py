"""Carry what a model stream produced before failing across a durable boundary, next to the model error.

A durable unit reports it to the durable container as JSON, and the container reads it back, so that the run knows
output already went out and doesn't start over.
"""

from __future__ import annotations

from dataclasses import fields, replace
from typing import cast

from pydantic import JsonValue, TypeAdapter, ValidationError
from pydantic_core import PydanticSerializationError

from ..messages import ModelResponse, ThinkingPart

__all__ = ('dump_streamed_response', 'load_streamed_response')

_response_adapter: TypeAdapter[ModelResponse] = TypeAdapter(ModelResponse)


def dump_streamed_response(response: ModelResponse) -> dict[str, JsonValue]:
    """The JSON form of what a model stream produced before failing, which `load_streamed_response` can read back.

    It crosses next to the encoded error. A model or provider can put values in it that can't be written as JSON, or
    that don't validate when read back. Each part and field that does both is kept, so the model error still crosses
    with its type.
    """
    # Both errors quote the response, so nothing else runs while one is being handled, which would chain it to
    # whatever that raised. For the same reason, only the first dump reports serializer warnings.
    try:
        data = _response_adapter.dump_python(response, mode='json')
    except PydanticSerializationError:
        data = None
    if data is None:
        parts = [part for part in response.parts if _is_writable(ModelResponse(parts=[part]))]
        kept = _with_parts(replace(response, parts=parts))
        unwritable = {field.name for field in fields(ModelResponse) if not _is_writable(kept, include={field.name})}
        # A field that is left out keeps the default an empty response has for it.
        data = {**_dump_quietly(ModelResponse(parts=[])), **_dump_quietly(kept, exclude=unwritable)}
    if not _is_readable(data):
        data = _dump_quietly(load_streamed_response(data))
    return data


def load_streamed_response(data: dict[str, JsonValue]) -> ModelResponse:
    """Read back what `dump_streamed_response` wrote, keeping each part and field that validates.

    Records written without that check can hold values that don't, and a workflow replaying one must still get the
    model error rather than a `ValidationError`.
    """
    if _is_readable(data):
        return _response_adapter.validate_python(data)
    # `dump_python` of a `ModelResponse` wrote `data`, so `parts` is a list.
    parts = cast(list[JsonValue], data['parts'])
    kept: dict[str, JsonValue] = {'parts': [part for part in parts if _is_readable({'parts': [part]})]}
    for name, value in data.items():
        if name != 'parts' and _is_readable({**kept, name: value}):
            kept[name] = value
    return _with_parts(_response_adapter.validate_python(kept))


def _with_parts(response: ModelResponse) -> ModelResponse:
    """`response`, with an empty `ThinkingPart` if it has no parts.

    A replayed stream with no parts yields no events, so its error would read as a failure to open the stream, which
    `ModelFallback` starts over from, though output already went out. It isn't an empty text part, because the response
    stays in the message history, and that would go back to a provider as an empty text block, which some APIs reject.
    By default the OpenAI, Anthropic, Google and Bedrock models send nothing for an empty thinking part. A chat model
    that sends thinking back in a field of its own sends that field empty.
    """
    return response if response.parts else replace(response, parts=[ThinkingPart('')])


def _dump_quietly(
    response: ModelResponse, *, include: set[str] | None = None, exclude: set[str] | None = None
) -> dict[str, JsonValue]:
    return _response_adapter.dump_python(response, mode='json', include=include, exclude=exclude, warnings=False)


def _is_writable(response: ModelResponse, *, include: set[str] | None = None) -> bool:
    try:
        _dump_quietly(response, include=include)
    except PydanticSerializationError:
        return False
    return True


def _is_readable(data: object) -> bool:
    try:
        _response_adapter.validate_python(data)
    except ValidationError:
        return False
    return True
