"""The context size of a model response, which its usage overstates when it sums several model requests.

Some responses sum the usage of several requests to the model: google-genai continues a long decode in further
requests, each sending the output so far back as input, and Anthropic samples the model once per round of a
server-side tool loop and once more for a compaction. That sum is what the requests cost, but overstates the context
the model was given. The model stamps the context size on the response, and context-size readers
(`RunContext.context_window_used`, the per-request input token limit, harness compaction) read it back here.

A response from `AnthropicModel.compact_messages` is stamped with zero input tokens: its usage is the conversation it
summarized, but the context it leaves behind is the summary, its output.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from . import _utils
from .messages import (
    _PYDANTIC_AI_METADATA_KEY,  # pyright: ignore[reportPrivateUsage]
    ModelMessage,
    ModelRequest,
    ModelResponse,
)

if TYPE_CHECKING:
    from .models import StreamedResponse

__all__ = (
    'compacted_size',
    'compaction_kept_responses',
    'context_input_tokens',
    'context_tokens',
    'mark_compacted_size',
    'mark_compaction_kept_responses',
    'mark_context_input_tokens',
    'mark_context_window',
    'marked_context_input_tokens',
    'recorded_context_window',
    'unmark_compacted_size',
)

# Unlike the continuation replace marker in `models/_continuation.py`, this one persists into history, where
# context-size estimates read it back.
_CONTEXT_INPUT_TOKENS_KEY = 'context_input_tokens'
# The key v2.56.0 stamped Google long decodes with, still read from the histories it saved.
_INITIAL_INPUT_TOKENS_KEY = 'initial_input_tokens'
# Internal, not public API: on the message holding a compaction's part, how many responses with usage the compaction kept
# as they were after it. They measured the history before the compaction, so context-size estimates don't read them as
# the compacted history's size. Responses rather than messages, as a request is sent merged with the ones next to it.
_COMPACTION_KEPT_RESPONSES_KEY = 'compaction_kept_responses'
# Internal, not public API: on the request a compaction with its part in a request ends with, the compacted history's
# estimated tokens. A conversation store keeps the messages that compaction replaced, so `_token_estimate` estimates a
# reloaded history beyond it, which the compacted request never sent.
_COMPACTED_SIZE_KEY = 'compacted_size'
# Internal, not public API: on a response a durable model unit returned, the context window of the model that served
# it, as `{'model_name': ..., 'tokens': ...}`. Measured inside the unit, so a replay reads the recorded window rather
# than the one its own release or pricing data would resolve, and decides what the recorded run did.
_CONTEXT_WINDOW_KEY = 'context_window'


def mark_context_input_tokens(response: ModelResponse | StreamedResponse, input_tokens: int) -> None:
    """Record the input tokens that measure the context of `response`, when its usage sums several model requests."""
    metadata = dict(response.metadata or {})
    namespace = metadata.get(_PYDANTIC_AI_METADATA_KEY)
    metadata[_PYDANTIC_AI_METADATA_KEY] = {
        **(namespace if _utils.is_str_dict(namespace) else {}),
        _CONTEXT_INPUT_TOKENS_KEY: input_tokens,
    }
    response.metadata = metadata


def marked_context_input_tokens(response: ModelResponse | StreamedResponse) -> int | None:
    """The input tokens `mark_context_input_tokens` recorded on `response`, or `None` if it has none."""
    namespace = (response.metadata or {}).get(_PYDANTIC_AI_METADATA_KEY)
    if not _utils.is_str_dict(namespace):
        return None
    for key in (_CONTEXT_INPUT_TOKENS_KEY, _INITIAL_INPUT_TOKENS_KEY):
        if isinstance(input_tokens := namespace.get(key), int) and not isinstance(input_tokens, bool):
            return input_tokens
    return None


def mark_compacted_size(request: ModelRequest, tokens: int) -> None:
    """Record on the request a compaction ends with the estimated tokens of the compacted history up to it."""
    metadata = dict(request.metadata or {})
    namespace = metadata.get(_PYDANTIC_AI_METADATA_KEY)
    metadata[_PYDANTIC_AI_METADATA_KEY] = {
        **(namespace if _utils.is_str_dict(namespace) else {}),
        _COMPACTED_SIZE_KEY: tokens,
    }
    request.metadata = metadata


def unmark_compacted_size(request: ModelRequest) -> None:
    """Remove the compacted size `mark_compacted_size` recorded on `request`, for a compaction that was discarded."""
    metadata = dict(request.metadata or {})
    namespace = metadata.pop(_PYDANTIC_AI_METADATA_KEY, None)
    # A hook may have replaced the metadata since the record was written: then there's nothing to remove.
    if not _utils.is_str_dict(namespace) or _COMPACTED_SIZE_KEY not in namespace:
        return
    rest = {key: value for key, value in namespace.items() if key != _COMPACTED_SIZE_KEY}
    if rest:
        metadata[_PYDANTIC_AI_METADATA_KEY] = rest
    request.metadata = metadata or None


def compacted_size(request: ModelRequest) -> int | None:
    """The estimated tokens of the compacted history ending in this request, if a compaction recorded them."""
    namespace = (request.metadata or {}).get(_PYDANTIC_AI_METADATA_KEY)
    size = namespace.get(_COMPACTED_SIZE_KEY) if _utils.is_str_dict(namespace) else None
    return size if isinstance(size, int) and not isinstance(size, bool) and size >= 0 else None


def mark_compaction_kept_responses(holder: ModelMessage, kept: int) -> None:
    """Record on the message holding a compaction's part how many responses with usage it kept as they were after it."""
    metadata = dict(holder.metadata or {})
    namespace = metadata.get(_PYDANTIC_AI_METADATA_KEY)
    metadata[_PYDANTIC_AI_METADATA_KEY] = {
        **(namespace if _utils.is_str_dict(namespace) else {}),
        _COMPACTION_KEPT_RESPONSES_KEY: kept,
    }
    holder.metadata = metadata


def compaction_kept_responses(holder: ModelMessage) -> int:
    """How many responses with usage `holder`'s compaction kept, as `mark_compaction_kept_responses` recorded, or 0."""
    namespace = (holder.metadata or {}).get(_PYDANTIC_AI_METADATA_KEY)
    if (
        _utils.is_str_dict(namespace)
        and isinstance(kept := namespace.get(_COMPACTION_KEPT_RESPONSES_KEY), int)
        and not isinstance(kept, bool)
    ):
        return kept
    return 0


def mark_context_window(response: ModelResponse, model_name: str, context_window: int | None) -> None:
    """Record on `response` the context window of the model named `model_name` that served it, if it's known.

    Called inside the durable unit that made the request, so the window is part of the unit's recorded result.
    """
    if context_window is None:
        return
    metadata = dict(response.metadata or {})
    namespace = metadata.get(_PYDANTIC_AI_METADATA_KEY)
    metadata[_PYDANTIC_AI_METADATA_KEY] = {
        **(namespace if _utils.is_str_dict(namespace) else {}),
        _CONTEXT_WINDOW_KEY: {
            'model_name': model_name,
            'tokens': context_window,
        },
    }
    response.metadata = metadata


def recorded_context_window(messages: Sequence[ModelMessage], model_name: str) -> int | None:
    """The context window `mark_context_window` recorded on the latest response served by `model_name`, or `None`."""
    for message in reversed(messages):
        if not isinstance(message, ModelResponse):
            continue
        namespace = (message.metadata or {}).get(_PYDANTIC_AI_METADATA_KEY)
        recorded = namespace.get(_CONTEXT_WINDOW_KEY) if _utils.is_str_dict(namespace) else None
        if (
            _utils.is_str_dict(recorded)
            and recorded.get('model_name') == model_name
            and isinstance(tokens := recorded.get('tokens'), int)
            and not isinstance(tokens, bool)
        ):
            return tokens
    return None


def context_input_tokens(response: ModelResponse) -> int:
    """The input tokens of `response` as a measure of context size, for context-window checks rather than cost.

    That is `usage.input_tokens`, except for a response whose usage sums several model requests (see
    `mark_context_input_tokens`): the first request's input tokens for a Google long decode, the last sampling pass's
    for an Anthropic response that reported its passes.
    """
    marked = marked_context_input_tokens(response)
    return response.usage.input_tokens if marked is None else marked


def context_tokens(response: ModelResponse) -> int:
    """The context `response` leaves behind: its input tokens, as `context_input_tokens` reads them, plus its output."""
    return context_input_tokens(response) + response.usage.output_tokens
