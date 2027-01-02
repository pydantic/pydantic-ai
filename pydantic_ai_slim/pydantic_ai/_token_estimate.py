"""Estimating the tokens a message history fills in a model's context window.

Shared by [`CompactionThreshold`][pydantic_ai.capabilities.CompactionThreshold] and Pydantic AI Harness, which
re-exports `estimate_text_tokens`, `estimate_token_count`, `estimate_context_tokens` and `estimate_message_tokens`.

Under durable execution, `CompactionThreshold` decides in workflow code, from the history's recorded usage and this
estimate, whether to compact. A workflow recorded by one release and replayed by another has to make the same
decision, so the estimate is pinned: `tests/test_token_estimate.py` checks it against exact values. A change to what
it returns ships behind a patch ID in `durable_exec/_base.py`, which each engine with a patch primitive checks, so a
history recorded before the change replays with the estimate it was recorded with. The estimate is synchronous, so it
never asks the engine itself: it reads the answer the current run recorded, which selects the count a replayed run gets.
Outside a run, and before a run has asked, it counts as the current release does.
"""

from __future__ import annotations

import re
import string
from collections.abc import Callable, Sequence
from json import dumps
from typing import TYPE_CHECKING, assert_never

from ._context_size import compacted_size, compaction_kept_responses, context_input_tokens, context_tokens
from ._instructions import instruction_window_start, is_loaded_block, is_lowered_statement, window_boundary_index
from ._run_context import LoweredEstimateAnswer, get_current_run_context
from .messages import (
    CapabilityLoadDeltaPart,
    CapabilityPart,
    CompactionPart,
    InstructionBaselinePart,
    InstructionDeltaPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    ModelSettingsDeltaPart,
    NativeToolCallPart,
    NativeToolReturnPart,
    RetryFeedbackPart,
    RetryPromptPart,  # pyright: ignore[reportDeprecated]  # TODO(v3): remove RetryPromptPart
    SpeechPart,
    StructuredContent,
    SystemPromptPart,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
    _post_compaction_window_start,  # pyright: ignore[reportPrivateUsage]
    is_multi_modal_content,
)

if TYPE_CHECKING:
    from .models import ModelRequestParameters
    from .tools import ToolDefinition

__all__ = (
    'CHARS_PER_TOKEN',
    'capability_part_text',
    'collect_message_text',
    'count_segments',
    'estimate_context_tokens',
    'estimate_message_tokens',
    'estimate_text_tokens',
    'estimate_token_count',
    'has_reported_usage',
    'tool_return_text',
    'user_prompt_texts',
)

CHARS_PER_TOKEN = 4
"""Rough approximation: ~4 characters per token on average."""


def user_prompt_texts(part: UserPromptPart) -> list[str]:
    """The textual items of a user prompt, in order, skipping binary and URL content.

    Only `str` and `TextContent` carry text. Callers choose how to join the items.
    """
    if isinstance(part.content, str):
        return [part.content]
    texts: list[str] = []
    for item in part.content:
        if isinstance(item, str):
            texts.append(item)
        elif isinstance(item, TextContent):
            texts.append(item.content)
    return texts


def tool_return_text(part: ToolReturnPart) -> str:
    """The tool return's content as text, with each file named by identifier rather than spelled out.

    The reference is the one a text-only tool result gives the model in its place
    (`ToolReturnPart.model_response_str_and_user_content`).
    """
    if not part.files:
        return str(part.content)
    return ' '.join(
        f'See file {item.identifier}.' if is_multi_modal_content(item) else str(item) for item in part.content_items()
    )


def capability_part_text(part: CapabilityPart) -> str:
    """The text of a capability part's content, as the model sees it, without a data kind's frame or note."""
    content = part.model_content()
    return ''.join(user_prompt_texts(UserPromptPart([content] if isinstance(content, StructuredContent) else content)))


def collect_message_text(messages: Sequence[ModelMessage]) -> list[str]:
    """Collect all text segments from a sequence of messages, excluding instructions."""
    return [segment for segments in _message_segments(messages) for segment in segments]


def _message_segments(messages: Sequence[ModelMessage]) -> list[list[str]]:
    """The text segments of each message, excluding instructions.

    Every part that carries text the provider is sent counts, including the ones a run only
    grows under load: a retry prompt, an extended-thinking block, the result of a
    provider-side tool. Leaving those out was tolerable while the budget was an absolute
    `max_tokens` the caller had calibrated against this same estimator; a fraction of the
    real window is only meaningful if the numerator measures the same request the
    denominator describes.

    `FilePart` is deliberately absent: its payload is binary, and counting its length as
    characters would be a number with no relation to what the provider bills.
    """
    # Core omits the changes from before the current instruction window, down to the part that opened it,
    # except the statements of a loaded capability and of one below operator authority, which it keeps sending
    # until a compaction.
    baseline_index = instruction_window_start(messages)
    loads_start = _post_compaction_window_start(messages)
    run_context = get_current_run_context()
    # From `__dict__`, as a context rebuilt inside a durable unit doesn't carry the field and raises on reading it.
    answer: LoweredEstimateAnswer | None = run_context.__dict__.get('_lowered_estimate') if run_context else None
    count_lowered = answer is None or answer.counts_lowered is not False
    per_message: list[list[str]] = []
    for index, message in enumerate(messages):
        if isinstance(message, ModelRequest):
            per_message.append(
                _request_segments(message, index, baseline_index, loads_start, count_lowered=count_lowered)
            )
        else:
            segments: list[str] = []
            for response_part in message.parts:
                segments.extend(_response_part_text(response_part))
            per_message.append(segments)
    return per_message


def _request_segments(
    message: ModelRequest, index: int, baseline_index: int, loads_start: tuple[int, int], *, count_lowered: bool
) -> list[str]:
    """The text segments of the request at *index*, without the instruction changes core omits."""
    opened_at = window_boundary_index(message) if index == baseline_index else -1
    segments: list[str] = []
    for part_index, request_part in enumerate(message.parts):
        if (
            isinstance(request_part, InstructionDeltaPart)
            and (index < baseline_index or part_index <= opened_at)
            and not (
                (is_loaded_block(request_part.id) or (count_lowered and is_lowered_statement(request_part)))
                and (index, part_index) >= loads_start
            )
        ):
            continue
        segments.extend(_request_part_text(request_part))
    return segments


def _collect_text(messages: Sequence[ModelMessage]) -> list[str]:
    """Collect all text segments from a sequence of messages, instructions included."""
    segments = collect_message_text(messages)
    segments.extend(_instructions_text(messages))
    return segments


def _request_part_text(part: ModelRequestPart) -> list[str]:
    """Text segments a single request part contributes to the token estimate."""
    match part:
        case UserPromptPart():
            return [''.join(user_prompt_texts(part))]
        case SystemPromptPart():
            return [part.content]
        case InstructionDeltaPart():
            return [part.render()]
        # Records what the request's instructions were made of, which are counted with the request.
        case InstructionBaselinePart():
            return []
        case ToolReturnPart():
            # Sent in full, a retried call's feedback included: a retry that answers a call travels as
            # that call's return. The tool-search and capability-load returns subclass `ToolReturnPart`,
            # so they arrive here too.
            return [tool_return_text(part)]
        case RetryFeedbackPart():
            # Retry feedback that answers no tool call. It is stored model-neutral and translated at
            # request time into a system prompt or a `<pyai:validation_errors>`-fenced user prompt, so it
            # occupies the window like the parts above. `model_response()` rather than
            # `str(part.content)`: the content is a list of `ErrorDetails` for a validation failure,
            # and this renders it the way the model sees it.
            return [part.model_response()]
        # TODO(v3): remove RetryPromptPart
        case RetryPromptPart():  # pyright: ignore[reportDeprecated]
            # The part the two above replaced. A stored history loads as one of them, but code that
            # builds one by hand and passes it as `message_history` still puts an instance here, and
            # this reads the history before the model translates it.
            return [str(part.content)]
        # Control bookkeeping rather than message text: it records which tools became available or capabilities were
        # loaded, and the schemas themselves travel in the request's tool definitions. Those schemas are not free -- this
        # estimator counts no tool definitions at all, so revealing tools mid-run costs context it does not see (tracked
        # separately); skipping the part is not a claim that the reveal was free.
        case ToolAvailabilityDeltaPart() | CapabilityLoadDeltaPart() | ModelSettingsDeltaPart():
            return []
        case CompactionPart():
            # A summary the application wrote, sent as text.
            return [part.content or '']
        case CapabilityPart():
            # A capability's record, rendered on the way to the model: its content fills the window. The frame's tags
            # and a kind's note aren't counted.
            return [capability_part_text(part)]
        case SpeechPart():
            # Count the transcript the provider bills against the window, not the binary audio.
            # Its own case keeps `case _` a real runtime branch.
            return [part.transcript or '']
        case _:  # pragma: no cover - reachable only on a pydantic-ai release newer than this one
            # A part type newer than this code: skip it, since this runs on every request.
            # `assert_never` under `TYPE_CHECKING` keeps the match exhaustive for pyright
            # without crashing at runtime on a newer pydantic-ai.
            if TYPE_CHECKING:
                assert_never(part)
            return []


def _response_part_text(part: ModelResponsePart) -> list[str]:
    """Text segments a single response part contributes to the token estimate."""
    if isinstance(part, TextPart):
        return [part.content]
    elif isinstance(part, ToolCallPart):
        return [part.tool_name, str(part.args)]
    elif isinstance(part, (ThinkingPart, CompactionPart)):
        # A redacted thinking block carries a signature and no text.
        return [part.content or '']
    elif isinstance(part, NativeToolCallPart):
        return [part.tool_name, str(part.args)]
    elif isinstance(part, NativeToolReturnPart):
        return [part.tool_name, part.model_response_str()]
    elif isinstance(part, SpeechPart):
        # `SpeechPart` is in both unions; a realtime assistant turn lands here. Count its
        # transcript for the same reason as on the request side.
        return [part.transcript or '']
    # Any other response part (e.g. `FilePart`) contributes no counted text, as before.
    return []


def _instructions_text(messages: Sequence[ModelMessage]) -> list[str]:
    """The instructions this history would be sent with, counted once.

    Every `ModelRequest` in a history carries the instructions in force when it was made, but
    a request sends one set. Summing them would multiply a system prompt by the number of
    turns, which is the opposite error from ignoring it. The most recent non-empty set is the
    one that goes, mirroring how a model synthesizes instructions from history.
    """
    for message in reversed(messages):
        if isinstance(message, ModelRequest) and message.instructions:
            return [message.instructions]
    return []


_LATIN_OR_CYRILLIC = re.compile(r'[\u00c0-\u024f\u0400-\u04ff]')
"""Accented Latin and Cyrillic letters, which tokenize denser than other non-ASCII text."""

_ASTRAL = re.compile(r'[\U00010000-\U0010ffff]')
"""Code points outside the BMP (emoji, CJK Extension B and later): about three tokens each."""

_ENCODED_RUN = re.compile(r'[A-Za-z0-9+/_-]{24,}={0,2}')
"""A base64 or base64url-like run, counted only when it mixes digits and both cases.

That rules out paths and identifiers, and leaves lowercase hex (hashes, UUIDs) at the prose rate.
"""


def _dense_surcharge(text: str) -> float:
    """Tokens *text* costs beyond `CHARS_PER_TOKEN`, for content that tokenizes denser than English prose.

    Rates are set at or above cl100k_base counts for Latin, Cyrillic, Greek, Arabic, CJK, base64 and
    JSON: an overcount compacts a little early, an undercount sends a request the provider rejects.
    cl100k_base spends more than the one-token rate on Hebrew and Thai (up to ~1.15 tokens per
    character), Indic scripts (1.3 to 1.5), Georgian, Armenian and Myanmar (~2) and Ethiopic (~2.3,
    on o200k_base too). o200k_base spends under 0.5 on most of these, so charging cl100k_base's rate
    would overcount newer tokenizers several times over; a `tokenizer` measures them exactly.

    - Accented Latin and Cyrillic cost 1.5 characters per token (Cyrillic measures ~2), code points
      outside the BMP three tokens each, and other non-ASCII characters a token each.
    - Encoded runs cost 1.25 characters per token (random base64 measures ~1.4).
    - Of the rest, the baseline covers a 12% share of JSON punctuation and an 8% share of digits, which
      prose and code stay under; each one beyond that costs ~1.25 and 0.5 tokens. Charging the surplus
      rather than switching on a density threshold means appended prose never lowers the estimate: the
      surplus shrinks by at most 0.14 tokens per added character, against the baseline's 0.25. Text
      under 32 characters skips this, so a reference like `See file 1a2b3c.` stays at the baseline.
    """
    baseline = 1 / CHARS_PER_TOKEN
    ascii_chars = len(text) if text.isascii() else len(text.encode('ascii', 'ignore'))
    non_ascii = len(text) - ascii_chars
    latin_or_cyrillic = len(text) - len(_LATIN_OR_CYRILLIC.sub('', text)) if non_ascii else 0
    astral = len(text) - len(_ASTRAL.sub('', text)) if non_ascii else 0
    runs = [
        run
        for run in _ENCODED_RUN.findall(text)
        if any(c.isdigit() for c in run) and any(c.isupper() for c in run) and any(c.islower() for c in run)
    ]
    encoded = sum(map(len, runs))
    surcharge = (
        latin_or_cyrillic * (1 / 1.5 - baseline)
        + astral * (3 - baseline)
        + (non_ascii - latin_or_cyrillic - astral) * (1 - baseline)
        + encoded * (1 / 1.25 - baseline)
    )
    if len(text) < 32:
        return surcharge
    plain = len(text) - encoded
    punctuation = sum(text.count(c) for c in '{}[],:"')
    digits = sum(text.count(c) - sum(run.count(c) for run in runs) for c in string.digits)
    return (
        surcharge
        + max(0, punctuation - 0.12 * plain) * (1.25 - baseline)
        + max(0, digits - 0.08 * plain) * (0.5 - baseline)
    )


def estimate_text_tokens(text: str, tokenizer: Callable[[str], int] | None = None) -> int:
    """Approximate the token count of a single string.

    Uses *tokenizer* when given, otherwise ~4 characters per token, priced up for non-ASCII
    scripts, base64-like runs and compact JSON.
    """
    return count_segments([text], tokenizer)


def count_segments(segments: Sequence[str], tokenizer: Callable[[str], int] | None) -> int:
    """Token count of text segments: per segment with *tokenizer* or the text estimate, truncated once over the sum."""
    if tokenizer is not None:
        return sum(tokenizer(s) for s in segments)
    return int(sum(len(s) / CHARS_PER_TOKEN + _dense_surcharge(s) for s in segments))


def estimate_token_count(
    messages: Sequence[ModelMessage],
    tokenizer: Callable[[str], int] | None = None,
) -> int:
    """Approximate token count for a sequence of messages.

    Args:
        messages: Messages to count tokens for.
        tokenizer: Optional callable that returns the token count for a string.
            When `None`, uses ~4 characters per token, priced up for non-ASCII scripts,
            base64-like runs and compact JSON.
    """
    return count_segments(_collect_text(messages), tokenizer)


def estimate_context_tokens(
    messages: Sequence[ModelMessage],
    tokenizer: Callable[[str], int] | None = None,
    *,
    model_request_parameters: ModelRequestParameters | None = None,
) -> int:
    """Best-available token count for the request this history would produce.

    Anchors on the most recent `ModelResponse` carrying provider-reported usage: its
    `input_tokens` measured everything the provider was actually sent for that request --
    instructions, tool definitions, and every prior message -- and its `output_tokens` measured
    the response's own parts, so their sum is ground truth for the history up to and including
    that response. A response whose usage sums several model requests re-counts the context of each,
    so it anchors on the input tokens of the one that measures the context instead: the first
    request of a Google long decode, the last sampling pass of an Anthropic response that reported
    its passes. Only the messages after the anchor are estimated with *tokenizer* or ~4
    characters per token, priced up for non-ASCII scripts, base64-like runs and compact JSON,
    without re-counting instructions, which the anchor already covers; when the instructions
    changed since the anchor, the estimate swaps the old set for the new one rather than adding
    the new set on top. Tool schemas named by availability deltas after the anchor are estimated
    from the pending request parameters. The tool definitions the heuristic cannot see, and the
    exact count of token-dense content before the anchor, are both inside the provider's number.

    Without provider usage, the history's message text falls back to `estimate_token_count`,
    while schemas named by availability deltas are still estimated from the pending request
    parameters.

    A response before the latest `CompactionPart`, or one a compaction kept as it was, measured the
    history the compaction replaced, so it's no anchor: see `_latest_usage_anchor`. When the anchor is from
    the run that compacted, the messages that compaction replaced and a history reloaded from a conversation
    store still holds are estimated too, since that run's requests never sent them but the next one does.

    A history rewritten *after* the anchor's request went out (a capability editing older
    messages mid-cycle) is overestimated, because the anchor still describes the pre-rewrite
    request; the next real response re-anchors it. Compacting slightly early is the cheap failure
    mode; the heuristic's multi-x underestimate on dense content, which lets the history blow the
    context window, is the expensive one.
    """
    if anchor := _latest_usage_anchor(messages, tokenizer):
        index, message, unsent = anchor
        anchored = context_tokens(message) + unsent
        segments = [
            *collect_message_text(messages[index + 1 :]),
            *_revealed_tool_schema_text(messages[index + 1 :], model_request_parameters),
        ]
        # The anchor paid for the instructions in force when its request was made. When the
        # latest instructions differ (dynamic instructions such as a clock, or a persisted
        # history resumed under a new prompt), the next request sends the new set *instead of*
        # the old one: swap one estimate for the other. Adding the new set on top would count
        # the instructions twice, and when unchanged neither needs counting.
        current_instructions = _instructions_text(messages)
        anchored_instructions = _instructions_text(messages[: index + 1])
        if current_instructions != anchored_instructions:
            anchored += count_segments(current_instructions, tokenizer)
            anchored -= count_segments(anchored_instructions, tokenizer)
        return max(anchored + count_segments(segments, tokenizer), 0)
    return count_segments(
        [*_collect_text(messages), *_revealed_tool_schema_text(messages, model_request_parameters)], tokenizer
    )


def estimate_message_tokens(
    messages: Sequence[ModelMessage],
    tokenizer: Callable[[str], int] | None = None,
) -> list[int]:
    """Tokens each message adds to a request, measured with provider-reported usage where the history has it.

    The text estimate (`tokenizer`, or ~4 characters per token priced up for dense text) misses
    what a provider counts but does not return as text, such as thinking kept as an empty part
    with a signature, and only approximates token-dense content. Usage measures both. A response
    counts at least its `output_tokens`. Between two responses that carry usage, the later
    `input_tokens` minus the earlier one is exactly what the earlier response and the requests
    after it added, so those messages share that difference in proportion to their estimates.
    Where the history did not grow between two such responses, as across a compaction, the
    difference measures nothing and the estimates stand; so do messages before the first such
    response and after the last. A response
    whose usage sums several model requests enters the difference with its input tokens as
    `context_input_tokens` reads them, since its summed `input_tokens` re-count each request's context.
    An Anthropic last pass also read that response's own earlier passes, so the difference credits
    them to the messages before it, which the response then counts again: the tail measures high.

    Instructions are left out: they are sent with every request, not carried by any one message.
    """
    counts = [
        max(
            count_segments(segments, tokenizer),
            message.usage.output_tokens if isinstance(message, ModelResponse) else 0,
        )
        for message, segments in zip(messages, _message_segments(messages))
    ]
    anchors = [index for index, message in enumerate(messages) if _reported_input_tokens(message)]
    for start, end in zip(anchors, anchors[1:]):
        span = _reported_input_tokens(messages[end]) - _reported_input_tokens(messages[start])
        if span <= 0:
            continue
        estimated = max(sum(counts[start:end]), 1)
        shares = [count * span // estimated for count in counts[start:end]]
        shares[0] += span - sum(shares)
        counts[start:end] = shares
    return counts


def _reported_input_tokens(message: ModelMessage) -> int:
    """The provider-reported input tokens of a response, or 0 for a request or a response without usage.

    For a response whose usage sums several model requests, as `context_input_tokens` reads it.
    """
    return context_input_tokens(message) if isinstance(message, ModelResponse) else 0


def has_reported_usage(messages: Sequence[ModelMessage]) -> bool:
    """Whether any response carries provider-reported input or output tokens."""
    return any(
        isinstance(message, ModelResponse) and (message.usage.input_tokens or message.usage.output_tokens)
        for message in messages
    )


def _latest_usage_anchor(
    messages: Sequence[ModelMessage], tokenizer: Callable[[str], int] | None = None
) -> tuple[int, ModelResponse, int] | None:
    """Return the latest usage anchor's index and response, and the estimated tokens before it that it never measured.

    A response before the latest `CompactionPart` measured the history that compaction replaced. So did one the
    compaction kept as it was, after its part: core records how many responses with usage a compaction kept on the
    message holding its part, and the first that many after it aren't anchors either, so a size trigger doesn't fire
    again right after a compaction. Counting responses rather than messages holds when consecutive requests are merged
    for sending. The response holding a provider's compaction part is one: its usage says what the compaction left
    behind.

    A conversation store keeps the messages a compaction replaced, so a reloaded history can hold more before the
    compacted request than it sent: core records the compacted history's size on that request to find them.
    """
    holder = next(
        (
            index
            for index in range(len(messages) - 1, -1, -1)
            if any(isinstance(part, CompactionPart) for part in messages[index].parts)
        ),
        None,
    )
    anchors = [
        (index, message)
        for index, message in enumerate(messages)
        if (holder is None or index >= holder) and isinstance(message, ModelResponse) and message.usage.input_tokens
    ]
    if holder is not None:
        fresh = [anchor for anchor in anchors if anchor[0] > holder][compaction_kept_responses(messages[holder]) :]
        anchors = fresh or [anchor for anchor in anchors if anchor[0] == holder]
    if not anchors:
        return None
    index, response = anchors[-1]
    return index, response, _unsent_tokens(messages, index, response, holder, tokenizer)


def _unsent_tokens(
    messages: Sequence[ModelMessage],
    index: int,
    anchor: ModelResponse,
    holder: int | None,
    tokenizer: Callable[[str], int] | None,
) -> int:
    """The estimated tokens a reloaded history holds up to `anchor` that the compacted request, so `anchor`, never sent.

    Those are the messages the compaction replaced, wherever a store keeps them: the reloaded history up to the request
    holding the record, less the compacted history's own estimate. The record is in the default estimate's units, so
    the difference is scaled to *tokenizer*'s. Only a response of the compacting run measured the compacted history
    alone: a later run sent what it reloaded.
    """
    stop = -1 if holder is None else holder - 1
    record = next(
        (
            (position, size)
            for position in range(index - 1, stop, -1)
            if isinstance(request := messages[position], ModelRequest) and (size := compacted_size(request)) is not None
        ),
        None,
    )
    if record is None:
        return 0
    position, sent = record
    answer = next(message for message in messages[position + 1 :] if isinstance(message, ModelResponse))
    if answer.run_id != anchor.run_id:
        return 0
    stored = messages[: position + 1]
    held = estimate_token_count(stored)
    unsent = max(held - sent, 0)
    return unsent * estimate_token_count(stored, tokenizer) // held if tokenizer and unsent else unsent


def _revealed_tool_names(messages: Sequence[ModelMessage]) -> set[str]:
    """Return tool names recorded as newly available in *messages*."""
    return {
        tool_name
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolAvailabilityDeltaPart)
        for tool_name in part.tools_added
    }


def _revealed_tool_schema_text(
    messages: Sequence[ModelMessage], model_request_parameters: ModelRequestParameters | None
) -> list[str]:
    """Return schemas added to the request by availability deltas in *messages*."""
    if model_request_parameters is None:
        return []
    return [
        _tool_schema_text(tool)
        for tool_name in _revealed_tool_names(messages)
        if (tool := model_request_parameters.tool_defs.get(tool_name)) is not None
    ]


def _tool_schema_text(tool: ToolDefinition) -> str:
    """Return the model-visible text fields of a tool definition for local estimation."""
    return ''.join((tool.name, tool.description or '', dumps(tool.parameters_json_schema, sort_keys=True)))
