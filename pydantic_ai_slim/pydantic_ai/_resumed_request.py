"""Boundary tracking for a trailing `ModelRequest` resumed from `message_history` without a new prompt."""

from __future__ import annotations as _annotations

from collections.abc import Sequence

from . import messages as _messages


def resumed_request_index(messages: Sequence[_messages.ModelMessage], request: _messages.ModelRequest) -> int:
    """The position of `request` in `messages`, the history the before-chain left on the step that resumes it.

    That's the last message, unless a hook added messages after it while also rebuilding the request, like
    system prompt reinjection, which defeats identity and value matching. A rebuild keeps the request's parts,
    so the last request holding one of them is the rebuilt request.
    """
    index = last_request_holding(messages, request.parts)
    return len(messages) - 1 if index is None else index


def last_request_holding(
    messages: Sequence[_messages.ModelMessage],
    parts: Sequence[_messages.ModelRequestPart],
    *,
    run_id: str | None = None,
) -> int | None:
    """The position of the last `ModelRequest` in `messages` holding one of `parts` itself, not an equal part.

    With `run_id`, only a request stamped with that run counts: a request built later out of parts moved from
    another one, such as the pinned parts a compaction gathers into a request of its own, isn't stamped yet.
    """
    # `parts` keeps its parts alive, so their ids can't be reused by other objects during the scan.
    part_ids = {id(part) for part in parts}
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if (
            isinstance(message, _messages.ModelRequest)
            and (run_id is None or message.run_id == run_id)
            and any(id(part) in part_ids for part in message.parts)
        ):
            return index
    return None


def first_run_id_index(messages: Sequence[_messages.ModelMessage], run_id: str) -> int:
    """Return the index of the first message for the current run, or len(messages) if none are found."""
    for index, message in enumerate(messages):
        if message.run_id == run_id:
            return index
    return len(messages)


def first_new_message_index(
    messages: list[_messages.ModelMessage],
    run_id: str,
    *,
    resumed_request: _messages.ModelRequest | None,
    resumed_request_index: int | None,
) -> int:
    """Return the first index that should be included in `new_messages()`.

    When resuming from `message_history` without a new user prompt, the trailing
    `ModelRequest` is prior context even though the framework stamps it with the current
    `run_id` for adapter bookkeeping, so it must be excluded. A capability or history processor
    can mutate the message list before this runs, so the resumed request is located by trying
    progressively looser fallbacks, each robust to a different kind of mutation:

    1. Object identity (`is`) — survives reordering, insertion, and removal of *other* messages.
       It also follows a `prepare_model_request` hook's in-place replacement of the request.
    2. Value match (`_is_same_request`) — survives loss of identity (e.g. a deep-copying
       processor) as long as the request's fields are unchanged.
    3. Part identity — the last request holding one of the request's part objects. Survives a
       rebuild that keeps some of its parts, alongside any change to the messages around it: system-prompt
       reinjection's `replace(request, parts=[*system_prompt, *parts])` keeps the parts after the prompt,
       and a processor that replaces those keeps a system prompt that renders the same. A look-alike
       request has parts of its own, so it never matches, and neither does a request built from parts moved out
       of the resumed request, like the pinned parts a compaction gathers: it isn't stamped with the run yet.
    4. Position (`resumed_request_index`, pinned while preparing the request) — survives an
       in-place rebuild that replaces all of the request's parts, which defeats the matches above,
       as long as no messages are added or removed after the request.

    Falling back to the first message carrying the current `run_id` is the last resort. The resuming
    step then tracks the request it located, so a rebuild on that step leaves identity matching
    working on later steps, and pins the position at the rebuilt request even when a hook added messages
    after it. Two kinds of change on a later step still put the boundary off the request. One is a rebuild by a
    history processor or `before_model_request` hook that replaces all of the request's parts, like a processor
    rewriting its prompt while the system prompt renders differently, while messages are added or removed after it,
    which defeats every layer. The other is a copy of the rebuilt request that shares its parts, placed after it,
    which is taken for the request.
    `ReinjectSystemPrompt(replace_existing=True)` only rebuilds the history's first request on a later
    step when the prompt it renders has changed, like a dynamic system prompt that renders differently.
    """
    if (
        resumed_request is not None
        and (index := locate_resumed_request_index(messages, resumed_request, run_id=resumed_request.run_id))
        is not None
    ):
        return index + 1

    if resumed_request_index is not None and 0 <= resumed_request_index < len(messages):
        return resumed_request_index + 1

    return first_run_id_index(messages, run_id)


def locate_resumed_request_index(
    messages: Sequence[_messages.ModelMessage],
    resumed_request: _messages.ModelRequest,
    *,
    run_id: str | None,
) -> int | None:
    """Locate `resumed_request` in `messages` by identity, value, or part identity."""
    for index, message in enumerate(messages):
        if message is resumed_request:
            return index

    for index in range(len(messages) - 1, -1, -1):
        if _is_same_request(messages[index], resumed_request):
            return index

    return last_request_holding(messages, resumed_request.parts, run_id=run_id)


def _is_same_request(message: _messages.ModelMessage, request: _messages.ModelRequest) -> bool:
    if not isinstance(message, _messages.ModelRequest):
        return False
    if message is request:  # pragma: no cover
        return True
    # Intentionally excludes `run_id`: the resumed request may not have `run_id` set yet when
    # this comparison is performed.
    return (
        message.parts == request.parts
        and message.timestamp == request.timestamp
        and message.instructions == request.instructions
        and message.metadata == request.metadata
    )
