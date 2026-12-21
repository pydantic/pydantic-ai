"""The state a conversation carries from one run to the next."""

from __future__ import annotations as _annotations

import dataclasses
from dataclasses import KW_ONLY
from typing import Annotated, Any, cast

import pydantic
from typing_extensions import TypedDict

from . import messages as _messages, usage as _usage
from ._deferred import DeferredToolRequests
from ._uuid import uuid7

__all__ = ('Conversation', 'ConversationTypeAdapter')


class _PolymorphicKwargs(TypedDict, total=False):
    polymorphic_serialization: bool


def _dump_messages_json(messages: list[_messages.ModelMessage], info: pydantic.SerializationInfo) -> Any:
    # Through `ModelMessagesTypeAdapter`, whose `ser_json_bytes='base64'` reaches the `Any`-typed fields
    # (a tool's raw `bytes` return, say) that a `Conversation`'s own schema can't configure: a
    # dataclass's config doesn't apply to the message types it holds. Read back, those values are
    # their base64 string, exactly as they are through the adapter itself.
    #
    # A plain serializer's return isn't shaped by the caller's dump settings, so every one of them is
    # passed on: without `include`/`exclude`, `exclude={'messages': {'__all__': {'metadata'}}}` would
    # dump the metadata it was asked to redact, and without `context` a context-aware serializer in
    # that metadata couldn't redact itself. `info` carries this field's own share of a nested spec.
    # Selections pass through unconverted here: the adapter-level dump accepts `IncExCall` as-is,
    # unlike the field-level content dump in `messages.py`, which converts via `_forward_selection`.
    # `polymorphic_serialization` only exists on newer pydantic, in both the info and the
    # `dump_python` keyword, so it forwards only where the info carries it.
    polymorphic_kwargs: _PolymorphicKwargs = (
        {'polymorphic_serialization': True} if getattr(info, 'polymorphic_serialization', False) else {}
    )
    return _messages.ModelMessagesTypeAdapter.dump_python(
        messages,
        mode='json',
        # `SerializationInfo` types these as `IncExCall`, the same shapes `dump_python` takes as `IncEx`.
        include=cast(Any, info.include),
        exclude=cast(Any, info.exclude),
        by_alias=info.by_alias,
        exclude_unset=info.exclude_unset,
        exclude_defaults=info.exclude_defaults,
        exclude_none=info.exclude_none,
        exclude_computed_fields=info.exclude_computed_fields,
        round_trip=info.round_trip,
        serialize_as_any=info.serialize_as_any,
        context=info.context,
        **polymorphic_kwargs,
    )


@dataclasses.dataclass
class Conversation:
    """Everything a conversation carries from one run to the next, in one object.

    This is the unit to continue and to store a conversation by. A run's
    [`AgentRunResult.conversation`][pydantic_ai.agent.AgentRunResult.conversation] (or a realtime
    session's [`conversation`][pydantic_ai.realtime.RealtimeSession.conversation]) produces one, and
    every entry point that starts a run takes it back as `conversation=`. See
    [Carrying a conversation whole](../message-history.md#carrying-a-conversation-whole).

    Passing `message_history=` instead still works, but carries only the messages. What it drops is
    what a conversation reassembled by hand loses: the running
    [`usage`][pydantic_ai.conversation.Conversation.usage], without which every turn's
    [`UsageLimits`][pydantic_ai.usage.UsageLimits] budget starts over from zero; the
    [`conversation_id`][pydantic_ai.conversation.Conversation.conversation_id] that correlates its
    runs; and the [`deferred_tool_requests`][pydantic_ai.conversation.Conversation.deferred_tool_requests]
    a paused run is waiting on, which can't be recovered from the messages. A carried `usage` makes
    `UsageLimits` cover the whole conversation; to cap each turn instead, see
    [Limiting each turn of a conversation](../agent.md#limiting-each-turn-of-a-conversation).

    It serializes like any Pydantic value — as a field on a model of your own, or with
    [`ConversationTypeAdapter`][pydantic_ai.conversation.ConversationTypeAdapter] — with the same
    fidelity as [`ModelMessagesTypeAdapter`][pydantic_ai.messages.ModelMessagesTypeAdapter]. See
    [Persistence](../persistence.md).
    """

    __pydantic_config__ = pydantic.ConfigDict(defer_build=True)

    _: KW_ONLY

    messages: Annotated[
        list[_messages.ModelMessage], pydantic.PlainSerializer(_dump_messages_json, when_used='json')
    ] = dataclasses.field(default_factory=list[_messages.ModelMessage])
    """The conversation so far, in the form `message_history=` takes."""

    usage: _usage.RunUsage = dataclasses.field(default_factory=_usage.RunUsage)
    """Usage accumulated across every run in this conversation.

    Only some of this can be recovered from `messages` after the fact: the token counts and
    `requests` are recorded on each [`ModelResponse`][pydantic_ai.messages.ModelResponse], but
    [`tool_calls`][pydantic_ai.usage.RunUsage.tool_calls] is not, and a history that has since been
    trimmed no longer accounts for what the dropped turns cost. Carrying it keeps a conversation's
    spend true to what was actually spent.
    """

    conversation_id: str = dataclasses.field(default_factory=lambda: str(uuid7()))
    """The identifier every run in this conversation shares, and the key to store it under."""

    deferred_tool_requests: DeferredToolRequests | None = None
    """The tool calls the conversation is waiting on, if its last run paused for them.

    Set when a run ends with [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] as its
    output: calls that need [approval](../deferred-tools.md#human-in-the-loop-tool-approval) or
    [external execution](../deferred-tools.md#external-tool-execution). The messages show which calls
    are unanswered, but not which kind of answer each needs or the metadata it was deferred with, so
    the requests travel with the conversation rather than being rebuilt from it.

    Answer them with [`build_results`][pydantic_ai.tools.DeferredToolRequests.build_results] and
    pass the results to the next run as `deferred_tool_results=` alongside the conversation; see
    [Pausing a conversation for deferred tools](../deferred-tools.md#pausing-a-conversation).
    """

    revision: str | None = None
    """The revision of the stored copy this conversation continues, or `None` if it wasn't loaded from a store.

    A [`ConversationStore`][pydantic_ai.conversation_store.ConversationStore]'s `load` sets it and
    its `save` checks and advances it, so a save can tell when someone else saved the conversation
    in between. A run carries it from the conversation it was given to its result's `conversation`.
    It is an opaque token, compared for equality only.
    """

    new_message_index: int | None = dataclasses.field(default=None, compare=False)
    """Where the messages the store doesn't have yet start in `messages`, or `None` if that isn't known.

    `load` sets it to the end of the messages it loaded, and a run sets it on its result's
    `conversation` to where the messages it added start. So a
    [`ConversationStore`][pydantic_ai.conversation_store.ConversationStore]'s `save` appends just the
    messages from this index on, even when a capability trimmed or rewrote the history the run was
    sent: the stored conversation only ever grows. When it's `None`, `save` compares `messages`
    with the stored history instead, and stores what differs as a branch.

    Messages added to the end of a loaded conversation before a run, like a user's new turn, are
    carried through the run and saved with it. If a message before the index may have changed,
    because one was removed, inserted or replaced, or the conversation was serialized, `save`
    compares the messages before the index with the last as many stored ones, or with the stored
    ones a run cleaned into them, say by merging adjacent requests, and stores what differs as a
    branch, so no message is dropped. A message changed in place isn't noticed, so replace it with
    an edited copy instead. It's bookkeeping about what's stored, so two conversations compare
    equal whatever it is.
    """


ConversationTypeAdapter: pydantic.TypeAdapter[Conversation] = pydantic.TypeAdapter(Conversation)
"""Pydantic [`TypeAdapter`][pydantic.type_adapter.TypeAdapter] for (de)serializing a [`Conversation`][pydantic_ai.conversation.Conversation].

The counterpart of [`ModelMessagesTypeAdapter`][pydantic_ai.messages.ModelMessagesTypeAdapter] for the
whole conversation rather than its messages alone.
"""
