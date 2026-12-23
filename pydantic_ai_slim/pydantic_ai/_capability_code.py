"""Which capability's own code is running, so a system prompt it builds carries that capability's authority.

Core marks the code of a capability below `'operator'` as it runs it: a hook, its `for_run`, an instruction or
description function, a `DynamicCapability` factory, and the toolsets and tools it contributes (see
`running_capability_code` in `_run_context.py`). A [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart] built
meanwhile is stamped with a `CapabilitySource` naming the capability and its authority, whichever way it reaches the
history later, and `Model.prepare_messages` sends one below `'operator'` as framed data, not as a system message,
except in a conversation the capability owns (below).

It's a `ContextVar`, so a task the capability starts, or a thread it hands work to, is marked too. The framework's own
code that runs while a capability's code is on the stack, such as the handler a `wrap_*` hook calls, or the steps of an
agent run that code starts, runs in `operator_scope()` instead.

A conversation a capability holds with a model of its own, through an agent run its code starts or a model request it
makes, belongs to that capability (`conversation_owner`): there, a system prompt its own code built is the
conversation's system prompt, and goes out as one. The part keeps its source, so the same part spliced into a
conversation the capability doesn't own is framed data there. The user content the capability passes into its
conversation, such as a task, goes out as given: holding it to the capability's authority is a follow-up (#19945).

A capability with no `id` owns no conversation: the key a run gives it differs every run, so a conversation resumed in
a later run couldn't be recognized as the same capability's, and would be sent differently. Where the run's key for it
isn't known, such as during model resolution or in a durable unit without the run's registry, it's named by its class
with an `UnownedCapabilityId`, which owns nothing either.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

from ._utils import _SYNTHETIC_CAPABILITY_ID  # pyright: ignore[reportPrivateUsage]

if TYPE_CHECKING:
    from .messages import Authority

_RUNNING: ContextVar[tuple[str, Authority] | None] = ContextVar('pydantic_ai.running_capability', default=None)

CONVERSATION_OWNER_VAR: ContextVar[tuple[str, Authority] | None] = ContextVar(
    'pydantic_ai.conversation_owner', default=None
)
"""The id and authority of the capability whose code started the current agent run, or `None` for the application's.

Set for each of the run's steps (see `run_step_scope`). A durable unit that runs on a worker gets it from the unit's
payload, with the running capability (see `capability_voice`).
"""


class UnownedCapabilityId(str):
    """The class name a capability with no `id` is named by where the run's key for it isn't known.

    That's in model resolution, which runs before the run has registered its capabilities, and in a durable unit whose
    context doesn't carry the registry. Like the run's key, it isn't stable, so it owns no conversation, and a part
    stamped with it is no conversation's own, even one held by a capability whose `id` is that same name.

    It's the name, so a note names the capability by its class as before; the marker is the type, which only lasts in
    memory: a stored part loads with a plain `str`.
    """

    __slots__ = ()


def is_synthetic_capability_id(capability_id: str) -> bool:
    """Whether `capability_id` is the key a run gave a capability with no `id` (`_utils.synthetic_capability_id`)."""
    return _SYNTHETIC_CAPABILITY_ID.fullmatch(capability_id) is not None


def owns_no_conversation(capability_id: str) -> bool:
    """Whether `capability_id` names a capability with no `id`, which holds no conversation of its own."""
    return isinstance(capability_id, UnownedCapabilityId) or is_synthetic_capability_id(capability_id)


def running_capability() -> tuple[str, Authority] | None:
    """The id and authority of the capability below `'operator'` whose code is running, or `None` for the operator's."""
    return _RUNNING.get()


def conversation_owner() -> tuple[str, Authority] | None:
    """The id and authority of the capability whose own conversation with a model a request made now belongs to.

    `None` for the application's conversation.

    A request a capability's code makes itself, such as with `pydantic_ai.direct.model_request`, belongs to that
    capability. One the framework makes for an agent run belongs to the capability whose code started the run, if any.
    """
    if (running := _RUNNING.get()) is not None:
        return None if owns_no_conversation(running[0]) else running
    return CONVERSATION_OWNER_VAR.get()


def capability_voice() -> tuple[tuple[str, Authority] | None, tuple[str, Authority] | None] | None:
    """The capability whose code is running and the capability whose conversation the run is, or `None` for neither.

    What a durable unit dispatched now has to run with, as both are context variables, which a unit that runs on a
    worker starts without: a durable engine's run context carries it (`DurableRunContext`), and the unit restores it
    (`carried_capability_voice`). Without it, a `SystemPromptPart` a lowered capability's durable operation or tool
    builds there would go out in the application's voice, and a request it makes would frame its own system prompt.
    """
    voice = (_RUNNING.get(), CONVERSATION_OWNER_VAR.get())
    return None if voice == (None, None) else voice


@contextmanager
def carried_capability_voice(
    voice: tuple[tuple[str, Authority] | None, tuple[str, Authority] | None] | None,
) -> Generator[None]:
    """Run what's inside with the `capability_voice` its durable unit was dispatched with, if the unit carried one.

    Only from the run context the dispatching side serialized, never from anything a unit returns. A unit that carried
    none, such as one dispatched by a worker that predates it, runs as before: as the operator's code, in the
    application's conversation.
    """
    if voice is None:
        yield
        return
    running, owner = voice
    previous = (_RUNNING.get(), CONVERSATION_OWNER_VAR.get())
    _RUNNING.set(running)
    CONVERSATION_OWNER_VAR.set(owner)
    try:
        yield
    finally:
        _RUNNING.set(previous[0])
        CONVERSATION_OWNER_VAR.set(previous[1])


@contextmanager
def capability_code(running: tuple[str, Authority] | None) -> Generator[None]:
    """Run what's inside as the code of `running`: a capability's id and authority below `'operator'`, or the operator.

    Restored by setting the value that was current before rather than with a `reset` token: a tool coroutine that's
    abandoned is closed in whatever `Context` collects it, where a token from the call's own `Context` raises.
    """
    previous = _RUNNING.get()
    if previous == running:
        yield
        return
    _RUNNING.set(running)
    try:
        yield
    finally:
        _RUNNING.set(previous)


@contextmanager
def operator_scope() -> Generator[None]:
    """Run what's inside as the framework's or the application's own code, whatever capability's code is running."""
    with capability_code(None):
        yield


@contextmanager
def operator_scope_in_own_conversation() -> Generator[None]:
    """`operator_scope()`, keeping whose conversation a request made inside belongs to (see `conversation_owner`).

    For the framework's own code that renders a request, such as `Model.prepare_messages`: the parts it builds are
    the operator's, but a request a capability's code makes itself is still that capability's conversation.
    """
    owner = conversation_owner()
    previous = CONVERSATION_OWNER_VAR.get()
    CONVERSATION_OWNER_VAR.set(owner)
    try:
        with operator_scope():
            yield
    finally:
        CONVERSATION_OWNER_VAR.set(previous)
