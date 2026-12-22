"""Which capability's own code is running, so a system prompt it builds carries that capability's authority.

Core marks the code of a capability below `'operator'` as it runs it: a hook, its `for_run`, an instruction or
description function, a `DynamicCapability` factory, and the toolsets and tools it contributes (see
`running_capability_code` in `_run_context.py`). A [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart] built
meanwhile is stamped with a `CapabilitySource` naming the capability and its authority, whichever way it reaches the
history later, and `Model.prepare_messages` sends one below `'operator'` as framed data, never as a system message.

It's a `ContextVar`, so a task the capability starts, or a thread it hands work to, is marked too. The framework's own
code that runs while a capability's code is on the stack, such as the handler a `wrap_*` hook calls, or the steps of an
agent run that code starts, runs in `operator_scope()` instead.

A conversation a capability holds with a model of its own, through an agent run its code starts or a model request it
makes, belongs to that capability (`conversation_owner`): there, a system prompt its own code built is the
conversation's system prompt, and goes out as one. The part keeps its source, so the same part spliced into a
conversation the capability doesn't own is framed data there. The user content in it is the capability's too, so it's
held to the capability's authority, as a sub-agent's task is: framed data at `'none'`, the user's words at `'user'`.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .messages import Authority

_RUNNING: ContextVar[tuple[str, Authority] | None] = ContextVar('pydantic_ai.running_capability', default=None)

CONVERSATION_OWNER_VAR: ContextVar[tuple[str, Authority] | None] = ContextVar(
    'pydantic_ai.conversation_owner', default=None
)
"""The id and authority of the capability whose code started the current agent run, or `None` for the application's.

Set for each of the run's steps (see `run_step_scope`). Not carried to a durable engine's worker, where a request is
then taken to be the application's conversation, and every system prompt below `'operator'` is framed data.
"""


def running_capability() -> tuple[str, Authority] | None:
    """The id and authority of the capability below `'operator'` whose code is running, or `None` for the operator's."""
    return _RUNNING.get()


def conversation_owner() -> tuple[str, Authority] | None:
    """The id and authority of the capability whose own conversation with a model a request made now belongs to.

    `None` for the application's conversation.

    A request a capability's code makes itself, such as with `pydantic_ai.direct.model_request`, belongs to that
    capability. One the framework makes for an agent run belongs to the capability whose code started the run, if any.
    """
    return _RUNNING.get() or CONVERSATION_OWNER_VAR.get()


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
