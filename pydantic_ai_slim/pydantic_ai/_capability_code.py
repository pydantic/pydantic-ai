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
conversation the capability doesn't own is framed data there. The user content the capability passes into it, such as
the task of the agent run it starts or a `UserPromptPart` its code builds, is held to the capability's authority, as a
sub-agent's task is: framed data at `'none'`, the user's words at `'user'`. History it only forwards, such as the
application's conversation it compacts, keeps its own voice. That provenance isn't stored with the part
(`capability_content`): it's recorded when the part is built, which includes when the capability's own code loads a
stored history. So a stored conversation the capability loads back in its own code is framed again, including any
history it had only forwarded, while one loaded anywhere else sends such content as the user's words. It's best
effort: a copy made with `copy` or `deepcopy`, or a part built where the context doesn't reach, isn't recorded either.

A capability with no `id` owns no conversation: the key a run gives it differs every run, so a conversation resumed in
a later run couldn't be recognized as the same capability's, and would be sent differently.
"""

from __future__ import annotations

import weakref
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

Set for each of the run's steps (see `run_step_scope`). Not carried to a durable engine's worker, where a request is
then taken to be the application's conversation, and every system prompt below `'operator'` is framed data.
"""


_RENDERING: ContextVar[bool] = ContextVar('pydantic_ai.rendering_request', default=False)
"""Whether `Model.prepare_messages` is rendering a request, whose parts are the framework's, not content to mark."""

_CAPABILITY_CONTENT: dict[int, str] = {}
"""The id of the capability that passed each live user prompt part into its own conversation, by the part's `id()`."""


def is_synthetic_capability_id(capability_id: str) -> bool:
    """Whether `capability_id` is the key a run gave a capability with no `id` (`_utils.synthetic_capability_id`)."""
    return _SYNTHETIC_CAPABILITY_ID.fullmatch(capability_id) is not None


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
        return None if is_synthetic_capability_id(running[0]) else running
    return CONVERSATION_OWNER_VAR.get()


def mark_capability_content(part: object) -> None:
    """Record `part`, a user prompt part being built, as what a capability at `'none'` passes into its conversation.

    That's the capability whose code is running, or, when the framework builds the part, the `'none'` owner of the
    conversation, such as the task of an agent run the capability starts. Nothing else is marked, and nothing
    `Model.prepare_messages` builds as it renders a request: a history prepared in an owned conversation, such as the
    one `InContextCompaction` sends again with `model_request`, is the framework's rendering of it, not content the
    capability passed in.
    """
    if _RENDERING.get():
        return
    owner = running_capability() or CONVERSATION_OWNER_VAR.get()
    if owner is None or owner[1] != 'none':
        return
    key = id(part)
    _CAPABILITY_CONTENT[key] = owner[0]
    weakref.finalize(part, _CAPABILITY_CONTENT.pop, key, None)


def capability_content(part: object) -> str | None:
    """The id of the capability that passed `part` into its own conversation (`mark_capability_content`), if any."""
    return _CAPABILITY_CONTENT.get(id(part))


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
    the operator's, and none is content the capability passed in (`mark_capability_content`), but a request a
    capability's code makes itself is still that capability's conversation.
    """
    owner = conversation_owner()
    previous = CONVERSATION_OWNER_VAR.get()
    previous_rendering = _RENDERING.get()
    CONVERSATION_OWNER_VAR.set(owner)
    _RENDERING.set(True)
    try:
        with operator_scope():
            yield
    finally:
        CONVERSATION_OWNER_VAR.set(previous)
        _RENDERING.set(previous_rendering)
