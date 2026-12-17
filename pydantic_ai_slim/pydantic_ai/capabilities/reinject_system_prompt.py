from __future__ import annotations

from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

from pydantic_ai.messages import ModelMessage, ModelRequest, ModelRequestPart, SystemPromptPart
from pydantic_ai.models import (
    Model,
    _standing_system_prompt_count,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.tools import AgentDepsT, RunContext

from .abstract import AbstractCapability

if TYPE_CHECKING:
    from pydantic_ai.models import ModelRequestContext
    from pydantic_ai.settings import ModelSettings


@dataclass
class ReinjectSystemPrompt(AbstractCapability[AgentDepsT]):
    """Capability that reinjects the agent's configured `system_prompt` when missing from history.

    Ensures the agent's configured `system_prompt` is present at the head of the first
    `ModelRequest` on every model request.

    Intended for callers that reconstruct a `message_history` from a source that doesn't
    round-trip system prompts — UI frontends, database persistence layers, conversation
    compaction pipelines. By default, if any `SystemPromptPart` is already present anywhere
    in the history (for example, preserved from a prior run or handed off from another
    agent), this capability leaves the messages untouched so that existing system prompts
    remain authoritative. Set `replace_existing=True` to instead strip the `SystemPromptPart`s
    the run started with before prepending the agent's configured prompt — useful when the
    history comes from an untrusted source (such as a UI frontend) and the server's prompt
    must win. A history processor's copy of one of those parts that keeps its `timestamp`, as
    `dataclasses.replace` does, is replaced too, even with its content changed. `SystemPromptPart`s
    added during the run (by a capability, a history processor, or
    [`ctx.enqueue`][pydantic_ai.tools.RunContext.enqueue]) are kept, including a new part a
    processor builds in place of one it removes. It works in `before_model_request`, which runs after
    every capability's `process_history`, so it sees the history the processors left, wherever it's
    listed.

    The UI adapters automatically add this capability in `manage_system_prompt='server'` mode
    with `replace_existing=True`. They strip the client's system prompts themselves, so their
    reinjector replaces only the system prompts the history opens with, every rendering of the
    agent's dynamic system prompts and any copy of its configured prompt, and keeps server-side
    history's other system prompts. Add it explicitly with
    `Agent(..., capabilities=[ReinjectSystemPrompt()])` or per-run via the `capabilities=`
    argument on [`Agent.run`][pydantic_ai.agent.AbstractAgent.run] to reinject the system prompt
    anywhere. An instance you add with `replace_existing=True` can't tell a client's system prompt
    from one an earlier server-side run persisted, so it replaces every system prompt in the
    history the run starts with, including one an earlier run enqueued.
    """

    replace_existing: bool = False
    """If `True`, strip the `SystemPromptPart`s that were in the message history when the run
    started before prepending the agent's configured prompt, keeping those added during the run.
    If `False` (the default), the capability is a no-op when any `SystemPromptPart` is already
    present."""

    _: KW_ONLY

    id: str | None = 'reinject_system_prompt'
    """One-off: an agent reinjects the system prompt one way, so the id is fixed by default.

    Two of them resolve to one via [`combine`][pydantic_ai.capabilities.AbstractCapability.combine],
    which keeps the last. Pass a distinct `id` to keep both, or `id=None` for derived ids.
    """

    _history_parts: list[SystemPromptPart] = field(default_factory=list[SystemPromptPart], init=False, repr=False)
    """With `replace_existing=True`, the system prompt parts in the history this run started with that it replaces."""

    _spared_parts: list[SystemPromptPart] = field(default_factory=list[SystemPromptPart], init=False, repr=False)
    """With `replace_existing=True`, the other system prompt parts in the history this run started with, which it
    keeps unless they repeat the configured prompt."""

    _head: list[SystemPromptPart] | None = field(default=None, init=False, repr=False)
    """The parts this run last put at the head of the history, or `None` while the head is still the
    agent's own system prompt, opening the first request of a fresh conversation."""

    _reinjected: bool = field(default=False, init=False, repr=False)
    """With `replace_existing=True`, whether this run has put the system prompt at the head of the history yet."""

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> ReinjectSystemPrompt[AgentDepsT]:
        if not self.replace_existing:
            return self
        # Only the history the run starts with can carry a system prompt the caller didn't author
        # (e.g. one a UI client sent), so that's what gets replaced. It can't tell a client's
        # prompt from one an earlier server-side run persisted, so it replaces both, unless a
        # caller that can tell them apart spares the server's in `_spared_history_parts`.
        run_capability = replace(self)
        spared = self._spared_history_parts(ctx.messages)
        spared_ids = {id(part) for part in spared}
        run_capability._spared_parts = spared
        run_capability._history_parts = [
            part
            for message in ctx.messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, SystemPromptPart) and id(part) not in spared_ids
        ]
        # With a history, the agent adds no system prompt, so the head only holds the parts
        # snapshotted above and any added since (e.g. a compaction summary), which are kept.
        run_capability._head = [] if ctx.messages else None
        return run_capability

    def _spared_history_parts(self, messages: Sequence[ModelMessage]) -> list[SystemPromptPart]:
        """The system prompt parts of the history the run starts with that `replace_existing=True` keeps: none."""
        return []

    async def before_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        request_messages = list(request_context.messages)
        persistent_messages = ctx.messages
        if (
            not self.replace_existing
            and _has_system_prompt(request_messages)
            and _has_system_prompt(persistent_messages)
        ):
            return request_context
        # `ctx.agent` is always set during an agent run.
        if ctx.agent is None:
            # `ctx.agent` is always set during an agent run.
            return request_context  # pragma: no cover
        # `ctx.model` is an `AbstractModel`, which is a regular `Model` on every path that makes
        # model requests; fall back to the agent's configured model otherwise. The `cast` only
        # pins `Model`'s client type parameter, which `isinstance` can't recover.
        ctx_model = ctx.model
        model = cast('Model[Any]', ctx_model) if isinstance(ctx_model, Model) else None
        replaceable = self._replaceable_parts(persistent_messages) if self.replace_existing else []
        sys_parts = await ctx.agent.system_prompt_parts(
            deps=ctx.deps,
            model=model,
            message_history=_without_parts(request_messages, replaceable)
            if self.replace_existing
            else request_messages,
            prompt=ctx.prompt,
            usage=ctx.usage,
            # This hook only runs in the classic request pipeline, where `ctx.model_settings`
            # never holds `RealtimeModelSettings`.
            model_settings=cast('ModelSettings | None', ctx.model_settings),
        )
        if self.replace_existing:
            if self._keeps_head(sys_parts, request_messages, persistent_messages):
                # What this capability put at the head on an earlier step is still there and renders the same.
                # Leaving the request as it is keeps it the object the run's message tracking holds.
                return request_context
            # A head part matching the configured prompt is that prompt, e.g. as another
            # reinjector already prepended it this step, unlike a summary a capability put there.
            # So is a spared part of the starting history that repeats it.
            configured = {(part.content, part.dynamic_ref) for part in sys_parts}
            replaceable += [
                part
                for part in [*_standing_system_prompt(persistent_messages), *self._spared_parts]
                if (part.content, part.dynamic_ref) in configured
            ]
            self._head = sys_parts
            self._reinjected = True
            request_messages = _without_parts(request_messages, replaceable)
            persistent_messages = _without_parts(persistent_messages, replaceable)
        request_context.messages = _reinject_system_prompt(
            request_messages, sys_parts, replace_existing=self.replace_existing
        )
        ctx.messages[:] = _reinject_system_prompt(
            persistent_messages, sys_parts, replace_existing=self.replace_existing
        )
        return request_context

    def _replaceable_parts(self, messages: Sequence[ModelMessage]) -> list[SystemPromptPart]:
        """With `replace_existing=True`, the system prompt parts of `messages` this step replaces before rendering."""
        # Besides the parts the run started with, replace the system prompt at the head: the one
        # this capability put there on an earlier step or, on a fresh conversation, the agent's own.
        head = self._head if self._head is not None else _standing_system_prompt(messages)
        replaceable = [*self._history_parts, *head]
        if not self._reinjected:
            # A history processor ran first and may have rewritten a part the run started with into a copy.
            # Once replaced, those parts are gone for good, so later steps don't look for copies.
            replaceable += _rewritten_parts(messages, self._history_parts, self._spared_parts)
        return replaceable

    def _keeps_head(
        self,
        sys_parts: Sequence[SystemPromptPart],
        request_messages: Sequence[ModelMessage],
        persistent_messages: Sequence[ModelMessage],
    ) -> bool:
        """Whether the head this capability put there on an earlier step is in place in both histories and unchanged."""
        head = self._head
        if not self._reinjected or head is None or len(sys_parts) != len(head):
            return False
        # Rendered again, the prompt is a new part, equal to the one put there in everything but its timestamp.
        if any(replace(part, timestamp=put.timestamp) != put for part, put in zip(sys_parts, head)):
            return False
        return all(
            len(standing := _standing_system_prompt(messages)) == len(head)
            and all(kept is put for kept, put in zip(standing, head))
            for messages in (request_messages, persistent_messages)
        )


def _has_system_prompt(messages: Sequence[ModelMessage]) -> bool:
    for msg in messages:
        if isinstance(msg, ModelRequest) and any(isinstance(p, SystemPromptPart) for p in msg.parts):
            return True
    return False


def _standing_system_prompt(messages: Sequence[ModelMessage]) -> list[SystemPromptPart]:
    # The history always holds the request about to be sent.
    first_request = next(m for m in messages if isinstance(m, ModelRequest))
    standing = first_request.parts[: _standing_system_prompt_count(first_request)]
    return [part for part in standing if isinstance(part, SystemPromptPart)]


def _rewritten_parts(
    messages: Sequence[ModelMessage], starting: Sequence[SystemPromptPart], spared: Sequence[SystemPromptPart]
) -> list[SystemPromptPart]:
    """The parts of `messages` that are copies of `starting` parts no longer there, by the timestamp a copy keeps.

    A part added during the run is stamped when it's made, so only a frozen or coarse clock gives it the timestamp
    of a part the run started with, and only a starting part that's gone makes that timestamp count. A spared part
    still in `messages` is never one of these copies.
    """
    present = [
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, SystemPromptPart)
    ]
    timestamps = {part.timestamp for part in starting if part not in present}
    return [part for part in present if part.timestamp in timestamps and part not in spared]


def _without_parts(messages: Sequence[ModelMessage], parts: Sequence[SystemPromptPart]) -> list[ModelMessage]:
    """Drop `parts` from `messages`, and any `ModelRequest` left empty.

    A dynamic system prompt in the history is re-rendered as a new part before the first model
    request, so a part sharing one of `parts`' `dynamic_ref`s is dropped too.
    """
    dynamic_refs = {part.dynamic_ref for part in parts if part.dynamic_ref is not None}

    kept: list[ModelMessage] = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            filtered_parts = [p for p in msg.parts if not _is_dropped(p, parts, dynamic_refs)]
            if not filtered_parts:
                continue
            if len(filtered_parts) != len(msg.parts):
                msg = replace(msg, parts=filtered_parts)
        kept.append(msg)
    return kept


def _is_dropped(part: ModelRequestPart, parts: Sequence[SystemPromptPart], dynamic_refs: set[str]) -> bool:
    return isinstance(part, SystemPromptPart) and (part in parts or part.dynamic_ref in dynamic_refs)


def _reinject_system_prompt(
    messages: Sequence[ModelMessage],
    sys_parts: list[SystemPromptPart],
    *,
    replace_existing: bool,
) -> list[ModelMessage]:
    messages = list(messages)
    if not replace_existing and _has_system_prompt(messages):
        return messages
    if sys_parts:
        i, first_request = next((i, m) for i, m in enumerate(messages) if isinstance(m, ModelRequest))
        messages[i] = replace(first_request, parts=[*sys_parts, *first_request.parts])
    return messages
