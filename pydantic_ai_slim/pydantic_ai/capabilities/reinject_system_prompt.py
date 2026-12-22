from __future__ import annotations

from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, cast

from pydantic_ai._capability_state import CapabilityState
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    SystemPromptPart,
    _CapabilityInstructionPart,  # pyright: ignore[reportPrivateUsage]
    _is_lowered_system_prompt,  # pyright: ignore[reportPrivateUsage]
    _lowered_system_prompt,  # pyright: ignore[reportPrivateUsage]
)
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
class _RunParts:
    """With `replace_existing=True`, the system prompt parts of the history a run started with, and its head."""

    history_parts: list[SystemPromptPart] = field(default_factory=list[SystemPromptPart])
    """The system prompt parts in the history the run started with that it replaces, except the renderings of a
    dynamic system prompt the agent doesn't render, which are foreign."""

    foreign_parts: list[SystemPromptPart] = field(default_factory=list[SystemPromptPart])
    """The other system prompt parts in the history the run started with, which it removes, or lowers with
    `forward_foreign_prompts=True`, unless they repeat the configured prompt."""

    lowered_parts: list[_CapabilityInstructionPart] = field(default_factory=list[_CapabilityInstructionPart])
    """The system prompts `sanitize_messages` lowered in the history the run started with, which it replaces when
    they repeat the configured prompt."""

    spared_parts: list[SystemPromptPart] = field(default_factory=list[SystemPromptPart])
    """The other system prompt parts in the history the run started with, which it keeps unless they repeat the
    configured prompt."""

    head: list[SystemPromptPart] | None = None
    """The parts the run last put at the head of the history, or `None` while the head is still the agent's own
    system prompt, opening the first request of a fresh conversation."""

    reinjected: bool = False
    """Whether the run has put the system prompt at the head of the history yet."""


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
    remain authoritative. Set `replace_existing=True` to instead make the agent's configured
    prompt win — useful when the history comes from an untrusted source (such as a UI frontend)
    and the server's prompt must win. The `SystemPromptPart`s the run started with that are the
    agent's own, every rendering of its dynamic system prompts and any copy of its configured
    prompt, are replaced by the prompt it prepends. Any other, such as the system prompt of an agent
    that handed the conversation over, is removed, so it reaches neither this agent's model nor its
    provider. Pass `forward_foreign_prompts=True` to keep those instead, lowered to the user's
    authority: they stay in the history as framed data that isn't in the application's voice, as
    [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] lowers them. A system
    prompt that [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] already lowered is
    replaced the same way when it repeats the agent's own, so a copy of the prompt that history
    carried back isn't repeated as text. A history processor's copy of a part the run started with that
    keeps its `timestamp`, as `dataclasses.replace` does, is replaced too, even with its content changed.
    `SystemPromptPart`s added during the run (by a capability, a history processor, or
    [`ctx.enqueue`][pydantic_ai.tools.RunContext.enqueue]) are kept, including a new part a processor
    builds in place of one it removes. It works in `before_model_request`, which runs after every
    capability's `process_history`, so it sees the history the processors left, wherever it's listed.

    The UI adapters automatically add this capability in `manage_system_prompt='server'` mode
    with `replace_existing=True`. The client's system prompts reach it already lowered, so their
    reinjector replaces the system prompts the history opens with, every rendering of the
    agent's dynamic system prompts and any copy of its configured prompt, including those the
    client sent back, and keeps server-side history's other system prompts. Add it explicitly with
    `Agent(..., capabilities=[ReinjectSystemPrompt()])` or per-run via the `capabilities=`
    argument on [`Agent.run`][pydantic_ai.agent.AbstractAgent.run] to reinject the system prompt
    anywhere. An instance you add with `replace_existing=True` can't tell a client's system prompt
    from one an earlier server-side run persisted, so it removes (or, with `forward_foreign_prompts=True`,
    lowers) every system prompt in the history the run starts with that isn't the agent's own,
    including one an earlier run enqueued.
    """

    replace_existing: bool = False
    """If `True`, replace the agent's own `SystemPromptPart`s that were in the message history when
    the run started with its configured prompt, and remove the others (see `forward_foreign_prompts`),
    keeping those added during the run. If `False` (the default), the capability is a no-op when any
    `SystemPromptPart` is already present."""

    _: KW_ONLY

    id: str | None = 'reinject_system_prompt'
    """One-off: an agent reinjects the system prompt one way, so the id is fixed by default.

    Two of them resolve to one via [`combine`][pydantic_ai.capabilities.AbstractCapability.combine],
    which keeps the last. Pass a distinct `id` to keep both, or `id=None` for derived ids.
    """

    forward_foreign_prompts: bool = False
    """With `replace_existing=True`, whether the history's system prompts that aren't the agent's own are kept,
    lowered to the user's authority as framed data, rather than removed. They're another agent's or another
    application's instructions, so they're removed by default; forward them only when this agent's model should read
    them, and its provider may receive them. A prompt an earlier `ReinjectSystemPrompt` forwarded is removed by default
    too, though it is already lowered.

    A forwarded prompt is lowered in what the model is sent, not in the run's record of the history it was given:
    the run's `conversation`, which a [`ConversationStore`][pydantic_ai.conversation_store.ConversationStore] saves,
    keeps the system prompt as it was given, and a guard's redaction of the lowered copy doesn't reach it."""

    # Only hooks read and change it, in the run's own code, which a durable engine replays, so the default
    # `tool_access='refuse'` keeps it out of every durable unit's payload.
    _run_parts: ClassVar[CapabilityState[_RunParts]] = CapabilityState(_RunParts)

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> ReinjectSystemPrompt[AgentDepsT]:
        """With `replace_existing=True`, return a fresh instance, so each registration keeps the history's parts.

        The parts themselves are per-run capability state, kept for each `for_run` copy apart from the others.
        """
        if not self.replace_existing:
            return self
        # Only the history the run starts with can carry a system prompt the caller didn't author
        # (e.g. one a UI client sent), so that's what gets replaced. It can't tell a client's
        # prompt from one an earlier server-side run persisted, so it replaces both, unless a
        # caller that can tell them apart spares the server's in `_spared_history_parts`.
        run_capability = replace(self)
        # Read on the copy, which the run's state carries over to the instance its hooks run on.
        run_parts = run_capability._run_parts(ctx)
        spared = self._spared_history_parts(ctx.messages)
        spared_ids = {id(part) for part in spared}
        run_parts.spared_parts = spared
        request_parts = [
            part for message in ctx.messages if isinstance(message, ModelRequest) for part in message.parts
        ]
        run_parts.history_parts, run_parts.foreign_parts = self._split_history_parts(
            [part for part in request_parts if isinstance(part, SystemPromptPart) and id(part) not in spared_ids]
        )
        run_parts.lowered_parts = [part for part in request_parts if _is_lowered_system_prompt(part)]
        # With a history, the agent adds no system prompt, so the head only holds the parts
        # snapshotted above and any added since (e.g. a compaction summary), which are kept.
        run_parts.head = [] if ctx.messages else None
        return run_capability

    def _spared_history_parts(self, messages: Sequence[ModelMessage]) -> list[SystemPromptPart]:
        """The system prompt parts of the history the run starts with that `replace_existing=True` keeps: none."""
        return []

    def _split_history_parts(
        self, parts: list[SystemPromptPart]
    ) -> tuple[list[SystemPromptPart], list[SystemPromptPart]]:
        """The history's system prompt parts, split into those `replace_existing=True` replaces and the foreign ones.

        A dynamic system prompt the agent renders again is replaced, every rendering of it; one it doesn't render is
        foreign, which only `before_model_request` can tell. The rest is the agent's own when it repeats the configured
        prompt, which only `before_model_request` can tell too, and foreign otherwise: removed, or lowered with
        `forward_foreign_prompts=True`.
        """
        return [part for part in parts if part.dynamic_ref is not None], [
            part for part in parts if part.dynamic_ref is None
        ]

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
        run_parts = self._run_parts(ctx) if self.replace_existing else None
        replaceable = self._replaceable_parts(run_parts, persistent_messages) if run_parts is not None else []
        sys_parts = await ctx.agent.system_prompt_parts(
            deps=ctx.deps,
            model=model,
            # The history's system prompts that aren't the agent's own are hidden from it too: the model reads them
            # as data, not in the application's voice, so a dynamic prompt has no business with them.
            message_history=_without_parts(request_messages, [*replaceable, *run_parts.foreign_parts])
            if run_parts is not None
            else request_messages,
            prompt=ctx.prompt,
            usage=ctx.usage,
            # This hook only runs in the classic request pipeline, where `ctx.model_settings`
            # never holds `RealtimeModelSettings`.
            model_settings=cast('ModelSettings | None', ctx.model_settings),
        )
        if run_parts is not None:
            if self._keeps_head(run_parts, sys_parts, request_messages, persistent_messages):
                # What this capability put at the head on an earlier step is still there and renders the same.
                # Leaving the request as it is keeps it the object the run's message tracking holds.
                return request_context
            replaced, foreign = self._replaced_and_foreign_parts(
                run_parts, sys_parts, replaceable, persistent_messages
            )
            run_parts.head = sys_parts
            run_parts.reinjected = True
            request_messages = _lowered(_without_parts(request_messages, replaced), foreign)
            persistent_messages = _lowered(_without_parts(persistent_messages, replaced), foreign)
        request_context.messages = _reinject_system_prompt(
            request_messages, sys_parts, replace_existing=self.replace_existing
        )
        ctx.messages[:] = _reinject_system_prompt(
            persistent_messages, sys_parts, replace_existing=self.replace_existing
        )
        return request_context

    def _replaced_and_foreign_parts(
        self,
        run_parts: _RunParts,
        sys_parts: list[SystemPromptPart],
        replaceable: list[SystemPromptPart],
        persistent_messages: Sequence[ModelMessage],
    ) -> tuple[list[ModelRequestPart], list[SystemPromptPart]]:
        """The history's parts `replace_existing=True` removes, and the foreign ones it lowers instead.

        Only now are the agent's own dynamic prompts known: a rendering of one it doesn't render is another agent's,
        as foreign as a static prompt that isn't its own.
        """
        own_refs = _dynamic_refs(sys_parts)
        foreign_dynamic = [
            part
            for part in run_parts.history_parts
            if part.dynamic_ref is not None and part.dynamic_ref not in own_refs
        ]
        foreign_parts = [*run_parts.foreign_parts, *foreign_dynamic]
        foreign_ids = {id(part) for part in foreign_dynamic}
        replaced: list[ModelRequestPart] = [
            *(part for part in replaceable if id(part) not in foreign_ids),
            *self._repeating_parts(run_parts, sys_parts, persistent_messages),
        ]
        if not self.forward_foreign_prompts:
            # A prompt an earlier handoff forwarded is another agent's too, lowered or not.
            replaced.extend([*foreign_parts, *(part for part in run_parts.lowered_parts if part.forwarded)])
        replaced_index = _PartIndex(replaced)
        return replaced, [part for part in foreign_parts if part not in replaced_index]

    def _repeating_parts(
        self, run_parts: _RunParts, sys_parts: list[SystemPromptPart], persistent_messages: Sequence[ModelMessage]
    ) -> list[ModelRequestPart]:
        """The history's parts that repeat the prompt the agent configures, which `replace_existing=True` replaces.

        A head part matching the configured prompt is that prompt, e.g. as another reinjector already prepended it
        this step, unlike a summary a capability put there. So is a spared or foreign part of the starting history that
        repeats it. A lowered copy of the agent's own prompt, which a client sent back, has no dynamic ref of its own
        when the protocol doesn't carry it, so it's the agent's own when its text is one the agent renders.
        """
        configured = {(part.content, part.dynamic_ref) for part in sys_parts}
        repeated: list[ModelRequestPart] = [
            part
            for part in [
                *_standing_system_prompt(persistent_messages),
                *run_parts.spared_parts,
                *run_parts.foreign_parts,
            ]
            if (part.content, part.dynamic_ref) in configured
        ]
        configured_refs = {part.dynamic_ref for part in sys_parts if part.dynamic_ref is not None}
        configured_texts = {part.content for part in sys_parts}
        repeated += [
            part
            for part in run_parts.lowered_parts
            if part.dynamic_ref in configured_refs or part.content in configured_texts
        ]
        return repeated

    def _replaceable_parts(self, run_parts: _RunParts, messages: Sequence[ModelMessage]) -> list[SystemPromptPart]:
        """With `replace_existing=True`, the system prompt parts of `messages` this step replaces before rendering."""
        # Besides the parts the run started with, replace the system prompt at the head: the one
        # this capability put there on an earlier step or, on a fresh conversation, the agent's own.
        head = run_parts.head if run_parts.head is not None else _standing_system_prompt(messages)
        replaceable = [*run_parts.history_parts, *head]
        if not run_parts.reinjected:
            # A history processor ran first and may have rewritten a part the run started with into a copy.
            # Once replaced, those parts are gone for good, so later steps don't look for copies.
            replaceable += _rewritten_parts(
                messages, [*run_parts.history_parts, *run_parts.foreign_parts], run_parts.spared_parts
            )
        return replaceable

    def _keeps_head(
        self,
        run_parts: _RunParts,
        sys_parts: Sequence[SystemPromptPart],
        request_messages: Sequence[ModelMessage],
        persistent_messages: Sequence[ModelMessage],
    ) -> bool:
        """Whether the head this capability put there on an earlier step is in place in both histories and unchanged."""
        head = run_parts.head
        if not run_parts.reinjected or head is None or len(sys_parts) != len(head):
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


class _PartIndex:
    """System prompt parts looked up by equality in constant time.

    Parts are bucketed by the fields that are hashable, and compared only within a bucket, so a client's thousands of
    parts can't make the lookups quadratic.
    """

    def __init__(self, parts: Sequence[ModelRequestPart]) -> None:
        self._buckets: dict[tuple[object, ...], list[SystemPromptPart]] = {}
        for part in parts:
            if isinstance(part, SystemPromptPart):
                self._buckets.setdefault(self._key(part), []).append(part)

    @staticmethod
    def _key(part: SystemPromptPart) -> tuple[object, ...]:
        return (part.content, part.timestamp, part.scope, part.dynamic_ref, part.context_id)

    def __contains__(self, part: object) -> bool:
        return isinstance(part, SystemPromptPart) and part in self._buckets.get(self._key(part), ())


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
    present_index, spared_index = _PartIndex(present), _PartIndex(spared)
    timestamps = {part.timestamp for part in starting if part not in present_index}
    return [part for part in present if part.timestamp in timestamps and part not in spared_index]


def _without_parts(messages: Sequence[ModelMessage], parts: Sequence[ModelRequestPart]) -> list[ModelMessage]:
    """Drop `parts` from `messages`, and any `ModelRequest` left empty.

    A dynamic system prompt in the history is re-rendered as a new part before the first model
    request, so a part sharing one of `parts`' `dynamic_ref`s is dropped too.
    """
    dropped = _Dropped.of(parts)
    kept: list[ModelMessage] = []
    for msg in messages:
        if not isinstance(msg, ModelRequest):
            kept.append(msg)
            continue
        filtered_parts = [p for p in msg.parts if not dropped(p)]
        if not filtered_parts:
            continue
        kept.append(msg if len(filtered_parts) == len(msg.parts) else replace(msg, parts=filtered_parts))
    return kept


def _dynamic_refs(parts: Sequence[ModelRequestPart]) -> set[str]:
    """The `dynamic_ref`s of the dynamic system prompts among `parts`."""
    refs = (part.dynamic_ref for part in parts if isinstance(part, SystemPromptPart))
    return {ref for ref in refs if ref is not None}


@dataclass
class _Dropped:
    """Which parts `_without_parts` drops.

    The ones given, and a dynamic system prompt sharing a `dynamic_ref` with one.
    """

    system_parts: _PartIndex
    lowered_records: set[tuple[str, str]]
    """The record and text of each lowered copy to drop. A client can send as many as it likes, so they are looked up,
    not searched for in a list. The text is part of the key because a record id only says where `sanitize_messages`
    found the prompt: two turns sanitized separately give prompts at the same position the same id."""
    dynamic_refs: set[str]

    @classmethod
    def of(cls, parts: Sequence[ModelRequestPart]) -> _Dropped:
        return cls(
            _PartIndex(parts),
            {(part.record_id, part.content) for part in parts if isinstance(part, _CapabilityInstructionPart)},
            _dynamic_refs(parts),
        )

    def __call__(self, part: ModelRequestPart) -> bool:
        if isinstance(part, SystemPromptPart):
            return part in self.system_parts or part.dynamic_ref in self.dynamic_refs
        return isinstance(part, _CapabilityInstructionPart) and (part.record_id, part.content) in self.lowered_records


def _lowered(messages: Sequence[ModelMessage], parts: Sequence[SystemPromptPart]) -> list[ModelMessage]:
    """`messages` with each of `parts`, system prompts that aren't the agent's own, lowered to the user's authority.

    As [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] lowers them, so the model reads each as framed
    data rather than in the application's voice.
    """
    if not parts:
        return list(messages)
    index = _PartIndex(parts)
    lowered: list[ModelMessage] = []
    for message_index, message in enumerate(messages):
        if isinstance(message, ModelRequest) and any(part in index for part in message.parts):
            message = replace(
                message,
                parts=[
                    _lowered_system_prompt(part, 'user', f'reinject:{message_index}:{part_index}', forwarded=True)
                    if isinstance(part, SystemPromptPart) and part in index
                    else part
                    for part_index, part in enumerate(message.parts)
                ],
            )
        lowered.append(message)
    return lowered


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
