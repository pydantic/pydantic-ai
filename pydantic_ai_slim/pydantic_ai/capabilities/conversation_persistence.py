"""Capability for incrementally persisting a run's conversation to a `ConversationStore`."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from copy import copy
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import TYPE_CHECKING, Any, TypeAlias

import anyio

from pydantic_ai import _agent_graph
from pydantic_ai._conversation_marks import stored_boundary
from pydantic_ai._run_conversation import current_live_run_conversation
from pydantic_ai._utils import await_maybe
from pydantic_ai.conversation import Conversation
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage
from pydantic_ai.tools import AgentDepsT, DeferredToolRequests, RunContext
from pydantic_ai.usage import RunUsage

from .abstract import AbstractCapability, AgentNode, NodeResult
from .durable_operation import durable_operation

if TYPE_CHECKING:
    from pydantic_ai.conversation_store import ConversationStore
    from pydantic_ai.models import ModelRequestContext
    from pydantic_ai.run import AgentRunResult

ConversationScopeFunc: TypeAlias = (
    Callable[[RunContext[AgentDepsT]], str | None] | Callable[[RunContext[AgentDepsT]], Awaitable[str | None]]
)
"""Sync or async callable resolving a conversation's `scope` from [`RunContext`][pydantic_ai.tools.RunContext]."""

ConversationScope: TypeAlias = str | ConversationScopeFunc[AgentDepsT]
"""A static `scope` string, or a callable resolving it per run from [`RunContext`][pydantic_ai.tools.RunContext]."""


@dataclass
class ConversationPersistence(AbstractCapability[AgentDepsT]):
    """Incrementally persist a run's [`Conversation`][pydantic_ai.conversation.Conversation] to a [`ConversationStore`][pydantic_ai.conversation_store.ConversationStore].

    Instead of saving only after an agent run finishes, this capability persists messages as soon as
    they become a stable part of the conversation, managing the run's
    [`revision`][pydantic_ai.conversation.Conversation.revision] and
    [`new_message_index`][pydantic_ai.conversation.Conversation.new_message_index] across successive
    writes so no messages are duplicated and later saves do not raise
    [`ConversationConflict`][pydantic_ai.conversation_store.ConversationConflict]:

    - **Before each model request** (when `persist_before_model_request=True`): persists the
      finalized `ModelRequest` (user prompt or tool returns from the previous step) before model
      inference begins.
    - **After each model request** (when `persist_after_model_request=True`): persists the
      accepted `ModelResponse` (text responses and tool calls) before tool execution begins.
    - **At the end of the run**: persists any remaining messages (such as output tool returns,
      streamed responses, or queued messages), final usage, and
      [`deferred_tool_requests`][pydantic_ai.conversation.Conversation.deferred_tool_requests],
      skipping the write when the store is already up to date.
    - **On errors or cancellations** (when `persist_on_error=True`): persists the interrupted
      conversation as far as it got, shielded against task cancellation, before re-raising.

    Storage errors (including [`ConversationConflict`][pydantic_ai.conversation_store.ConversationConflict]
    when another writer modified the conversation concurrently) propagate immediately rather than
    being swallowed, so the run stops instead of continuing on stale state.

    Example:
        ```python
        from pydantic_ai import Agent, Conversation
        from pydantic_ai.capabilities import ConversationPersistence
        from pydantic_ai.conversation_store import InMemoryConversationStore

        store = InMemoryConversationStore()
        agent = Agent(
            'test',
            capabilities=[ConversationPersistence(store=store)],
        )


        async def main():
            conversation = await store.load('chat-1') or Conversation(conversation_id='chat-1')
            result = await agent.run('Hello!', conversation=conversation)
            loaded = await store.load('chat-1')
            assert loaded is not None
            assert loaded.messages == result.all_messages()
        ```
    """

    store: ConversationStore
    """The [`ConversationStore`][pydantic_ai.conversation_store.ConversationStore] to persist conversations to."""

    _: KW_ONLY

    scope: ConversationScope[AgentDepsT] | None = None
    """Optional `scope` passed to [`ConversationStore.save`][pydantic_ai.conversation_store.ConversationStore.save].

    Accepts a static string, or a sync or async callable taking [`RunContext`][pydantic_ai.tools.RunContext]
    (for example, reading a tenant or user ID from `ctx.deps`). When `None`, the conversation keeps
    the scope it was saved with before, or `None` for a new conversation.
    """

    persist_before_model_request: bool = True
    """Whether to persist the finalized `ModelRequest` before each model inference."""

    persist_after_model_request: bool = True
    """Whether to persist the accepted `ModelResponse` after each model request completes, before executing tools."""

    persist_on_error: bool = True
    """Whether to persist the conversation as far as it got when the run fails or is cancelled."""

    id: str | None = 'conversation_persistence'
    """One-off: a run persists its conversation to one store under one configuration, so the id is fixed by default.

    Two instances that agree resolve to one; two that disagree raise a [`UserError`][pydantic_ai.exceptions.UserError].
    """

    _resolved_scope: str | None = field(default=None, init=False, repr=False, compare=False)
    _scope_resolved: bool = field(default=False, init=False, repr=False, compare=False)
    _initial_revision: str | None = field(default=None, init=False, repr=False, compare=False)
    _initial_usage: RunUsage | None = field(default=None, init=False, repr=False, compare=False)
    _initial_deferred: DeferredToolRequests | None = field(default=None, init=False, repr=False, compare=False)
    _last_saved_revision: str | None = field(default=None, init=False, repr=False, compare=False)
    _last_saved_usage: RunUsage | None = field(default=None, init=False, repr=False, compare=False)
    _last_saved_deferred: DeferredToolRequests | None = field(default=None, init=False, repr=False, compare=False)
    _last_save_error: BaseException | None = field(default=None, init=False, repr=False, compare=False)

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return None  # Not spec-serializable (holds a live ConversationStore)

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Resolve capabilities sharing an `id`: identical configurations collapse to one; disagreements raise."""
        first = capabilities[0]
        assert isinstance(first, cls)
        for other in capabilities[1:]:
            assert isinstance(other, cls)
            if disagree := _disagreeing_fields(first, other):
                names = ', '.join(repr(name) for name in disagree)
                raise UserError(
                    f'Capability id {first.id!r} is used by multiple {cls.__name__} capabilities that disagree '
                    f'on {names}. Keep a single {cls.__name__} configuration per agent, or make them agree.'
                )
        return first

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT]:
        """Return a fresh per-run copy so revision and scope bookkeeping stay isolated across runs."""
        return replace(self)

    @durable_operation('save_conversation')
    async def _persist_conversation(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        conversation: Conversation,
        scope: str | None,
        allow_replay_match: bool = False,
    ) -> str:
        from pydantic_ai.conversation_store import ConversationConflict

        try:
            await self.store.save(conversation, scope=scope)
        except ConversationConflict:
            if not allow_replay_match:
                raise
            existing = await self.store.load(conversation.conversation_id)
            if existing is None or not _matches_persisted_conversation(existing, conversation):
                raise
            assert existing.revision is not None
            return existing.revision
        assert conversation.revision is not None
        return conversation.revision

    async def _resolve_scope(self, ctx: RunContext[AgentDepsT]) -> str | None:
        if not self._scope_resolved:
            if self.scope is None or isinstance(self.scope, str):
                self._resolved_scope = self.scope
            else:
                self._resolved_scope = await await_maybe(self.scope(ctx))
            self._scope_resolved = True
        return self._resolved_scope

    def _is_unchanged_since_last_save(self, conversation: Conversation) -> bool:
        return (
            self._last_saved_revision is not None
            and conversation.revision == self._last_saved_revision
            and stored_boundary(conversation) == len(conversation.messages)
            and conversation.usage == self._last_saved_usage
            and conversation.deferred_tool_requests == self._last_saved_deferred
        )

    def _is_unchanged_loaded(self, conversation: Conversation) -> bool:
        return (
            self._last_saved_revision is None
            and conversation.revision is not None
            and stored_boundary(conversation) == len(conversation.messages)
            and (self._initial_revision is None or conversation.revision == self._initial_revision)
            and (self._initial_usage is None or conversation.usage == self._initial_usage)
            and conversation.deferred_tool_requests == self._initial_deferred
        )

    async def _save_snapshot(
        self,
        ctx: RunContext[AgentDepsT],
        conversation: Conversation,
        *,
        on_saved: Callable[[str, Sequence[ModelMessage]], None],
    ) -> None:
        messages = list(conversation.messages)
        usage = copy(conversation.usage)
        deferred = conversation.deferred_tool_requests
        try:
            scope = await self._resolve_scope(ctx)
            revision = await self._persist_conversation(
                ctx,
                conversation=conversation,
                scope=scope,
                allow_replay_match=ctx.in_durable_context,
            )
        except BaseException as exc:
            self._last_save_error = exc
            raise
        self._last_saved_revision = revision
        self._last_saved_usage = usage
        self._last_saved_deferred = deferred
        self._last_save_error = None
        on_saved(revision, messages)

    async def _save_live(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        only_if_unsaved_messages: bool = False,
        skip_empty_new: bool = False,
        skip_unchanged_loaded: bool = False,
    ) -> None:
        handle = current_live_run_conversation(ctx.run_id)
        if handle is None or handle.compaction_only:
            return
        conversation = handle.snapshot()
        if only_if_unsaved_messages and stored_boundary(conversation) == len(conversation.messages):
            return
        if (
            skip_empty_new
            and conversation.revision is None
            and not conversation.messages
            and conversation.usage == RunUsage()
            and conversation.deferred_tool_requests is None
        ):
            return
        if skip_unchanged_loaded and self._is_unchanged_loaded(conversation):
            return
        if self._is_unchanged_since_last_save(conversation):
            return
        await self._save_snapshot(ctx, conversation, on_saved=handle.record_save)

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        """Record the initial conversation snapshot so error teardown can skip no-op saves."""
        handle = current_live_run_conversation(ctx.run_id)
        if handle is None or handle.compaction_only:
            return
        initial = handle.snapshot()
        self._initial_revision = initial.revision
        self._initial_usage = copy(initial.usage)
        self._initial_deferred = initial.deferred_tool_requests

    async def prepare_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Persist the finalized `ModelRequest` before the step's first model inference attempt."""
        if self.persist_before_model_request and request_context.attempt == 1:
            await self._save_live(ctx, only_if_unsaved_messages=True)
        return request_context

    async def after_node_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        node: AgentNode[AgentDepsT],
        result: NodeResult[AgentDepsT],
    ) -> NodeResult[AgentDepsT]:
        """Persist the accepted `ModelResponse` after `ModelRequestNode` finishes, before tools run."""
        if self.persist_after_model_request and isinstance(node, _agent_graph.ModelRequestNode):
            await self._save_live(ctx)
        return result

    async def after_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        result: AgentRunResult[Any],
    ) -> AgentRunResult[Any]:
        """Persist any remaining messages, final usage, and deferred tool requests at run end."""
        handle = current_live_run_conversation(ctx.run_id)
        if handle is not None and handle.compaction_only:
            return result
        conversation = result.conversation
        if self._is_unchanged_since_last_save(conversation) and self._last_saved_revision is not None:
            result._conversation_saved(self._last_saved_revision)  # pyright: ignore[reportPrivateUsage]
            return result
        await self._save_snapshot(
            ctx,
            conversation,
            on_saved=lambda revision, _messages: result._conversation_saved(revision),  # pyright: ignore[reportPrivateUsage]
        )
        return result

    async def on_run_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        error: BaseException,
    ) -> AgentRunResult[Any]:
        """Persist the interrupted conversation before re-raising, unless the error came from saving."""
        if self.persist_on_error and error is not self._last_save_error:
            with anyio.CancelScope(shield=True):
                await self._save_live(ctx, skip_empty_new=True, skip_unchanged_loaded=True)
        raise error


def _disagreeing_fields(first: ConversationPersistence[Any], other: ConversationPersistence[Any]) -> list[str]:
    checks = (
        ('store', first.store == other.store),
        ('scope', first.scope == other.scope),
        ('persist_before_model_request', first.persist_before_model_request == other.persist_before_model_request),
        ('persist_after_model_request', first.persist_after_model_request == other.persist_after_model_request),
        ('persist_on_error', first.persist_on_error == other.persist_on_error),
    )
    return [name for name, agrees in checks if not agrees]


def _matches_persisted_conversation(existing: Conversation, target: Conversation) -> bool:
    """Whether `existing` already holds the state `target` tried to save (for at-least-once durable retries)."""
    if existing.usage != target.usage or existing.deferred_tool_requests != target.deferred_tool_requests:
        return False
    if not target.messages:
        return not existing.messages
    return (
        len(existing.messages) >= len(target.messages) and existing.messages[-len(target.messages) :] == target.messages
    )
