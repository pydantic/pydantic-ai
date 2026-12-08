"""Ephemeral side-turn scope, input preparation, and host-note builder for `AbstractAgent.run_ephemeral`."""

from __future__ import annotations as _annotations

import dataclasses
import uuid
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy, deepcopy
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, TypeVar

from . import messages as _messages
from ._run_context import EphemeralTurn, RunContext, get_current_run_context
from .exceptions import ModelRetry, UserError
from .tools import AgentDepsT, ToolSelector
from .toolsets.abstract import ToolsetTool
from .toolsets.wrapper import WrapperToolset

if TYPE_CHECKING:
    from .conversation import Conversation
    from .settings import ModelSettings
    from .toolsets import AbstractToolset

_T = TypeVar('_T')
_EPHEMERAL_DURABLE_NAMESPACE = uuid.UUID('01950f4b-8e2a-7b3d-9c1e-4a7f2d6b8e01')

__all__ = (
    'DISABLED_TOOL_CALL_MESSAGE',
    'DisabledFunctionToolset',
    'EphemeralRun',
    'EphemeralTools',
    'PreparedEphemeralInputs',
    'build_ephemeral_note',
    'claim_ephemeral_run',
    'ephemeral_run_pending',
    'ephemeral_run',
    'resolve_ephemeral_turn',
    'filter_ephemeral_native_tools',
    'in_ephemeral_run',
    'prepare_ephemeral_inputs',
    'resolve_durable_conversation_id',
    'restricts_ephemeral_tools',
    'validate_ephemeral_tools',
)

EphemeralTools: TypeAlias = Literal['none'] | ToolSelector[AgentDepsT]
"""Which tools [`run_ephemeral`][pydantic_ai.agent.AbstractAgent.run_ephemeral] exposes to the side turn.

- `'none'` (default): forces `tool_choice='none'` (overriding any `tool_choice` a callable `model_settings` returns
  per step), drops native tools, and returns a retry prompt without running any function, deferred, or
  `load_capability` tool call the model emits, while keeping function tool declarations (including
  `load_capability`) intact for provider compatibility (e.g. Bedrock Converse on tool-bearing histories) and
  prompt-cache stability. Output tools for structured `output_type` still run.
- `'all'`: keeps all function, deferred, and native tools configured on the agent (preserves the prompt-cache prefix).
- Any other [`ToolSelector`][pydantic_ai.tools.ToolSelector] (`Sequence[str]`, metadata `dict`, or predicate
  callable): drops native tools and deferred capability loaders, and filters tools both before and after wrapper
  capabilities, so wrappers (such as `CodeMode` and `ToolSearch`) only see the selected tools and their own tools
  (`run_code`, `search_tools`) are exposed only when selected too; `CodeMode` `'read-write'` mounts become
  `'read-only'`. Applies only to the side turn's own tools, not to nested agents
  invoked by a selected delegation tool.
"""


DISABLED_TOOL_CALL_MESSAGE = 'Tool calls are disabled for this ephemeral turn. Answer directly without calling tools.'


@dataclasses.dataclass
class DisabledFunctionToolset(WrapperToolset[AgentDepsT]):
    """Keeps function tool definitions declared for `tool_choice='none'` while refusing execution."""

    normalize_for_dispatch: bool = True

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        tools = await super().get_tools(ctx)
        if not self.normalize_for_dispatch:
            return tools
        # Rebind `toolset=self` so wrapper capabilities inspecting `tool.toolset` (such as
        # `CodeModeToolset.from_run_context` for eager/speculative streaming) stay inactive, and
        # normalize `'external'`/`'unapproved'` tools to `'function'` (with `max_retries >= 1`) so
        # `_collect_deferred_calls` cannot dispatch them before the tool manager refuses them.
        return {
            name: dataclasses.replace(
                tool,
                toolset=self,
                tool_def=(
                    dataclasses.replace(tool.tool_def, kind='function')
                    if tool.tool_def.kind != 'function'
                    else tool.tool_def
                ),
                max_retries=max(tool.max_retries, 1) if tool.tool_def.kind != 'function' else tool.max_retries,
            )
            for name, tool in tools.items()
        }

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[AgentDepsT],
        tool: ToolsetTool[AgentDepsT],
    ) -> Any:
        # Backstop for wrappers that dispatch inner tools themselves; `ToolManager` refuses these calls first.
        raise ModelRetry(DISABLED_TOOL_CALL_MESSAGE)  # pragma: no cover


def restricts_ephemeral_tools(tools: EphemeralTools[Any] | None) -> bool:
    """Whether `tools` restricts function/native/deferred tools for an ephemeral side turn."""
    return tools not in (None, 'all')


def filter_ephemeral_native_tools(native_tools: list[_T], ephemeral_tools: EphemeralTools[Any] | None) -> list[_T]:
    """Drop native tools whenever an ephemeral run restricts its tool policy."""
    return [] if restricts_ephemeral_tools(ephemeral_tools) else native_tools


def validate_ephemeral_tools(tools: EphemeralTools[Any]) -> None:
    """Reject `None` or a bare string that is not one of the named ephemeral tool modes."""
    if tools is None or (isinstance(tools, str) and tools not in ('none', 'all')):
        raise UserError(
            f"Unknown `tools` mode {tools!r}. Expected `'none'`, `'all'`, "
            'a sequence of tool names, a metadata dict, or a selector callable.'
        )


def _validate_ephemeral_conversation(
    conversation: Conversation,
    message_history: Sequence[_messages.ModelMessage] | None,
) -> None:
    if message_history is not None:
        raise UserError(
            '`conversation` already carries `message_history`, so passing both is ambiguous. '
            'Pass the conversation on its own, or pass its pieces yourself.'
        )
    if conversation.deferred_tool_requests is not None:
        raise UserError(
            'Cannot run an ephemeral side turn on a conversation with pending deferred tool requests. '
            'Resolve the deferred tools first, or pass `message_history=repair_messages(conversation.messages)` '
            'to inspect a repaired copy.'
        )


@dataclasses.dataclass(slots=True)
class PreparedEphemeralInputs:
    """Validated inputs and isolated grounding copy for a `run_ephemeral()` call."""

    prior_messages: list[_messages.ModelMessage]
    grounding_history: list[_messages.ModelMessage] | None
    side_conversation_id: str
    grounding_conversation_id: str | None
    source_conversation: Conversation | None
    """The source conversation as it was when the side turn started, so a save of the result is checked against it."""


def prepare_ephemeral_inputs(
    *,
    conversation: Conversation | None,
    message_history: Sequence[_messages.ModelMessage] | None,
    side_conversation_id: str | None,
    tools: EphemeralTools[Any],
    toolsets: Sequence[AbstractToolset[Any]] | None,
    model_settings: ModelSettings | Callable[..., ModelSettings | None] | None = None,
) -> PreparedEphemeralInputs:
    """Validate `run_ephemeral()` arguments and prepare the isolated grounding history."""
    if conversation is not None:
        _validate_ephemeral_conversation(conversation, message_history)

    validate_ephemeral_tools(tools)
    if tools == 'none' and toolsets:
        raise UserError(
            "Cannot pass `toolsets` when `tools='none'`. Pass `tools='all'` or a tool selector to expose tools."
        )
    if (
        tools == 'none'
        and model_settings is not None
        and not callable(model_settings)
        and (tool_choice := model_settings.get('tool_choice')) not in (None, 'none', [])
    ):
        raise UserError(
            f"Cannot pass `tool_choice={tool_choice!r}` in `model_settings` when `tools='none'`. "
            "Pass `tools='all'` or a tool selector to expose tools."
        )

    prior_messages = list(conversation.messages) if conversation is not None else list(message_history or ())
    grounding_history = deepcopy(prior_messages) if prior_messages else None
    resolved_side_cid = 'new' if side_conversation_id is None else side_conversation_id
    grounding_conversation_id = (
        conversation.conversation_id
        if conversation is not None
        else next(
            (msg.conversation_id for msg in reversed(prior_messages) if msg.conversation_id is not None),
            None,
        )
    )
    source_conversation = None
    if conversation is not None:
        source_conversation = copy(conversation)
        source_conversation.messages = prior_messages
        source_conversation.usage = copy(conversation.usage)
    return PreparedEphemeralInputs(
        prior_messages=prior_messages,
        grounding_history=grounding_history,
        side_conversation_id=resolved_side_cid,
        grounding_conversation_id=grounding_conversation_id,
        source_conversation=source_conversation,
    )


def resolve_durable_conversation_id(grounding_conversation_id: str | None, *, run_id: str) -> str:
    """Return the durable conversation ID for an ephemeral result, derived deterministically when ungrounded."""
    if grounding_conversation_id is not None:
        return grounding_conversation_id
    return str(uuid.uuid5(_EPHEMERAL_DURABLE_NAMESPACE, run_id))


def _prompt_text(messages: Sequence[_messages.ModelMessage]) -> str | None:
    """The side turn's prompt as the run recorded it, after any input processing such as a guardrail's redaction.

    `None` when a capability answered in place of the model (a response with no `model_id`, as a guardrail's block
    returns), since the prompt it refused shouldn't reach durable history.
    """
    if any(isinstance(m, _messages.ModelResponse) and m.model_id is None for m in messages):
        return None
    user_prompt = next(
        (
            part.content
            for message in messages
            if isinstance(message, _messages.ModelRequest)
            for part in message.parts
            if isinstance(part, _messages.UserPromptPart)
        ),
        None,
    )
    if user_prompt is None or isinstance(user_prompt, str):
        return user_prompt
    text_parts = [
        item if isinstance(item, str) else item.content
        for item in user_prompt
        if isinstance(item, str | _messages.TextContent)
    ]
    return ' '.join(text_parts) if text_parts else None


def _model_answer(messages: Sequence[_messages.ModelMessage]) -> str | None:
    """The side turn's final answer as the model wrote it: its output tool call's arguments, or its text.

    Not the run's `output`: an output function's return value is the application's, and stays out of history.
    """
    response = next((m for m in reversed(messages) if isinstance(m, _messages.ModelResponse)), None)
    if response is None:
        return None
    for part in response.parts:
        if isinstance(part, _messages.ToolCallPart) and part.tool_kind == 'output':
            return part.args_as_json_str()
    return response.text


def build_ephemeral_note(
    record_summary: bool | Callable[[Any], str],
    *,
    side_messages: Sequence[_messages.ModelMessage],
    output: Any,
    run_id: str,
    conversation_id: str | None,
    timestamp: datetime,
) -> _messages.ModelRequest | None:
    """Build the single opt-in `EphemeralTurnSummaryPart` host note, or `None` when disabled.

    `EphemeralTurnSummaryPart` is a `DataCapabilityPart` (data voice, `'none'` authority) attributed to
    `ModelSource('ephemeral side turn')` because both `True` and formatter callables derive from model output.
    """
    if record_summary is not True and not callable(record_summary):
        return None
    if callable(record_summary):
        content = record_summary(output)
        if not content.strip():
            raise UserError('`record_summary` must not be empty.')
    else:
        answer = _model_answer(side_messages) or ''
        prompt_text = _prompt_text(side_messages)
        content = f'Question: {prompt_text}\nAnswer: {answer}' if prompt_text else answer
    return _messages.ModelRequest(
        parts=[
            _messages.EphemeralTurnSummaryPart(
                content=content,
                source=_messages.ModelSource('ephemeral side turn'),
            )
        ],
        timestamp=timestamp,
        run_id=run_id,
        conversation_id=conversation_id,
    )


@dataclasses.dataclass
class EphemeralRun:
    """Pending `ephemeral_run`, recording its tool policy, grounding conversation, and whether an `Agent` run claimed it."""

    tools: EphemeralTools[Any] = 'none'
    grounding_conversation_id: str | None = None
    claimed: bool = False


_ephemeral: ContextVar[EphemeralRun | None] = ContextVar('pydantic_ai.ephemeral_run', default=None)
"""The pending `ephemeral_run` for the next agent run started in this context, if any."""

_in_ephemeral: ContextVar[bool] = ContextVar('pydantic_ai.in_ephemeral_run', default=False)
"""Whether this task is currently inside an ephemeral side turn (inherited by nested runs)."""


def in_ephemeral_run() -> bool:
    """Whether the current async context is executing inside an ephemeral side turn."""
    if _in_ephemeral.get():
        return True
    ambient = get_current_run_context()
    return ambient is not None and ambient.ephemeral_turn is not None


def resolve_ephemeral_turn(claimed: EphemeralRun | None) -> EphemeralTurn | None:
    """The `RunContext.ephemeral_turn` of a run that claimed `claimed`, or of one started inside a side turn."""
    if claimed is not None:
        return EphemeralTurn(
            grounding_conversation_id=claimed.grounding_conversation_id,
            restricts_tools=restricts_ephemeral_tools(claimed.tools),
        )
    return EphemeralTurn(nested=True) if in_ephemeral_run() else None


@contextmanager
def ephemeral_run(
    tools: EphemeralTools[Any] = 'none',
    *,
    grounding_conversation_id: str | None = None,
) -> Generator[EphemeralRun]:
    """Mark the next agent run started in this context as an ephemeral side turn."""
    pending = EphemeralRun(tools=tools, grounding_conversation_id=grounding_conversation_id)
    pending_token = _ephemeral.set(pending)
    active_token = _in_ephemeral.set(True)
    try:
        yield pending
    finally:
        _in_ephemeral.reset(active_token)
        _ephemeral.reset(pending_token)


def ephemeral_run_pending() -> bool:
    """Whether a `run_ephemeral()` call is waiting for the run started in this context to claim it."""
    return _ephemeral.get() is not None


@contextmanager
def claim_ephemeral_run() -> Generator[EphemeralRun | None]:
    """Claim the pending `ephemeral_run` for the run started in this context, until that run ends.

    Nested runs started inside this run do not inherit `tools`, while still seeing `in_ephemeral_run() == True`
    so persistence capabilities like `StepPersistence` do not record them either.
    """
    if (pending := _ephemeral.get()) is None:
        yield None
        return
    pending.claimed = True
    token = _ephemeral.set(None)
    try:
        yield pending
    finally:
        _ephemeral.reset(token)
