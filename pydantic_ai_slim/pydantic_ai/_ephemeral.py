"""Ephemeral side-turn scope, input preparation, and host-note builder for `AbstractAgent.run_ephemeral`."""

from __future__ import annotations as _annotations

import dataclasses
import uuid
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, TypeVar, cast

from pydantic_core import to_json

from . import messages as _messages
from ._run_context import get_current_run_context
from .exceptions import UserError
from .settings import ModelSettings
from .tools import AgentDepsT, ToolSelector

if TYPE_CHECKING:
    from .conversation import Conversation
    from .models import AbstractModel
    from .toolsets import AbstractToolset

_T = TypeVar('_T')
_EPHEMERAL_DURABLE_NAMESPACE = uuid.UUID('01950f4b-8e2a-7b3d-9c1e-4a7f2d6b8e01')

__all__ = (
    'EphemeralRun',
    'EphemeralTools',
    'PreparedEphemeralInputs',
    'build_ephemeral_note',
    'claim_ephemeral_run',
    'ephemeral_run',
    'filter_ephemeral_native_tools',
    'in_ephemeral_run',
    'prepare_ephemeral_inputs',
    'resolve_durable_conversation_id',
    'restricts_ephemeral_tools',
    'strip_ephemeral_provider_native_tools',
    'validate_ephemeral_tools',
)

_PROVIDER_NATIVE_TOOL_SETTING_KEYS: tuple[str, ...] = (
    'openai_native_tools',
    'google_interactions_native_tools',
)

EphemeralTools: TypeAlias = Literal['none'] | ToolSelector[AgentDepsT]
"""Which tools [`run_ephemeral`][pydantic_ai.agent.AbstractAgent.run_ephemeral] exposes to the side turn.

- `'none'` (default): disables native tools, enforces `tool_choice='none'`, and blocks function/wrapper/deferred tool
  execution while keeping function tool declarations intact for provider compatibility (e.g. Bedrock Converse on
  tool-bearing histories) and prompt-cache stability. Output tools for structured `output_type` still run.
- `'all'`: all function, deferred, and native tools configured on the agent (preserves the prompt-cache prefix).
- Any other [`ToolSelector`][pydantic_ai.tools.ToolSelector] (`Sequence[str]`, metadata `dict`, or predicate
  callable): disables native tools and deferred capability loaders, and filters function tools before wrapper
  capabilities (such as `CodeMode` and `ToolSearch`) so wrappers only see the selected tools. Applies only to the
  side turn's own tools, not to nested agents invoked by a selected delegation tool.
"""


def restricts_ephemeral_tools(tools: EphemeralTools[Any] | None) -> bool:
    """Whether `tools` restricts function/native/deferred tools for an ephemeral side turn."""
    return tools not in (None, 'all')


def filter_ephemeral_native_tools(native_tools: list[_T], ephemeral_tools: EphemeralTools[Any] | None) -> list[_T]:
    """Drop native tools whenever an ephemeral run restricts its tool policy."""
    return [] if restricts_ephemeral_tools(ephemeral_tools) else native_tools


def _iter_model_settings(model: AbstractModel) -> Generator[ModelSettings]:
    """Yield non-empty default `ModelSettings` from `model` and any wrapped or fallback children."""
    from .models import Model
    from .models.fallback import FallbackModel
    from .models.wrapper import WrapperModel

    if isinstance(model, Model) and model.settings:
        yield model.settings
    if isinstance(model, WrapperModel):
        yield from _iter_model_settings(model.wrapped)
    elif isinstance(model, FallbackModel):
        for child in model.models:
            yield from _iter_model_settings(child)


def strip_ephemeral_provider_native_tools(
    model_settings: ModelSettings | None,
    *,
    model: AbstractModel,
) -> ModelSettings | None:
    """Clear provider-native tool settings for restricted ephemeral runs.

    Overrides any configured `openai_native_tools` or `google_interactions_native_tools` key (from
    model defaults, static/callable settings layers, or capability hooks) with an empty list so later
    `merge_model_settings(model.settings, model_settings)` calls cannot re-introduce them, while
    leaving settings untouched when no provider-native tool setting is configured.
    """
    sources: list[ModelSettings] = list(_iter_model_settings(model))
    if model_settings:
        sources.append(model_settings)
    keys_to_clear = [key for key in _PROVIDER_NATIVE_TOOL_SETTING_KEYS if any(key in source for source in sources)]
    if not keys_to_clear:
        return model_settings
    cleared: dict[str, Any] = dict(model_settings) if model_settings else {}
    for key in keys_to_clear:
        cleared[key] = []
    return cast(ModelSettings, cleared)


def validate_ephemeral_tools(tools: EphemeralTools[Any]) -> None:
    """Reject a bare string that is not one of the named ephemeral tool modes."""
    if isinstance(tools, str) and tools not in ('none', 'all'):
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


def prepare_ephemeral_inputs(
    *,
    conversation: Conversation | None,
    message_history: Sequence[_messages.ModelMessage] | None,
    side_conversation_id: str | None,
    tools: EphemeralTools[Any],
    toolsets: Sequence[AbstractToolset[Any]] | None,
) -> PreparedEphemeralInputs:
    """Validate `run_ephemeral()` arguments and prepare the isolated grounding history."""
    if conversation is not None:
        _validate_ephemeral_conversation(conversation, message_history)

    validate_ephemeral_tools(tools)
    if tools == 'none' and toolsets:
        raise UserError(
            "Cannot pass `toolsets` when `tools='none'`. Pass `tools='all'` or a tool selector to expose tools."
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
    return PreparedEphemeralInputs(
        prior_messages=prior_messages,
        grounding_history=grounding_history,
        side_conversation_id=resolved_side_cid,
        grounding_conversation_id=grounding_conversation_id,
    )


def resolve_durable_conversation_id(grounding_conversation_id: str | None, *, run_id: str) -> str:
    """Return the durable conversation ID for an ephemeral result, derived deterministically when ungrounded."""
    if grounding_conversation_id is not None:
        return grounding_conversation_id
    return str(uuid.uuid5(_EPHEMERAL_DURABLE_NAMESPACE, run_id))


def _prompt_text(user_prompt: str | Sequence[_messages.UserContent]) -> str | None:
    if isinstance(user_prompt, str):
        return user_prompt
    text_parts = [item for item in user_prompt if isinstance(item, str)]
    return ' '.join(text_parts) if text_parts else None


def build_ephemeral_note(
    record_summary: bool | Callable[[Any], str],
    *,
    user_prompt: str | Sequence[_messages.UserContent],
    output: Any,
    run_id: str,
    conversation_id: str | None,
    timestamp: datetime,
) -> _messages.ModelRequest | None:
    """Build the single opt-in `EphemeralTurnSummaryPart` host note, or `None` when disabled.

    `EphemeralTurnSummaryPart` is a `DataCapabilityPart` (data voice, `'none'` authority) attributed to
    `ModelSource('ephemeral side turn')` because both `True` and formatter callables derive from model output.
    """
    if record_summary is False:
        return None
    if callable(record_summary):
        content = record_summary(output)
        if not content.strip():
            raise UserError('`record_summary` must not be empty.')
    else:
        answer = output if isinstance(output, str) else to_json(output, fallback=str).decode()
        prompt_text = _prompt_text(user_prompt)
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
    return ambient is not None and ambient.ephemeral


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
