"""Pax's notes telling the model that its session changed model or moved to a new process."""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from uuid import uuid4

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import InstructionCapabilityPart, ModelMessage, OperatorSource, OperatorText
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_pax.models.profiles import base_model

MODEL = 'pax_model'
"""Request metadata naming the session's model when it was sent, empty for the agent's own."""
PROCESS = 'pax_process'
"""Request metadata identifying the Pax process that sent it."""
PROCESS_ID = uuid4().hex
"""This process. A PID won't do: `/update` keeps it."""

NEW_PROCESS_NOTICE = (
    'This session now runs in a new Pax process, because it was restarted or resumed. Commands, background tasks and '
    'other work started before this may have stopped or only partly finished: check their state before relying on them.'
)

_MODEL_NAME = re.compile(r'[A-Za-z0-9_.:/@+-]{1,128}')
"""A name safe to state in the application's voice; a chain's or a project file's can hold any text."""


@dataclass(kw_only=True)
class ModelSwitchPart(InstructionCapabilityPart, namespace='pax', name='model_switch'):
    """Pax's note that the session's model changed since the previous request."""


@dataclass(kw_only=True)
class NewProcessPart(InstructionCapabilityPart, namespace='pax', name='new_process'):
    """Pax's note that another process sent the previous request."""


@dataclass
class SessionNotices(AbstractCapability[AgentDepsT]):
    """Tells the model when the session's model or process changed since `previous`, and marks each request with both.

    The marks are in the history, so a restart, rewind, fork or failed turn compares against what the model last saw.
    """

    previous: Sequence[ModelMessage]
    model: str | None
    _told: bool = field(default=False, init=False, repr=False)

    @classmethod
    def get_serialization_name(cls) -> str | None:
        """Not spec-serializable: it holds the session's history."""
        return None

    async def before_model_request(
        self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if not self._told:
            self._told = True
            for part in _notices(self.previous, base_model(self.model or '')):
                ctx.enqueue(part)
        return request_context

    async def prepare_model_request(
        self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        # Not in `before_model_request`: core replaces the request a notice joins with a copy, without the marks.
        latest = ctx.messages[-1]
        latest.metadata = {**(latest.metadata or {}), MODEL: base_model(self.model or ''), PROCESS: PROCESS_ID}
        return request_context


def _notices(previous: Sequence[ModelMessage], model: str) -> Iterator[ModelSwitchPart | NewProcessPart]:
    marks = next((m.metadata for m in reversed(previous) if m.metadata and PROCESS in m.metadata), None)
    if marks is None:
        return
    if marks[MODEL] != model:
        before, after = _model_label(marks[MODEL]), _model_label(model)
        text = (
            f"This session's model was switched from {before} to {after}. "
            f'Earlier replies in this conversation may have come from {before}.'
        )
        yield ModelSwitchPart(content=OperatorText(text), source=OperatorSource())
    if marks[PROCESS] != PROCESS_ID:
        yield NewProcessPart(content=NEW_PROCESS_NOTICE, source=OperatorSource())


def _model_label(name: str) -> str:
    if not name:
        return "the agent's own model"
    return f'`{name}`' if _MODEL_NAME.fullmatch(name) else 'another model'
