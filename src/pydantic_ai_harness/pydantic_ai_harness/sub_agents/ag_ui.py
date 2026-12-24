"""Show `SubAgents` delegations to an AG-UI client as the protocol's `SUBAGENT_*` events."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from pydantic_ai import CapabilityEvent
from pydantic_ai._uuid import uuid7
from pydantic_ai.output import OutputDataT
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.ui.ag_ui import AGUIAdapter, AGUIEventStream
from pydantic_ai_harness.sub_agents._events import DelegationFinishedEvent, DelegationStartedEvent

try:
    from ag_ui.core import (
        BaseEvent,
        SubagentErrorEvent,
        SubagentFinishedEvent,
        SubagentFinishedSuspendedOutcome,
        SubagentStartedEvent,
    )
except ImportError as e:  # pragma: no cover
    raise ImportError(
        'Sending `SUBAGENT_*` events needs `ag-ui-protocol` 1.0 or newer: '
        '`pip install "pydantic-ai-slim[ag-ui]" "ag-ui-protocol>=1.0"`'
    ) from e

__all__ = ['SubAgentsAGUIAdapter', 'SubAgentsAGUIEventStream']


@dataclass
class SubAgentsAGUIEventStream(AGUIEventStream[AgentDepsT, OutputDataT]):
    """An `AGUIEventStream` that also sends when each `SubAgents` delegation starts and ends.

    Only a client that declared AG-UI 1.0 gets them, as an older one rejects event types it doesn't know. They carry
    the sub-agent's name and how it ended, not its task or output.
    """

    _open_subagents: dict[str, str] = field(default_factory=dict[str, str], init=False)
    """The `subagentRunId` of each delegation that has started and not ended, by its task or tool call ID."""

    async def handle_capability_event(self, event: CapabilityEvent) -> AsyncIterator[BaseEvent]:
        """Send a delegation's start and end, and leave every other capability event out."""
        if not self._emit_1_0_outcomes or not isinstance(event, DelegationStartedEvent | DelegationFinishedEvent):
            return
        key = event.task_id or event.tool_call_id
        if key is None:
            return
        if isinstance(event, DelegationStartedEvent):
            # A client rejects an ID started twice in a run, and a provider can repeat a tool call ID.
            self._open_subagents[key] = subagent_run_id = str(uuid7())
            yield SubagentStartedEvent(
                subagent_run_id=subagent_run_id,
                name=event.agent_name,
                parent_subagent_run_id=self._open_subagents.get(event.parent_task_id or ''),
                parent_tool_call_id=event.tool_call_id,
            )
        elif (subagent_run_id := self._open_subagents.pop(key, None)) is not None:
            if event.outcome == 'ok':
                yield SubagentFinishedEvent(subagent_run_id=subagent_run_id)
            else:
                # Not `event.output`, which no `ToolGuardrail` has screened yet.
                message = event.error_summary or f'The sub-agent ended with outcome {event.outcome!r}.'
                yield SubagentErrorEvent(subagent_run_id=subagent_run_id, message=message, code=event.outcome)

    async def after_stream(self) -> AsyncIterator[BaseEvent]:
        """Close the delegations still open, as a client rejects a `RUN_FINISHED` that leaves one open."""
        if not self._error:
            for subagent_run_id in self._open_subagents.values():
                if self._cancelled_run:
                    yield SubagentErrorEvent(
                        subagent_run_id=subagent_run_id, message='The run was cancelled.', code='cancelled'
                    )
                else:
                    # A background task that goes on after this run.
                    yield SubagentFinishedEvent(
                        subagent_run_id=subagent_run_id, outcome=SubagentFinishedSuspendedOutcome()
                    )
        async for event in super().after_stream():
            yield event


@dataclass
class SubAgentsAGUIAdapter(AGUIAdapter[AgentDepsT, OutputDataT]):
    """An `AGUIAdapter` that shows `SubAgents` delegations to the client as `SUBAGENT_*` events.

    Use it in place of `AGUIAdapter`, with the same arguments. It is a class of its own because the names of an
    application's sub-agents may be something it doesn't want to send to the client.
    """

    def build_event_stream(self) -> SubAgentsAGUIEventStream[AgentDepsT, OutputDataT]:
        """Build the event stream that sends the `SUBAGENT_*` events."""
        return SubAgentsAGUIEventStream(
            self.run_input,
            accept=self.accept,
            ag_ui_version=self.ag_ui_version,
            include_usage=self.include_usage,
            manage_system_prompt=self.manage_system_prompt,
            preserve_file_data=self.preserve_file_data,
        )
