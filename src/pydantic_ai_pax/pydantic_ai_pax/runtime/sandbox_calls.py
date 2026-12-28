"""Events that show tools called from inside `run_code` the same way as direct tool calls.

Harness `CodeMode` runs sandbox calls through capability hooks but emits no call or result events
for them, so the renderer would print only the `run_code` header. `ShowSandboxCalls` in
`speculative_mode` reports them with these events, and `SandboxCallOrder` turns each report back
into the core event the renderer already draws. This module stays free of harness imports because
the renderer loads it at startup.
"""

from dataclasses import dataclass, field

from pydantic_ai.messages import (
    AgentStreamEvent,
    CapabilityEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ToolCallPart,
    ToolReturnPart,
)

SHOW_SANDBOX_CALLS_EVENTS = 'show_sandbox_calls'
"""The namespace of the events `ShowSandboxCalls` emits."""


@dataclass(kw_only=True)
class SandboxCallStartedEvent(CapabilityEvent, namespace=SHOW_SANDBOX_CALLS_EVENTS):
    """A tool called from inside `run_code` started, or a speculative launch was claimed."""

    call: ToolCallPart


@dataclass(kw_only=True)
class DelegationCallStartedEvent(SandboxCallStartedEvent):
    """A managed delegation inside code mode, rendered by its typed lifecycle events."""


class DelegationToolCallEvent(FunctionToolCallEvent):
    """A native managed delegation, rendered by its typed lifecycle events."""


@dataclass(kw_only=True)
class SandboxCallFinishedEvent(CapabilityEvent, namespace=SHOW_SANDBOX_CALLS_EVENTS):
    """A tool called from inside `run_code` returned or failed."""

    result: ToolReturnPart


@dataclass
class SandboxCallOrder:
    """Show a `run_code` header only when it comes before the calls it made.

    Eager execution runs sandbox calls while `run_code` is still streaming, but core emits the
    `run_code` call event only once streaming ends. When a sandbox call comes first, its calls are
    the snippet's lines and core's late event is dropped; when the snippet ran after the stream,
    core's event shows its code above them. Ids are kept for the renderer's lifetime because calls
    whose statements close at the end of the stream still arrive after the late event.
    """

    _announced: set[str] = field(default_factory=set[str], init=False, repr=False)

    def tool_events(self, event: AgentStreamEvent) -> list[FunctionToolCallEvent | FunctionToolResultEvent] | None:
        """Core tool events to render in place of `event`, or `None` to render `event` as usual."""
        if isinstance(event, DelegationCallStartedEvent):
            return []
        if isinstance(event, SandboxCallStartedEvent):
            self._announced.add(event.call.tool_call_id.rpartition('__')[0])
            return [FunctionToolCallEvent(event.call)]
        if isinstance(event, SandboxCallFinishedEvent):
            return [FunctionToolResultEvent(event.result)]
        if isinstance(event, FunctionToolCallEvent) and event.part.tool_name == 'run_code':
            if event.part.tool_call_id in self._announced:
                return []
            self._announced.add(event.part.tool_call_id)
        return None
