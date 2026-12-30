"""Real `RunningCalls` helpers for Pax tests without stub `RunningCalls` subclasses."""

import asyncio
import io
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import asynccontextmanager, suppress

from rich.console import Console

from pydantic_ai import Agent, ModelRetry
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.background_tools import BackgroundToolResultPart, BackgroundTools, RunningCalls
from pydantic_ai_pax.runtime.tasks import PickerRequest, Tasks
from tests._timeouts import READINESS_WAIT_TIMEOUT


@asynccontextmanager
async def live_tools(
    *specs: tuple[str, str],
    calls: RunningCalls | None = None,
    conversation_id: str = 'root',
    background: bool = False,
    fail: str | None = None,
) -> AsyncGenerator[tuple[RunningCalls, asyncio.Event]]:
    """Run real foreground (or backgrounded) calls through `BackgroundTools(calls=...)` and yield `(calls, release)`."""
    handle = RunningCalls() if calls is None else calls
    started = asyncio.Event()
    ack_seen = asyncio.Event()
    release = asyncio.Event()
    started_count = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(
            isinstance(part, ToolReturnPart) for msg in messages if isinstance(msg, ModelRequest) for part in msg.parts
        ):
            ack_seen.set()
            return ModelResponse(parts=[TextPart(content='done')])
        return ModelResponse(parts=[ToolCallPart(tool_name=name, args='{}', tool_call_id=cid) for cid, name in specs])

    agent = Agent(FunctionModel(model_fn), capabilities=[BackgroundTools(tools=[], model_facing=False, calls=handle)])
    for name in dict.fromkeys(tool_name for _, tool_name in specs):

        async def _tool() -> str:
            nonlocal started_count
            started_count += 1
            if started_count == len(specs):
                started.set()
            await release.wait()
            if fail is not None:
                raise ModelRetry(fail)
            return 'ok'

        agent.tool_plain(name=name)(_tool)

    run_task = asyncio.create_task(agent.run('go', conversation_id=conversation_id))
    try:
        await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        if background:
            spec_ids = {cid for cid, _ in specs}
            for snap in handle.live(conversation_id=conversation_id):
                if snap.call_id in spec_ids:
                    handle.background(snap)
            await asyncio.wait_for(ack_seen.wait(), timeout=READINESS_WAIT_TIMEOUT)
        yield handle, release
    finally:
        release.set()
        with suppress(asyncio.CancelledError):
            await asyncio.wait_for(run_task, timeout=READINESS_WAIT_TIMEOUT)
        await handle.aclose(conversation_id=conversation_id)


def tasks_with(
    calls: RunningCalls | None = None,
    *,
    request_picker: bool | None = None,
    clock: Callable[[], float] | None = None,
) -> tuple[Tasks, list[bool]]:
    """Build a `Tasks` view over `calls` with an optional picker callback spy and injected clock."""
    picker_calls: list[bool] = []

    def req() -> PickerRequest:
        picker_calls.append(True)
        return 'opened' if request_picker else 'unavailable'

    ui = Tasks(
        console=Console(file=io.StringIO()),
        conversation_id=lambda: 'root',
        directory=None,
        calls=calls,
        clock=clock if clock is not None else (lambda: 0.0),
        request_picker=None if request_picker is None else req,
    )
    return ui, picker_calls


def bg_result_parts(messages: Sequence[ModelMessage]) -> list[BackgroundToolResultPart]:
    """Return every `BackgroundToolResultPart` present in `messages`."""
    return [
        part
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, BackgroundToolResultPart)
    ]
