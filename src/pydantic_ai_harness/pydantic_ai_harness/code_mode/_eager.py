"""Eager `CodeMode` toolset and its streamed-call state."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Generic, NoReturn

import anyio

from pydantic_ai import AbstractToolset, RunContext
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.in_flight import InFlightWork
from pydantic_ai.messages import AgentStreamEvent, PartDeltaEvent, PartStartEvent, ToolCallPart, ToolCallPartDelta
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.toolsets.abstract import ToolsetTool
from pydantic_ai_harness.guardrails._capability import input_guardrails_allow

from ._parts import RUN_CODE_TOOL_NAME
from ._streaming import (
    CANCEL_TIMEOUT_SECONDS,
    MAX_SCAN_CHARS,
    MAX_SCAN_WORK_CHARS,
    closed_statements,
    decode_partial_args,
)
from ._toolset import CodeModeToolset, RunCodeExecution

PUMP_KIND = 'code_mode_eager'
"""The in-flight kind of a streamed call's pump."""


@dataclass(kw_only=True)
class StreamedCodeCall:
    """State for one `run_code` call while its arguments are streaming."""

    tool_call_id: str
    execution: RunCodeExecution
    args_text: str = ''
    args_dict: dict[str, Any] | None = None
    halted: bool = False
    scan_work_chars: int = 0
    fed_line_count: int = 0
    fed_prefix: str = ''
    queue: deque[str] = field(default_factory=deque[str])
    pump: InFlightWork[None] | None = None
    pumps_started: int = 0
    pump_running: bool = False
    error: BaseException | None = None


@dataclass
class EagerCoordinator(Generic[AgentDepsT]):
    """Follow streamed `run_code` calls for one agent run and inject closed statements into the REPL.

    The stream side only speculates: it feeds statements that can no longer change and stops
    when unsure. Dispatch in `EagerCodeModeToolset.call_tool` decides whether the fed prefix
    still matches the final call, handles `restart`, and returns the single combined result.
    """

    calls: dict[str, StreamedCodeCall] = field(default_factory=dict[str, StreamedCodeCall], init=False)
    call_ids_by_part_index: dict[int, str] = field(default_factory=dict[int, str], init=False)
    abandoned: set[asyncio.Task[None]] = field(default_factory=set[asyncio.Task[None]], init=False)
    """Pump tasks that outlived their cancel budget, held so they aren't garbage-collected while still running."""
    feed_lock: anyio.Lock = field(default_factory=lambda: anyio.Lock(fast_acquire=True), init=False)
    run_step: int | None = field(default=None, init=False)
    first_tool_part_index: int | None = field(default=None, init=False)

    async def observe(
        self,
        event: AgentStreamEvent,
        ctx: RunContext[AgentDepsT],
        executor: EagerCodeModeToolset[AgentDepsT],
    ) -> None:
        """Consume one stream event and schedule newly completed statements."""
        if self.run_step != ctx.run_step:
            # Argument validation can reject a call before `call_tool` consumes its stream state.
            # Retire that orphan before it can disable eager execution on the retry step.
            stale_calls = list(self.calls.values())
            self.calls.clear()
            self.call_ids_by_part_index.clear()
            self.first_tool_part_index = None
            for call in stale_calls:
                await self.discard(call)
            self.run_step = ctx.run_step

        match event:
            case PartStartEvent(part=ToolCallPart() as part):
                if self.first_tool_part_index is None:
                    self.first_tool_part_index = event.index
                if part.tool_name != RUN_CODE_TOOL_NAME:
                    return
                call = self.calls.get(part.tool_call_id)
                if call is None:
                    call = StreamedCodeCall(
                        tool_call_id=part.tool_call_id,
                        execution=RunCodeExecution(parent_tool_call_id=part.tool_call_id),
                        # Eager work may start only for the response's first tool call. Anything
                        # earlier must reach normal dispatch before this sequential tool can run.
                        halted=event.index != self.first_tool_part_index,
                    )
                    self.calls[part.tool_call_id] = call
                    self.call_ids_by_part_index[event.index] = part.tool_call_id
                if await self.receive_args(call, part.args, replace_dict=True):
                    await self.scan(call, ctx, executor)

            case PartDeltaEvent(delta=ToolCallPartDelta() as delta):
                call = self.find_call(event.index, delta.tool_call_id)
                if call is not None and await self.receive_args(call, delta.args_delta, replace_dict=False):
                    await self.scan(call, ctx, executor)

            case _:
                return

    async def receive_args(
        self,
        call: StreamedCodeCall,
        args: str | dict[str, Any] | None,
        *,
        replace_dict: bool,
    ) -> bool:
        """Retain arguments while eager scanning is active; report whether a scan is worthwhile.

        Once scanning halts, dict updates can still invalidate work that has already started.
        """
        if call.halted:
            if isinstance(args, dict) and self._invalidates_fed_prefix(call, args, replace_dict=replace_dict):
                await self.discard(call)
            return False
        if isinstance(args, str):
            return self._receive_args_text(call, args)
        if isinstance(args, dict):
            return await self._receive_args_dict(call, args, replace_dict=replace_dict)
        return False

    @staticmethod
    def _invalidates_fed_prefix(call: StreamedCodeCall, args: Mapping[str, object], *, replace_dict: bool) -> bool:
        """Whether a dict update to a halted call invalidates statements already fed or queued."""
        code = args.get('code')
        invalid_prefix = 'code' in args and (
            not isinstance(code, str) or code != call.fed_prefix and not code.startswith(f'{call.fed_prefix}\n')
        )
        return bool(
            args.get('restart') or call.fed_prefix and (invalid_prefix or replace_dict and not isinstance(code, str))
        )

    def _receive_args_text(self, call: StreamedCodeCall, args: str) -> bool:
        if len(args) > MAX_SCAN_CHARS - len(call.args_text):
            call.halted = True
            self.drop_queued(call)
            return False
        previous_char = call.args_text[-1:]
        call.args_text += args
        # A statement can only close on a newline, so deltas without one need no decoding. The
        # previous character joins the check because a provider can split the `\n` escape.
        return '\\n' in previous_char + args

    async def _receive_args_dict(
        self, call: StreamedCodeCall, args: Mapping[str, object], *, replace_dict: bool
    ) -> bool:
        code = args.get('code')
        if args.get('restart'):
            call.halted = True
            await self.discard(call)
            return False
        if isinstance(code, str) and len(code) > MAX_SCAN_CHARS:
            # A dict replacement is the complete code, so unlike the string and cumulative
            # limits (which fire mid-stream, before the final code is known) we can check
            # whether the already-run prefix still holds. When it does, the queued-but-
            # unrun statements are still a valid continuation, so they are kept; a diverged
            # prefix discards them.
            call.halted = True
            if call.fed_prefix and code != call.fed_prefix and not code.startswith(f'{call.fed_prefix}\n'):
                await self.discard(call)
            return False
        if replace_dict and call.fed_prefix and not isinstance(code, str):
            call.halted = True
            await self.discard(call)
            return False
        relevant: dict[str, object] = {}
        if isinstance(code, str):
            relevant['code'] = code
        call.args_dict = relevant if replace_dict else {**(call.args_dict or {}), **relevant}
        return True

    @staticmethod
    def drop_queued(call: StreamedCodeCall) -> None:
        """Return queued statements to the tail that normal dispatch will execute."""
        if not call.queue:
            return
        queued_lines = sum(source.count('\n') + 1 for source in call.queue)
        call.fed_line_count -= queued_lines
        call.fed_prefix = '\n'.join(call.fed_prefix.split('\n')[: call.fed_line_count])
        call.queue.clear()

    def find_call(self, part_index: int, tool_call_id: str | None) -> StreamedCodeCall | None:
        """Route a delta by part index, following a call ID the provider rewrites mid-stream."""
        indexed_call_id = self.call_ids_by_part_index.get(part_index)
        if indexed_call_id is None:
            return None
        call = self.calls[indexed_call_id]
        if tool_call_id is not None and tool_call_id != indexed_call_id:
            del self.calls[indexed_call_id]
            self.calls[tool_call_id] = call
            self.call_ids_by_part_index[part_index] = tool_call_id
            call.tool_call_id = tool_call_id
        return call

    async def scan(
        self,
        call: StreamedCodeCall,
        ctx: RunContext[AgentDepsT],
        executor: EagerCodeModeToolset[AgentDepsT],
    ) -> None:
        """Queue top-level statements that have become stable in the stream."""
        args: Mapping[str, object] | None = call.args_dict
        if args is None:
            args = self._decode_args_text(call)
            if args is None:
                return
        if args.get('restart'):
            call.halted = True
            await self.discard(call)
            return
        code = args.get('code')
        if not isinstance(code, str):
            return
        if call.args_dict is not None:
            if len(code) > MAX_SCAN_WORK_CHARS - call.scan_work_chars:
                call.halted = True
                self.drop_queued(call)
                return
            call.scan_work_chars += len(code)

        lines = code.split('\n')
        if call.fed_line_count and '\n'.join(lines[: call.fed_line_count]) != call.fed_prefix:
            call.halted = True
            await self.discard(call)
            return

        # Fed statements are closed top-level statements, so the unfed suffix parses on its own.
        # Parsing only that suffix keeps each scan proportional to what is still open.
        unfed = '\n'.join(lines[call.fed_line_count :])

        scan_start = call.fed_line_count
        for statement in closed_statements(unfed):
            end = scan_start + (statement.end_lineno or statement.lineno)
            call.queue.append('\n'.join(lines[call.fed_line_count : end]))
            call.fed_line_count = end
        call.fed_prefix = '\n'.join(lines[: call.fed_line_count])

        if call.queue and not call.pump_running:
            # A finished pump's registry entry is removed by a callback that can still be pending here, so a
            # later pump of the same call gets a suffixed ID rather than colliding with it.
            suffix = f'#{call.pumps_started}' if call.pumps_started else ''
            call.pumps_started += 1
            call.pump_running = True
            call.pump = ctx.in_flight.start(
                lambda: self.run_bounded_pump(call, ctx, executor),
                kind=PUMP_KIND,
                name='Code Mode eager execution',
                id=f'{call.tool_call_id}{suffix}',
                on_end='cancel',
            )

    def _decode_args_text(self, call: StreamedCodeCall) -> Mapping[str, object] | None:
        """Decode the streamed argument text, or `None` while it does not decode or once the scan budget is spent."""
        if len(call.args_text) > MAX_SCAN_WORK_CHARS - call.scan_work_chars:
            call.halted = True
            self.drop_queued(call)
            return None
        call.scan_work_chars += len(call.args_text)
        return decode_partial_args(call.args_text)

    async def run_pump(
        self,
        call: StreamedCodeCall,
        ctx: RunContext[AgentDepsT],
        executor: EagerCodeModeToolset[AgentDepsT],
    ) -> None:
        """Feed a streamed call's queued statements in program order.

        Nothing is fed before a parallel `InputGuardrail` has allowed the prompt: a statement can write
        to a mount or call `os_access` without going through a tool. Without the verdict the queued
        statements go back to the tail, which normal dispatch runs only after the guard allowed it.
        """
        try:
            if not await input_guardrails_allow(ctx):
                call.halted = True
                self.drop_queued(call)
                return
            while call.queue and call.error is None:
                source = call.queue.popleft()
                feed_ctx = replace(ctx, tool_call_id=call.tool_call_id, tool_name=RUN_CODE_TOOL_NAME)
                try:
                    async with self.feed_lock:
                        await executor.feed_fragment(call, source, feed_ctx)
                except Exception as error:
                    call.error = error
                    call.queue.clear()
        finally:
            # Cleared synchronously as the pump ends, since the registry handle settles a loop iteration later and
            # a statement queued in between must start a new pump.
            call.pump_running = False

    async def run_bounded_pump(
        self,
        call: StreamedCodeCall,
        ctx: RunContext[AgentDepsT],
        executor: EagerCodeModeToolset[AgentDepsT],
    ) -> None:
        """Run the pump so that cancelling it waits for it to stop only within `CANCEL_TIMEOUT_SECONDS`.

        The registry waits for cancelled work without a deadline, and a nested tool that swallows the
        cancellation would then hang run teardown. The pump therefore runs as an inner task that is
        abandoned once the budget is spent, and kept in `abandoned` until it finishes.
        """
        pump = asyncio.create_task(self.run_pump(call, ctx, executor))
        try:
            # Not `await pump`: that would forward our cancellation and then wait for it without a deadline.
            await asyncio.wait({pump})
        except asyncio.CancelledError:
            # Anything holding the run's registry can cancel the pump, not just `discard`. The statement it was
            # running and those queued behind it are lost, so no later pump may continue past them: `drain`
            # reports the cancelled pump and dispatch restarts the session.
            call.halted = True
            pump.cancel()
            stopped, _ = await asyncio.wait({pump}, timeout=CANCEL_TIMEOUT_SECONDS)
            if not stopped:
                self.abandoned.add(pump)
                pump.add_done_callback(self.abandoned.discard)
            raise
        # Re-raise what the pump ended with, so the work settles as failed rather than succeeded.
        pump.result()

    @staticmethod
    async def drain(call: StreamedCodeCall) -> bool:
        """Wait for the call's pump to settle; report whether it ran every statement it was handed."""
        if call.pump is None:
            return True
        await call.pump.wait()
        return call.pump.state == 'succeeded'

    async def discard(self, call: StreamedCodeCall) -> None:
        call.queue.clear()
        if call.pump is not None:
            call.pump.cancel()
            await call.pump.wait()

    def close(self) -> bool:
        """Forget the run's streamed calls; report whether every pump stopped.

        The registry has already cancelled the pumps by the time the run's toolset exits, and an
        abandoned pump that has since finished no longer counts.
        """
        self.calls.clear()
        self.call_ids_by_part_index.clear()
        self.run_step = None
        self.first_tool_part_index = None
        return not self.abandoned


@dataclass
class EagerCodeModeToolset(CodeModeToolset[AgentDepsT]):
    """Run-scoped `CodeModeToolset` specialization for streamed execution."""

    execution: EagerCoordinator[AgentDepsT] = field(default_factory=EagerCoordinator, init=False, repr=False)

    async def for_run_step(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        new_self = await super().for_run_step(ctx)
        if new_self is not self:
            assert isinstance(new_self, EagerCodeModeToolset), '`replace` preserves the class'
            # Step-specific toolset copies participate in the same run-owned stream coordination.
            new_self.execution = self.execution
        return new_self

    async def __aexit__(self, *args: Any) -> bool | None:
        try:
            if not self.execution.close() and self._repl is not None:
                # A pump that ignored cancellation may still be feeding, so there is no idle REPL to save.
                self._repl.skip_save()
        finally:
            result = await super().__aexit__(*args)
        return result

    async def observe_stream_event(self, event: AgentStreamEvent, ctx: RunContext[AgentDepsT]) -> None:
        # Speculation first: a call launches the moment its text completes, so a statement the
        # pump feeds right after can claim it.
        await super().observe_stream_event(event, ctx)
        await self.execution.observe(event, ctx, self)

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[AgentDepsT],
        tool: ToolsetTool[AgentDepsT],
    ) -> Any:
        run_code_tool = self._as_run_code_tool(tool)
        code = tool_args.get('code')
        call = self.execution.calls.pop(ctx.tool_call_id or 'pyd_ai_code_mode', None)
        if run_code_tool is None or call is None or not isinstance(code, str):
            return await super().call_tool(name, tool_args, ctx, tool)

        if tool_args.get('restart', False):
            await self.execution.discard(call)
            if call.execution.run_ending_error is not None:
                # No failure is stored alongside a run-ending error, so this records only the budget. Otherwise
                # the restarted run records its own outcome, and a discarded statement's failure is moot.
                call.execution.record_outcome(ctx)
                raise call.execution.run_ending_error
            async with self.execution.feed_lock:
                return await super().call_tool(name, tool_args, ctx, tool)

        lines = code.split('\n')
        if '\n'.join(lines[: call.fed_line_count]) != call.fed_prefix:
            await self._restart_session(
                call, ctx, 'The submitted code no longer matches the prefix eager execution already ran'
            )

        if not await self.execution.drain(call):
            await self._restart_session(
                call, ctx, 'Eager execution of the submitted code was cancelled before it finished'
            )
        try:
            if call.error is not None:
                raise call.error
            tail = '\n'.join(lines[call.fed_line_count :])
            async with self.execution.feed_lock:
                result = await self._execute_code(tail, ctx, run_code_tool, call.execution)
        finally:
            # A statement fed while the call streamed failed outside this span, so record it here.
            call.execution.record_outcome(ctx)
        return await self._complete(ctx, call.execution, result)

    async def _restart_session(self, call: StreamedCodeCall, ctx: RunContext[AgentDepsT], reason: str) -> NoReturn:
        """Throw away a partially run program's session and ask the model to send it again."""
        await self.execution.discard(call)
        run_state = self._run_state
        assert run_state is not None, '`CodeModeToolset` must be entered before calling `run_code`'
        await run_state.reset()
        # The streamed code was discarded, so a statement of it that failed early is not this call's outcome.
        call.execution.failure = None
        call.execution.record_outcome(ctx)
        if call.execution.run_ending_error is not None:
            raise call.execution.run_ending_error
        raise ModelRetry(f'{reason}, so the session was restarted. Send the snippet again.')

    async def feed_fragment(
        self,
        call: StreamedCodeCall,
        source: str,
        ctx: RunContext[AgentDepsT],
    ) -> None:
        tools = await self.get_tools(ctx)
        run_code_tool = self._as_run_code_tool(tools[RUN_CODE_TOOL_NAME])
        assert run_code_tool is not None, '`get_tools` always builds the `run_code` tool'
        await self._execute_code(source, ctx, run_code_tool, call.execution)
