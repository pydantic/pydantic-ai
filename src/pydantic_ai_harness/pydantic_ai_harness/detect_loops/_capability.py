"""Detect repeated-action loops in a run and interrupt them."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from collections import Counter
from collections.abc import AsyncIterable, Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from hashlib import sha256
from itertools import takewhile
from typing import TYPE_CHECKING, ClassVar, Literal, TypeAlias

import anyio
from opentelemetry.util.types import AttributeValue

from pydantic_ai._utils import ScopedTask
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering, CapabilityState, WrapModelRequestHandler
from pydantic_ai.exceptions import AgentRunError, ModelRetry
from pydantic_ai.messages import (
    AgentStreamEvent,
    InstructionCapabilityPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponsePart,
    ModelResponsePartDelta,
    OperatorSource,
    OperatorText,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    ToolCallPartDelta,
    ToolReturnPart,
)
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness.detect_loops._detectors import (
    LoopDetector,
    Repetition,
    RepetitionDetector,
    StreamChannel,
    StreamSample,
)
from pydantic_ai_harness.guardrails._capability import input_guardrails_allow

if TYPE_CHECKING:
    from pydantic_ai.models import ModelRequestContext

__all__ = ['DetectLoops', 'DetectedLoop', 'LoopDetectedError', 'LoopHandler', 'LoopNudgePart', 'LoopPattern']

LoopPattern: TypeAlias = Literal[
    'repeated_call',
    'repeated_result',
    'alternating_calls',
    'repeated_text',
    'repeated_thinking',
    'repeated_stream_text',
    'repeated_tool_args',
    'repeated_parallel_call',
]
"""Which kind of loop was detected.

Across the run's responses:

- `'repeated_call'`: one tool call (same tool, same arguments) made many times among the recent calls.
- `'repeated_result'`: one tool call that returned the same result each of the last several times it was made.
- `'alternating_calls'`: two different tool calls made in turn, A-B-A-B.
- `'repeated_text'`: consecutive responses without tool calls whose text is the same.

Within one response, as it streams:

- `'repeated_thinking'`: a thinking part that keeps repeating the same passage.
- `'repeated_stream_text'`: a text part that keeps repeating the same passage.
- `'repeated_tool_args'`: one tool call's arguments that keep repeating the same passage.
- `'repeated_parallel_call'`: the same tool call (same tool, same arguments) made many times in one response.
"""

_IN_RESPONSE_PATTERNS: dict[StreamChannel, LoopPattern] = {
    'thinking': 'repeated_thinking',
    'text': 'repeated_stream_text',
    'tool_args': 'repeated_tool_args',
}

_UNSAFE_NAME_CHARACTERS = re.compile(r'[^A-Za-z0-9_]')

_UNOFFERED_TOOL = "a tool this run doesn't offer"
"""How a nudge refers to a tool the run never offered, since the name is the model's own output."""

_CHANGE_APPROACH = 'Change your approach, or explain what is blocking you.'

_REJECTED = 'Your previous response was rejected because it kept repeating itself.'
"""The `ModelRetry` message a nudge for a loop within a response retries the request with."""


@dataclass(frozen=True, kw_only=True)
class DetectedLoop:
    """A loop `DetectLoops` found in the run.

    Passed to a `LoopHandler`, and carried by `LoopDetectedError` as `loop`.
    """

    pattern: LoopPattern
    """Which kind of loop it is."""

    tool_names: tuple[str, ...]
    """The tools involved: one for `'repeated_call'`, `'repeated_result'`, `'repeated_tool_args'` and
    `'repeated_parallel_call'`, two for `'alternating_calls'`, none for the others."""

    count: int
    """How many times the pattern repeated: calls for `'repeated_call'`, `'repeated_result'` and
    `'repeated_parallel_call'`, A-B cycles for `'alternating_calls'`, responses for `'repeated_text'`, and
    repeats of the passage for the other patterns within one response."""

    window: int
    """How much the detection looked at: recent tool calls for the call patterns, responses for
    `'repeated_text'`, the response's tool calls so far for `'repeated_parallel_call'`, and characters
    of the part for the other patterns within one response."""

    fingerprints: tuple[str, ...]
    """Stable hashes of what repeated.

    For the call patterns, each covers a tool name and its canonical arguments: one for `'repeated_call'`,
    `'repeated_result'` and `'repeated_parallel_call'`, two for `'alternating_calls'`. For `'repeated_text'`,
    it's the hash of the normalized text, and for the other patterns the hash of the passage that repeated.
    They don't contain argument values or text in the clear, but a short argument such as a user id can be
    recovered by hashing candidate values.
    """

    message: str
    """The explanation sent to the model as the nudge, and used as the `LoopDetectedError` message."""

    passage: str | None = None
    """The passage that repeated, for `'repeated_thinking'`, `'repeated_stream_text'` and
    `'repeated_tool_args'`; `None` for the other patterns. Unlike `fingerprints`, it's the model's own text."""


class LoopDetectedError(AgentRunError):
    """Raised by `DetectLoops(action='error')` when it detects a loop.

    Subclasses `AgentRunError`, so code that already stops on agent run errors stops on this one too.
    """

    loop: DetectedLoop
    """The loop that was detected."""

    def __init__(self, loop: DetectedLoop) -> None:
        self.loop = loop
        super().__init__(loop.message)


@dataclass(kw_only=True)
class LoopNudgePart(InstructionCapabilityPart, namespace='detect_loops', name='nudge'):
    """The nudge `DetectLoops(action='nudge')` adds to the conversation when it detects a loop.

    Its `content` is the loop's `message`, in the application's voice. Find nudges in history by this type.
    """

    pattern: LoopPattern
    """Which kind of loop it is. Never sent to the model."""

    tool_names: tuple[str, ...] = ()
    """The real names of the tools involved. The message names only the ones the run offered, spelled with only
    letters, digits and `_`. Never sent to the model."""


LoopHandler: TypeAlias = Callable[[RunContext[AgentDepsT], DetectedLoop], Awaitable[None] | None]
"""A sync or async function `DetectLoops` calls with each loop it detects.

Raise from it to stop the run, or call `ctx.enqueue(...)` to steer the model your own way.
"""


@dataclass
class _Call:
    tool_name: str
    tool_call_id: str
    fingerprint: str
    result: str | None = None
    """A hash of what the call returned, or `None` until its result arrives."""


@dataclass(frozen=True)
class _Step:
    """What one model response in the run did."""

    timestamp: datetime
    """The response's timestamp, which finds it in history even after a capability replaced its parts."""

    calls: tuple[_Call, ...]
    text: str | None
    """The normalized text of a response without tool calls, or `None`."""


@dataclass
class _Record:
    """What a run's model responses did, and how much of it reported loops used up."""

    steps: list[_Step] = field(default_factory=list[_Step])
    """What each of the run's model responses did, in order."""

    results_pending: bool = False
    """Whether the last recorded response's results are still to be read."""

    counted_steps: int = 0
    """How many of `steps` a reported loop already used up."""

    offered_tool_names: set[str] = field(default_factory=set[str])
    """Tool names offered by any model request in the run."""

    reported_in_stream: bool = False
    """Whether a loop was reported in the response being streamed, which then went on, so the response
    `after_model_request` records next isn't counted again across responses."""


@dataclass
class _Part:
    """What one thinking part, text part or tool call's arguments in a response has had so far."""

    channel: StreamChannel
    tool_name: str | None
    keep: int
    """How many of the most recent characters `text` holds."""
    text: str = ''
    total: int = 0
    unchecked: int = 0
    """How many characters arrived since the part was last checked."""


@dataclass
class _ResponseCheck:
    """The checks on one model response, fed as it streams, or all at once when it arrives whole."""

    parts: dict[int, _Part] = field(default_factory=dict[int, _Part])
    calls: Counter[str] = field(default_factory=Counter[str])
    """How many times each tool call fingerprint appears in the response so far, since it was last reported."""
    call_count: int = 0
    streamed: bool = False
    found: DetectedLoop | None = None
    """A loop found in the stream, waiting for `wrap_model_request` to act on it."""
    detected: asyncio.Event = field(default_factory=asyncio.Event)  # noqa: TID251  (not converted to anyio yet)
    resumed: asyncio.Event = field(default_factory=asyncio.Event)  # noqa: TID251  (not converted to anyio yet)
    stopped: bool = False
    """Whether `wrap_model_request` stopped the stream, so the stream should pass nothing more on."""

    async def hand_over(self, loop: DetectedLoop) -> bool:
        """Hold the stream until `wrap_model_request` has acted on `loop`, and return whether it stopped the stream."""
        self.found = loop
        self.detected.set()
        await self.resumed.wait()
        self.resumed.clear()
        return self.stopped

    def take(self) -> DetectedLoop:
        loop = self.found
        assert loop is not None
        self.found = None
        self.detected.clear()
        return loop

    def release(self, *, stopped: bool) -> None:
        self.stopped = self.stopped or stopped
        self.resumed.set()


@dataclass(kw_only=True)
class DetectLoops(AbstractCapability[AgentDepsT]):
    """Detect when an agent repeats the same actions without making progress, and interrupt it.

    Each model response's tool calls and text are recorded as it arrives, and each call's result from the
    request that follows it. Before each model request, the run so far is checked for four patterns: the
    same tool call made `repeated_call_threshold` times within the last `window` tool calls, the same
    tool call returning the same result `repeated_result_threshold` times in a row, two tool calls
    alternating for `alternating_calls_threshold` cycles, and `repeated_text_threshold` consecutive
    responses without tool calls whose text is the same. Set a threshold to `None` to turn that check off.

    Each response is also checked on its own, as it streams: its thinking, its text and each tool call's
    arguments are handed to `stream_detector` every `stream_check_every` characters, to catch a model
    repeating the same passage, and the same tool call made `repeated_parallel_call_threshold` times in the
    response is reported before any of them run. A response that isn't streamed gets the same checks when
    it arrives.

    On detection, `action` runs: `'nudge'` (the default) adds a `LoopNudgePart` to the conversation, from
    the current request on, asking the model to change its approach, and for a loop within a response
    also stops the stream and makes the request again; `'error'` raises `LoopDetectedError`; and a
    `LoopHandler` is called with the `DetectedLoop`. The calls or text that formed the loop are then not
    counted again, so the same loop has to build up again before it is reported a second time.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai_harness import DetectLoops

    agent = Agent('anthropic:claude-opus-5-5', capabilities=[DetectLoops()])
    ```

    Only the current run's responses are recorded, so a run that continues an earlier conversation
    starts with nothing counted. Compaction that later drops or rewrites messages doesn't change what
    was recorded.
    """

    telemetry_namespace = 'detect_loops'

    window: int = 10
    """How many of the most recent tool calls the call-based checks look at."""

    repeated_call_threshold: int | None = 5
    """Report a tool call (same tool, same arguments) made this many times within `window`."""

    repeated_result_threshold: int | None = 3
    """Report a tool call that returned the same result each of the last this-many times it was made
    within `window`, with no different result in between."""

    alternating_calls_threshold: int | None = 3
    """Report two different tool calls made in turn (A-B-A-B) for this many A-B cycles."""

    repeated_text_threshold: int | None = 3
    """Report this many consecutive responses without tool calls whose text is the same, ignoring case
    and whitespace."""

    stream_detector: LoopDetector[AgentDepsT] | None = field(default_factory=lambda: RepetitionDetector[AgentDepsT]())
    """How each response's thinking, text and tool call arguments are checked for a repeating passage.

    `RepetitionDetector` by default, a text heuristic. Pass `LoopJudge` to have a model confirm or find loops,
    your own `LoopDetector`, or `None` to turn these checks off.
    """

    stream_channels: Sequence[StreamChannel] = ('thinking', 'text', 'tool_args')
    """Which parts of a response `stream_detector` checks."""

    stream_check_every: int = 256
    """Check each part every this many characters, and once more when it ends."""

    repeated_parallel_call_threshold: int | None = 5
    """Report a tool call (same tool, same arguments) made this many times in one response, before any of
    them run."""

    action: Literal['nudge', 'error'] | LoopHandler[AgentDepsT] = 'nudge'
    """What to do when a loop is detected.

    - `'nudge'`: enqueue a `LoopNudgePart` telling the model which loop it is in and asking it to change
      its approach. It joins the current request and keeps the default conversation scope, so it keeps
      applying on later requests instead of being shown once. For a loop within a response, the stream
      is also stopped and the request made again through a `ModelRetry`, and the nudge is request-scoped,
      so only that request carries it.
    - `'error'`: raise `LoopDetectedError`, ending the run.
    - a `LoopHandler`: call it with the run context and the `DetectedLoop`. For a loop within a response,
      the response continues when it returns; raise `ModelRetry` from it to stop the stream and make the
      request again.
    """

    # Only hooks read and change it, in the run's own code, which a durable engine replays, so the default
    # `tool_access='refuse'` keeps it out of every durable unit's payload.
    _record: ClassVar[CapabilityState[_Record]] = CapabilityState(_Record)

    _streaming: _ResponseCheck | None = field(default=None, init=False, repr=False, compare=False)
    """The checks on the response being streamed, while one is, on the instance `for_run` creates for the run.

    Not capability state: `wrap_run_event_stream` reads and changes it, and under durable execution that hook runs in
    the model request's durable unit, which can't read capability state. It holds nothing there: a durable run's
    responses are checked whole, in workflow code.
    """

    def __post_init__(self) -> None:
        if self.window < 2:
            raise ValueError(f'`window` must be at least 2, got {self.window}.')
        thresholds = {
            'repeated_call_threshold': self.repeated_call_threshold,
            'repeated_result_threshold': self.repeated_result_threshold,
            'alternating_calls_threshold': self.alternating_calls_threshold,
            'repeated_text_threshold': self.repeated_text_threshold,
            'repeated_parallel_call_threshold': self.repeated_parallel_call_threshold,
        }
        if self.stream_check_every < 1:
            raise ValueError(f'`stream_check_every` must be at least 1, got {self.stream_check_every}.')
        if unknown := [channel for channel in self.stream_channels if channel not in _IN_RESPONSE_PATTERNS]:
            raise ValueError(f'Unknown `stream_channels` {unknown}; choose from {list(_IN_RESPONSE_PATTERNS)}.')
        for name, threshold in thresholds.items():
            if threshold is not None and threshold < 2:
                raise ValueError(f'`{name}` must be at least 2 or `None`, got {threshold}.')
        alternating_calls = self.alternating_calls_threshold
        calls_needed = {
            'repeated_call_threshold': self.repeated_call_threshold,
            'repeated_result_threshold': self.repeated_result_threshold,
            'alternating_calls_threshold': None if alternating_calls is None else alternating_calls * 2,
        }
        for name, needed in calls_needed.items():
            if needed is not None and needed > self.window:
                raise ValueError(
                    f'`{name}` needs {needed} tool calls, more than the {self.window} that `window` keeps, '
                    'so it could never fire.'
                )

    def get_ordering(self) -> CapabilityOrdering:
        """Run outermost, so the newest results are read before other capabilities, such as compaction, rewrite them."""
        return CapabilityOrdering(position='outermost')

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> DetectLoops[AgentDepsT]:
        """Return a fresh instance, so runs don't share the response being streamed.

        It also keeps a record for each registration of an instance registered more than once: what a run recorded is
        per-run capability state, kept for each `for_run` copy apart from the others.
        """
        return replace(self)

    async def after_model_request(
        self, ctx: RunContext[AgentDepsT], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        """Record the response's tool calls, or its text when it has none."""
        calls = tuple(
            _Call(tool_name=tool_name, tool_call_id=tool_call_id, fingerprint=fingerprint)
            for tool_name, tool_call_id, fingerprint in _call_keys(response)
        )
        text = None if calls else ' '.join((response.text or '').split()).lower() or None
        record = self._record(ctx)
        record.steps.append(_Step(timestamp=response.timestamp, calls=calls, text=text))
        record.results_pending = True
        if record.reported_in_stream:
            record.counted_steps = len(record.steps)
        return response

    async def before_model_request(
        self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        """Record the results of the previous response's tool calls, then act on the first loop found."""
        record = self._record(ctx)
        record.offered_tool_names.update(ctx.tools)
        if record.results_pending:
            _record_results(record.steps[-1], request_context.messages)
            record.results_pending = False
        loop = self._detect(record.steps[record.counted_steps :], record.offered_tool_names)
        if loop is not None:
            record.counted_steps = len(record.steps)
            await self._act(ctx, loop)
        return request_context

    @property
    def has_wrap_run_event_stream(self) -> bool:
        """`False`, so a run isn't made to stream for these checks: a response that isn't streamed is checked whole."""
        return False

    async def wrap_run_event_stream(
        self, ctx: RunContext[AgentDepsT], *, stream: AsyncIterable[AgentStreamEvent]
    ) -> AsyncIterable[AgentStreamEvent]:
        """Check the response being streamed as its events pass, holding an event that completes a loop until it's acted on."""
        async for event in stream:
            check = self._streaming
            if check is not None and not check.stopped:
                for loop in await self._observe(ctx, check, event):
                    if await check.hand_over(loop):
                        break
                if check.stopped:
                    # The request is being torn down, so the stream ends without this event.
                    continue
            yield event

    async def wrap_model_request(
        self, ctx: RunContext[AgentDepsT], *, request_context: ModelRequestContext, handler: WrapModelRequestHandler
    ) -> ModelResponse:
        """Act on loops within the response: as it streams, or once it has arrived whole."""
        if self.stream_detector is None and self.repeated_parallel_call_threshold is None:
            return await handler(request_context)
        check = _ResponseCheck()
        # Under durable execution the response streams inside an activity or step, and the workflow
        # only replays it, so it's checked whole here, in workflow code.
        if request_context.streaming and not ctx.durability.active:
            self._streaming = check
            try:
                response = await self._watch_stream(ctx, check, request_context, handler)
            finally:
                self._streaming = None
                self._record(ctx).reported_in_stream = False
        else:
            response = await handler(request_context)
        if not check.streamed and (loops := await self._whole_response_loops(ctx, check, response)):
            # `after_model_request` already recorded the response; it isn't counted again across responses.
            record = self._record(ctx)
            record.counted_steps = len(record.steps)
            for loop in loops:
                await self._act(ctx, loop, in_response=True)
        return response

    async def _watch_stream(
        self,
        ctx: RunContext[AgentDepsT],
        check: _ResponseCheck,
        request_context: ModelRequestContext,
        handler: WrapModelRequestHandler,
    ) -> ModelResponse:
        """Run the request while acting on each loop the stream hands over, stopping the request when an action raises."""

        async def run_request() -> ModelResponse:
            return await handler(request_context)

        # A `ScopedTask` takes the cancellation that stops it as a cancel of its own scope, so the agent's shielded
        # teardown of the model stream inside it finishes.
        request = ScopedTask(run_request())
        errors: list[Exception] = []

        async def act_on_loops(stop: anyio.CancelScope) -> None:
            while True:
                await check.detected.wait()
                # Stopping the request would cancel a parallel input guard that hasn't decided, and the retry
                # isn't screened again, so the verdict comes first. A guard that didn't allow ends the request.
                if not await input_guardrails_allow(ctx):
                    return
                try:
                    await self._act(ctx, check.take(), in_response=True)
                except Exception as error:
                    errors.append(error)
                    stop.cancel()
                    return
                self._record(ctx).reported_in_stream = True
                check.release(stopped=False)

        response: ModelResponse | None = None
        try:
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(act_on_loops, tasks.cancel_scope)
                # Raised outside the task group, which would wrap it in an `ExceptionGroup`.
                try:
                    response = await request.result()
                except Exception as error:
                    errors.append(error)
                tasks.cancel_scope.cancel()
        finally:
            # Only now that the request has stopped, and with it the agent's pull of the stream, is the stream released.
            check.release(stopped=True)
        if errors:
            raise errors[0]
        assert response is not None
        return response

    async def _observe(
        self, ctx: RunContext[AgentDepsT], check: _ResponseCheck, event: AgentStreamEvent
    ) -> list[DetectedLoop]:
        """Feed one stream event to the checks, returning the loops it completes."""
        check.streamed = True
        if isinstance(event, PartStartEvent):
            text = self._start_part(check, event.index, event.part)
            return [] if text is None else await self._feed(ctx, check, event.index, text)
        if isinstance(event, PartDeltaEvent):
            if event.index not in check.parts or (text := _delta_text(event.delta)) is None:
                return []
            return await self._feed(ctx, check, event.index, text)
        if isinstance(event, PartEndEvent):
            return await self._end_part(ctx, check, event.index, event.part)
        return []

    async def _whole_response_loops(
        self, ctx: RunContext[AgentDepsT], check: _ResponseCheck, response: ModelResponse
    ) -> list[DetectedLoop]:
        """Run the checks a stream gets over a response that arrived whole, part by part."""
        loops: list[DetectedLoop] = []
        for index, part in enumerate(response.parts):
            if (text := self._start_part(check, index, part)) is not None:
                loops += await self._feed(ctx, check, index, text)
            loops += await self._end_part(ctx, check, index, part)
        return loops

    def _start_part(self, check: _ResponseCheck, index: int, part: ModelResponsePart) -> str | None:
        """Start checking a part that `stream_detector` checks, returning the text it starts with."""
        detector = self.stream_detector
        if detector is None:
            return None
        channel: StreamChannel
        if isinstance(part, ThinkingPart):
            channel, tool_name, text = 'thinking', None, part.content
        elif isinstance(part, TextPart):
            channel, tool_name, text = 'text', None, part.content
        elif isinstance(part, ToolCallPart):
            channel, tool_name, text = 'tool_args', part.tool_name, part.args if isinstance(part.args, str) else ''
        else:
            return None
        if channel not in self.stream_channels:
            return None
        check.parts[index] = _Part(channel=channel, tool_name=tool_name, keep=detector.sample_chars)
        return text

    async def _feed(
        self, ctx: RunContext[AgentDepsT], check: _ResponseCheck, index: int, text: str
    ) -> list[DetectedLoop]:
        """Add `text` to a part, checking it each time another `stream_check_every` characters have arrived."""
        part = check.parts[index]
        loops: list[DetectedLoop] = []
        every = self.stream_check_every
        start = 0
        while start < len(text):
            piece = text[start : start + every - part.unchecked]
            start += len(piece)
            part.text = (part.text + piece)[-part.keep :]
            part.total += len(piece)
            part.unchecked += len(piece)
            if part.unchecked == every and (loop := await self._check_part(ctx, part)) is not None:
                loops.append(loop)
        return loops

    async def _end_part(
        self, ctx: RunContext[AgentDepsT], check: _ResponseCheck, index: int, part: ModelResponsePart
    ) -> list[DetectedLoop]:
        """Check the rest of a finished part, and count it if it's a tool call."""
        loops: list[DetectedLoop] = []
        if index in check.parts and isinstance(part, ToolCallPart) and part.args and not isinstance(part.args, str):
            # Arguments that came as an object are checked as JSON, the way a model writes them.
            loops += await self._feed(ctx, check, index, json.dumps(part.args))
        checked = check.parts.pop(index, None)
        if checked is not None and checked.unchecked and (loop := await self._check_part(ctx, checked)) is not None:
            loops.append(loop)
        threshold = self.repeated_parallel_call_threshold
        if threshold is None or not isinstance(part, ToolCallPart):
            return loops
        fingerprint = _call_fingerprint(part)
        check.calls[fingerprint] += 1
        check.call_count += 1
        count = check.calls[fingerprint]
        if count >= threshold:
            check.calls[fingerprint] = 0
            tool = _tool_reference(part.tool_name, self._record(ctx).offered_tool_names)
            loops.append(
                DetectedLoop(
                    pattern='repeated_parallel_call',
                    tool_names=(part.tool_name,),
                    count=count,
                    window=check.call_count,
                    fingerprints=(fingerprint,),
                    message=(
                        f'You called {tool} with the same arguments {count} times '
                        f'in one response, which is not making progress. {_CHANGE_APPROACH}'
                    ),
                )
            )
        return loops

    async def _check_part(self, ctx: RunContext[AgentDepsT], part: _Part) -> DetectedLoop | None:
        detector = self.stream_detector
        assert detector is not None
        sample = StreamSample(
            channel=part.channel,
            text=part.text,
            total_chars=part.total,
            new_chars=part.unchecked,
            tool_name=part.tool_name,
        )
        part.unchecked = 0
        repetition = await detector.detect(ctx, sample)
        if repetition is None:
            return None
        # The passages that formed the loop are not counted again.
        part.text = ''
        offered = self._record(ctx).offered_tool_names
        tool = None if part.tool_name is None else _tool_reference(part.tool_name, offered)
        return _in_part_loop(part, repetition, tool=tool, window=len(sample.text))

    def _detect(self, steps: Sequence[_Step], offered: Collection[str]) -> DetectedLoop | None:
        """The first loop across `steps`, naming only the tools in `offered`, the ones the run offered."""
        recent = [call for step in steps for call in step.calls][-self.window :]
        return (
            self._repeated_result(recent, offered)
            or self._alternating_calls(recent, offered)
            or self._repeated_call(recent, offered)
            or self._repeated_text(steps)
        )

    def _repeated_result(self, recent: Sequence[_Call], offered: Collection[str]) -> DetectedLoop | None:
        threshold = self.repeated_result_threshold
        if threshold is None:
            return None
        streaks: dict[str, tuple[str | None, int]] = {}
        for call in recent:
            previous, streak = streaks.get(call.fingerprint, (None, 0))
            same = call.result is not None and call.result == previous
            streaks[call.fingerprint] = (call.result, streak + 1 if same else 1)
        for call in reversed(recent):
            _, streak = streaks[call.fingerprint]
            if streak >= threshold:
                return DetectedLoop(
                    pattern='repeated_result',
                    tool_names=(call.tool_name,),
                    count=streak,
                    window=len(recent),
                    fingerprints=(call.fingerprint,),
                    message=(
                        f'Your last {streak} calls to {_tool_reference(call.tool_name, offered)} used the same '
                        f'arguments and returned the same result, so calling it again will not change the outcome. '
                        f'{_CHANGE_APPROACH}'
                    ),
                )
        return None

    def _alternating_calls(self, recent: Sequence[_Call], offered: Collection[str]) -> DetectedLoop | None:
        cycles = self.alternating_calls_threshold
        if cycles is None or len(recent) < cycles * 2:
            return None
        tail = recent[-cycles * 2 :]
        first, second = tail[0], tail[1]
        expected = (first.fingerprint, second.fingerprint)
        if first.fingerprint == second.fingerprint or any(
            call.fingerprint != expected[index % 2] for index, call in enumerate(tail)
        ):
            return None
        first_name, second_name = _tool_reference(first.tool_name, offered), _tool_reference(second.tool_name, offered)
        if first_name == second_name == _UNOFFERED_TOOL and first.tool_name != second.tool_name:
            calls = "alternated between the same calls to two tools this run doesn't offer"
        elif first_name == second_name:
            calls = f'alternated between two calls to {first_name} with different arguments'
        else:
            calls = f'alternated between the same calls to {first_name} and {second_name}'
        return DetectedLoop(
            pattern='alternating_calls',
            tool_names=(first.tool_name, second.tool_name),
            count=cycles,
            window=len(recent),
            fingerprints=expected,
            message=f'You have {calls} {cycles} times without making progress. {_CHANGE_APPROACH}',
        )

    def _repeated_call(self, recent: Sequence[_Call], offered: Collection[str]) -> DetectedLoop | None:
        threshold = self.repeated_call_threshold
        if threshold is None or not recent:
            return None
        fingerprint, count = Counter(call.fingerprint for call in recent).most_common(1)[0]
        if count < threshold:
            return None
        tool_name = next(call.tool_name for call in recent if call.fingerprint == fingerprint)
        return DetectedLoop(
            pattern='repeated_call',
            tool_names=(tool_name,),
            count=count,
            window=len(recent),
            fingerprints=(fingerprint,),
            message=(
                f'You have called {_tool_reference(tool_name, offered)} with the same arguments {count} times in your '
                f'last {len(recent)} tool calls, which is not making progress. {_CHANGE_APPROACH}'
            ),
        )

    def _repeated_text(self, steps: Sequence[_Step]) -> DetectedLoop | None:
        threshold = self.repeated_text_threshold
        if threshold is None or not steps or (text := steps[-1].text) is None:
            return None
        count = 0
        for step in reversed(steps):
            if step.text != text:
                break
            count += 1
        if count < threshold:
            return None
        return DetectedLoop(
            pattern='repeated_text',
            tool_names=(),
            count=count,
            window=count,
            fingerprints=(_digest(text),),
            message=(
                f'Your last {count} responses had the same text and no tool calls, so repeating it will not '
                f'change the outcome. {_CHANGE_APPROACH}'
            ),
        )

    async def _act(self, ctx: RunContext[AgentDepsT], loop: DetectedLoop, *, in_response: bool = False) -> None:
        """Act on a loop: across the run's responses before a model request, or within the response `in_response`."""
        self._trace(ctx, loop)
        action = self.action
        if not isinstance(action, str):
            # The handler is the application's code, not this capability's, so what it enqueues is the application's:
            # neither attributed to this capability nor warned about as hand-built capability speech.
            result = action(replace(ctx, _capability=None), loop)
            if inspect.isawaitable(result):
                await result
        elif action == 'error':
            raise LoopDetectedError(loop)
        else:
            nudge = LoopNudgePart(
                # The capability's own wording, naming only offered tools, reduced to letters, digits and `_`.
                content=OperatorText(loop.message),
                source=OperatorSource(),
                pattern=loop.pattern,
                tool_names=loop.tool_names,
                scope='request' if in_response else 'conversation',
            )
            ctx.enqueue(nudge)
            if not in_response:
                return
            # Rejecting the response makes the request again, and the nudge joins that request only: the response
            # that looped is gone, so the loop doesn't build up in history the way a loop across responses does.
            raise ModelRetry(_REJECTED)

    def _trace(self, ctx: RunContext[AgentDepsT], loop: DetectedLoop) -> None:
        action = self.action
        # The names come from the model's tool calls, so one the run never offered is model output: the full
        # list is content, and replaces the offered ones when content is recorded.
        offered = tuple(name for name in loop.tool_names if name in self._record(ctx).offered_tool_names)
        # Hashes of short arguments, such as a user id, can be reversed by trying candidate values.
        content: dict[str, AttributeValue] = {
            'pydantic_ai.detect_loops.tool_names': loop.tool_names,
            'pydantic_ai.detect_loops.fingerprints': loop.fingerprints,
        }
        if loop.passage is not None:
            content['pydantic_ai.detect_loops.passage'] = loop.passage
        ctx.instrumentation.record_decision(
            'loop detected',
            attributes={
                'pydantic_ai.detect_loops.pattern': loop.pattern,
                'pydantic_ai.detect_loops.action': action if isinstance(action, str) else 'handler',
                'pydantic_ai.detect_loops.count': loop.count,
                'pydantic_ai.detect_loops.window': loop.window,
                'pydantic_ai.detect_loops.tool_names': offered,
            },
            content=content,
        )


def _in_part_loop(part: _Part, repetition: Repetition, *, tool: str | None, window: int) -> DetectedLoop:
    """The loop a repeating passage in `part` forms, with `tool` how the nudge refers to the part's tool."""
    count = repetition.count
    if part.channel == 'thinking':
        what = 'Your thinking'
    elif part.channel == 'text':
        what = 'Your response'
    else:
        assert tool is not None
        what = f'The arguments of your call to {tool}'
    return DetectedLoop(
        pattern=_IN_RESPONSE_PATTERNS[part.channel],
        tool_names=() if part.tool_name is None else (part.tool_name,),
        count=count,
        window=window,
        fingerprints=(_digest(repetition.text),),
        message=(
            f'{what} repeated the same passage {count} times, which is not making progress. {_CHANGE_APPROACH}'
            if count > 1
            # A judge can report a loop without a passage that repeats exactly.
            else f'{what} kept repeating itself without making progress. {_CHANGE_APPROACH}'
        ),
        passage=repetition.text,
    )


def _delta_text(delta: ModelResponsePartDelta) -> str | None:
    if isinstance(delta, ToolCallPartDelta):
        # Arguments that arrive as an object are merged key by key, so they're checked once the call ends.
        return delta.args_delta if isinstance(delta.args_delta, str) else None
    # Only thinking parts, text parts and tool calls are checked.
    assert isinstance(delta, TextPartDelta | ThinkingPartDelta)
    return delta.content_delta


def _call_keys(response: ModelResponse) -> list[tuple[str, str, str]]:
    """The tool name, tool call id, and fingerprint of each tool call in `response`."""
    return [(part.tool_name, part.tool_call_id, _call_fingerprint(part)) for part in response.tool_calls]


def _call_fingerprint(part: ToolCallPart) -> str:
    """A hash of a tool call's name and canonical arguments."""
    return _digest(_canonical([part.tool_name, part.args_as_dict()]))


def _tool_reference(tool_name: str, offered: Collection[str]) -> str:
    """How a nudge refers to a tool: by name if the run `offered` it, otherwise generically, as it's model output."""
    if tool_name in offered:
        return f'`{_model_facing(tool_name)}`'
    return _UNOFFERED_TOOL


def _record_results(step: _Step, messages: Sequence[ModelMessage]) -> None:
    """Fill in the results of `step`'s calls from the requests that follow its response in `messages`.

    The response is the last one with the step's timestamp and tool call ids, because a capability that
    short-circuits a model request can put a response DetectLoops never recorded after it, and some models
    reuse tool call ids across responses. If none matches, the last response is used. Only the requests up
    to the next response are read.
    """
    ids = [(call.tool_name, call.tool_call_id) for call in step.calls]
    responses = [(index, message) for index, message in enumerate(messages) if isinstance(message, ModelResponse)]
    matching = (
        index
        for index, response in reversed(responses)
        if response.timestamp == step.timestamp
        and [(part.tool_name, part.tool_call_id) for part in response.tool_calls] == ids
    )
    start = next(matching, responses[-1][0] if responses else len(messages)) + 1
    digests: dict[str, list[str]] = {}
    for message in takewhile(lambda message: isinstance(message, ModelRequest), messages[start:]):
        for part in message.parts:
            if isinstance(part, ToolReturnPart):
                digests.setdefault(part.tool_call_id, []).append(_result_digest(part))
    for call in step.calls:
        # Calls that share an id within one response take their results in order.
        results = digests.get(call.tool_call_id)
        call.result = results.pop(0) if results else None


def _result_digest(part: ToolReturnPart) -> str:
    """A hash of what a tool returned: its outcome, its structured content, and the identifiers of its files."""
    files = [file.identifier for file in part.files]
    return _digest(_canonical([part.outcome, part.model_response_object(), files]))


def _canonical(value: object) -> str:
    """JSON with sorted keys, so equal structured values serialize identically."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'), default=str)


def _digest(text: str) -> str:
    return sha256(text.encode()).hexdigest()[:16]


def _model_facing(tool_name: str) -> str:
    """The tool name as it may appear in framework text: only `[A-Za-z0-9_]`."""
    return _UNSAFE_NAME_CHARACTERS.sub('_', tool_name)
