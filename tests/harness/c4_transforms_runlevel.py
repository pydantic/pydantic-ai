"""C4's run-level transformations: model fallback switches, compaction and history processors.

`test_history_transformations.py` merges `RUN_LEVEL_TRANSFORMS` into its registry, so each one runs every case and
probe through the same three checks as the cheap transforms there. Each one turns the case's native history into the
history a real run would go on with. Three rerun the case: the fallback switches, through `FallbackModel` and through
the `ModelFallback` capability, with the primary model failing from its second request, and the history processor
through a `ProcessHistory` capability. The other four apply the real
compaction strategy or provider trim to the native history, with a `RunContext` of their own. Not VCR tests: every
model here is a `FunctionModel`, and the provider trim runs offline.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import HistoryProcessor, ModelFallback, ProcessHistory
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequestPart,
    ModelResponse,
    SystemPromptPart,
    TextPart,
)
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import (
    AgentInfo,
    BuiltinToolCallsReturns,
    DeltaThinkingCalls,
    DeltaToolCalls,
    FunctionModel,
)
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.compaction import (
    CompactionReceiptPart,
    ResetCompaction,
    ResetNoticePart,
    SlidingWindowCompaction,
    SummarizingCompaction,
)
from pydantic_ai_harness.work_log import InMemoryWorkLogStore, WorkLog

from ..append_only import OneCallPerResponse, drain_events
from .test_capability_routes import RouteRun, _built  # pyright: ignore[reportPrivateUsage]
from .test_history_transformations import NativeRun, Transform, Transformation


def _context() -> RunContext[None]:
    return RunContext(deps=None, model=FunctionModel(_summarize), usage=RunUsage(), run_step=1)


def _not_standing_prompt(part: ModelRequestPart) -> bool:
    """What a compaction may drop: everything but the standing system prompt, which it keeps ahead of the rest."""
    return not isinstance(part, SystemPromptPart)


def is_receipt(part: ModelRequestPart) -> bool:
    """A compaction receipt: the application's note, in a part of its own type, about the history it replaced."""
    return isinstance(part, CompactionReceiptPart)


# --- model_fallback_switch -----------------------------------------------------------------------------------------


def _failing_primary(native: NativeRun) -> tuple[FunctionModel, FunctionModel]:
    """The case's scripted model as a backup, and a primary that answers like it but fails from its second request."""
    backup = OneCallPerResponse(native.calls.made).model
    assert backup.function is not None and backup.stream_function is not None
    scripted_stream = backup.stream_function

    def failing(step: int) -> None:
        if step >= 1:
            raise ModelHTTPError(status_code=503, model_name='primary', body='overloaded')

    # The run streams every request it makes; a capability's own unstreamed run on this model, like `BrowserUse`'s
    # browser agent, gets the scripted answer, as on the backup.
    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls | DeltaThinkingCalls | BuiltinToolCallsReturns]:
        failing(sum(isinstance(message, ModelResponse) for message in messages))
        async for chunk in scripted_stream(messages, info):
            yield chunk

    return FunctionModel(backup.function, stream_function=stream, model_name='primary'), backup


async def _model_fallback_switch(native: RouteRun, directory: Path) -> list[ModelMessage]:
    """The case rerun with a `FallbackModel` whose primary fails from its second request, so the backup finishes it."""
    assert isinstance(native, NativeRun)
    primary, backup = _failing_primary(native)
    capabilities, observer = await _built(native.calls, directory)
    agent = Agent(FallbackModel(primary, backup), deps_type=type(None), capabilities=[*capabilities, observer])
    result = await agent.run('go', event_stream_handler=drain_events)
    return result.all_messages()


# --- model_fallback_capability_switch ------------------------------------------------------------------------------


async def _model_fallback_capability_switch(native: RouteRun, directory: Path) -> list[ModelMessage]:
    """The same switch through the `ModelFallback` capability, which moves the request on in its hooks.

    It's the path users are told to take inside an agent: the agent's primary fails from its second request, and
    the capability retries the step on the backup, re-running `prepare_model_request` for it.
    """
    assert isinstance(native, NativeRun)
    primary, backup = _failing_primary(native)
    capabilities, observer = await _built(native.calls, directory)
    agent = Agent(primary, deps_type=type(None), capabilities=[*capabilities, observer, ModelFallback[None](backup)])
    result = await agent.run('go', event_stream_handler=drain_events)
    return result.all_messages()


# --- summarizing and sliding_window --------------------------------------------------------------------------------


def _summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('The user asked for some tool calls, and they ran.')])


async def _summarizing(native: RouteRun, directory: Path) -> list[ModelMessage]:
    """`SummarizingCompaction` keeping only the newest message, with a receipt for what it summarized."""
    compaction = SummarizingCompaction[None](model=FunctionModel(_summarize), keep_messages=1, receipts=True)
    return await compaction.compact(list(native.messages), _context())


async def _sliding_window(native: RouteRun, directory: Path) -> list[ModelMessage]:
    """`SlidingWindowCompaction` keeping only the newest message, with a receipt for what it dropped."""
    return await SlidingWindowCompaction[None](keep_messages=1, receipts=True).compact(
        list(native.messages), _context()
    )


async def _reset(native: RouteRun, directory: Path) -> list[ModelMessage]:
    """`ResetCompaction` keeping only the newest message, with its notice pointing at an in-memory work log."""
    reset = ResetCompaction[None](WorkLog[None](InMemoryWorkLogStore()), keep_messages=1)
    return await reset.compact(list(native.messages), _context())


def is_reset_notice(part: ModelRequestPart) -> bool:
    """The reset's notice: the application's own note about the clearing, not cleared content."""
    return isinstance(part, ResetNoticePart)


# --- compaction_part -----------------------------------------------------------------------------------------------


async def _compaction_part(native: RouteRun, directory: Path) -> list[ModelMessage]:
    """What Anthropic is sent when its compaction block comes back before the case's last request.

    The block is a `CompactionPart` in a response, so it's no request part to compare: what's checked is the request
    parts the provider trim keeps around it. The trim is called directly: a public run renders it into Anthropic's wire
    format, where the registry's checks, which compare `ModelRequestPart`s, can't read the parts it kept.
    """
    *before, last = native.messages
    block = ModelResponse(
        parts=[CompactionPart(content='Earlier turns, summarized.', provider_name='anthropic')],
        provider_name='anthropic',
    )
    model = AnthropicModel('claude-sonnet-5-5', provider=AnthropicProvider(api_key='test'))
    return model._trim_before_compaction([*before, block, last])  # pyright: ignore[reportPrivateUsage]


# --- history_processor ---------------------------------------------------------------------------------------------


def rebuilt(ctx: RunContext[None], messages: list[ModelMessage]) -> list[ModelMessage]:
    """A user's processor that returns a rebuilt copy, as a filtering one does, with nothing filtered out.

    Sync and taking the context, so the runner takes its executor path. What's checked is that the runner and
    `ProcessHistory` hand every part on as it was.
    """
    return [replace(message, parts=list(message.parts)) for message in messages]


async def run_with_processor(
    native: NativeRun, directory: Path, processor: HistoryProcessor[None]
) -> list[ModelMessage]:
    """The case rerun with a `ProcessHistory` capability, which also rewrites the history the run keeps."""
    script = OneCallPerResponse(native.calls.made)
    capabilities, observer = await _built(native.calls, directory)
    capability = ProcessHistory[None](processor)
    agent = Agent(script.model, deps_type=type(None), capabilities=[*capabilities, observer, capability])
    result = await agent.run('go', event_stream_handler=drain_events)
    return result.all_messages()


async def _history_processor(native: RouteRun, directory: Path) -> list[ModelMessage]:
    assert isinstance(native, NativeRun)
    return await run_with_processor(native, directory, rebuilt)


RUN_LEVEL_TRANSFORMS: dict[Transformation, Transform] = {
    'model_fallback_switch': Transform(
        'model_fallback_switch',
        _model_fallback_switch,
    ),
    # None of `ModelFallback`'s methods return a history, so it has no functions for the registry guard.
    'model_fallback_capability_switch': Transform(
        'model_fallback_capability_switch',
        _model_fallback_capability_switch,
    ),
    'summarizing': Transform(
        'summarizing',
        _summarizing,
        drops=_not_standing_prompt,
        # The summary, and the receipt naming what it replaced.
        creates_part=lambda part: isinstance(part, CompactionPart) or is_receipt(part),
        # The receipt is the harness's own note about the cut, not replaced content.
        notes=is_receipt,
        functions=(
            'pydantic_ai_harness.compaction._summarizing_compaction.SummarizingCompaction.compact',
            'pydantic_ai_harness.compaction._summarizing_compaction.SummarizingCompaction._insert_receipt',
        ),
    ),
    'sliding_window': Transform(
        'sliding_window',
        _sliding_window,
        drops=_not_standing_prompt,
        creates_part=is_receipt,
        notes=is_receipt,
        functions=(
            'pydantic_ai_harness.compaction._sliding_window_compaction.SlidingWindowCompaction.compact',
            'pydantic_ai_harness.compaction._sliding_window_compaction.SlidingWindowCompaction._prepend_receipt',
            'pydantic_ai_harness.compaction._sliding_window_compaction.SlidingWindowCompaction._without_receipts',
            'pydantic_ai_harness.compaction._sliding_window_compaction.SlidingWindowCompaction._dropped_messages',
        ),
    ),
    'reset': Transform(
        'reset',
        _reset,
        drops=_not_standing_prompt,
        creates_part=is_reset_notice,
        notes=is_reset_notice,
        functions=(
            'pydantic_ai_harness.compaction._reset_compaction.ResetCompaction.compact',
            'pydantic_ai_harness.compaction._reset_compaction.without_reset_parts',
            'pydantic_ai_harness.compaction._shared.prepend_first_user_message',
        ),
    ),
    'compaction_part': Transform(
        'compaction_part',
        _compaction_part,
        drops=_not_standing_prompt,
        functions=(
            'pydantic_ai.models.Model._trim_before_compaction',
            'pydantic_ai.models._trim_messages_before_compaction',
        ),
    ),
    'history_processor': Transform(
        'history_processor',
        _history_processor,
        functions=('pydantic_ai.capabilities.process_history._run_history_processor',),
    ),
}
