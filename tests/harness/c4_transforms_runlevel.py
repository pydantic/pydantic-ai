"""C4's run-level transformations: model fallback switches, compaction and history processors.

`test_history_transformations.py` merges `RUN_LEVEL_TRANSFORMS` into its registry, so each one runs every case and
probe through the same three checks as the cheap transforms there. Each one turns the case's native history into the
history a real run would go on with. Three rerun the case: the fallback switches, through `FallbackModel` and through
the `ModelFallback` capability, with the primary model failing from its second request, and the history processor
through a `ProcessHistory` capability. The other four apply the real
compaction strategy, through `Agent.compact_history`, or provider trim to the native history. Not VCR tests: every
model here is a `FunctionModel`, and the provider trim runs offline.
"""

from __future__ import annotations

import warnings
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
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai_harness.compaction import (
    CompactionReceiptPart,
    ResetCompaction,
    ResetNotice,
    ResetNoticePart,
    SlidingWindowCompaction,
    SummarizingCompaction,
    default_reset_notice,
)
from pydantic_ai_harness.work_log import InMemoryWorkLogStore, WorkLog

from ..append_only import OneCallPerResponse, drain_events
from .capability_runs import RouteRun, build_lowered
from .compaction._compact import compacted
from .test_history_transformations import NativeRun, Transform, Transformation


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
    capabilities, observer = await build_lowered(native.calls, directory)
    agent = Agent(FallbackModel(primary, backup), deps_type=type(None), capabilities=[*capabilities, observer])
    with warnings.catch_warnings():
        # `Coder` warns that it can't give each model of a `FallbackModel` its own instructions, as intended.
        warnings.filterwarnings('ignore', "`Coder` can't read model-specific instructions from `FallbackModel`")
        result = await agent.run('go', event_stream_handler=drain_events)
    return result.all_messages()


# --- model_fallback_capability_switch ------------------------------------------------------------------------------


async def _model_fallback_capability_switch(native: RouteRun, directory: Path) -> list[ModelMessage]:
    """The same switch through the `ModelFallback` capability, which moves the request on in its hooks.

    It's the path users are told to take inside an agent: the agent's primary fails from its second request, and
    the capability retries the step on the backup, re-running `prepare_model_request` for it.
    """
    assert isinstance(native, NativeRun)
    primary, scripted = _failing_primary(native)
    # Named as the `ModelFallback` case's own fallback, which that case leaves available on the first request while
    # every other model is unavailable, so the switch has a backup to move to in that case too.
    assert scripted.function is not None and scripted.stream_function is not None
    backup = FunctionModel(scripted.function, stream_function=scripted.stream_function, model_name=_CASE_FALLBACK)
    capabilities, observer = await build_lowered(native.calls, directory)
    agent = Agent(primary, deps_type=type(None), capabilities=[*capabilities, observer, ModelFallback[None](backup)])
    result = await agent.run('go', event_stream_handler=drain_events)
    return result.all_messages()


_CASE_FALLBACK = 'conformance:fallback'
"""The model the `ModelFallback` conformance case falls back to."""


# --- summarizing and sliding_window --------------------------------------------------------------------------------


def _summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('The user asked for some tool calls, and they ran.')])


async def _summarizing(native: RouteRun, directory: Path) -> list[ModelMessage]:
    """`SummarizingCompaction` keeping only the newest message, with a receipt for what it summarized."""
    compaction = SummarizingCompaction[None](model=FunctionModel(_summarize), keep_messages=1, receipts=True)
    output = await compacted(compaction, list(native.messages), model=FunctionModel(_summarize))
    assert output != native.messages, 'the strategy declined to compact'
    return output


async def _sliding_window(native: RouteRun, directory: Path) -> list[ModelMessage]:
    """`SlidingWindowCompaction` keeping only the newest message, with a receipt for what it dropped.

    Compacted by an agent with the probe's own capabilities, so its run doesn't record the probe's tool as withdrawn.
    """
    assert isinstance(native, NativeRun)
    capabilities, _ = await build_lowered(native.calls, directory)
    agent = Agent(
        TestModel(),
        deps_type=type(None),
        capabilities=[*capabilities, SlidingWindowCompaction[None](keep_messages=1, receipts=True)],
    )
    result = await agent.compact_history(list(native.messages))
    output = result.all_messages() if result.compactions else list(native.messages)
    assert output != native.messages, 'the strategy declined to compact'
    return output


async def _reset(native: RouteRun, directory: Path) -> list[ModelMessage]:
    """`ResetCompaction` keeping only the newest message, with its notice pointing at an in-memory work log."""
    work_log = WorkLog[None](InMemoryWorkLogStore())
    agent = Agent(
        FunctionModel(_summarize),
        deps_type=type(None),
        capabilities=[work_log, ResetCompaction[None](work_log, keep_messages=1, notice=_recorded_notice)],
    )
    result = await agent.compact_history(list(native.messages), reason='manual')
    assert result.compactions
    return result.all_messages()


def is_reset_notice(part: ModelRequestPart) -> bool:
    """The reset's notice: the application's own note about the clearing, not cleared content."""
    return isinstance(part, ResetNoticePart)


_RESET_WORDING: set[str] = set()
"""Every notice `default_reset_notice` wrote for `_reset`: the reset's own wording, filled in from facts alone."""


def _recorded_notice(facts: ResetNotice) -> str:
    _RESET_WORDING.add(notice := default_reset_notice(facts))
    return notice


def reset_notice_carried_text(part: ModelRequestPart) -> str:
    """A reset notice's text without the default wording, which may share a phrase like "in this conversation" with a
    capability's instructions but carries none of the history."""
    assert isinstance(part, ResetNoticePart)
    text = str(part.content)
    # Longest first: a wording that ends before the "kept" sentence is a prefix of one that has it.
    for wording in sorted(_RESET_WORDING, key=len, reverse=True):
        text = text.replace(wording, '\n')
    return text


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
    capabilities, observer = await build_lowered(native.calls, directory)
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
        functions=('pydantic_ai_harness.compaction._summarizing_compaction.SummarizingCompaction._insert_receipt',),
    ),
    'sliding_window': Transform(
        'sliding_window',
        _sliding_window,
        drops=_not_standing_prompt,
        # The note standing in for what it dropped, the receipt with `receipts=True`, at no authority.
        creates_part=lambda part: isinstance(part, CompactionPart),
        functions=('pydantic_ai_harness.compaction._sliding_window_compaction._user_content',),
    ),
    'reset': Transform(
        'reset',
        _reset,
        drops=_not_standing_prompt,
        # The note saying how much was cleared, at no authority, and the notice pointing at the work log.
        creates_part=lambda part: isinstance(part, CompactionPart) or is_reset_notice(part),
        notes=is_reset_notice,
        carried_text=reset_notice_carried_text,
        functions=(
            'pydantic_ai_harness.compaction._reset_compaction.without_reset_parts',
            'pydantic_ai_harness.compaction._reset_compaction._first_user_content',
        ),
    ),
    'compaction_part': Transform(
        'compaction_part',
        _compaction_part,
        drops=_not_standing_prompt,
        # It adds the provider's compaction block on purpose, and the trim keeps what follows it.
        compacts=True,
        functions=(
            'pydantic_ai.models.Model._trim_before_compaction',
            'pydantic_ai.models._trim_messages_before_compaction',
        ),
    ),
    'history_processor': Transform(
        'history_processor',
        _history_processor,
        functions=(
            'pydantic_ai.capabilities.abstract._process_history_held',
            'pydantic_ai.capabilities.process_history._run_history_processor',
            'pydantic_ai.capabilities.process_history.ProcessHistory.process_history',
        ),
    ),
}
