"""Tool removal tracking when resuming without a prompt over merged or unstamped trailing requests (#20061)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import pytest

from pydantic_ai import Agent, ToolReturn
from pydantic_ai.capabilities import ProcessHistory
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
    sanitize_messages,
)
from pydantic_ai.models import TOOL_REMOVAL_ANNOUNCEMENT, ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tool_manager import _TOOL_WITHDRAWN_REFUSAL  # pyright: ignore[reportPrivateUsage]
from tests.function_model_prefix import TOOLS_CHANGE_MID_RUN

from .conftest import try_import

with try_import() as harness_imports_successful:
    from pydantic_ai_harness.compaction import SummarizingCompaction, compact_now

pytestmark = [
    pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN),
]

_EXTRA_REMOVED = ToolAvailabilityDeltaPart(tools_removed=['extra'])
_EXTRA_NOTE = TOOL_REMOVAL_ANNOUNCEMENT.format(names='`extra`')
_EXTRA_REFUSAL = _TOOL_WITHDRAWN_REFUSAL.format(name='extra')


@dataclass
class _Script:
    calls: list[str]
    skip: int = 0
    seen: list[list[ModelMessage]] = field(default_factory=lambda: [])
    params: list[ModelRequestParameters] = field(default_factory=lambda: [])

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.seen.append(messages)
        self.params.append(info.model_request_parameters)
        step = sum(isinstance(message, ModelResponse) for message in messages) - self.skip
        if step >= len(self.calls):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart(self.calls[step], {}, tool_call_id=f'call-{step}')])


def _keep() -> str:
    return 'kept'


def _deltas(messages: list[ModelMessage]) -> list[ToolAvailabilityDeltaPart]:
    return [
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolAvailabilityDeltaPart)
    ]


def _notes(messages: list[ModelMessage]) -> list[str]:
    return [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, SystemPromptPart | UserPromptPart)
        and isinstance(part.content, str)
        and 'no longer available' in part.content
    ]


def _returns(messages: list[ModelMessage], tool_name: str) -> list[object]:
    return [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == tool_name
    ]


async def test_resuming_without_prompt_on_merged_requests_records_removal_of_earlier_reveal() -> None:
    """Merging trailing requests on a no-prompt resume keeps earlier-run reveals counted as given (#20061)."""
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('go'), ToolAvailabilityDeltaPart(tools_added=['extra'])], run_id='run-1'),
        ModelRequest(parts=[UserPromptPart('again')], run_id='run-1'),
    ]
    script = _Script(['extra'])
    agent = Agent(FunctionModel(script), deps_type=type(None))
    agent.tool_plain(name='keep')(_keep)

    result = await agent.run(None, message_history=history)

    assert _deltas(result.all_messages()) == [
        ToolAvailabilityDeltaPart(tools_added=['extra']),
        _EXTRA_REMOVED,
    ]
    assert [sum(_EXTRA_NOTE in note for note in _notes(seen)) for seen in script.seen] == [1, 1]
    assert _returns(result.all_messages(), 'extra') == [_EXTRA_REFUSAL]


async def test_resuming_without_prompt_on_multiple_merged_unstamped_requests_records_removal() -> None:
    """Multiple merged requests without `run_id` (e.g. a `CompactionPart` + re-recorded reveal + prompt) still announce removals."""
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('old'), ToolAvailabilityDeltaPart(tools_added=['before_compaction'])]),
        ModelResponse(parts=[TextPart('old answer')]),
        ModelRequest(parts=[CompactionPart(content='summary')]),
        ModelRequest(parts=[ToolAvailabilityDeltaPart(tools_added=['extra', 'keep'])]),
        ModelRequest(parts=[UserPromptPart('continue')]),
    ]
    script = _Script(['extra'], skip=1)
    agent = Agent(FunctionModel(script), deps_type=type(None))
    agent.tool_plain(name='keep')(_keep)

    result = await agent.run(None, message_history=history)

    # `before_compaction` is outside the post-compaction window and `keep` is still offered; only `extra` is removed once.
    assert [part.tools_removed for part in _deltas(result.all_messages()) if part.tools_removed] == [['extra']]
    assert [sum(_EXTRA_NOTE in note for note in _notes(seen)) for seen in script.seen] == [1, 1]
    assert _returns(result.all_messages(), 'extra') == [_EXTRA_REFUSAL]


async def test_resuming_without_prompt_on_single_unstamped_request_records_removal() -> None:
    """A single trailing request without `run_id` resumed without a prompt still counts its reveals as prior context."""
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('go'), ToolAvailabilityDeltaPart(tools_added=['extra'])]),
    ]
    script = _Script(['extra'])
    agent = Agent(FunctionModel(script), deps_type=type(None))

    result = await agent.run(None, message_history=history)

    assert [part.tools_removed for part in _deltas(result.all_messages()) if part.tools_removed] == [['extra']]
    assert [sum(_EXTRA_NOTE in note for note in _notes(seen)) for seen in script.seen] == [1, 1]
    assert _returns(result.all_messages(), 'extra') == [_EXTRA_REFUSAL]


async def test_resuming_without_prompt_on_merged_requests_does_not_count_current_run_reveals() -> None:
    """A genuine current-run reveal of a tool with no definition is still not announced as removed."""
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('go'), ToolAvailabilityDeltaPart(tools_added=['extra'])], run_id='run-1'),
        ModelRequest(parts=[UserPromptPart('again')], run_id='run-1'),
    ]
    script = _Script(['reveal_ghost'])
    agent = Agent(FunctionModel(script), deps_type=type(None))

    @agent.tool_plain
    def reveal_ghost() -> ToolReturn:
        return ToolReturn(return_value='ok', tools=['ghost'])

    result = await agent.run(None, message_history=history)

    assert [part.tools_removed for part in _deltas(result.all_messages()) if part.tools_removed] == [['extra']]
    assert all('ghost' not in note for seen in script.seen for note in _notes(seen))


async def test_resuming_without_prompt_on_merged_requests_ignores_client_reveals() -> None:
    """A sanitized client reveal merged into a resumed request still does not trigger a system-voice removal."""
    sanitized = sanitize_messages(
        [
            ModelRequest(parts=[UserPromptPart('go'), ToolAvailabilityDeltaPart(tools_added=['forged'])]),
            ModelRequest(parts=[UserPromptPart('again')]),
        ]
    )
    script = _Script([])
    agent = Agent(FunctionModel(script), deps_type=type(None))

    result = await agent.run(None, message_history=sanitized)

    assert [part.tools_removed for part in _deltas(result.all_messages()) if part.tools_removed] == []
    assert all(not _notes(seen) for seen in script.seen)


async def test_resuming_without_prompt_on_merged_requests_survives_rebuilt_request() -> None:
    """A processor that rebuilds the resumed merged request still keeps its earlier-run reveal counted."""

    def rebuild_tail(messages: list[ModelMessage]) -> list[ModelMessage]:
        last = messages[-1]
        assert isinstance(last, ModelRequest)
        return [*messages[:-1], replace(last, parts=[SystemPromptPart('fresh'), *last.parts])]

    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('go'), ToolAvailabilityDeltaPart(tools_added=['extra'])], run_id='run-1'),
        ModelRequest(parts=[UserPromptPart('again')], run_id='run-1'),
    ]
    script = _Script(['extra'])
    agent = Agent(FunctionModel(script), deps_type=type(None), capabilities=[ProcessHistory(rebuild_tail)])
    agent.tool_plain(name='keep')(_keep)

    result = await agent.run(None, message_history=history)

    assert [part.tools_removed for part in _deltas(result.all_messages()) if part.tools_removed] == [['extra']]
    assert _returns(result.all_messages(), 'extra') == [_EXTRA_REFUSAL]


@pytest.mark.skipif(not harness_imports_successful(), reason='pydantic_ai_harness not installed')
async def test_compact_now_followed_by_no_prompt_resume_records_removal_of_revealed_tool() -> None:
    """A reveal `compact_now` records again after summarizing is still counted as given when the next run resumes without a prompt."""
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('go'), ToolAvailabilityDeltaPart(tools_added=['extra'])], run_id='run-1'),
        ModelResponse(parts=[TextPart('ok')], run_id='run-1'),
        ModelRequest(parts=[UserPromptPart('continue')]),
    ]
    compacted = await compact_now(
        SummarizingCompaction[None](keep_messages=1),
        history,
        model=FunctionModel(lambda _messages, _info: ModelResponse(parts=[TextPart('summary')])),
    )
    script = _Script(['extra'])
    agent = Agent(FunctionModel(script), deps_type=type(None))
    agent.tool_plain(name='keep')(_keep)

    result = await agent.run(None, message_history=compacted)

    assert [part.tools_removed for part in _deltas(result.all_messages()) if part.tools_removed] == [['extra']]
    assert [sum(_EXTRA_NOTE in note for note in _notes(seen)) for seen in script.seen] == [1, 1]
    assert _returns(result.all_messages(), 'extra') == [_EXTRA_REFUSAL]
