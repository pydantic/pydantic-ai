"""`WarnOnCacheBusts` under a journaling engine: a recovery judges the journaled responses again in its own state."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness.warn_on_cache_busts import CacheBustWarning, WarnOnCacheBusts
from tests.durable_exec.test_durable_unit_side_effects import JournalDurability


def _usage(*, read: int = 0, write: int = 0) -> RequestUsage:
    return RequestUsage(input_tokens=10, output_tokens=5, cache_read_tokens=read, cache_write_tokens=write)


async def test_recovery_after_a_tool_unit_counts_the_same_requests() -> None:
    """A recovery takes the responses and the tool calls from the journal, and its hook observes them again.

    The worker crashes on the request after the tool calls, once the run's state counted two requests and bound the
    conversation's marks. The recovered run replays both journaled responses through `after_model_request`, so its
    own state counts them and establishes the prefix again, and the collapsing third request warns as request 3
    against a prior request of the same run.
    """
    journal: dict[tuple[str, int], object] = {}
    model_calls: list[int] = []
    tool_runs: list[str] = []
    crash = True
    # One instance for both attempts, as a worker's agent would hold: the recovery must not see the first attempt's
    # count.
    monitor = WarnOnCacheBusts[None]()

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answered = sum(isinstance(message, ModelResponse) for message in messages)
        model_calls.append(answered)
        if answered == 0:
            return ModelResponse(parts=[ToolCallPart('look', {}, tool_call_id='look-1')], usage=_usage(write=8000))
        if answered == 1:
            return ModelResponse(parts=[ToolCallPart('look', {}, tool_call_id='look-2')], usage=_usage(read=8000))
        if crash:
            raise RuntimeError('worker crashed')
        return ModelResponse(parts=[TextPart('done')], usage=_usage(read=100))

    def build() -> Agent[None, str]:
        agent = Agent(
            FunctionModel(model),
            name='warn_on_cache_busts_journal',
            deps_type=type(None),
            capabilities=[monitor, JournalDurability(journal)],
        )

        @agent.tool_plain
        def look() -> str:
            tool_runs.append('look')
            return 'seen'

        return agent

    # The first attempt sees no collapse: the conversation's prefix reads back in full before the crash.
    with pytest.raises(RuntimeError, match='worker crashed'):
        await build().run('go')
    assert model_calls == [0, 1, 2]

    crash = False
    with pytest.warns(CacheBustWarning) as record:
        result = await build().run('go')

    assert result.output == 'done'
    # The recovery took both tool calls and the first two responses from the journal: only the request that crashed
    # was sent again, and the replayed responses were counted in the recovered run's own state.
    assert tool_runs == ['look', 'look']
    assert model_calls == [0, 1, 2, 2]
    [bust] = [warning.message for warning in record if isinstance(warning.message, CacheBustWarning)]
    assert (bust.established_tokens, bust.cache_read_tokens) == (8000, 100)
    assert 'Cache hit collapsed at model request 3: ' in str(bust)
    assert 'but a prior request established ~8000' in str(bust)
