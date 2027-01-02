"""A recorded OpenAI compaction that reads the prompt cache (#20701).

The request-body tests are in `test_openai_prompt_cache.py`.
"""

from __future__ import annotations as _annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import NativeCompaction

from ..conftest import RequestCapture, try_import

with try_import() as imports_successful:
    from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.providers.openai import OpenAIProvider

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='openai not installed'),
]


@pytest.mark.vcr
async def test_compaction_after_a_run_against_the_api(
    allow_model_requests: None, openai_api_key: str, request_capture: RequestCapture
):
    model = OpenAIResponsesModel(
        'gpt-6.1-sol', provider=OpenAIProvider(api_key=openai_api_key, http_client=request_capture.client)
    )
    agent = Agent(
        model,
        # Over the 1,024 input tokens the API needs before it caches a prefix.
        instructions='You are the concierge of a hotel. Answer in one short sentence.\n'
        + '\n'.join(f'Room {room} is cleaned at {room % 12 + 1} and seats {room % 3 + 2}.' for room in range(100, 300)),
        capabilities=[NativeCompaction()],
        model_settings=OpenAIResponsesModelSettings(
            thinking='low', openai_text_verbosity='low', parallel_tool_calls=False
        ),
    )

    @agent.tool_plain
    def room_rate(room: int) -> int:
        """The nightly rate of a room."""
        return 100  # pragma: no cover

    result = await agent.run('Is breakfast included?')
    compacted = await agent.compact_history(result.all_messages())

    (run,) = request_capture.bodies('/responses')
    (compaction,) = request_capture.bodies('/responses/compact')
    fields = ('tools', 'reasoning', 'text', 'parallel_tool_calls')
    assert {name: compaction.get(name) for name in fields} == {name: run[name] for name in fields}
    assert compacted.usage.cache_read_tokens == 2668
