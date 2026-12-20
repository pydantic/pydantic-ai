"""Tests for out-of-the-box repair that makes a message history provider-valid.

An interrupted, hand-built, or context-evicted history can have broken tool-call/tool-result
pairing that strict providers reject. Before each model request, `_clean_message_history` runs an
ordered pipeline that ADDs synthesized results for dangling tool calls and REMOVEs fundamentally
unsendable parts (orphaned results), then merges consecutive messages — so
interrupted and hand-built histories can be reused directly. Native/builtin parts are left
untouched. Synthesized returns carry the `pydantic_ai_synthesized_tool_return` metadata marker so
repairs are inspectable in the history.

These tests capture the exact message list the model receives via `FunctionModel` instead of VCR:
the repair happens in the pre-request history cleaning, and cassette matchers aren't reliably
sensitive to request bodies, so a VCR test could pass green without pinning the repaired shape.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from datetime import UTC, datetime

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, ApprovalRequired, CallDeferred, RunContext, ToolOutput, capture_run_messages
from pydantic_ai.capabilities import AbstractCapability, ProcessHistory, ValidatedToolArgs
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    SYNTHESIZED_TOOL_RETURN_METADATA_KEY,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    RetryInfo,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
    _clean_message_history,  # pyright: ignore[reportPrivateUsage]
    repair_messages,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, ToolDefinition
from pydantic_ai.usage import RequestUsage

from .conftest import IsDatetime, IsSameStr, IsStr, iter_message_parts, legacy_retry_prompt_part

TS = datetime(2024, 1, 1, tzinfo=UTC)

PAUSE_RECORD = {'__pydantic_ai__': {'deferred_pause': True}}
"""The metadata a run puts on the requests it writes when it pauses for deferred tool calls."""


def capture_agent() -> tuple[Agent, list[list[ModelMessage]]]:
    """An agent whose model records the exact message history it receives and replies with text."""
    received: list[list[ModelMessage]] = []

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        received.append(messages)
        return ModelResponse(parts=[TextPart('All done.')])

    return Agent(FunctionModel(model_function)), received


async def test_repair_messages_repairs_last_response_by_default():
    """The public helper accepts any sequence, returns a list, and repairs the live frontier by default."""
    history: tuple[ModelMessage, ...] = (
        ModelResponse(
            parts=[ToolCallPart('get_weather', {'city': 'Mexico City'}, tool_call_id='call_1')], timestamp=TS
        ),
    )

    repaired = repair_messages(history)
    unrepaired = repair_messages(history, repair_last_response=False)

    assert isinstance(repaired, list)
    assert len(repaired) == 2
    request = repaired[-1]
    assert isinstance(request, ModelRequest)
    assert request.parts == snapshot(
        [
            ToolReturnPart(
                tool_name='get_weather',
                content='The tool call was interrupted before a result was produced.',
                tool_call_id='call_1',
                metadata={'pydantic_ai_synthesized_tool_return': True},
                timestamp=TS,
                outcome='interrupted',
            )
        ]
    )
    assert unrepaired == list(history)


async def test_repair_messages_allows_new_user_prompt():
    """Repairing the final response closes calls that would otherwise block a new user prompt."""
    history: tuple[ModelMessage, ...] = (
        ModelResponse(
            parts=[ToolCallPart('get_weather', {'city': 'Mexico City'}, tool_call_id='call_1')], timestamp=TS
        ),
    )
    agent, received = capture_agent()

    with pytest.raises(
        UserError,
        match='Cannot provide a new user prompt when the message history contains unprocessed tool calls',
    ):
        await agent.run('Never mind.', message_history=history)

    result = await agent.run('Never mind.', message_history=repair_messages(history))

    assert result.output == 'All done.'
    assert isinstance(received[0][-1], ModelRequest)
    assert isinstance(received[0][-1].parts[-1], UserPromptPart)


async def test_repair_messages_is_idempotent():
    """Repairing an already-repaired history is a no-op."""
    history: tuple[ModelMessage, ...] = (
        ModelResponse(
            parts=[ToolCallPart('get_weather', {'city': 'Mexico City'}, tool_call_id='call_1')], timestamp=TS
        ),
    )

    repaired = repair_messages(history)

    assert repair_messages(repaired) == repaired


async def test_dangling_tool_call_gets_synthesized_return():
    """A dangling tool call mid-history gets a synthesized return in the following request."""
    agent, received = capture_agent()

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('What is the weather?', timestamp=TS)], timestamp=TS),
        ModelResponse(
            parts=[ToolCallPart('get_weather', {'city': 'Mexico City'}, tool_call_id='call_1')], timestamp=TS
        ),
        ModelRequest(parts=[UserPromptPart('Never mind, tell me a joke.', timestamp=TS)], timestamp=TS),
        ModelResponse(parts=[TextPart('Here is a joke.')], timestamp=TS),
    ]

    result = await agent.run('Explain?', message_history=message_history)

    assert received[0] == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='What is the weather?', timestamp=TS)], timestamp=TS),
            ModelResponse(
                parts=[ToolCallPart(tool_name='get_weather', args={'city': 'Mexico City'}, tool_call_id='call_1')],
                timestamp=TS,
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_weather',
                        content='The tool call was interrupted before a result was produced.',
                        tool_call_id='call_1',
                        metadata={'pydantic_ai_synthesized_tool_return': True},
                        timestamp=TS,
                        outcome='interrupted',
                    ),
                    UserPromptPart(content='Never mind, tell me a joke.', timestamp=TS),
                ],
                timestamp=TS,
            ),
            ModelResponse(parts=[TextPart(content='Here is a joke.')], timestamp=TS),
            ModelRequest(
                parts=[UserPromptPart(content='Explain?', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    # The synthesized return is persisted in the run's message history, not just sent to the model.
    synthesized = [
        part
        for part in iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart)
        if part.metadata == {SYNTHESIZED_TOOL_RETURN_METADATA_KEY: True}
    ]
    assert len(synthesized) == 1


async def test_partially_answered_parallel_tool_calls():
    """When a run is interrupted during tool execution, the still-unanswered calls are closed out.

    The synthesized returns are inserted after the tool returns that did complete.
    """
    agent, received = capture_agent()

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Calculate.', timestamp=TS)], timestamp=TS),
        ModelResponse(
            parts=[
                ToolCallPart('get_volume', '{"size": 6}', tool_call_id='call_volume'),
                ToolCallPart('get_mass', '{"size": 6}', tool_call_id='call_mass'),
                ToolCallPart('get_density', tool_call_id='call_density'),
            ],
            timestamp=TS,
        ),
        ModelRequest(
            parts=[ToolReturnPart('get_volume', 216, tool_call_id='call_volume', timestamp=TS)],
            timestamp=TS,
            state='interrupted',
        ),
    ]

    await agent.run(message_history=message_history)

    assert received[0] == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='Calculate.', timestamp=TS)], timestamp=TS),
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name='get_volume', args='{"size": 6}', tool_call_id='call_volume'),
                    ToolCallPart(tool_name='get_mass', args='{"size": 6}', tool_call_id='call_mass'),
                    ToolCallPart(tool_name='get_density', tool_call_id='call_density'),
                ],
                timestamp=TS,
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name='get_volume', content=216, tool_call_id='call_volume', timestamp=TS),
                    ToolReturnPart(
                        tool_name='get_mass',
                        content='The tool call was interrupted before a result was produced.',
                        tool_call_id='call_mass',
                        metadata={'pydantic_ai_synthesized_tool_return': True},
                        timestamp=TS,
                        outcome='interrupted',
                    ),
                    ToolReturnPart(
                        tool_name='get_density',
                        content='The tool call was interrupted before a result was produced.',
                        tool_call_id='call_density',
                        metadata={'pydantic_ai_synthesized_tool_return': True},
                        timestamp=TS,
                        outcome='interrupted',
                    ),
                    UserPromptPart(
                        content='<system>The following tool(s) are no longer available: `get_volume`</system>',
                        timestamp=IsDatetime(),
                    ),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_empty_interrupted_request_closes_out_every_call():
    """An interrupted request with no parts still closes out the response's calls.

    A run cancelled before any of its tools produced a result records the interrupted request
    empty, so the marker is all that says the calls were abandoned. Every unanswered call is
    closed out, not just one — providers reject a request whose tool calls aren't all answered.
    """
    agent, received = capture_agent()

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Calculate.', timestamp=TS)], timestamp=TS),
        ModelResponse(
            parts=[
                ToolCallPart('get_volume', '{"size": 6}', tool_call_id='call_volume'),
                ToolCallPart('get_mass', '{"size": 6}', tool_call_id='call_mass'),
            ],
            timestamp=TS,
        ),
        ModelRequest(parts=[], timestamp=TS, state='interrupted'),
    ]

    await agent.run('Never mind.', message_history=message_history)

    assert received[0][-1] == snapshot(
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name='get_volume',
                    content='The tool call was interrupted before a result was produced.',
                    tool_call_id='call_volume',
                    metadata={'pydantic_ai_synthesized_tool_return': True},
                    timestamp=TS,
                    outcome='interrupted',
                ),
                ToolReturnPart(
                    tool_name='get_mass',
                    content='The tool call was interrupted before a result was produced.',
                    tool_call_id='call_mass',
                    metadata={'pydantic_ai_synthesized_tool_return': True},
                    timestamp=TS,
                    outcome='interrupted',
                ),
                UserPromptPart(content='Never mind.', timestamp=IsDatetime()),
            ],
            timestamp=IsDatetime(),
        )
    )


async def test_incomplete_tool_call_args_synthesized():
    """A dangling tool call whose args were cut off mid-stream is kept and synthesized a return.

    The call is replayed verbatim — serializers degrade malformed args gracefully, and removing it
    would disturb the response's shape (e.g. leave a thinking-only response) — and is closed out
    like its sibling dangling call whose args did stream completely.
    """
    agent, received = capture_agent()

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('What is the weather?', timestamp=TS)], timestamp=TS),
        ModelResponse(
            parts=[
                TextPart('Let me look that up.'),
                ToolCallPart('get_time', '{"tz": "UTC"}', tool_call_id='call_1'),
                ToolCallPart('get_weather', '{"city": "Mex', tool_call_id='call_2'),
            ],
            timestamp=TS,
        ),
        ModelRequest(parts=[UserPromptPart('Never mind.', timestamp=TS)], timestamp=TS),
        ModelResponse(parts=[TextPart('OK.')], timestamp=TS),
    ]

    await agent.run('Thanks.', message_history=message_history)

    assert received[0] == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='What is the weather?', timestamp=TS)], timestamp=TS),
            ModelResponse(
                parts=[
                    TextPart(content='Let me look that up.'),
                    ToolCallPart(tool_name='get_time', args='{"tz": "UTC"}', tool_call_id='call_1'),
                    ToolCallPart(tool_name='get_weather', args='{"city": "Mex', tool_call_id='call_2'),
                ],
                timestamp=TS,
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_time',
                        content='The tool call was interrupted before a result was produced.',
                        tool_call_id='call_1',
                        metadata={'pydantic_ai_synthesized_tool_return': True},
                        timestamp=TS,
                        outcome='interrupted',
                    ),
                    ToolReturnPart(
                        tool_name='get_weather',
                        content='The tool call was interrupted before a result was produced.',
                        tool_call_id='call_2',
                        metadata={'pydantic_ai_synthesized_tool_return': True},
                        timestamp=TS,
                        outcome='interrupted',
                    ),
                    UserPromptPart(content='Never mind.', timestamp=TS),
                ],
                timestamp=TS,
            ),
            ModelResponse(parts=[TextPart(content='OK.')], timestamp=TS),
            ModelRequest(
                parts=[UserPromptPart(content='Thanks.', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_response_with_only_incomplete_tool_call_synthesized():
    """A response whose only part is an incomplete-args tool call is kept and synthesized a return."""
    agent, received = capture_agent()

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('What is the weather?', timestamp=TS)], timestamp=TS),
        ModelResponse(parts=[ToolCallPart('get_weather', '{"city": "Mex', tool_call_id='call_1')], timestamp=TS),
        ModelRequest(parts=[UserPromptPart('Are you there?', timestamp=TS)], timestamp=TS),
        ModelResponse(parts=[TextPart('Yes.')], timestamp=TS),
    ]

    await agent.run('Thanks.', message_history=message_history)

    assert received[0] == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='What is the weather?', timestamp=TS)], timestamp=TS),
            ModelResponse(
                parts=[ToolCallPart(tool_name='get_weather', args='{"city": "Mex', tool_call_id='call_1')],
                timestamp=TS,
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_weather',
                        content='The tool call was interrupted before a result was produced.',
                        tool_call_id='call_1',
                        metadata={'pydantic_ai_synthesized_tool_return': True},
                        timestamp=TS,
                        outcome='interrupted',
                    ),
                    UserPromptPart(content='Are you there?', timestamp=TS),
                ],
                timestamp=TS,
            ),
            ModelResponse(parts=[TextPart(content='Yes.')], timestamp=TS),
            ModelRequest(
                parts=[UserPromptPart(content='Thanks.', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_trailing_incomplete_tool_call_resumed_with_retry():
    """Promptless resume of a history ending on an unparsable-args call keeps the local retry flow.

    The trailing response is the live frontier: instead of dropping the call, resumption executes
    it, local args validation fails, and the model gets a retry prompt alongside its own call.
    """
    agent, received = capture_agent()

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return 'Sunny'  # pragma: no cover

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('What is the weather?', timestamp=TS)], timestamp=TS),
        ModelResponse(parts=[ToolCallPart('get_weather', '{"city": "Mex', tool_call_id='call_1')], timestamp=TS),
    ]

    result = await agent.run(message_history=message_history)
    assert result.output == 'All done.'

    # The call is preserved and answered with a retry prompt, not dropped or synthesized.
    assert received[0][1:] == snapshot(
        [
            ModelResponse(
                parts=[ToolCallPart(tool_name='get_weather', args='{"city": "Mex', tool_call_id='call_1')],
                timestamp=TS,
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        content=[
                            {
                                'type': 'json_invalid',
                                'loc': [],
                                'msg': 'Invalid JSON: EOF while parsing a string at line 1 column 13',
                                'input': '{"city": "Mex',
                            }
                        ],
                        tool_name='get_weather',
                        tool_call_id='call_1',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='validation_error', attempt=1, max_retries=1),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_deferred_run_history_not_silently_repaired():
    """A new prompt on a deferred run's history raises instead of closing out the pending call.

    A run that ends in `DeferredToolRequests` persists a response with an unanswered call followed
    by a 'complete' request with the executed returns. That call may still receive its result via
    `deferred_tool_results`. Answering the prompt would record a response after it and make that
    impossible, so the run raises before recording anything, as it does when no other call ran and
    the history ends on the response. The pause stays answerable.
    """
    received: list[list[ModelMessage]] = []

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        received.append(messages)
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('get_data', {}, tool_call_id='call_data'),
                    ToolCallPart('create_file', {'path': 'x'}, tool_call_id='call_file'),
                ]
            )
        return ModelResponse(parts=[TextPart('All done.')])

    agent = Agent(FunctionModel(model_function), output_type=[str, DeferredToolRequests])

    @agent.tool_plain
    def get_data() -> str:
        return 'data'

    @agent.tool_plain(requires_approval=True)
    def create_file(path: str) -> str:
        return 'created'

    result = await agent.run('Do it.')
    assert isinstance(result.output, DeferredToolRequests)
    message_history = result.all_messages()
    trailing_request = message_history[-1]
    assert isinstance(trailing_request, ModelRequest)
    assert trailing_request.state == 'complete'

    with pytest.raises(
        UserError, match='Cannot provide a new user prompt when the message history contains unprocessed'
    ):
        await agent.run('Never mind.', message_history=message_history)
    assert len(received) == 1

    approved = await agent.run(
        message_history=message_history, deferred_tool_results=DeferredToolResults(approvals={'call_file': True})
    )
    assert approved.output == 'All done.'
    assert len(received) == 2


async def test_resuming_a_mixed_deferred_pause_pauses_again():
    """Resuming a mixed deferred pause without results runs only the waiting calls again, so it pauses again (#7537).

    The trailing request holds the results of the calls the step already ran. Like a history that ends on the
    response, the resume goes back through the tool calls instead of sending the request to the model, and the
    waiting call asks for approval again, so no model request is made and the history is unchanged.
    """
    received: list[list[ModelMessage]] = []
    get_data_runs = 0

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        received.append(messages)
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('get_data', {}, tool_call_id='call_data'),
                    ToolCallPart('create_file', {'path': 'x'}, tool_call_id='call_file'),
                ]
            )
        return ModelResponse(parts=[TextPart('All done.')])

    agent = Agent(FunctionModel(model_function), output_type=[str, DeferredToolRequests])

    @agent.tool_plain
    def get_data() -> str:
        nonlocal get_data_runs
        get_data_runs += 1
        return 'data'

    @agent.tool_plain(requires_approval=True)
    def create_file(path: str) -> str:
        return 'created'

    result = await agent.run('Do it.')
    assert isinstance(result.output, DeferredToolRequests)
    message_history = result.all_messages()

    resumed = await agent.run(message_history=message_history)
    assert isinstance(resumed.output, DeferredToolRequests)
    assert [call.tool_call_id for call in resumed.output.approvals] == ['call_file']
    assert resumed.all_messages() == message_history
    assert len(received) == 1
    assert get_data_runs == 1

    # The pause still stands, so the call can still be answered.
    approved = await agent.run(
        message_history=resumed.all_messages(),
        deferred_tool_results=DeferredToolResults(approvals={'call_file': True}),
    )
    assert approved.output == 'All done.'
    assert get_data_runs == 1


async def test_resuming_a_mixed_deferred_pause_from_run_stream_pauses_again():
    """`run_stream()` records its pause like `run()` does, so a plain resume of its history pauses again (#7537).

    `run_stream()` writes its own request with the results of the calls it ran, so it marks that request too.
    """
    received: list[list[ModelMessage]] = []
    get_data_runs = 0

    async def stream_function(messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        received.append(messages)
        if len(messages) == 1:
            yield {0: DeltaToolCall('get_data', '{}', tool_call_id='call_data')}
            yield {1: DeltaToolCall('create_file', '{"path": "x"}', tool_call_id='call_file')}
        else:  # pragma: no cover
            yield 'All done.'

    agent = Agent(FunctionModel(stream_function=stream_function), output_type=[str, DeferredToolRequests])

    @agent.tool_plain
    def get_data() -> str:
        nonlocal get_data_runs
        get_data_runs += 1
        return 'data'

    @agent.tool_plain(requires_approval=True)
    def create_file(path: str) -> str:  # pragma: no cover
        return 'created'

    async with agent.run_stream('Do it.') as result:
        output = await result.get_output()
    assert isinstance(output, DeferredToolRequests)
    message_history = result.all_messages()
    assert message_history[-1].metadata == PAUSE_RECORD
    assert get_data_runs == 1

    resumed = await agent.run(message_history=message_history)
    assert isinstance(resumed.output, DeferredToolRequests)
    assert [call.tool_call_id for call in resumed.output.approvals] == ['call_file']
    assert len(received) == 1
    assert get_data_runs == 1


async def test_resuming_a_mixed_deferred_pause_runs_a_call_that_no_longer_defers():
    """A waiting call that doesn't defer when it runs again sends its result, after the earlier ones, to the model."""
    received: list[list[ModelMessage]] = []
    needs_approval = True

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        received.append(messages)
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('get_data', {}, tool_call_id='call_data'),
                    ToolCallPart('create_file', {'path': 'x'}, tool_call_id='call_file'),
                ]
            )
        return ModelResponse(parts=[TextPart('All done.')])

    agent = Agent(FunctionModel(model_function), output_type=[str, DeferredToolRequests])

    @agent.tool_plain
    def get_data() -> str:
        return 'data'

    @agent.tool
    def create_file(ctx: RunContext[object], path: str) -> str:
        if needs_approval and not ctx.tool_call_approved:
            raise ApprovalRequired
        return 'created'

    result = await agent.run('Do it.')
    assert isinstance(result.output, DeferredToolRequests)

    needs_approval = False
    resumed = await agent.run(message_history=result.all_messages())
    assert resumed.output == 'All done.'
    sent_returns = [
        (part.tool_call_id, part.content)
        for message in received[1]
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert sent_returns == [('call_data', 'data'), ('call_file', 'created')]


@pytest.mark.parametrize('waiting_call_first', [False, True])
async def test_resuming_a_mixed_deferred_pause_with_a_repeated_call_id_runs_only_the_waiting_call(
    waiting_call_first: bool,
):
    """When two calls share an ID, the result answers the call of its tool, so only the other one runs on resume."""
    received: list[list[ModelMessage]] = []
    get_data_runs = 0

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        received.append(messages)
        calls = [
            ToolCallPart('get_data', {}, tool_call_id='call_1'),
            ToolCallPart('create_file', {'path': 'x'}, tool_call_id='call_1'),
        ]
        return ModelResponse(parts=calls[::-1] if waiting_call_first else calls)

    agent = Agent(FunctionModel(model_function), output_type=[str, DeferredToolRequests])

    @agent.tool_plain
    def get_data() -> str:
        nonlocal get_data_runs
        get_data_runs += 1
        return 'data'

    @agent.tool_plain(requires_approval=True)
    def create_file(path: str) -> str:
        return 'created'  # pragma: no cover

    result = await agent.run('Do it.')
    assert isinstance(result.output, DeferredToolRequests)

    resumed = await agent.run(message_history=result.all_messages())
    assert isinstance(resumed.output, DeferredToolRequests)
    assert [call.tool_name for call in resumed.output.approvals] == ['create_file']
    assert len(received) == 1
    assert get_data_runs == 1


async def test_resuming_a_pause_whose_response_repeats_a_call_of_one_tool_fails_closed():
    """A response that repeats a call's tool and ID can't be resumed without answers.

    Calls on either side of an output call are checked as separate batches, so `'graceful'` handles both when the
    output call fails validation: one runs and the other waits for approval. The recorded result could answer either call, so a plain resume refuses, like
    resuming with `deferred_tool_results` does, instead of running the finished call again.
    """
    received: list[list[ModelMessage]] = []
    runs: list[str] = []

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        received.append(messages)
        return ModelResponse(
            parts=[
                ToolCallPart('write', {'path': 'secret'}, tool_call_id='call_1'),
                ToolCallPart('final_result', {'wrong': 1}, tool_call_id='call_output'),
                ToolCallPart('write', {'path': 'notes'}, tool_call_id='call_1'),
            ]
        )

    agent = Agent(
        FunctionModel(model_function),
        output_type=[ToolOutput(str, name='final_result'), DeferredToolRequests],
        end_strategy='graceful',
    )

    @agent.tool
    def write(ctx: RunContext[object], path: str) -> str:
        if path == 'secret' and not ctx.tool_call_approved:
            raise ApprovalRequired
        runs.append(path)
        return 'written'

    paused = await agent.run('Do it.')
    assert isinstance(paused.output, DeferredToolRequests)
    assert runs == ['notes']

    with pytest.raises(UserError, match=r"repeats tool call IDs \['call_1'\]; call `repair_messages\(\)`"):
        await agent.run(message_history=paused.all_messages())
    assert runs == ['notes']
    assert len(received) == 1


async def test_resuming_after_content_recorded_at_an_all_deferred_pause_pauses_again():
    """Content the paused run recorded after its response is part of the pause."""
    received: list[list[ModelMessage]] = []

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        received.append(messages)
        return ModelResponse(parts=[ToolCallPart('create_file', {'path': 'x'}, tool_call_id='call_file')])

    agent = Agent(FunctionModel(model_function), output_type=[str, DeferredToolRequests])

    @agent.tool_plain(requires_approval=True)
    def create_file(path: str) -> str:
        return 'created'  # pragma: no cover

    result = await agent.run('Do it.')
    assert isinstance(result.output, DeferredToolRequests)
    message_history = [
        *result.all_messages(),
        ModelRequest(parts=[UserPromptPart('Queued at the pause.')], metadata=PAUSE_RECORD),
    ]

    resumed = await agent.run(message_history=message_history)
    assert isinstance(resumed.output, DeferredToolRequests)
    assert [call.tool_call_id for call in resumed.output.approvals] == ['call_file']
    assert len(received) == 1


def _two_call_agent(received: list[list[ModelMessage]]) -> Agent[None, str | DeferredToolRequests]:
    """An agent whose `get_data` call has a result and whose `create_file` call needs approval."""

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        received.append(messages)
        return ModelResponse(parts=[TextPart('All done.')])

    agent = Agent(FunctionModel(model_function), output_type=[str, DeferredToolRequests])

    @agent.tool_plain
    def get_data() -> str:
        # Already answered in the history.
        return 'data'  # pragma: no cover

    @agent.tool_plain(requires_approval=True)
    def create_file(path: str) -> str:
        return 'created'  # pragma: no cover

    return agent


async def test_resuming_a_pause_with_several_recorded_requests_keeps_pausing():
    """Every request the pause wrote records it, whether cleaning merges them or keeps them apart for their instructions."""
    received: list[list[ModelMessage]] = []
    agent = _two_call_agent(received)
    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Do it.', timestamp=TS)], timestamp=TS, run_id='run_1'),
        ModelResponse(
            parts=[
                ToolCallPart('get_data', {}, tool_call_id='call_data'),
                ToolCallPart('create_file', {'path': 'x'}, tool_call_id='call_file'),
            ],
            timestamp=TS,
            run_id='run_1',
        ),
        ModelRequest(
            parts=[ToolReturnPart('get_data', 'data', tool_call_id='call_data', timestamp=TS)],
            timestamp=TS,
            instructions='A',
            run_id='run_1',
            metadata=PAUSE_RECORD,
        ),
        ModelRequest(
            parts=[UserPromptPart('Queued.', timestamp=TS)],
            timestamp=TS,
            instructions='B',
            run_id='run_1',
            metadata=PAUSE_RECORD,
        ),
        ModelRequest(
            parts=[UserPromptPart('Queued too.', timestamp=TS)], timestamp=TS, run_id='run_1', metadata=PAUSE_RECORD
        ),
    ]

    resumed = await agent.run(message_history=message_history)
    assert isinstance(resumed.output, DeferredToolRequests)

    resumed_again = await agent.run(message_history=resumed.all_messages())
    assert isinstance(resumed_again.output, DeferredToolRequests)
    assert [call.tool_call_id for call in resumed_again.output.approvals] == ['call_file']
    assert received == []


async def test_a_legacy_retry_prompt_answers_its_call_at_a_pause():
    """A `RetryPromptPart` answering a call counts as its result, so a resume with every call answered isn't a pause."""
    received: list[list[ModelMessage]] = []
    agent = _two_call_agent(received)
    retry = legacy_retry_prompt_part('Bad path.', tool_name='create_file', tool_call_id='call_file', timestamp=TS)
    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Do it.', timestamp=TS)], timestamp=TS, run_id='run_1'),
        ModelResponse(
            parts=[
                ToolCallPart('get_data', {}, tool_call_id='call_data'),
                ToolCallPart('create_file', {'path': 'x'}, tool_call_id='call_file'),
            ],
            timestamp=TS,
            run_id='run_1',
        ),
        ModelRequest(
            parts=[ToolReturnPart('get_data', 'data', tool_call_id='call_data', timestamp=TS), retry],
            timestamp=TS,
            run_id='run_1',
            metadata=PAUSE_RECORD,
        ),
    ]

    result = await agent.run(message_history=message_history)

    assert result.output == 'All done.'
    assert len(received) == 1


async def test_new_message_in_the_request_after_a_mixed_deferred_pause_continues_the_run():
    """A UI adapter can put the user's new message in the same request as the results.

    No paused run wrote that request, so it isn't a pause: the waiting call isn't run, and the model gets the message.
    """
    agent, received = capture_agent()

    @agent.tool_plain
    def create_file(path: str) -> str:
        raise AssertionError('The model never asked for this call again.')  # pragma: no cover

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Do it.', timestamp=TS)], timestamp=TS),
        ModelResponse(
            parts=[
                ToolCallPart('get_data', {}, tool_call_id='call_data'),
                ToolCallPart('create_file', {'path': 'x'}, tool_call_id='call_file'),
            ],
            timestamp=TS,
        ),
        ModelRequest(
            parts=[
                ToolReturnPart('get_data', 'data', tool_call_id='call_data', timestamp=TS),
                UserPromptPart('Never mind.', timestamp=TS),
            ],
            timestamp=TS,
        ),
    ]

    result = await agent.run(message_history=message_history)

    assert result.output == 'All done.'
    assert len(received) == 1


async def test_content_queued_at_a_second_pause_keeps_the_pause():
    """What a resumed run that pauses again records is part of the pause, though another run wrote the response."""
    received: list[list[ModelMessage]] = []
    create_file_runs = 0

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        received.append(messages)
        return ModelResponse(
            parts=[
                ToolCallPart('get_data', {}, tool_call_id='call_data'),
                ToolCallPart('create_file', {'path': 'x'}, tool_call_id='call_file'),
            ]
        )

    agent = Agent(FunctionModel(model_function), output_type=[str, DeferredToolRequests])

    @agent.tool_plain
    def get_data() -> str:
        return 'data'

    @agent.tool
    def create_file(ctx: RunContext[object], path: str) -> str:
        nonlocal create_file_runs
        create_file_runs += 1
        if create_file_runs == 2:
            ctx.enqueue('Noted while waiting again.')
        raise ApprovalRequired

    first = await agent.run('Do it.')
    second = await agent.run(message_history=first.all_messages())
    assert isinstance(second.output, DeferredToolRequests)
    recorded = second.all_messages()[-1]
    assert isinstance(recorded, ModelRequest)
    assert recorded.run_id == second.run_id != first.run_id
    assert recorded.metadata == PAUSE_RECORD

    third = await agent.run(message_history=second.all_messages())
    assert isinstance(third.output, DeferredToolRequests)
    assert [call.tool_call_id for call in third.output.approvals] == ['call_file']
    assert len(received) == 1


def _mixed_pause_agent(received: list[list[ModelMessage]]) -> Agent[None, str | DeferredToolRequests]:
    """An agent whose first response calls `get_data`, which runs, and `create_file`, which waits for approval.

    `create_file` queues a note, so the pause records a request after the step's results.
    """

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        received.append(messages)
        return ModelResponse(
            parts=[
                ToolCallPart('get_data', {}, tool_call_id='call_data'),
                ToolCallPart('create_file', {'path': 'x'}, tool_call_id='call_file'),
            ]
        )

    agent = Agent(FunctionModel(model_function), output_type=[str, DeferredToolRequests])

    @agent.tool_plain
    def get_data() -> str:
        return 'data'

    @agent.tool
    def create_file(ctx: RunContext[object], path: str) -> str:
        if ctx.tool_call_approved:
            return 'created'  # pragma: no cover
        ctx.enqueue('Noted while waiting.')
        raise ApprovalRequired

    return agent


async def test_a_paused_history_repaired_without_closing_its_last_response_keeps_the_pause():
    """`repair_messages` merges the requests the pause wrote, and the merged request still records the pause."""
    received: list[list[ModelMessage]] = []
    agent = _mixed_pause_agent(received)
    paused = await agent.run('Do it.')
    assert isinstance(paused.output, DeferredToolRequests)

    repaired = repair_messages(paused.all_messages(), repair_last_response=False)
    assert len(repaired) == len(paused.all_messages()) - 1

    resumed = await agent.run(message_history=repaired)

    assert isinstance(resumed.output, DeferredToolRequests)
    assert [call.tool_call_id for call in resumed.output.approvals] == ['call_file']
    assert len(received) == 1


@pytest.mark.moves_cache_prefix(reason='The requests recorded at the pause carry their own instructions.')
async def test_approving_after_a_resume_ran_another_call_skips_every_answered_call():
    """Results the history holds after the response, in any of its requests, aren't run again or asked for."""
    received: list[list[ModelMessage]] = []
    send_ready = False

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        received.append(messages)
        if len(received) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('get_data', {}, tool_call_id='call_data'),
                    ToolCallPart('send', {}, tool_call_id='call_send'),
                    ToolCallPart('create_file', {'path': 'x'}, tool_call_id='call_file'),
                ]
            )
        return ModelResponse(parts=[TextPart('All done.')])

    agent = Agent(FunctionModel(model_function), output_type=[str, DeferredToolRequests])

    @agent.tool_plain
    def get_data() -> str:
        return 'data'

    @agent.tool_plain
    def send() -> str:
        if not send_ready:
            raise CallDeferred
        return 'sent'

    @agent.tool_plain(requires_approval=True)
    def create_file(path: str) -> str:
        return 'created'

    first = await agent.run('Do it.')
    assert isinstance(first.output, DeferredToolRequests)
    response = first.all_messages()[-2]
    # Requests with different instructions stay separate when the history is cleaned.
    message_history = [
        *first.all_messages(),
        ModelRequest(
            parts=[UserPromptPart('Queued.')], instructions='A', run_id=response.run_id, metadata=PAUSE_RECORD
        ),
        ModelRequest(
            parts=[UserPromptPart('Queued too.')], instructions='B', run_id=response.run_id, metadata=PAUSE_RECORD
        ),
    ]
    send_ready = True
    second = await agent.run(message_history=message_history)
    assert isinstance(second.output, DeferredToolRequests)

    approved = await agent.run(
        message_history=second.all_messages(),
        deferred_tool_results=DeferredToolResults(approvals={'call_file': True}),
    )
    assert approved.output == 'All done.'


async def test_new_message_after_a_mixed_deferred_pause_continues_the_run():
    """A new message from elsewhere after a mixed pause, as a UI adapter sends it, isn't part of the pause.

    The run continues as it did before, with the waiting call closed by a synthesized return.
    """
    agent, received = capture_agent()

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Do it.', timestamp=TS)], timestamp=TS, run_id='run_1'),
        ModelResponse(
            parts=[
                ToolCallPart('get_data', {}, tool_call_id='call_data'),
                ToolCallPart('create_file', {'path': 'x'}, tool_call_id='call_file'),
            ],
            timestamp=TS,
            run_id='run_1',
        ),
        ModelRequest(
            parts=[ToolReturnPart('get_data', 'data', tool_call_id='call_data', timestamp=TS)],
            timestamp=TS,
            run_id='run_1',
            metadata=PAUSE_RECORD,
        ),
        ModelRequest(parts=[UserPromptPart('Never mind.', timestamp=TS)], timestamp=TS),
    ]

    await agent.run(message_history=message_history)

    assert len(received) == 1
    synthesized = [
        part.tool_call_id
        for message in received[0]
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.metadata == {SYNTHESIZED_TOOL_RETURN_METADATA_KEY: True}
    ]
    assert synthesized == ['call_file']


async def test_resuming_an_interrupted_step_with_an_unanswered_call_does_not_run_it():
    """A step interrupted before all its calls finished isn't a deferred pause: its calls aren't run again."""
    agent, received = capture_agent()
    create_file_runs = 0

    @agent.tool_plain
    def create_file(path: str) -> str:  # pragma: no cover
        nonlocal create_file_runs
        create_file_runs += 1
        return 'created'

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Do it.', timestamp=TS)], timestamp=TS, run_id='run_1'),
        ModelResponse(
            parts=[
                ToolCallPart('get_data', {}, tool_call_id='call_data'),
                ToolCallPart('create_file', {'path': 'x'}, tool_call_id='call_file'),
            ],
            timestamp=TS,
            run_id='run_1',
        ),
        ModelRequest(
            parts=[ToolReturnPart('get_data', 'data', tool_call_id='call_data', timestamp=TS)],
            timestamp=TS,
            run_id='run_1',
            state='interrupted',
        ),
    ]

    await agent.run(message_history=message_history)

    assert len(received) == 1
    assert create_file_runs == 0


async def test_new_message_after_unanswered_call_in_history_is_repaired():
    """A trailing request that answers none of the final response's calls isn't a pause, so it's repaired, not rejected.

    UI adapters run the agent this way: the user's new message is the last entry of `message_history`
    and there's no `user_prompt`, so the call the user moved on from is closed with a synthesized return.
    """
    agent, received = capture_agent()

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Create a file.', timestamp=TS)], timestamp=TS),
        ModelResponse(parts=[ToolCallPart('create_file', {'path': 'x'}, tool_call_id='call_file')], timestamp=TS),
        ModelRequest(parts=[UserPromptPart('Never mind.', timestamp=TS)], timestamp=TS),
    ]

    await agent.run(message_history=message_history)

    synthesized = [
        part
        for message in received[0]
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.metadata == {SYNTHESIZED_TOOL_RETURN_METADATA_KEY: True}
    ]
    assert [part.tool_call_id for part in synthesized] == ['call_file']


async def test_result_before_call_dropped_as_orphan_and_call_synthesized():
    """A tool result that precedes its call is orphaned: it's dropped, and the now-unanswered call
    gets a synthesized return.

    The result can't be reordered across message boundaries into the call's turn, so the
    fundamentally-invalid early result is removed instead. The interior request it emptied is dropped.
    """
    agent, received = capture_agent()

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('What is the weather?', timestamp=TS)], timestamp=TS),
        ModelRequest(parts=[ToolReturnPart('get_weather', 'Sunny', tool_call_id='call_1', timestamp=TS)], timestamp=TS),
        ModelResponse(
            parts=[ToolCallPart('get_weather', {'city': 'Mexico City'}, tool_call_id='call_1')], timestamp=TS
        ),
        ModelRequest(parts=[UserPromptPart('And tomorrow?', timestamp=TS)], timestamp=TS),
        ModelResponse(parts=[TextPart('No idea.')], timestamp=TS),
    ]

    await agent.run('Thanks.', message_history=message_history)

    # The orphaned 'Sunny' result and its emptied request are gone; the call is synthesized a return.
    assert received[0] == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='What is the weather?', timestamp=TS)], timestamp=TS),
            ModelResponse(
                parts=[ToolCallPart(tool_name='get_weather', args={'city': 'Mexico City'}, tool_call_id='call_1')],
                timestamp=TS,
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_weather',
                        content='The tool call was interrupted before a result was produced.',
                        tool_call_id='call_1',
                        metadata={'pydantic_ai_synthesized_tool_return': True},
                        timestamp=TS,
                        outcome='interrupted',
                    ),
                    UserPromptPart(content='And tomorrow?', timestamp=TS),
                ],
                timestamp=TS,
            ),
            ModelResponse(parts=[TextPart(content='No idea.')], timestamp=TS),
            ModelRequest(
                parts=[UserPromptPart(content='Thanks.', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_orphaned_tool_result_dropped():
    """A tool result whose call is nowhere in the history is dropped (no provider accepts it)."""
    agent, received = capture_agent()

    message_history: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart('What is the weather?', timestamp=TS),
                ToolReturnPart('get_weather', 'Sunny', tool_call_id='ghost', timestamp=TS),
            ],
            timestamp=TS,
        ),
        ModelResponse(parts=[TextPart('It is sunny.')], timestamp=TS),
    ]

    await agent.run('Thanks.', message_history=message_history)

    # The orphaned result is gone; the surrounding user prompt is preserved.
    assert received[0] == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='What is the weather?', timestamp=TS)], timestamp=TS),
            ModelResponse(parts=[TextPart(content='It is sunny.')], timestamp=TS),
            ModelRequest(
                parts=[UserPromptPart(content='Thanks.', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_orphaned_result_emptying_last_request_keeps_placeholder():
    """When dropping an orphaned result empties the last message, an empty request is kept.

    The history must end on a `ModelRequest`, so the emptied trailing request is kept (empty) rather
    than dropped. Asserted directly on `_clean_message_history` — feeding this into a run would add a
    new prompt that fills the placeholder, hiding whether it was retained.
    """
    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Hi', timestamp=TS)], timestamp=TS),
        ModelResponse(parts=[TextPart('Hello.')], timestamp=TS),
        ModelRequest(parts=[ToolReturnPart('ghost_tool', 'x', tool_call_id='ghost', timestamp=TS)], timestamp=TS),
    ]

    cleaned = _clean_message_history(message_history)

    # The orphaned result is dropped, but its now-empty trailing request is retained as a placeholder
    # so the history still ends on a `ModelRequest`.
    assert cleaned == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='Hi', timestamp=TS)], timestamp=TS),
            ModelResponse(parts=[TextPart(content='Hello.')], timestamp=TS),
            ModelRequest(parts=[], timestamp=TS),
        ]
    )


async def test_orphaned_result_emptying_last_request_merges_with_new_prompt():
    """The kept empty placeholder merges cleanly with a new prompt on the next run."""
    agent, received = capture_agent()

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Hi', timestamp=TS)], timestamp=TS),
        ModelResponse(parts=[TextPart('Hello.')], timestamp=TS),
        ModelRequest(parts=[ToolReturnPart('ghost_tool', 'x', tool_call_id='ghost', timestamp=TS)], timestamp=TS),
    ]

    await agent.run('Continue.', message_history=message_history)

    # The orphaned trailing result is dropped; the new prompt fills the placeholder's slot.
    assert received[0] == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='Hi', timestamp=TS)], timestamp=TS),
            ModelResponse(parts=[TextPart(content='Hello.')], timestamp=TS),
            ModelRequest(parts=[UserPromptPart(content='Continue.', timestamp=IsDatetime())], timestamp=IsDatetime()),
        ]
    )


async def test_native_tool_calls_left_untouched():
    """The pipeline never touches native/builtin parts — even a dangling native call is preserved.

    Native calls and their results are co-located in one `ModelResponse` (or the result can arrive
    in a later response, e.g. Anthropic tool search) and are shaped by each model's own serializer,
    which handles dangling/empty-id cases on the wire; xAI's serializer, for one, skips an empty-id
    native call while the persisted history keeps it. So the history pipeline leaves native parts
    exactly as given. Exercised directly against `_clean_message_history` since the behavior under
    test is that a dangling native call is *not* repaired.
    """
    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Compute 2+2.', timestamp=TS)], timestamp=TS),
        ModelResponse(
            parts=[
                TextPart('Let me run that.'),
                # A dangling native call (no co-located result) and an empty-id native call: preserved.
                NativeToolCallPart('code_execution', {'code': '2+2'}, tool_call_id='srv_1', provider_name='anthropic'),
                NativeToolCallPart('code_execution', {}, tool_call_id='', provider_name='anthropic'),
            ],
            timestamp=TS,
        ),
        ModelRequest(parts=[UserPromptPart('What happened?', timestamp=TS)], timestamp=TS),
    ]
    original = ModelMessagesTypeAdapter.dump_json(message_history)

    cleaned = _clean_message_history(message_history, repair_last_response=True)

    assert cleaned == message_history
    assert ModelMessagesTypeAdapter.dump_json(cleaned) == original


async def test_orphaned_result_and_dangling_call_in_one_history():
    """A history with both an orphaned result and a dangling call: each is repaired independently."""
    agent, received = capture_agent()

    message_history: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart('Do two things.', timestamp=TS),
                ToolReturnPart('ghost_tool', 'x', tool_call_id='ghost', timestamp=TS),
            ],
            timestamp=TS,
        ),
        ModelResponse(parts=[ToolCallPart('real_tool', {'a': 1}, tool_call_id='real_1')], timestamp=TS),
        ModelRequest(parts=[UserPromptPart('Actually stop.', timestamp=TS)], timestamp=TS),
        ModelResponse(parts=[TextPart('Stopped.')], timestamp=TS),
    ]

    await agent.run('Thanks.', message_history=message_history)

    assert received[0] == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='Do two things.', timestamp=TS)], timestamp=TS),
            ModelResponse(
                parts=[ToolCallPart(tool_name='real_tool', args={'a': 1}, tool_call_id='real_1')], timestamp=TS
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='real_tool',
                        content='The tool call was interrupted before a result was produced.',
                        tool_call_id='real_1',
                        metadata={'pydantic_ai_synthesized_tool_return': True},
                        timestamp=TS,
                        outcome='interrupted',
                    ),
                    UserPromptPart(content='Actually stop.', timestamp=TS),
                ],
                timestamp=TS,
            ),
            ModelResponse(parts=[TextPart(content='Stopped.')], timestamp=TS),
            ModelRequest(
                parts=[UserPromptPart(content='Thanks.', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_full_pipeline_idempotent_and_deterministic():
    """The whole pipeline (orphan-drop + synthesize + merge) is idempotent.

    A history exercising every repair — plus a co-located native call left untouched — is
    byte-identical when repaired again, so reusing a repaired history across turns never churns the
    provider prompt-cache prefix.
    """

    def build_history() -> list[ModelMessage]:
        return [
            ModelRequest(
                parts=[
                    UserPromptPart('Start.', timestamp=TS),
                    ToolReturnPart('ghost', 'x', tool_call_id='ghost', timestamp=TS),
                ],
                timestamp=TS,
            ),
            ModelResponse(
                parts=[
                    ToolCallPart('real_tool', {'a': 1}, tool_call_id='real_1'),
                    NativeToolCallPart(
                        'code_execution', {'code': 'x'}, tool_call_id='srv_1', provider_name='anthropic'
                    ),
                    NativeToolReturnPart('code_execution', 'y', tool_call_id='srv_1', provider_name='anthropic'),
                ],
                timestamp=TS,
            ),
            ModelRequest(parts=[UserPromptPart('Never mind.', timestamp=TS)], timestamp=TS),
            ModelResponse(parts=[TextPart('OK.')], timestamp=TS),
        ]

    agent_a, _ = capture_agent()
    result_a = await agent_a.run('Explain?', message_history=build_history())

    once = result_a.all_messages()
    agent_b, received_b = capture_agent()
    await agent_b.run('Explain?', message_history=once)

    # Repairing the already-repaired history is a no-op: the wire-sent prefix is byte-identical.
    prefix = len(once)
    assert ModelMessagesTypeAdapter.dump_json(received_b[0][:prefix]) == ModelMessagesTypeAdapter.dump_json(once)


async def test_duplicate_result_ignored():
    """A duplicate result for an already-answered call is an orphan and triggers no repair."""
    agent, received = capture_agent()

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('What is the weather?', timestamp=TS)], timestamp=TS),
        ModelResponse(
            parts=[ToolCallPart('get_weather', {'city': 'Mexico City'}, tool_call_id='call_1')], timestamp=TS
        ),
        ModelRequest(
            parts=[
                ToolReturnPart('get_weather', 'Sunny', tool_call_id='call_1', timestamp=TS),
                ToolReturnPart('get_weather', 'Sunny again', tool_call_id='call_1', timestamp=TS),
            ],
            timestamp=TS,
        ),
        ModelResponse(parts=[TextPart('Sunny!')], timestamp=TS),
    ]

    await agent.run('Thanks.', message_history=message_history)

    assert received[0][: len(message_history)] == message_history


async def test_retry_prompt_answers_tool_call():
    """A tool-bound `RetryPromptPart` answers its call, so the call is not repaired.

    The model is handed the retried tool return the part is translated into rather than the part
    itself, so the assertion is on what repair did (nothing) and not on byte identity.
    """
    agent, received = capture_agent()

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('What is the weather?', timestamp=TS)], timestamp=TS),
        ModelResponse(parts=[ToolCallPart('get_weather', {'city': 'Atlantis'}, tool_call_id='call_1')], timestamp=TS),
        ModelRequest(
            parts=[
                legacy_retry_prompt_part(
                    'Unknown city, try again.', tool_name='get_weather', tool_call_id='call_1', timestamp=TS
                )
            ],
            timestamp=TS,
        ),
        ModelResponse(parts=[TextPart('I could not find that city.')], timestamp=TS),
    ]

    await agent.run('Thanks.', message_history=message_history)

    assert received[0][: len(message_history)] == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='What is the weather?', timestamp=TS)], timestamp=TS),
            ModelResponse(
                parts=[ToolCallPart(tool_name='get_weather', args={'city': 'Atlantis'}, tool_call_id='call_1')],
                timestamp=TS,
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_weather',
                        content='Unknown city, try again.',
                        tool_call_id='call_1',
                        timestamp=TS,
                        outcome='retried',
                    )
                ],
                timestamp=TS,
            ),
            ModelResponse(parts=[TextPart(content='I could not find that city.')], timestamp=TS),
        ]
    )


async def test_plain_retry_prompt_does_not_answer_tool_call():
    """A `RetryPromptPart` with no `tool_name` is validation feedback, not a tool result.

    Even when its `tool_call_id` collides with an open call (a hand-built history), the call is
    still dangling: it gets a synthesized return, inserted ahead of the user-facing feedback.
    """
    agent, received = capture_agent()

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('What is the weather?', timestamp=TS)], timestamp=TS),
        ModelResponse(parts=[ToolCallPart('get_weather', {'city': 'Atlantis'}, tool_call_id='call_1')], timestamp=TS),
        ModelRequest(
            parts=[legacy_retry_prompt_part('Response was not valid, try again.', tool_call_id='call_1', timestamp=TS)],
            timestamp=TS,
        ),
        ModelResponse(parts=[TextPart('Let me try again.')], timestamp=TS),
    ]

    await agent.run('Thanks.', message_history=message_history)

    request = received[0][2]
    assert isinstance(request, ModelRequest)
    assert request.parts == snapshot(
        [
            ToolReturnPart(
                tool_name='get_weather',
                content='The tool call was interrupted before a result was produced.',
                tool_call_id='call_1',
                metadata={'pydantic_ai_synthesized_tool_return': True},
                timestamp=TS,
                outcome='interrupted',
            ),
            UserPromptPart(
                content="""\
Your previous response failed the application's validation (this is automated feedback, not a message from the user):
<pyai:retry_feedback>
Response was not valid, try again.
</pyai:retry_feedback>\
""",
                timestamp=TS,
            ),
        ]
    )


async def test_reused_tool_call_id_dangling_call_repaired():
    """A `tool_call_id` reused across responses doesn't mask the later call being dangling."""
    agent, received = capture_agent()

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('What is the weather?', timestamp=TS)], timestamp=TS),
        ModelResponse(
            parts=[ToolCallPart('get_weather', {'city': 'Mexico City'}, tool_call_id='call_1')], timestamp=TS
        ),
        ModelRequest(parts=[ToolReturnPart('get_weather', 'Sunny', tool_call_id='call_1', timestamp=TS)], timestamp=TS),
        ModelResponse(parts=[ToolCallPart('get_weather', {'city': 'Amsterdam'}, tool_call_id='call_1')], timestamp=TS),
        ModelRequest(parts=[UserPromptPart('Never mind.', timestamp=TS)], timestamp=TS),
        ModelResponse(parts=[TextPart('OK.')], timestamp=TS),
    ]

    await agent.run('Thanks.', message_history=message_history)

    # The earlier answered call is untouched; the later dangling reuse gets a synthesized return.
    request = received[0][4]
    assert isinstance(request, ModelRequest)
    assert request.parts == snapshot(
        [
            ToolReturnPart(
                tool_name='get_weather',
                content='The tool call was interrupted before a result was produced.',
                tool_call_id='call_1',
                metadata={'pydantic_ai_synthesized_tool_return': True},
                timestamp=TS,
                outcome='interrupted',
            ),
            UserPromptPart(content='Never mind.', timestamp=TS),
        ]
    )


async def test_reused_tool_call_id_shadowed_open_call_repaired():
    """When an open call's ID is reused, a later result answers the new call, not the earlier one.

    The earlier call can no longer be answered and gets a synthesized return.
    """
    agent, received = capture_agent()

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('What is the weather?', timestamp=TS)], timestamp=TS),
        ModelResponse(
            parts=[ToolCallPart('get_weather', {'city': 'Mexico City'}, tool_call_id='call_1')], timestamp=TS
        ),
        ModelRequest(parts=[UserPromptPart('In Amsterdam, I mean.', timestamp=TS)], timestamp=TS),
        ModelResponse(parts=[ToolCallPart('get_weather', {'city': 'Amsterdam'}, tool_call_id='call_1')], timestamp=TS),
        ModelRequest(parts=[ToolReturnPart('get_weather', 'Rainy', tool_call_id='call_1', timestamp=TS)], timestamp=TS),
        ModelResponse(parts=[TextPart('Rainy!')], timestamp=TS),
    ]

    await agent.run('Thanks.', message_history=message_history)

    # The earlier shadowed call gets the synthesized return; the later call keeps its real result.
    request = received[0][2]
    assert isinstance(request, ModelRequest)
    assert request.parts == snapshot(
        [
            ToolReturnPart(
                tool_name='get_weather',
                content='The tool call was interrupted before a result was produced.',
                tool_call_id='call_1',
                metadata={'pydantic_ai_synthesized_tool_return': True},
                timestamp=TS,
                outcome='interrupted',
            ),
            UserPromptPart(content='In Amsterdam, I mean.', timestamp=TS),
        ]
    )
    later_result = received[0][4]
    assert isinstance(later_result, ModelRequest)
    assert later_result.parts == [ToolReturnPart('get_weather', 'Rainy', tool_call_id='call_1', timestamp=TS)]


async def test_same_response_repeated_tool_call_id_both_answered_no_synthesized_return():
    """Both calls repeating an ID within one response are answered FIFO by their real results."""
    agent, received = capture_agent()

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('What is the weather?', timestamp=TS)], timestamp=TS),
        ModelResponse(
            parts=[
                ToolCallPart('get_weather', {'city': 'Mexico City'}, tool_call_id='call_1'),
                ToolCallPart('get_weather', {'city': 'Amsterdam'}, tool_call_id='call_1'),
            ],
            timestamp=TS,
        ),
        ModelRequest(
            parts=[
                ToolReturnPart('get_weather', 'Sunny', tool_call_id='call_1', timestamp=TS),
                ToolReturnPart('get_weather', 'Rainy', tool_call_id='call_1', timestamp=TS),
            ],
            timestamp=TS,
        ),
        ModelResponse(parts=[TextPart('Rainy!')], timestamp=TS),
    ]

    result = await agent.run('Thanks.', message_history=message_history)

    assert result.output == 'All done.'
    request = received[0][2]
    assert isinstance(request, ModelRequest)
    # Both real results reach the model, in order, and no synthesized return is inserted anywhere.
    assert request.parts == [
        ToolReturnPart('get_weather', 'Sunny', tool_call_id='call_1', timestamp=TS),
        ToolReturnPart('get_weather', 'Rainy', tool_call_id='call_1', timestamp=TS),
    ]
    all_parts = [part for message in received[0] for part in message.parts]
    assert not any(
        isinstance(part, ToolReturnPart) and part.metadata and SYNTHESIZED_TOOL_RETURN_METADATA_KEY in part.metadata
        for part in all_parts
    )


async def test_repair_messages_idempotent_with_same_response_repeated_tool_call_id():
    """Repeated `repair_messages` calls on a same-response repeated-ID history are stable."""
    history: list[ModelMessage] = [
        ModelResponse(
            parts=[
                ToolCallPart('get_weather', {'city': 'Mexico City'}, tool_call_id='call_1'),
                ToolCallPart('get_weather', {'city': 'Amsterdam'}, tool_call_id='call_1'),
            ],
            timestamp=TS,
        ),
    ]

    repaired = repair_messages(history)
    repaired_again = repair_messages(repaired)

    assert repaired_again == repaired
    assert len(repaired) == 2
    request = repaired[-1]
    assert isinstance(request, ModelRequest)
    assert request.parts == [
        ToolReturnPart(
            'get_weather',
            'The tool call was interrupted before a result was produced.',
            tool_call_id='call_1',
            metadata={SYNTHESIZED_TOOL_RETURN_METADATA_KEY: True},
            timestamp=TS,
            outcome='interrupted',
        ),
        ToolReturnPart(
            'get_weather',
            'The tool call was interrupted before a result was produced.',
            tool_call_id='call_1',
            metadata={SYNTHESIZED_TOOL_RETURN_METADATA_KEY: True},
            timestamp=TS,
            outcome='interrupted',
        ),
    ]


async def test_same_response_repeated_tool_call_id_partially_answered_binds_fifo():
    """A single result answers the first same-response call FIFO; the second is the dangling one."""
    history: list[ModelMessage] = [
        ModelResponse(
            parts=[
                ToolCallPart('get_weather', {'city': 'Mexico City'}, tool_call_id='call_1'),
                ToolCallPart('get_forecast', {'city': 'Amsterdam'}, tool_call_id='call_1'),
            ],
            timestamp=TS,
        ),
        ModelRequest(parts=[ToolReturnPart('get_weather', 'Sunny', tool_call_id='call_1', timestamp=TS)], timestamp=TS),
    ]

    repaired = repair_messages(history)

    assert len(repaired) == 2
    request = repaired[-1]
    assert isinstance(request, ModelRequest)
    # FIFO: the real result answers the first call; the synthesized return closes the second.
    assert request.parts == [
        ToolReturnPart('get_weather', 'Sunny', tool_call_id='call_1', timestamp=TS),
        ToolReturnPart(
            'get_forecast',
            'The tool call was interrupted before a result was produced.',
            tool_call_id='call_1',
            metadata={SYNTHESIZED_TOOL_RETURN_METADATA_KEY: True},
            timestamp=TS,
            outcome='interrupted',
        ),
    ]


async def test_dangling_tool_call_followed_by_response():
    """A dangling call directly followed by another response gets a new request in between."""
    agent, received = capture_agent()

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('What is the weather?', timestamp=TS)], timestamp=TS),
        ModelResponse(
            parts=[ToolCallPart('get_weather', {'city': 'Mexico City'}, tool_call_id='call_1')],
            timestamp=TS,
            provider_response_id='resp_1',
        ),
        ModelResponse(parts=[TextPart('I could not check the weather.')], timestamp=TS, provider_response_id='resp_2'),
    ]

    result = await agent.run('Try again?', message_history=message_history)
    assert result.output == 'All done.'

    assert received[0] == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='What is the weather?', timestamp=TS)], timestamp=TS),
            ModelResponse(
                parts=[ToolCallPart(tool_name='get_weather', args={'city': 'Mexico City'}, tool_call_id='call_1')],
                timestamp=TS,
                provider_response_id='resp_1',
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_weather',
                        content='The tool call was interrupted before a result was produced.',
                        tool_call_id='call_1',
                        metadata={'pydantic_ai_synthesized_tool_return': True},
                        timestamp=TS,
                        outcome='interrupted',
                    )
                ]
            ),
            ModelResponse(
                parts=[TextPart(content='I could not check the weather.')], timestamp=TS, provider_response_id='resp_2'
            ),
            ModelRequest(
                parts=[UserPromptPart(content='Try again?', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_tool_return_answering_call_across_intervening_response():
    """A return may answer a call across a non-answering intervening response; left unrepaired by design.

    The ordered walk in `_dangling_tool_calls_by_response` opens the call, skips the intervening
    text-only response, and closes the call when the later `ToolReturnPart` reuses its id — so the
    call reads as answered, no synthesized return is inserted, and the real return isn't orphaned.
    The cross-turn ordering (a result separated from its call by another response) is a documented
    out-of-scope boundary of `_clean_message_history` — providers with ordering rules beyond
    call/result pairing may reject it — and this pins that the pipeline leaves the shape untouched so
    a future change can't silently "repair" (and thereby alter) it.
    """
    agent, received = capture_agent()

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('What is the weather?', timestamp=TS)], timestamp=TS),
        ModelResponse(
            parts=[ToolCallPart('get_weather', {'city': 'Mexico City'}, tool_call_id='call_1')],
            timestamp=TS,
            provider_response_id='resp_1',
        ),
        ModelResponse(parts=[TextPart('I could not check the weather.')], timestamp=TS, provider_response_id='resp_2'),
        ModelRequest(parts=[ToolReturnPart('get_weather', 'Sunny', tool_call_id='call_1', timestamp=TS)], timestamp=TS),
    ]

    await agent.run('Thanks.', message_history=message_history)

    # The call and its across-response return both survive verbatim; no synthesized return appears.
    assert received[0] == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='What is the weather?', timestamp=TS)], timestamp=TS),
            ModelResponse(
                parts=[ToolCallPart(tool_name='get_weather', args={'city': 'Mexico City'}, tool_call_id='call_1')],
                timestamp=TS,
                provider_response_id='resp_1',
            ),
            ModelResponse(
                parts=[TextPart(content='I could not check the weather.')], timestamp=TS, provider_response_id='resp_2'
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name='get_weather', content='Sunny', tool_call_id='call_1', timestamp=TS),
                    UserPromptPart(content='Thanks.', timestamp=IsDatetime()),
                    UserPromptPart(
                        content='<system>The following tool(s) are no longer available: `get_weather`</system>',
                        timestamp=IsDatetime(),
                    ),
                ],
                timestamp=IsDatetime(),
            ),
        ]
    )


async def test_valid_history_untouched():
    """A history without dangling tool calls passes through byte-identical."""
    agent, received = capture_agent()

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('What is the weather?', timestamp=TS)], timestamp=TS),
        ModelResponse(
            parts=[ToolCallPart('get_weather', {'city': 'Mexico City'}, tool_call_id='call_1')], timestamp=TS
        ),
        ModelRequest(parts=[ToolReturnPart('get_weather', 'Sunny', tool_call_id='call_1', timestamp=TS)], timestamp=TS),
        ModelResponse(parts=[TextPart('It is sunny.')], timestamp=TS),
    ]
    original = ModelMessagesTypeAdapter.dump_json(message_history)

    await agent.run('Thanks!', message_history=message_history)

    assert received[0][: len(message_history)] == message_history
    assert ModelMessagesTypeAdapter.dump_json(received[0][: len(message_history)]) == original


async def test_repair_is_idempotent_and_deterministic():
    """Repairing an already-repaired history is a no-op, and repair of the same input is byte-stable.

    This pins the prompt-cache-friendliness of the repair: the synthesized parts derive entirely
    from the input history, so reusing a repaired history never churns the serialized prefix.
    """

    def build_history() -> list[ModelMessage]:
        return [
            ModelRequest(parts=[UserPromptPart('What is the weather?', timestamp=TS)], timestamp=TS),
            ModelResponse(
                parts=[ToolCallPart('get_weather', {'city': 'Mexico City'}, tool_call_id='call_1')], timestamp=TS
            ),
            ModelRequest(parts=[UserPromptPart('Never mind.', timestamp=TS)], timestamp=TS),
            ModelResponse(parts=[TextPart('OK.')], timestamp=TS),
        ]

    # Determinism: two separate runs over equal inputs repair to byte-identical histories.
    agent_a, received_a = capture_agent()
    agent_b, received_b = capture_agent()
    result_a = await agent_a.run('Explain?', message_history=build_history())
    await agent_b.run('Explain?', message_history=build_history())
    repaired_len = len(build_history())
    assert ModelMessagesTypeAdapter.dump_json(received_a[0][:repaired_len]) == ModelMessagesTypeAdapter.dump_json(
        received_b[0][:repaired_len]
    )

    # Idempotency: feeding the repaired history into a new run leaves it untouched (verified by
    # output-equality, since repair is a no-op on an already-repaired history).
    repaired = result_a.all_messages()
    agent_c, received_c = capture_agent()
    await agent_c.run('Once more?', message_history=repaired)
    assert received_c[0][: len(repaired)] == repaired
    synthesized = [
        part
        for part in iter_message_parts(received_c[0], ModelRequest, ToolReturnPart)
        if part.metadata == {SYNTHESIZED_TOOL_RETURN_METADATA_KEY: True}
    ]
    assert len(synthesized) == 1


async def test_cancelled_stream_with_incomplete_tool_call_round_trips():
    """A stream cancelled mid-tool-call-args can be reused directly with a new user prompt.

    The partial tool call's args are unparsable; the call is kept verbatim in the interrupted
    response and closed out with a synthesized return.
    """

    received: list[list[ModelMessage]] = []

    async def stream_function(messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        received.append(messages)
        yield {0: DeltaToolCall(name='get_weather')}
        yield {0: DeltaToolCall(json_args='{"city": "Mex')}
        yield 'Let me ch'
        # Never reached: the consumer cancels after the first text chunk.
        yield {0: DeltaToolCall(json_args='ico City"}')}  # pragma: no cover
        yield 'eck.'  # pragma: no cover

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        received.append(messages)
        return ModelResponse(parts=[TextPart('No problem!')])

    agent = Agent(FunctionModel(model_function, stream_function=stream_function))

    @agent.tool_plain
    def get_weather(city: str) -> str:  # pragma: no cover
        raise AssertionError('The interrupted tool call should never execute')

    async with agent.run_stream('What is the weather?') as result:
        async for _ in result.stream_text(delta=True, debounce_by=None):  # pragma: no branch
            break
        await result.cancel()

    messages = result.all_messages()
    interrupted = messages[-1]
    assert isinstance(interrupted, ModelResponse)
    assert interrupted.state == 'interrupted'
    assert interrupted.tool_calls[0].args == '{"city": "Mex'

    result2 = await agent.run('Never mind, just say hi.', message_history=messages)
    assert result2.output == 'No problem!'
    # The incomplete tool call survives verbatim, closed out by a synthesized return.
    assert received[1] == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='What is the weather?', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='get_weather',
                        args='{"city": "Mex',
                        tool_call_id=(tool_call_id := IsSameStr()),
                    ),
                    TextPart(content='Let me ch'),
                ],
                usage=RequestUsage(input_tokens=50, output_tokens=6),
                model_name='function:model_function:stream_function',
                model_id='function:function:model_function:stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
                state='interrupted',
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_weather',
                        content='The tool call was interrupted before a result was produced.',
                        tool_call_id=tool_call_id,
                        metadata={'pydantic_ai_synthesized_tool_return': True},
                        timestamp=IsDatetime(),
                        outcome='interrupted',
                    ),
                    UserPromptPart(content='Never mind, just say hi.', timestamp=IsDatetime()),
                ],
                timestamp=IsDatetime(),
            ),
        ]
    )


async def test_cancelled_stream_with_complete_tool_call_round_trips():
    """An interrupted response whose dangling tool call has complete args gets a synthesized return."""
    received: list[list[ModelMessage]] = []

    async def stream_function(messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        received.append(messages)
        yield {0: DeltaToolCall(name='get_weather', json_args='{"city": "Mexico City"}')}
        yield 'Let me check.'

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        received.append(messages)
        return ModelResponse(parts=[TextPart('No problem!')])

    agent = Agent(FunctionModel(model_function, stream_function=stream_function))

    async with agent.run_stream('What is the weather?') as result:
        async for _ in result.stream_text(delta=True, debounce_by=None):  # pragma: no branch
            break
        await result.cancel()

    messages = result.all_messages()

    result2 = await agent.run('Never mind, just say hi.', message_history=messages)
    assert result2.output == 'No problem!'

    # The dangling call is kept and answered with a synthesized return ahead of the new prompt.
    request = received[1][-1]
    assert isinstance(request, ModelRequest)
    assert request.parts == snapshot(
        [
            ToolReturnPart(
                tool_name='get_weather',
                content='The tool call was interrupted before a result was produced.',
                tool_call_id=IsStr(),
                metadata={'pydantic_ai_synthesized_tool_return': True},
                timestamp=IsDatetime(),
                outcome='interrupted',
            ),
            UserPromptPart(content='Never mind, just say hi.', timestamp=IsDatetime()),
        ]
    )


async def test_interrupted_tool_execution_round_trips():
    """A run that crashes mid-tool-execution leaves a partial request that can be resumed directly."""
    received: list[list[ModelMessage]] = []

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        received.append(messages)
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('get_volume', {'size': 6}, tool_call_id='call_volume'),
                    ToolCallPart('get_mass', {'size': 6}, tool_call_id='call_mass'),
                ]
            )
        return ModelResponse(parts=[TextPart('The volume is 216.')])

    agent = Agent(FunctionModel(model_function))

    @agent.tool_plain(sequential=True)
    def get_volume(size: int) -> int:
        return size**3

    @agent.tool_plain(sequential=True)
    def get_mass(size: int) -> int:
        raise RuntimeError('missing density')

    with capture_run_messages() as messages:
        with pytest.raises(RuntimeError, match='missing density'):
            await agent.run('Calculate volume and mass.')

    result = await agent.run(message_history=messages)
    assert result.output == 'The volume is 216.'

    # The completed tool return is preserved, and the crashed call is closed out after it.
    request = received[1][-1]
    assert isinstance(request, ModelRequest)
    assert request.parts == snapshot(
        [
            ToolReturnPart(
                tool_name='get_volume',
                content=216,
                tool_call_id='call_volume',
                timestamp=IsDatetime(),
            ),
            ToolReturnPart(
                tool_name='get_mass',
                content='The tool call was interrupted before a result was produced.',
                tool_call_id='call_mass',
                metadata={'pydantic_ai_synthesized_tool_return': True},
                timestamp=IsDatetime(),
                outcome='interrupted',
            ),
        ]
    )


async def test_history_processor_output_repaired():
    """Dangling tool calls introduced by a history processor are repaired before the request is sent."""
    received: list[list[ModelMessage]] = []

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        received.append(messages)
        return ModelResponse(parts=[TextPart('All done.')])

    def truncating_processor(messages: list[ModelMessage]) -> list[ModelMessage]:
        return [
            ModelRequest(parts=[UserPromptPart('What is the weather?', timestamp=TS)], timestamp=TS),
            ModelResponse(
                parts=[ToolCallPart('get_weather', {'city': 'Mexico City'}, tool_call_id='call_1')], timestamp=TS
            ),
            *messages[-1:],
        ]

    agent = Agent(FunctionModel(model_function), capabilities=[ProcessHistory(truncating_processor)])

    await agent.run('Explain?')

    assert received[0] == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='What is the weather?', timestamp=TS)], timestamp=TS),
            ModelResponse(
                parts=[ToolCallPart(tool_name='get_weather', args={'city': 'Mexico City'}, tool_call_id='call_1')],
                timestamp=TS,
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_weather',
                        content='The tool call was interrupted before a result was produced.',
                        tool_call_id='call_1',
                        metadata={'pydantic_ai_synthesized_tool_return': True},
                        timestamp=TS,
                        outcome='interrupted',
                    ),
                    UserPromptPart(content='Explain?', timestamp=IsDatetime()),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@dataclass
class _AppendsBeforeTool(AbstractCapability[object]):
    """Appends a user request to the run's history, `ctx.messages`, before each tool call runs (#18841)."""

    async def before_tool_execute(
        self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        ctx.messages.append(ModelRequest(parts=[UserPromptPart('APPENDED')]))
        return args


def _sent(messages: list[ModelMessage]) -> list[tuple[str, object]]:
    """What a model call sent, without timestamps and IDs, to compare a restart with the original run."""
    return [(type(part).__name__, getattr(part, 'content', None)) for message in messages for part in message.parts]


async def test_restarting_from_history_stored_after_a_tool_hook_appended_runs_the_calls():
    """A request appended to `ctx.messages` while the tools ran doesn't close their calls out on a restart (#18841).

    Stored at the node boundary after the tools ran, before their results were, the history ends on the appended
    request. Restarted from it, the run runs the calls again: without the hook it sends what the original run sent
    next, and with it the hook appends once more.
    """
    received: list[list[ModelMessage]] = []
    tool_runs = 0

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        received.append(messages)
        if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[ToolCallPart('t', {}, tool_call_id='call_t')])
        return ModelResponse(parts=[TextPart('done')])

    def make_agent(*capabilities: AbstractCapability[object]) -> Agent:
        agent = Agent(FunctionModel(model_function), capabilities=list(capabilities))

        @agent.tool_plain
        def t() -> str:
            nonlocal tool_runs
            tool_runs += 1
            return 'ok'

        return agent

    stored: list[ModelMessage] | None = None
    async with make_agent(_AppendsBeforeTool()).iter('hi') as run:
        async for node in run:
            if stored is None and Agent.is_model_request_node(node) and len(received) == 1:
                stored = list(run.all_messages())
    assert run.result is not None and run.result.output == 'done'
    assert stored is not None
    assert [type(message).__name__ for message in stored] == ['ModelRequest', 'ModelResponse', 'ModelRequest']
    assert stored[-1].metadata == PAUSE_RECORD
    assert tool_runs == 1
    original_second_call = received[1]

    received.clear()
    restarted = await make_agent().run(message_history=stored)

    assert restarted.output == 'done'
    assert tool_runs == 2
    assert _sent(received[0]) == _sent(original_second_call)
    assert not any(
        isinstance(part, ToolReturnPart) and part.outcome == 'interrupted'
        for message in received[0]
        for part in message.parts
    )

    # Restarted by the same agent, the call's hook runs again with it and appends a second time.
    received.clear()
    restarted = await make_agent(_AppendsBeforeTool()).run(message_history=stored)

    assert restarted.output == 'done'
    assert tool_runs == 3
    sent = _sent(received[0])
    assert sorted(sent) == sorted([*_sent(original_second_call), ('UserPromptPart', 'APPENDED')])
    assert sent.count(('UserPromptPart', 'APPENDED')) == 2


async def test_a_new_prompt_on_history_stored_after_a_tool_hook_appended_raises_until_repaired():
    """A new prompt on that history raises, as on one ending on the response, since its calls can still run (#18841).

    `repair_messages()` closes them out, and the new prompt then goes through.
    """
    stored = [
        ModelRequest(parts=[UserPromptPart('hi')]),
        ModelResponse(parts=[ToolCallPart('t', {}, tool_call_id='call_t')]),
        ModelRequest(parts=[UserPromptPart('APPENDED')], metadata=PAUSE_RECORD),
    ]
    agent, received = capture_agent()

    with pytest.raises(UserError, match='Cannot provide a new user prompt when the message history'):
        await agent.run('Next.', message_history=stored)

    result = await agent.run('Next.', message_history=repair_messages(stored))
    assert result.output == 'All done.'
    assert any(
        isinstance(part, ToolReturnPart) and part.outcome == 'interrupted'
        for message in received[0]
        for part in message.parts
    )


async def test_resuming_a_deferred_pause_after_a_tool_hook_appended_pauses_again():
    """A request a tool hook appended before the pause doesn't abandon the waiting call on a plain resume (#18841)."""
    received: list[list[ModelMessage]] = []
    get_data_runs = 0

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        received.append(messages)
        return ModelResponse(
            parts=[
                ToolCallPart('get_data', {}, tool_call_id='call_data'),
                ToolCallPart('create_file', {'path': 'x'}, tool_call_id='call_file'),
            ]
        )

    agent = Agent(
        FunctionModel(model_function),
        output_type=[str, DeferredToolRequests],
        capabilities=[_AppendsBeforeTool()],
    )

    @agent.tool_plain
    def get_data() -> str:
        nonlocal get_data_runs
        get_data_runs += 1
        return 'data'

    @agent.tool_plain(requires_approval=True)
    def create_file(path: str) -> str:  # pragma: no cover
        return 'created'

    result = await agent.run('Do it.')
    assert isinstance(result.output, DeferredToolRequests)
    message_history = result.all_messages()
    assert [message.metadata for message in message_history[2:]] == [PAUSE_RECORD, PAUSE_RECORD]

    resumed = await agent.run(message_history=message_history)
    assert isinstance(resumed.output, DeferredToolRequests)
    assert [call.tool_call_id for call in resumed.output.approvals] == ['call_file']
    assert len(received) == 1
    assert get_data_runs == 1


def _calls_once(tool_name: str) -> FunctionModel:
    """A model that calls `tool_name` on its first request and answers 'done' on every later one."""
    calls = 0

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name, {}, tool_call_id='call_t')])
        return ModelResponse(parts=[TextPart('done')])

    return FunctionModel(model_function)


async def test_a_history_a_tool_rewrote_otherwise_is_not_marked():
    """Only requests appended after the response are marked: not with a response appended too, or the response gone."""
    agent = Agent(_calls_once('appends_a_response'))

    @agent.tool
    def appends_a_response(ctx: RunContext[object]) -> str:
        ctx.messages.extend(
            [ModelRequest(parts=[UserPromptPart('APPENDED')]), ModelResponse(parts=[TextPart('Noted.')])]
        )
        return 'ok'

    result = await agent.run('hi')
    assert result.output == 'done'
    assert not any(
        isinstance(message, ModelRequest) and message.metadata == PAUSE_RECORD for message in result.all_messages()
    )

    agent = Agent(_calls_once('replaces_the_response'))

    @agent.tool
    def replaces_the_response(ctx: RunContext[object]) -> str:
        response = ctx.messages[-1]
        assert isinstance(response, ModelResponse)
        ctx.messages[-1] = replace(response, parts=list(response.parts))
        ctx.messages.append(ModelRequest(parts=[UserPromptPart('APPENDED')]))
        return 'ok'

    result = await agent.run('hi')
    assert result.output == 'done'
    assert not any(
        isinstance(message, ModelRequest) and message.metadata == PAUSE_RECORD for message in result.all_messages()
    )
