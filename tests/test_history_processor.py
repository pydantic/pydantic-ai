import re
import sys
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, Literal

import pytest

from pydantic_ai import (
    Agent,
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserContent,
    UserPromptPart,
    capture_run_messages,
)
from pydantic_ai.capabilities import FileUnderstanding, HistoryProcessor, Hooks, ProcessHistory, ReinjectSystemPrompt
from pydantic_ai.exceptions import RetryModelRequest, UserError
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RequestUsage

from ._inline_snapshot import snapshot
from .append_only import inject_clock
from .conftest import IsDatetime, IsInstance, IsStr
from .function_model_prefix import HOOK_REWRITES_REQUEST


@pytest.fixture
def received_messages() -> list[ModelMessage]:
    return []


@pytest.fixture
def function_model(received_messages: list[ModelMessage]) -> FunctionModel:
    def capture_model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # Capture the messages that the provider actually receives
        received_messages.clear()
        received_messages.extend(messages)
        return ModelResponse(parts=[TextPart(content='Provider response')])

    async def capture_model_stream_function(messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        received_messages.clear()
        received_messages.extend(messages)
        yield 'hello'

    return FunctionModel(capture_model_function, stream_function=capture_model_stream_function)


async def test_history_processor_public_type(function_model: FunctionModel) -> None:
    """`HistoryProcessor` is publicly importable so consumers can type their own processors."""

    def drop_system_prompts(messages: list[ModelMessage]) -> list[ModelMessage]:
        return [
            replace(m, parts=[p for p in m.parts if not isinstance(p, SystemPromptPart)])
            if isinstance(m, ModelRequest)
            else m
            for m in messages
        ]

    # The public type annotates a processor that is then handed to `ProcessHistory`.
    processor: HistoryProcessor[None] = drop_system_prompts
    agent = Agent(function_model, system_prompt='SYSTEM', capabilities=[ProcessHistory(processor)])

    result = await agent.run('Hello')
    assert result.output == 'Provider response'


async def test_history_processor_no_op(function_model: FunctionModel, received_messages: list[ModelMessage]):
    def no_op_history_processor(messages: list[ModelMessage]) -> list[ModelMessage]:
        return messages

    agent = Agent(function_model, capabilities=[ProcessHistory(no_op_history_processor)])

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Previous question')]),
        ModelResponse(parts=[TextPart(content='Previous answer')]),
    ]

    with capture_run_messages() as captured_messages:
        result = await agent.run('New question', message_history=message_history)

    assert received_messages == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='Previous question', timestamp=IsDatetime())]),
            ModelResponse(parts=[TextPart(content='Previous answer')], timestamp=IsDatetime()),
            ModelRequest(
                parts=[UserPromptPart(content='New question', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='Previous question', timestamp=IsDatetime())]),
            ModelResponse(parts=[TextPart(content='Previous answer')], timestamp=IsDatetime()),
            ModelRequest(
                parts=[UserPromptPart(content='New question', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Provider response')],
                usage=RequestUsage(input_tokens=54, output_tokens=4),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.new_messages() == result.all_messages()[-2:]


async def test_history_processor_run_replaces_message_history(
    function_model: FunctionModel, received_messages: list[ModelMessage]
):
    """Test that the history processor replaces the message history in the state."""

    def process_previous_answers(messages: list[ModelMessage]) -> list[ModelMessage]:
        # Keep the last message (last question) and add a new system prompt
        return messages[-1:] + [ModelRequest(parts=[SystemPromptPart(content='Processed answer')])]

    agent = Agent(function_model, capabilities=[ProcessHistory(process_previous_answers)])

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Question 1')]),
        ModelResponse(parts=[TextPart(content='Answer 1')]),
        ModelRequest(parts=[UserPromptPart(content='Question 2')]),
        ModelResponse(parts=[TextPart(content='Answer 2')]),
    ]

    with capture_run_messages() as captured_messages:
        result = await agent.run('Question 3', message_history=message_history)

    assert received_messages == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Question 3',
                        timestamp=IsDatetime(),
                    ),
                    UserPromptPart(
                        content='<system>Processed answer</system>',
                        timestamp=IsDatetime(),
                    ),
                ],
                timestamp=IsDatetime(),
            )
        ]
    )
    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Question 3', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[SystemPromptPart(content='Processed answer', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Provider response')],
                usage=RequestUsage(input_tokens=54, output_tokens=2),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.new_messages() == result.all_messages()


async def test_history_processor_streaming_replaces_message_history(
    function_model: FunctionModel, received_messages: list[ModelMessage]
):
    """Test that the history processor replaces the message history in the state."""

    def process_previous_answers(messages: list[ModelMessage]) -> list[ModelMessage]:
        # Keep the last message (last question) and add a new system prompt
        return messages[-1:] + [ModelRequest(parts=[SystemPromptPart(content='Processed answer')])]

    agent = Agent(function_model, capabilities=[ProcessHistory(process_previous_answers)])

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Question 1')]),
        ModelResponse(parts=[TextPart(content='Answer 1')]),
        ModelRequest(parts=[UserPromptPart(content='Question 2')]),
        ModelResponse(parts=[TextPart(content='Answer 2')]),
    ]

    with capture_run_messages() as captured_messages:
        async with agent.run_stream('Question 3', message_history=message_history) as result:
            async for _ in result.stream_text():
                pass

    assert received_messages == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Question 3',
                        timestamp=IsDatetime(),
                    ),
                    UserPromptPart(
                        content='<system>Processed answer</system>',
                        timestamp=IsDatetime(),
                    ),
                ],
                timestamp=IsDatetime(),
            )
        ]
    )
    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Question 3', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[SystemPromptPart(content='Processed answer', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='hello')],
                usage=RequestUsage(input_tokens=50, output_tokens=1),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.new_messages() == result.all_messages()


async def test_history_processor_messages_sent_to_provider(
    function_model: FunctionModel, received_messages: list[ModelMessage]
):
    """Test what messages are actually sent to the provider after processing."""

    def capture_messages_processor(messages: list[ModelMessage]) -> list[ModelMessage]:
        # Filter out ModelResponse messages
        return [msg for msg in messages if isinstance(msg, ModelRequest)]

    agent = Agent(function_model, capabilities=[ProcessHistory(capture_messages_processor)])

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Previous question')]),
        ModelResponse(parts=[TextPart(content='Previous answer')]),  # This should be filtered out
    ]

    with capture_run_messages() as captured_messages:
        result = await agent.run('New question', message_history=message_history)

    assert received_messages == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Previous question',
                        timestamp=IsDatetime(),
                    ),
                    UserPromptPart(
                        content='New question',
                        timestamp=IsDatetime(),
                    ),
                ],
                timestamp=IsDatetime(),
            )
        ]
    )
    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='Previous question', timestamp=IsDatetime())]),
            ModelRequest(
                parts=[UserPromptPart(content='New question', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Provider response')],
                usage=RequestUsage(input_tokens=54, output_tokens=2),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.new_messages() == result.all_messages()[-2:]


async def test_multiple_history_processors(function_model: FunctionModel, received_messages: list[ModelMessage]):
    """Test that multiple processors are applied in sequence."""

    def first_processor(messages: list[ModelMessage]) -> list[ModelMessage]:
        # Add a prefix to user prompts
        processed: list[ModelMessage] = []
        for msg in messages:
            if isinstance(msg, ModelRequest):
                new_parts: list[ModelRequestPart] = []
                for part in msg.parts:
                    if isinstance(part, UserPromptPart):  # pragma: no branch
                        new_parts.append(UserPromptPart(content=f'[FIRST] {part.content}'))
                processed.append(ModelRequest(parts=new_parts))
            else:
                processed.append(msg)
        return processed

    def second_processor(messages: list[ModelMessage]) -> list[ModelMessage]:
        # Add another prefix to user prompts
        processed: list[ModelMessage] = []
        for msg in messages:
            if isinstance(msg, ModelRequest):
                new_parts: list[ModelRequestPart] = []
                for part in msg.parts:
                    if isinstance(part, UserPromptPart):  # pragma: no branch
                        new_parts.append(UserPromptPart(content=f'[SECOND] {part.content}'))
                processed.append(ModelRequest(parts=new_parts))
            else:
                processed.append(msg)
        return processed

    agent = Agent(function_model, capabilities=[ProcessHistory(first_processor), ProcessHistory(second_processor)])

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Question')]),
        ModelResponse(parts=[TextPart(content='Answer')]),
    ]

    with capture_run_messages() as captured_messages:
        result = await agent.run('New question', message_history=message_history)
    assert received_messages == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='[SECOND] [FIRST] Question', timestamp=IsDatetime())]),
            ModelResponse(parts=[TextPart(content='Answer')], timestamp=IsDatetime()),
            ModelRequest(
                parts=[UserPromptPart(content='[SECOND] [FIRST] New question', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='[SECOND] [FIRST] Question',
                        timestamp=IsDatetime(),
                    )
                ]
            ),
            ModelResponse(
                parts=[TextPart(content='Answer')],
                timestamp=IsDatetime(),
            ),
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='[SECOND] [FIRST] New question',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Provider response')],
                usage=RequestUsage(input_tokens=57, output_tokens=3),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.new_messages() == result.all_messages()[-2:]


async def test_async_history_processor(function_model: FunctionModel, received_messages: list[ModelMessage]):
    """Test that async processors work."""

    async def async_processor(messages: list[ModelMessage]) -> list[ModelMessage]:
        return [msg for msg in messages if isinstance(msg, ModelRequest)]

    agent = Agent(function_model, capabilities=[ProcessHistory(async_processor)])

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Question 1')]),
        ModelResponse(parts=[TextPart(content='Answer 1')]),  # Should be filtered out
    ]

    with capture_run_messages() as captured_messages:
        result = await agent.run('Question 2', message_history=message_history)
    assert received_messages == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Question 1',
                        timestamp=IsDatetime(),
                    ),
                    UserPromptPart(
                        content='Question 2',
                        timestamp=IsDatetime(),
                    ),
                ],
                timestamp=IsDatetime(),
            )
        ]
    )
    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Question 1',
                        timestamp=IsDatetime(),
                    )
                ]
            ),
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Question 2',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Provider response')],
                usage=RequestUsage(input_tokens=54, output_tokens=2),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.new_messages() == result.all_messages()[-2:]


async def test_sync_history_processor_returning_coroutine(
    function_model: FunctionModel, received_messages: list[ModelMessage]
):
    """A plain `def` (not `async def`) that returns a coroutine must have that coroutine awaited.

    Such a processor is valid per the `HistoryProcessor` type (its members include
    `Callable[[list[ModelMessage]], Awaitable[list[ModelMessage]]]`). It is not an
    `is_async_callable`, so it runs in the executor; the returned coroutine must still be
    awaited or the transformation never takes effect.
    """

    async def _filter_responses(messages: list[ModelMessage]) -> list[ModelMessage]:
        return [msg for msg in messages if isinstance(msg, ModelRequest)]

    def sync_processor_returning_coroutine(messages: list[ModelMessage]) -> Awaitable[list[ModelMessage]]:
        # Plain `def`: returns the coroutine without awaiting it here.
        return _filter_responses(messages)

    agent = Agent(function_model, capabilities=[ProcessHistory(sync_processor_returning_coroutine)])

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Previous question')]),
        ModelResponse(parts=[TextPart(content='Previous answer')]),  # This should be filtered out
    ]

    with capture_run_messages() as captured_messages:
        result = await agent.run('New question', message_history=message_history)

    assert received_messages == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Previous question',
                        timestamp=IsDatetime(),
                    ),
                    UserPromptPart(
                        content='New question',
                        timestamp=IsDatetime(),
                    ),
                ],
                timestamp=IsDatetime(),
            )
        ]
    )
    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='Previous question', timestamp=IsDatetime())]),
            ModelRequest(
                parts=[UserPromptPart(content='New question', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Provider response')],
                usage=RequestUsage(input_tokens=54, output_tokens=2),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.new_messages() == result.all_messages()[-2:]


async def test_sync_history_processor_with_context_returning_coroutine(
    function_model: FunctionModel, received_messages: list[ModelMessage]
):
    """The plain-`def`-returning-coroutine shape must also be awaited for the with-`RunContext` variant."""

    async def _prefix(ctx: RunContext[str], messages: list[ModelMessage]) -> list[ModelMessage]:
        prefix = ctx.deps
        return [
            ModelRequest(
                parts=[
                    UserPromptPart(content=f'{prefix}: {part.content}') if isinstance(part, UserPromptPart) else part
                    for part in msg.parts
                ]
            )
            if isinstance(msg, ModelRequest)
            else msg
            for msg in messages
        ]

    def sync_context_processor_returning_coroutine(
        ctx: RunContext[str], messages: list[ModelMessage]
    ) -> Awaitable[list[ModelMessage]]:
        # Plain `def`: returns the coroutine without awaiting it here.
        return _prefix(ctx, messages)

    agent = Agent(
        function_model,
        capabilities=[ProcessHistory(sync_context_processor_returning_coroutine)],
        deps_type=str,
    )
    with capture_run_messages() as captured_messages:
        result = await agent.run('test', deps='PREFIX')

    assert received_messages == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='PREFIX: test',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            )
        ]
    )
    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='PREFIX: test',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Provider response')],
                usage=RequestUsage(input_tokens=52, output_tokens=2),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.new_messages() == result.all_messages()[-2:]


async def test_history_processor_on_streamed_run(function_model: FunctionModel, received_messages: list[ModelMessage]):
    """Test that history processors work on streamed runs."""

    async def async_processor(messages: list[ModelMessage]) -> list[ModelMessage]:
        return [msg for msg in messages if isinstance(msg, ModelRequest)]

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Question 1')]),
        ModelResponse(parts=[TextPart(content='Answer 1')]),
    ]

    agent = Agent(function_model, capabilities=[ProcessHistory(async_processor)])
    with capture_run_messages() as captured_messages:
        async with agent.iter('Question 2', message_history=message_history) as run:
            async for node in run:
                if agent.is_model_request_node(node):
                    async with node.stream(run.ctx) as stream:
                        async for _ in stream.stream_response(debounce_by=None):
                            ...

    result = run.result
    assert result is not None
    assert received_messages == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Question 1',
                        timestamp=IsDatetime(),
                    ),
                    UserPromptPart(
                        content='Question 2',
                        timestamp=IsDatetime(),
                    ),
                ],
                timestamp=IsDatetime(),
            )
        ]
    )
    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Question 1',
                        timestamp=IsDatetime(),
                    )
                ]
            ),
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Question 2',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='hello')],
                usage=RequestUsage(input_tokens=50, output_tokens=1),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.new_messages() == result.all_messages()[-2:]


async def test_history_processor_with_context(function_model: FunctionModel, received_messages: list[ModelMessage]):
    """Test history processor that takes RunContext."""

    def context_processor(ctx: RunContext[str], messages: list[ModelMessage]) -> list[ModelMessage]:
        # Access deps from context
        prefix = ctx.deps
        processed: list[ModelMessage] = []
        for msg in messages:
            if isinstance(msg, ModelRequest):
                new_parts: list[ModelRequestPart] = []
                for part in msg.parts:
                    if isinstance(part, UserPromptPart):
                        new_parts.append(UserPromptPart(content=f'{prefix}: {part.content}'))
                    else:
                        new_parts.append(part)  # pragma: no cover
                processed.append(ModelRequest(parts=new_parts))
            else:
                processed.append(msg)  # pragma: no cover
        return processed

    agent = Agent(function_model, capabilities=[ProcessHistory(context_processor)], deps_type=str)
    with capture_run_messages() as captured_messages:
        result = await agent.run('test', deps='PREFIX')

    assert received_messages == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='PREFIX: test',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            )
        ]
    )
    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='PREFIX: test',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Provider response')],
                usage=RequestUsage(input_tokens=52, output_tokens=2),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.new_messages() == result.all_messages()[-2:]


@pytest.mark.skipif(sys.version_info < (3, 12), reason='PEP 695 type alias syntax requires Python 3.12+')
async def test_history_processor_with_type_alias_context(
    function_model: FunctionModel, create_module: Callable[[str], Any]
):
    """Test history processor whose context parameter uses a PEP 695 alias of `RunContext`."""
    mod = create_module("""
from pydantic_ai import RunContext
from pydantic_ai.messages import ModelMessage

type Ctx = RunContext[str]

seen_deps: list[str] = []


def context_processor(ctx: Ctx, messages: list[ModelMessage]) -> list[ModelMessage]:
    seen_deps.append(ctx.deps)
    return messages
    """)

    agent = Agent(function_model, capabilities=[ProcessHistory(mod.context_processor)], deps_type=str)
    result = await agent.run('test', deps='PREFIX')

    assert mod.seen_deps == ['PREFIX']
    assert result.output == 'Provider response'


async def test_history_processor_with_annotated_context(
    function_model: FunctionModel, create_module: Callable[[str], Any]
):
    """Test history processor whose context parameter is annotated `Annotated[RunContext[str], ...]`.

    `RunContext` classification is a local signature check when the processor is built, so a
    recorded model response adds no coverage; this is not a VCR test.
    """
    mod = create_module("""
from typing import Annotated

from pydantic_ai import RunContext
from pydantic_ai.messages import ModelMessage

seen_deps: list[str] = []


def context_processor(ctx: Annotated[RunContext[str], 'meta'], messages: list[ModelMessage]) -> list[ModelMessage]:
    seen_deps.append(ctx.deps)
    return messages
    """)

    agent = Agent(function_model, capabilities=[ProcessHistory(mod.context_processor)], deps_type=str)
    result = await agent.run('test', deps='PREFIX')

    assert mod.seen_deps == ['PREFIX']
    assert result.output == 'Provider response'


@pytest.mark.skipif(sys.version_info < (3, 12), reason='PEP 695 type alias syntax requires Python 3.12+')
async def test_history_processor_with_alias_of_annotated_context(
    function_model: FunctionModel, create_module: Callable[[str], Any]
):
    """Test history processor whose context parameter uses a PEP 695 alias of `Annotated[RunContext[str], ...]`.

    `RunContext` classification is a local signature check when the processor is built, so a
    recorded model response adds no coverage; this is not a VCR test.
    """
    mod = create_module("""
from typing import Annotated

from pydantic_ai import RunContext
from pydantic_ai.messages import ModelMessage

type Ctx = Annotated[RunContext[str], 'meta']

seen_deps: list[str] = []


def context_processor(ctx: Ctx, messages: list[ModelMessage]) -> list[ModelMessage]:
    seen_deps.append(ctx.deps)
    return messages
    """)

    agent = Agent(function_model, capabilities=[ProcessHistory(mod.context_processor)], deps_type=str)
    result = await agent.run('test', deps='PREFIX')

    assert mod.seen_deps == ['PREFIX']
    assert result.output == 'Provider response'


async def test_history_processor_with_context_async(
    function_model: FunctionModel, received_messages: list[ModelMessage]
):
    """Test async history processor that takes RunContext."""

    async def async_context_processor(ctx: RunContext[Any], messages: list[ModelMessage]) -> list[ModelMessage]:
        return messages[-1:]  # Keep only the last message

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Question 1')]),
        ModelResponse(parts=[TextPart(content='Answer 1')]),
        ModelRequest(parts=[UserPromptPart(content='Question 2')]),
        ModelResponse(parts=[TextPart(content='Answer 2')]),
    ]

    agent = Agent(function_model, capabilities=[ProcessHistory(async_context_processor)])
    with capture_run_messages() as captured_messages:
        result = await agent.run('Question 3', message_history=message_history)

    assert received_messages == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Question 3',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            )
        ]
    )
    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Question 3',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Provider response')],
                usage=RequestUsage(input_tokens=52, output_tokens=2),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.new_messages() == result.all_messages()[-2:]


async def test_history_processor_mixed_signatures(function_model: FunctionModel, received_messages: list[ModelMessage]):
    """Test mixing processors with and without context."""

    def simple_processor(messages: list[ModelMessage]) -> list[ModelMessage]:
        # Filter out responses
        return [msg for msg in messages if isinstance(msg, ModelRequest)]

    def context_processor(ctx: RunContext[Any], messages: list[ModelMessage]) -> list[ModelMessage]:
        # Add prefix based on deps
        prefix = getattr(ctx.deps, 'prefix', 'DEFAULT')
        processed: list[ModelMessage] = []
        for msg in messages:
            if isinstance(msg, ModelRequest):
                new_parts: list[ModelRequestPart] = []
                for part in msg.parts:
                    if isinstance(part, UserPromptPart):
                        new_parts.append(UserPromptPart(content=f'{prefix}: {part.content}'))
                    else:
                        new_parts.append(part)  # pragma: no cover
                processed.append(ModelRequest(parts=new_parts))
            else:
                processed.append(msg)  # pragma: no cover
        return processed

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Question 1')]),
        ModelResponse(parts=[TextPart(content='Answer 1')]),
    ]

    # Create deps with prefix attribute
    class Deps:
        prefix = 'TEST'

    agent = Agent(
        function_model,
        capabilities=[ProcessHistory(simple_processor), ProcessHistory(context_processor)],
        deps_type=Deps,
    )
    with capture_run_messages() as captured_messages:
        result = await agent.run('Question 2', message_history=message_history, deps=Deps())

    # Should have filtered responses and added prefix
    assert received_messages == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='TEST: Question 1',
                        timestamp=IsDatetime(),
                    ),
                    UserPromptPart(
                        content='TEST: Question 2',
                        timestamp=IsDatetime(),
                    ),
                ],
                timestamp=IsDatetime(),
            )
        ]
    )
    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='TEST: Question 1',
                        timestamp=IsDatetime(),
                    )
                ]
            ),
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='TEST: Question 2',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Provider response')],
                usage=RequestUsage(input_tokens=56, output_tokens=2),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.new_messages() == result.all_messages()[-2:]


async def test_history_processor_replace_messages(function_model: FunctionModel, received_messages: list[ModelMessage]):
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Original message')]),
        ModelResponse(parts=[TextPart(content='Original response')]),
        ModelRequest(parts=[UserPromptPart(content='Original followup')]),
    ]

    def return_new_history(messages: list[ModelMessage]) -> list[ModelMessage]:
        return [
            ModelRequest(parts=[UserPromptPart(content='Modified message')]),
        ]

    agent = Agent(function_model, capabilities=[ProcessHistory(return_new_history)])

    with capture_run_messages() as captured_messages:
        result = await agent.run('foobar', message_history=history)

    assert received_messages == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Modified message',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            )
        ]
    )
    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Modified message',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Provider response')],
                usage=RequestUsage(input_tokens=52, output_tokens=2),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.new_messages() == result.all_messages()[-2:]


async def test_history_processor_empty_history(function_model: FunctionModel, received_messages: list[ModelMessage]):
    def return_new_history(messages: list[ModelMessage]) -> list[ModelMessage]:
        return []

    agent = Agent(function_model, capabilities=[ProcessHistory(return_new_history)])

    with pytest.raises(UserError, match=re.escape('Processed history cannot be empty.')):
        await agent.run('foobar')


async def test_history_processor_history_ending_in_response(
    function_model: FunctionModel, received_messages: list[ModelMessage]
):
    def return_new_history(messages: list[ModelMessage]) -> list[ModelMessage]:
        return [ModelResponse(parts=[TextPart(content='Provider response')])]

    agent = Agent(function_model, capabilities=[ProcessHistory(return_new_history)])

    with pytest.raises(UserError, match=re.escape('Processed history must end with a `ModelRequest`.')):
        await agent.run('foobar')


async def test_callable_class_history_processor_no_op(
    function_model: FunctionModel, received_messages: list[ModelMessage]
):
    class NoOpHistoryProcessor:
        def __call__(self, messages: list[ModelMessage]) -> list[ModelMessage]:
            return messages

    agent = Agent(function_model, capabilities=[ProcessHistory(NoOpHistoryProcessor())])

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Previous question')]),
        ModelResponse(parts=[TextPart(content='Previous answer')]),
    ]

    with capture_run_messages() as captured_messages:
        result = await agent.run('New question', message_history=message_history)

    assert received_messages == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='Previous question', timestamp=IsDatetime())]),
            ModelResponse(parts=[TextPart(content='Previous answer')], timestamp=IsDatetime()),
            ModelRequest(
                parts=[UserPromptPart(content='New question', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='Previous question', timestamp=IsDatetime())]),
            ModelResponse(parts=[TextPart(content='Previous answer')], timestamp=IsDatetime()),
            ModelRequest(
                parts=[UserPromptPart(content='New question', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Provider response')],
                usage=RequestUsage(input_tokens=54, output_tokens=4),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.new_messages() == result.all_messages()[-2:]


async def test_callable_class_history_processor_with_ctx_no_op(
    function_model: FunctionModel, received_messages: list[ModelMessage]
):
    class NoOpHistoryProcessorWithCtx:
        def __call__(self, _: RunContext, messages: list[ModelMessage]) -> list[ModelMessage]:
            return messages

    agent = Agent(function_model, capabilities=[ProcessHistory(NoOpHistoryProcessorWithCtx())])

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Previous question')]),
        ModelResponse(parts=[TextPart(content='Previous answer')]),
    ]

    with capture_run_messages() as captured_messages:
        result = await agent.run('New question', message_history=message_history)

    assert received_messages == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='Previous question', timestamp=IsDatetime())]),
            ModelResponse(parts=[TextPart(content='Previous answer')], timestamp=IsDatetime()),
            ModelRequest(
                parts=[UserPromptPart(content='New question', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='Previous question', timestamp=IsDatetime())]),
            ModelResponse(parts=[TextPart(content='Previous answer')], timestamp=IsDatetime()),
            ModelRequest(
                parts=[UserPromptPart(content='New question', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Provider response')],
                usage=RequestUsage(input_tokens=54, output_tokens=4),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.new_messages() == result.all_messages()[-2:]


async def test_new_messages_index_during_iter_with_pruning():
    """
    When a pruning history processor removes the initial user prompt during
    a multi-step tool calling run, new_messages() should still return all
    messages generated in this run.
    """

    def keep_last_2(messages: list[ModelMessage]) -> list[ModelMessage]:
        return messages[-2:] if len(messages) > 2 else messages

    call_count = 0

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id='tool_call_1')],
            )
        return ModelResponse(parts=[TextPart(content='done')])

    agent = Agent(model=FunctionModel(model_function, model_name='test'), capabilities=[ProcessHistory(keep_last_2)])

    @agent.tool
    async def my_tool(ctx: RunContext) -> str:
        return 'tool executed'

    with capture_run_messages() as captured_messages:
        async with agent.iter('start') as run:
            async for _ in run:
                pass

    result = run.result
    assert result is not None

    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelResponse(
                parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=51, output_tokens=2),
                model_name='test',
                model_id='function:test',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='my_tool',
                        content='tool executed',
                        tool_call_id=IsStr(),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=52, output_tokens=3),
                model_name='test',
                model_id='function:test',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.new_messages() == result.all_messages()


async def test_new_messages_index_during_iter_with_pruning_and_history():
    """
    When running with prior message_history and a pruning history processor
    that progressively removes older messages during a multi-step tool calling
    run, new_messages() should return only the messages from the current run,
    excluding the pruned history.
    """

    def keep_last_2(messages: list[ModelMessage]) -> list[ModelMessage]:
        return messages[-2:] if len(messages) > 2 else messages

    call_count = 0

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id='tool_call_1')],
            )
        return ModelResponse(parts=[TextPart(content='done')])

    agent = Agent(model=FunctionModel(model_function, model_name='test'), capabilities=[ProcessHistory(keep_last_2)])

    @agent.tool
    async def my_tool(ctx: RunContext) -> str:
        return 'tool executed'

    history = [
        ModelRequest(parts=[UserPromptPart(content='Old message 1')]),
        ModelResponse(parts=[TextPart(content='Old response 1')]),
    ]

    with capture_run_messages() as captured_messages:
        async with agent.iter('start', message_history=history) as run:
            async for _ in run:
                pass

    result = run.result
    assert result is not None

    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelResponse(
                parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=51, output_tokens=5),
                model_name='test',
                model_id='function:test',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='my_tool',
                        content='tool executed',
                        tool_call_id=IsStr(),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=52, output_tokens=3),
                model_name='test',
                model_id='function:test',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.new_messages() == result.all_messages()


async def test_history_processor_reorder_old_new(function_model: FunctionModel, received_messages: list[ModelMessage]):
    """
    When a history processor reorders old and new messages, the old history
    message receives the current run_id, so new_messages() treats it as
    part of the current run and includes it in the result.
    """

    def swap_last_two(messages: list[ModelMessage]) -> list[ModelMessage]:
        return messages[:-2] + messages[-2:][::-1]

    agent = Agent(function_model, capabilities=[ProcessHistory(swap_last_two)])

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Old question')]),
    ]

    with capture_run_messages() as captured_messages:
        result = await agent.run('New question', message_history=message_history)

    assert received_messages == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='New question', timestamp=IsDatetime()),
                    UserPromptPart(content='Old question', timestamp=IsDatetime()),
                ],
                timestamp=IsDatetime(),
            )
        ]
    )

    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='New question', timestamp=IsDatetime()),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    UserPromptPart(content='Old question', timestamp=IsDatetime()),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Provider response')],
                usage=RequestUsage(input_tokens=54, output_tokens=2),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    assert result.new_messages() == result.all_messages()


async def test_history_processor_injects_into_new_stream(
    function_model: FunctionModel, received_messages: list[ModelMessage]
):
    """
    When a history processor injects a new message tagged with the current
    run_id into the message list, new_messages() should include the injected
    message alongside the other messages from this run.
    """

    def inject_middle(ctx: RunContext[Any], messages: list[ModelMessage]) -> list[ModelMessage]:
        return (
            messages[:-1]
            + [ModelRequest(parts=[UserPromptPart(content='Inserted')], run_id=ctx.run_id)]
            + messages[-1:]
        )

    agent = Agent(function_model, capabilities=[ProcessHistory(inject_middle)])

    message_history = [ModelRequest(parts=[UserPromptPart(content='Old')])]

    with capture_run_messages() as captured_messages:
        result = await agent.run('New question', message_history=message_history)

    assert received_messages == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='Old', timestamp=IsDatetime()),
                    UserPromptPart(content='Inserted', timestamp=IsDatetime()),
                    UserPromptPart(content='New question', timestamp=IsDatetime()),
                ],
                timestamp=IsDatetime(),
            )
        ]
    )

    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='Old', timestamp=IsDatetime()),
                ]
            ),
            ModelRequest(
                parts=[
                    UserPromptPart(content='Inserted', timestamp=IsDatetime()),
                ],
                run_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    UserPromptPart(content='New question', timestamp=IsDatetime()),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Provider response')],
                usage=RequestUsage(input_tokens=54, output_tokens=2),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    new_msgs = result.new_messages()
    assert new_msgs == result.all_messages()[1:]


async def test_history_processor_injects_without_run_id_before_current_run(
    function_model: FunctionModel, received_messages: list[ModelMessage]
):
    """
    When a history processor injects a message without a run_id before the
    current run, new_messages() should exclude the injected message and only
    return messages that belong to the current run.
    """

    def inject_middle_without_run_id(messages: list[ModelMessage]) -> list[ModelMessage]:
        return messages[:-1] + [ModelRequest(parts=[UserPromptPart(content='Inserted')])] + messages[-1:]

    agent = Agent(function_model, capabilities=[ProcessHistory(inject_middle_without_run_id)])

    message_history = [ModelRequest(parts=[UserPromptPart(content='Old')])]

    with capture_run_messages() as captured_messages:
        result = await agent.run('New question', message_history=message_history)

    assert received_messages == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='Old', timestamp=IsDatetime()),
                    UserPromptPart(content='Inserted', timestamp=IsDatetime()),
                    UserPromptPart(content='New question', timestamp=IsDatetime()),
                ],
                timestamp=IsDatetime(),
            )
        ]
    )

    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='Old', timestamp=IsDatetime()),
                ]
            ),
            ModelRequest(
                parts=[
                    UserPromptPart(content='Inserted', timestamp=IsDatetime()),
                ]
            ),
            ModelRequest(
                parts=[
                    UserPromptPart(content='New question', timestamp=IsDatetime()),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Provider response')],
                usage=RequestUsage(input_tokens=54, output_tokens=2),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.new_messages() == result.all_messages()[2:]


async def test_history_processor_overrides_run_id_uses_response_as_new_messages(function_model: FunctionModel):
    """
    When a history processor overwrites the run_id on all messages,
    new_messages() should fall back to returning only the model response
    appended after processing.
    """

    def override_run_id(ctx: RunContext[Any], messages: list[ModelMessage]) -> list[ModelMessage]:
        override = f'{ctx.run_id}-override'
        for message in messages:
            message.run_id = override
        return messages

    agent = Agent(function_model, capabilities=[ProcessHistory(override_run_id)])

    message_history = [ModelRequest(parts=[UserPromptPart(content='Old')])]

    with capture_run_messages() as captured_messages:
        result = await agent.run('New question', message_history=message_history)

    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='Old', timestamp=IsDatetime()),
                ],
                run_id=IsStr(regex='.+-override'),
            ),
            ModelRequest(
                parts=[
                    UserPromptPart(content='New question', timestamp=IsDatetime()),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(regex='.+-override'),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Provider response')],
                usage=RequestUsage(input_tokens=53, output_tokens=2),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    assert result.new_messages() == result.all_messages()[-1:]


async def test_history_processor_resuming_without_prompt(
    function_model: FunctionModel, received_messages: list[ModelMessage]
):
    """
    When running without a user prompt (resuming from history), new_messages()
    should exclude the request supplied via message_history even when that
    request gets the current run_id.
    """

    def prepend_summary(messages: list[ModelMessage]) -> list[ModelMessage]:
        return [ModelRequest(parts=[SystemPromptPart(content='History summary')]), *messages]

    agent = Agent(function_model, capabilities=[ProcessHistory(prepend_summary)])

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Original prompt')]),
    ]

    with capture_run_messages() as captured_messages:
        result = await agent.run(message_history=message_history)

    assert received_messages == snapshot(
        [
            ModelRequest(
                parts=[
                    SystemPromptPart(
                        content='History summary',
                        timestamp=IsDatetime(),
                    ),
                    UserPromptPart(
                        content='Original prompt',
                        timestamp=IsDatetime(),
                    ),
                ],
                timestamp=IsDatetime(),
            )
        ]
    )
    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    SystemPromptPart(
                        content='History summary',
                        timestamp=IsDatetime(),
                    )
                ]
            ),
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Original prompt',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Provider response')],
                usage=RequestUsage(input_tokens=54, output_tokens=2),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.new_messages() == result.all_messages()[-1:]


async def test_resuming_without_prompt_with_tool_calls_excludes_resumed_request():
    """
    When resuming without a user prompt and the model enters a tool-call loop,
    new_messages() should exclude the resumed history request even though it
    gets the current run_id.
    """

    call_count = 0

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id='tool_call_1')],
            )
        return ModelResponse(parts=[TextPart(content='done')])

    agent = Agent(model=FunctionModel(model_function, model_name='test'))

    @agent.tool
    async def my_tool(_ctx: RunContext) -> str:
        return 'tool executed'

    with capture_run_messages() as captured_messages:
        result = await agent.run(message_history=[ModelRequest(parts=[UserPromptPart(content='Original prompt')])])

    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Original prompt', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id='tool_call_1')],
                usage=RequestUsage(input_tokens=52, output_tokens=2),
                model_name='test',
                model_id='function:test',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='my_tool',
                        content='tool executed',
                        tool_call_id='tool_call_1',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=54, output_tokens=3),
                model_name='test',
                model_id='function:test',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    assert result.new_messages() == result.all_messages()[1:]


async def test_resuming_without_prompt_excludes_request_with_different_run_id(
    function_model: FunctionModel, received_messages: list[ModelMessage]
):
    """
    When running without a user prompt and the resumed request already has a
    run_id from a *previous* run, new_messages() should exclude it — only
    messages stamped with the current run_id should be returned.
    """
    previous_run_id = str(uuid.uuid4())

    agent = Agent(function_model)

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Earlier question')]),
        ModelResponse(parts=[TextPart(content='Earlier answer')]),
        ModelRequest(
            parts=[UserPromptPart(content='Previous run prompt')],
            run_id=previous_run_id,
        ),
    ]

    with capture_run_messages() as captured_messages:
        result = await agent.run(message_history=message_history)

    assert received_messages == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='Earlier question', timestamp=IsDatetime())]),
            ModelResponse(parts=[TextPart(content='Earlier answer')], timestamp=IsDatetime()),
            ModelRequest(
                parts=[UserPromptPart(content='Previous run prompt', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=previous_run_id,
                conversation_id=IsStr(),
            ),
        ]
    )

    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='Earlier question', timestamp=IsDatetime())]),
            ModelResponse(parts=[TextPart(content='Earlier answer')], timestamp=IsDatetime()),
            ModelRequest(
                parts=[UserPromptPart(content='Previous run prompt', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=previous_run_id,
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Provider response')],
                usage=RequestUsage(input_tokens=55, output_tokens=4),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    # The resumed request has a run_id from a different run: excluded from new_messages().
    assert result.new_messages() == result.all_messages()[-1:]
    assert result.new_messages()[0].run_id != previous_run_id


async def test_history_processor_deepcopy_resuming_without_prompt(
    function_model: FunctionModel, received_messages: list[ModelMessage]
):
    """
    When a history processor deep-copies messages (breaking object identity),
    new_messages() should still exclude the resumed request supplied via
    message_history.
    """

    def deepcopy_processor(messages: list[ModelMessage]) -> list[ModelMessage]:
        return deepcopy(messages)

    agent = Agent(function_model, capabilities=[ProcessHistory(deepcopy_processor)])

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Original prompt')]),
    ]

    with capture_run_messages() as captured_messages:
        result = await agent.run(message_history=message_history)

    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Original prompt',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Provider response')],
                usage=RequestUsage(input_tokens=52, output_tokens=2),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    assert result.new_messages() == result.all_messages()[-1:]


async def test_history_processor_rebuild_resuming_without_prompt(
    function_model: FunctionModel, received_messages: list[ModelMessage]
):
    """
    When a history processor rebuilds `ModelRequest` instances with equivalent
    values, new_messages() should still exclude the resumed request supplied
    via message_history.
    """

    def rebuild_processor(messages: list[ModelMessage]) -> list[ModelMessage]:
        rebuilt_messages: list[ModelMessage] = []
        for message in messages:
            if isinstance(message, ModelRequest):
                rebuilt_messages.append(
                    ModelRequest(
                        parts=list(message.parts),
                        timestamp=message.timestamp,
                        instructions=message.instructions,
                        run_id=message.run_id,
                        metadata=message.metadata.copy() if message.metadata is not None else None,
                    )
                )
            else:
                rebuilt_messages.append(message)
        return rebuilt_messages

    agent = Agent(function_model, capabilities=[ProcessHistory(rebuild_processor)])

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Old question')]),
        ModelResponse(parts=[TextPart(content='Old answer')]),
        ModelRequest(parts=[UserPromptPart(content='Original prompt')]),
    ]

    with capture_run_messages() as captured_messages:
        result = await agent.run(message_history=message_history)

    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Old question',
                        timestamp=IsDatetime(),
                    )
                ],
            ),
            ModelResponse(
                parts=[TextPart(content='Old answer')],
                timestamp=IsDatetime(),
            ),
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Original prompt',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Provider response')],
                usage=RequestUsage(input_tokens=54, output_tokens=4),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    assert result.new_messages() == result.all_messages()[-1:]


async def test_history_processor_replace_resumed_request_excludes_resumed_request(
    function_model: FunctionModel, received_messages: list[ModelMessage]
):
    """
    When a history processor replaces the resumed request with completely different content,
    new_messages() still excludes it. The full rewrite defeats both the object identity and value
    matches, so the pinned-position fallback is what keeps it excluded. This is consistent with the
    other (non-resumed) request the same processor replaces, which is likewise prior context: a
    processor's transient reshaping of prior context is not a new message to persist.
    """

    def replace_all_requests(messages: list[ModelMessage]) -> list[ModelMessage]:
        rebuilt: list[ModelMessage] = []
        for msg in messages:
            if isinstance(msg, ModelRequest):
                rebuilt.append(
                    ModelRequest(
                        parts=[UserPromptPart(content='Replaced content')],
                        timestamp=msg.timestamp,
                        run_id=msg.run_id,
                    )
                )
            else:
                rebuilt.append(msg)
        return rebuilt

    agent = Agent(function_model, capabilities=[ProcessHistory(replace_all_requests)])

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Old question')]),
        ModelResponse(parts=[TextPart(content='Old answer')]),
        ModelRequest(parts=[UserPromptPart(content='Original prompt')]),
    ]

    with capture_run_messages() as captured_messages:
        result = await agent.run(message_history=message_history)

    assert captured_messages == result.all_messages()
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Replaced content',
                        timestamp=IsDatetime(),
                    )
                ],
            ),
            ModelResponse(
                parts=[TextPart(content='Old answer')],
                timestamp=IsDatetime(),
            ),
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Replaced content',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Provider response')],
                usage=RequestUsage(input_tokens=54, output_tokens=4),
                model_name='function:capture_model_function:capture_model_stream_function',
                model_id='function:function:capture_model_function:capture_model_stream_function',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    # The resumed request is excluded via the position fallback even though the processor rebuilt
    # it with the current run_id and different content; only the model response is new.
    assert result.new_messages() == result.all_messages()[-1:]


async def test_reinject_system_prompt_resuming_without_prompt_excludes_resumed_request(
    function_model: FunctionModel, received_messages: list[ModelMessage]
):
    """
    System-prompt reinjection (the UI adapters' default with `manage_system_prompt='server'`)
    rebuilds the first request via `replace(...)`, prepending a `SystemPromptPart`. When
    resuming without a new user prompt on the first turn, that first request *is* the resumed
    request, so the rewrite changes both its identity and its `parts`. It must still be treated
    as prior context and excluded from new_messages(). Regression test for the turn-1 leak in
    https://github.com/pydantic/pydantic-ai/issues/6025.
    """

    agent = Agent(
        function_model,
        system_prompt='Server prompt',
        capabilities=[ReinjectSystemPrompt(replace_existing=True)],
    )

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Original prompt')]),
    ]

    with capture_run_messages() as captured_messages:
        result = await agent.run(message_history=message_history)

    # The model received the resumed request with the server prompt reinjected into it.
    assert received_messages == snapshot(
        [
            ModelRequest(
                parts=[
                    SystemPromptPart(content='Server prompt', timestamp=IsDatetime()),
                    UserPromptPart(content='Original prompt', timestamp=IsDatetime()),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            )
        ]
    )
    assert captured_messages == result.all_messages()
    # The reinjected resumed request is excluded; only the model response is new.
    assert result.new_messages() == result.all_messages()[-1:]


async def test_history_processor_mutates_resumed_request_excludes_resumed_request(
    function_model: FunctionModel, received_messages: list[ModelMessage]
):
    """
    A history processor that rebuilds the trailing resumed request with any changed field
    (here `metadata`) must not leak it into new_messages(). Re-matching the request by value
    would fail on the changed field and fall back to run_id detection — which the framework
    stamps on the resumed request — leaking it. Tracking the boundary by position excludes it
    regardless of the rewrite. Covers the generalized leak described in
    https://github.com/pydantic/pydantic-ai/issues/6025.
    """

    def touch_request_metadata(messages: list[ModelMessage]) -> list[ModelMessage]:
        rebuilt: list[ModelMessage] = []
        for message in messages:
            if isinstance(message, ModelRequest):
                rebuilt.append(replace(message, metadata={'touched': True}))
            else:
                rebuilt.append(message)
        return rebuilt

    agent = Agent(function_model, capabilities=[ProcessHistory(touch_request_metadata)])

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Earlier question')]),
        ModelResponse(parts=[TextPart(content='Earlier answer')]),
        ModelRequest(parts=[UserPromptPart(content='Original prompt')]),
    ]

    with capture_run_messages() as captured_messages:
        result = await agent.run(message_history=message_history)

    assert captured_messages == result.all_messages()
    # The resumed request reached the model carrying the mutated metadata...
    assert result.all_messages()[-2].metadata == snapshot({'touched': True})
    # ...but it is still excluded from new_messages(): only the model response is new.
    assert result.new_messages() == result.all_messages()[-1:]


def _user_request_present(messages: list[ModelMessage]) -> bool:
    return any(isinstance(m, ModelRequest) and any(isinstance(p, UserPromptPart) for p in m.parts) for m in messages)


async def test_reinject_system_prompt_resumed_tool_loop_excludes_resumed_request():
    """
    System-prompt reinjection rebuilds the resumed request in place on *every* step of a
    multi-step resumed run (a tool-call loop). The resumed request must stay excluded from
    new_messages() across all steps, while every message produced this run is included.
    The pinned boundary is translated per step so the in-place rebuild never leaks it.
    """

    call_count = 0

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id='tool_call_1')])
        return ModelResponse(parts=[TextPart(content='done')])

    agent = Agent(
        model=FunctionModel(model_function, model_name='test'),
        system_prompt='Server prompt',
        capabilities=[ReinjectSystemPrompt(replace_existing=True)],
    )

    @agent.tool
    async def my_tool(_ctx: RunContext) -> str:
        return 'tool executed'

    with capture_run_messages() as captured_messages:
        result = await agent.run(message_history=[ModelRequest(parts=[UserPromptPart(content='Original prompt')])])

    assert captured_messages == result.all_messages()
    # The reinjected resumed request stays excluded; everything produced this run is new.
    assert result.new_messages() == result.all_messages()[1:]
    assert not _user_request_present(result.new_messages())


@pytest.mark.parametrize('tool_calls', [0, 1])
@pytest.mark.parametrize('replace_existing', [False, True])
async def test_reinject_system_prompt_resumed_run_keeps_messages_a_hook_enqueues(
    replace_existing: bool, tool_calls: int
):
    """
    A `before_model_request` hook's `'asap'` content is appended after the request being prepared, on every
    step. With system-prompt reinjection rebuilding the resumed request, the boundary falls back to its
    position, which must not count those appended messages as ones before the resumed request.
    """

    call_count = 0

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count <= tool_calls:
            return ModelResponse(
                parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id=f'tool_call_{call_count}')]
            )
        return ModelResponse(parts=[TextPart(content='done')])

    async def remind(ctx: RunContext, request_context: ModelRequestContext) -> ModelRequestContext:
        ctx.enqueue('Reminder: be brief.')
        return request_context

    agent = Agent(
        model=FunctionModel(model_function, model_name='test'),
        system_prompt='Server prompt',
        capabilities=[ReinjectSystemPrompt(replace_existing=replace_existing), Hooks(before_model_request=remind)],
    )

    @agent.tool
    async def my_tool(_ctx: RunContext) -> str:
        return 'tool executed'

    result = await agent.run(message_history=[ModelRequest(parts=[UserPromptPart(content='Original prompt')])])

    assert result.new_messages() == result.all_messages()[1:]
    # Keyed by `tool_calls` only: `replace_existing` changes the resumed request, which isn't new.
    expected_new_messages: dict[int, list[ModelMessage]] = {
        0: snapshot(
            [
                ModelRequest(
                    parts=[UserPromptPart(content='Reminder: be brief.', timestamp=IsDatetime())],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[TextPart(content='done')],
                    usage=RequestUsage(input_tokens=58, output_tokens=1),
                    model_name='test',
                    model_id='function:test',
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        ),
        1: snapshot(
            [
                ModelRequest(
                    parts=[UserPromptPart(content='Reminder: be brief.', timestamp=IsDatetime())],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id='tool_call_1')],
                    usage=RequestUsage(input_tokens=58, output_tokens=2),
                    model_name='test',
                    model_id='function:test',
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='my_tool',
                            content='tool executed',
                            tool_call_id='tool_call_1',
                            timestamp=IsDatetime(),
                        )
                    ],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[UserPromptPart(content='Reminder: be brief.', timestamp=IsDatetime())],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[TextPart(content='done')],
                    usage=RequestUsage(input_tokens=64, output_tokens=3),
                    model_name='test',
                    model_id='function:test',
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        ),
    }
    assert result.new_messages() == expected_new_messages[tool_calls]


async def test_history_processor_truncation_during_resumed_tool_loop_keeps_run_messages():
    """
    A "keep last N" history processor can drop the resumed request partway through a
    multi-step resumed run (here a tool-call loop). Once the resumed request is gone the
    pinned boundary must not exclude messages produced earlier in the same run: new_messages()
    should return every surviving message. Regression for the stale-pinned-index case raised
    in review of the position-based boundary fix.
    """

    call_count = 0

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id='tool_call_1')])
        return ModelResponse(parts=[TextPart(content='done')])

    def keep_last_two(messages: list[ModelMessage]) -> list[ModelMessage]:
        return messages[-2:]

    agent = Agent(
        model=FunctionModel(model_function, model_name='test'),
        capabilities=[ProcessHistory(keep_last_two)],
    )

    @agent.tool
    async def my_tool(_ctx: RunContext) -> str:
        return 'tool executed'

    with capture_run_messages() as captured_messages:
        result = await agent.run(message_history=[ModelRequest(parts=[UserPromptPart(content='Original prompt')])])

    assert captured_messages == result.all_messages()
    # The resumed request was truncated away, so every surviving message is from this run —
    # in particular the first model response must not be dropped by a stale boundary.
    assert result.new_messages() == result.all_messages()
    assert not _user_request_present(result.new_messages())


async def test_history_processor_removes_message_after_resumed_request_excludes_resumed_request():
    """
    A history processor can remove a message positioned *after* the resumed request on a later step
    (here dropping the model's tool-call response once the tool result is in history). The pinned
    position can't follow a removal after the resumed request, but the resumed request object is
    left untouched, so identity matching still excludes it from new_messages(). Guards against the
    regression a purely position-based boundary would introduce — object matching and position
    matching each cover mutations the other misses.
    """

    call_count = 0

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id='tool_call_1')])
        return ModelResponse(parts=[TextPart(content='done')])

    def drop_tool_call_response(messages: list[ModelMessage]) -> list[ModelMessage]:
        # Only once the tool result is back: drop the model's tool-call response, which sits after
        # the resumed request — a count change after it that the pinned index cannot track.
        has_tool_return = any(
            isinstance(m, ModelRequest) and any(isinstance(p, ToolReturnPart) for p in m.parts) for m in messages
        )
        if not has_tool_return:
            return messages
        first_response = next((m for m in messages if isinstance(m, ModelResponse)), None)
        return [m for m in messages if m is not first_response]

    agent = Agent(
        model=FunctionModel(model_function, model_name='test'),
        capabilities=[ProcessHistory(drop_tool_call_response)],
    )

    @agent.tool
    async def my_tool(_ctx: RunContext) -> str:
        return 'tool result'

    with capture_run_messages() as captured_messages:
        result = await agent.run(message_history=[ModelRequest(parts=[UserPromptPart(content='Original prompt')])])

    assert captured_messages == result.all_messages()
    # The tool-call response was dropped, but the resumed request stays excluded via identity
    # matching; only the messages after it are new.
    assert result.new_messages() == result.all_messages()[1:]
    assert not _user_request_present(result.new_messages())


# Keyed by `change` alone: the new messages don't depend on reinjection, which only changes the usage, since the usage
# counts the reinjected system prompt.
RESUMED_TOOL_LOOP_NEW_MESSAGES: dict[str | None, list[ModelMessage]] = {
    None: snapshot(
        [
            ModelResponse(
                parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id='tool_call_1')],
                usage=IsInstance(RequestUsage),
                model_name='test',
                model_id='function:test',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='my_tool', content='tool result', tool_call_id='tool_call_1', timestamp=IsDatetime()
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=IsInstance(RequestUsage),
                model_name='test',
                model_id='function:test',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    ),
    'remove_after': snapshot(
        [
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='my_tool', content='tool result', tool_call_id='tool_call_1', timestamp=IsDatetime()
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=IsInstance(RequestUsage),
                model_name='test',
                model_id='function:test',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    ),
    'remove_ahead': snapshot(
        [
            ModelResponse(
                parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id='tool_call_1')],
                usage=IsInstance(RequestUsage),
                model_name='test',
                model_id='function:test',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='my_tool', content='tool result', tool_call_id='tool_call_1', timestamp=IsDatetime()
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=IsInstance(RequestUsage),
                model_name='test',
                model_id='function:test',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    ),
    'append_on_first_step': snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Note', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id='tool_call_1')],
                usage=IsInstance(RequestUsage),
                model_name='test',
                model_id='function:test',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='my_tool', content='tool result', tool_call_id='tool_call_1', timestamp=IsDatetime()
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=IsInstance(RequestUsage),
                model_name='test',
                model_id='function:test',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    ),
    'insert_after': snapshot(
        [
            ModelRequest(parts=[UserPromptPart(content='Note', timestamp=IsDatetime())]),
            ModelResponse(
                parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id='tool_call_1')],
                usage=IsInstance(RequestUsage),
                model_name='test',
                model_id='function:test',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='my_tool', content='tool result', tool_call_id='tool_call_1', timestamp=IsDatetime()
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=IsInstance(RequestUsage),
                model_name='test',
                model_id='function:test',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    ),
}


@pytest.mark.parametrize(
    ('replace_existing', 'change'),
    [
        pytest.param(replace_existing, change, id=f'{label}-{change}')
        for replace_existing, label in [(None, 'no_reinject'), (False, 'reinject'), (True, 'reinject_replace')]
        for change in ['remove_after', 'remove_ahead', 'insert_after', 'append_on_first_step', None]
    ],
)
async def test_resumed_tool_loop_excludes_resumed_request_when_a_processor_removes_or_inserts_a_message(
    replace_existing: bool | None,
    change: Literal['remove_after', 'remove_ahead', 'insert_after', 'append_on_first_step'] | None,
):
    """
    On the step after a tool call, a history processor removes the message after the resumed request (the
    tool-call response), removes the one ahead of it, inserts one after it, or changes nothing; or, on the first
    step, it appends a message after the resumed request. System-prompt reinjection rebuilds the resumed request on
    the first step, so it's no longer the object the run resumed from: the boundary has to follow the rebuilt
    request through a change on either side of it, on the step that rebuilds it or a later one.
    Regression test for https://github.com/pydantic/pydantic-ai/issues/15039 and
    https://github.com/pydantic/pydantic-ai/issues/15205.

    Not a VCR test: `new_messages()` depends only on how the run changes the history between model requests, which
    no provider response affects.
    """

    call_count = 0

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id='tool_call_1')])
        return ModelResponse(parts=[TextPart(content='done')])

    def change_history(messages: list[ModelMessage]) -> list[ModelMessage]:
        if change == 'append_on_first_step':
            # On the first step, the history is the greeting and the resumed request.
            return [*messages, ModelRequest(parts=[UserPromptPart(content='Note')])] if len(messages) == 2 else messages
        # Once the tool result is back, the history is the greeting, the resumed request, the tool-call
        # response and the tool result.
        if len(messages) != 4:
            return messages
        if change == 'remove_after':
            return [*messages[:2], *messages[3:]]
        if change == 'remove_ahead':
            return messages[1:]
        if change == 'insert_after':
            return [*messages[:2], ModelRequest(parts=[UserPromptPart(content='Note')]), *messages[2:]]
        return messages

    capabilities = [ProcessHistory(change_history)]
    if replace_existing is not None:
        capabilities = [ReinjectSystemPrompt(replace_existing=replace_existing), *capabilities]
    agent = Agent(
        model=FunctionModel(model_function, model_name='test'), system_prompt='Server prompt', capabilities=capabilities
    )

    @agent.tool
    async def my_tool(_ctx: RunContext) -> str:
        return 'tool result'

    message_history: list[ModelMessage] = [
        ModelResponse(parts=[TextPart(content='Hello!')]),
        ModelRequest(parts=[UserPromptPart(content='Original prompt')]),
    ]
    result = await agent.run(message_history=message_history)

    # Only the messages after the resumed request are new, an inserted one included.
    new_messages = result.new_messages()
    assert new_messages == RESUMED_TOOL_LOOP_NEW_MESSAGES[change]
    resumed_request = result.all_messages()[-len(new_messages) - 1]
    assert resumed_request.parts[-1] == UserPromptPart(content='Original prompt', timestamp=IsDatetime())


@pytest.mark.moves_cache_prefix(reason='the dynamic system prompt renders differently on every step, by design')
@pytest.mark.parametrize('change', ['remove_after', 'insert_after', 'copy_and_remove_after'])
async def test_resumed_tool_loop_follows_a_resumed_request_reinjection_rebuilds_on_a_later_step(
    change: Literal['remove_after', 'insert_after', 'copy_and_remove_after'],
):
    """
    With `ReinjectSystemPrompt(replace_existing=True)` and a dynamic system prompt that renders differently on
    every step, reinjection rebuilds the resumed request on the step after a tool call too. On that step, a history
    processor removes the message after it, inserts one after it, or replaces it with a copy sharing its parts and
    removes the message after it. The rebuilt request keeps the resumed request's other parts, so the boundary
    follows it. A message added this run stays in `new_messages()`, and the resumed request stays out.
    Regression test for https://github.com/pydantic/pydantic-ai/issues/15205.

    Not a VCR test: `new_messages()` depends only on how the run changes the history between model requests, which
    no provider response affects.
    """

    call_count = 0

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id='tool_call_1')])
        return ModelResponse(parts=[TextPart(content='done')])

    def change_history(messages: list[ModelMessage]) -> list[ModelMessage]:
        # Once the tool result is back, the history is the greeting, the resumed request, the tool-call
        # response and the tool result.
        if len(messages) != 4:
            return messages
        if change == 'remove_after':
            return [*messages[:2], *messages[3:]]
        if change == 'insert_after':
            return [*messages[:2], ModelRequest(parts=[UserPromptPart(content='Note')]), *messages[2:]]
        # `replace` shares the request's parts list with the copy.
        return [messages[0], replace(messages[1], metadata={'tag': 'x'}), *messages[3:]]

    agent = Agent(
        FunctionModel(model_function, model_name='test'),
        capabilities=[ReinjectSystemPrompt(replace_existing=True), ProcessHistory(change_history)],
    )
    renders = 0

    @agent.system_prompt(dynamic=True)
    def server_prompt() -> str:
        nonlocal renders
        renders += 1
        return f'Server prompt {renders}'

    @agent.tool_plain
    def my_tool() -> str:
        return 'tool result'

    message_history: list[ModelMessage] = [
        ModelResponse(parts=[TextPart(content='Hello!')]),
        ModelRequest(parts=[UserPromptPart(content='Original prompt')]),
    ]
    result = await agent.run(message_history=message_history)

    new_messages = result.new_messages()
    assert (
        new_messages == RESUMED_TOOL_LOOP_NEW_MESSAGES['insert_after' if change == 'insert_after' else 'remove_after']
    )
    # The resumed request, rebuilt with the prompt the second step rendered.
    assert result.all_messages()[-len(new_messages) - 1].parts == snapshot(
        [
            SystemPromptPart(content='Server prompt 2', timestamp=IsDatetime(), dynamic_ref=server_prompt.__qualname__),
            UserPromptPart(content='Original prompt', timestamp=IsDatetime()),
        ]
    )


@pytest.mark.moves_cache_prefix(reason=HOOK_REWRITES_REQUEST)
async def test_resumed_tool_loop_follows_a_resumed_request_a_processor_rewrites_by_its_system_prompt():
    """
    With `ReinjectSystemPrompt(replace_existing=True)` and a system prompt that renders the same on every step, the
    prompt reinjection put in the resumed request stays in place. On the step after a tool call, a history processor
    replaces the request's user prompt, keeping the system prompt, and removes the message after it. The system
    prompt is the one part the rewritten request keeps, so the boundary follows it.

    Not a VCR test: `new_messages()` depends only on how the run changes the history between model requests, which
    no provider response affects.
    """

    call_count = 0

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id='tool_call_1')])
        return ModelResponse(parts=[TextPart(content='done')])

    def rewrite_prompt(messages: list[ModelMessage]) -> list[ModelMessage]:
        # Once the tool result is back, the history is the greeting, the resumed request, the tool-call
        # response and the tool result.
        if len(messages) != 4:
            return messages
        resumed = messages[1]
        assert isinstance(resumed, ModelRequest)
        kept = [part for part in resumed.parts if isinstance(part, SystemPromptPart)]
        return [messages[0], replace(resumed, parts=[*kept, UserPromptPart(content='Rewritten prompt')]), messages[3]]

    agent = Agent(
        FunctionModel(model_function, model_name='test'),
        system_prompt='Server prompt',
        capabilities=[ReinjectSystemPrompt(replace_existing=True), ProcessHistory(rewrite_prompt)],
    )

    @agent.tool_plain
    def my_tool() -> str:
        return 'tool result'

    message_history: list[ModelMessage] = [
        ModelResponse(parts=[TextPart(content='Hello!')]),
        ModelRequest(parts=[UserPromptPart(content='Original prompt')]),
    ]
    result = await agent.run(message_history=message_history)

    new_messages = result.new_messages()
    assert new_messages == RESUMED_TOOL_LOOP_NEW_MESSAGES['remove_after']
    assert result.all_messages()[-len(new_messages) - 1].parts == snapshot(
        [
            SystemPromptPart(content='Server prompt', timestamp=IsDatetime()),
            UserPromptPart(content='Rewritten prompt', timestamp=IsDatetime()),
        ]
    )


@pytest.mark.parametrize('change', ['remove_after', 'insert_after', None])
@pytest.mark.parametrize('retry_once', [False, True], ids=['no_retry', 'retry'])
@pytest.mark.parametrize('with_file', [True, False], ids=['file', 'no_file'])
async def test_resumed_tool_loop_excludes_resumed_request_that_file_understanding_rewrote(
    with_file: bool, retry_once: bool, change: Literal['remove_after', 'insert_after'] | None
):
    """
    When the resumed request holds a file the model can't read, `FileUnderstanding` replaces it in history with a copy
    that records the file's description, after the resuming step tracked the request. A later `prepare_model_request`
    hook may retry that first attempt, whose retry finds the description recorded and records nothing. On the step
    after a tool call, a history processor removes the message after the resumed request, inserts one there, or
    changes nothing: the boundary has to land right after the rewritten request, as it does for the same run without
    the file. Regression test for https://github.com/pydantic/pydantic-ai/issues/15232.

    Not a VCR test: `new_messages()` depends only on how the run changes the history between model requests, which
    no provider response affects.
    """

    call_count = 0

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id='tool_call_1')])
        return ModelResponse(parts=[TextPart(content='done')])

    def describe(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content='A chart.')])

    def change_history(messages: list[ModelMessage]) -> list[ModelMessage]:
        # Once the tool result is back, the history is the resumed request, the tool-call response and the tool result.
        if len(messages) != 3:
            return messages
        if change == 'remove_after':
            return [messages[0], messages[2]]
        if change == 'insert_after':
            return [messages[0], ModelRequest(parts=[UserPromptPart(content='Note')]), *messages[1:]]
        return messages

    retried = False

    async def retry_first_attempt(_ctx: RunContext, request_context: ModelRequestContext) -> ModelRequestContext:
        nonlocal retried
        if retry_once and not retried:
            retried = True
            raise RetryModelRequest()
        return request_context

    agent = Agent(
        FunctionModel(model_function, model_name='test', profile=ModelProfile(supports_image_input=False)),
        capabilities=[
            FileUnderstanding(fallback_subagent_model=FunctionModel(describe)),
            ProcessHistory(change_history),
            Hooks(prepare_model_request=retry_first_attempt),
        ],
    )

    @agent.tool
    async def my_tool(_ctx: RunContext) -> str:
        return 'tool result'

    content: list[UserContent] = ['Describe this.']
    if with_file:
        content.append(BinaryContent(b'\x89PNG', media_type='image/png'))
    result = await agent.run(message_history=[ModelRequest(parts=[UserPromptPart(content=content)])])

    assert retried == retry_once
    # `FileUnderstanding` rewrote the resumed request only when it held the file.
    assert ('__pydantic_ai__' in (result.all_messages()[0].metadata or {})) == with_file
    # The copy keeps the request's parts.
    assert result.all_messages()[0].parts == [UserPromptPart(content=content, timestamp=IsDatetime())]
    # Only the messages after the resumed request are new, an inserted one included.
    assert result.new_messages() == result.all_messages()[1:]


async def test_resumed_tool_loop_keeps_out_a_request_a_prepare_hook_inserts_ahead_of_one_file_understanding_rewrote():
    """
    On the step `FileUnderstanding` replaces the resumed request with a copy recording a file's description, a later
    `prepare_model_request` hook inserts a request ahead of it through `ctx.messages`. Where the request was, the
    history now holds the inserted one, which must not be taken for the resumed request: on the next step, which
    inserts a message after the resumed request, the copy and the request ahead of it stay out of `new_messages()`.

    Not a VCR test: `new_messages()` depends only on how the run changes the history between model requests, which
    no provider response affects.
    """

    call_count = 0

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id='tool_call_1')])
        return ModelResponse(parts=[TextPart(content='done')])

    def describe(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content='A chart.')])

    async def insert_ahead(ctx: RunContext, request_context: ModelRequestContext) -> ModelRequestContext:
        # Only on the first step, while the resumed request is the whole history.
        if len(ctx.messages) == 1:
            ctx.messages.insert(0, ModelRequest(parts=[UserPromptPart(content='Context')]))
        return request_context

    def insert_after(messages: list[ModelMessage]) -> list[ModelMessage]:
        # Once the tool result is back, the history is the inserted request, the resumed request, the tool-call
        # response and the tool result.
        if len(messages) != 4:
            return messages
        return [*messages[:2], ModelRequest(parts=[UserPromptPart(content='Note')]), *messages[2:]]

    agent = Agent(
        FunctionModel(model_function, model_name='test', profile=ModelProfile(supports_image_input=False)),
        capabilities=[
            FileUnderstanding(fallback_subagent_model=FunctionModel(describe)),
            ProcessHistory(insert_after),
            Hooks(prepare_model_request=insert_ahead),
        ],
    )

    @agent.tool
    async def my_tool(_ctx: RunContext) -> str:
        return 'tool result'

    image = BinaryContent(b'\x89PNG', media_type='image/png')
    result = await agent.run(message_history=[ModelRequest(parts=[UserPromptPart(content=['Describe this.', image])])])

    inserted_ahead, resumed = result.all_messages()[:2]
    assert inserted_ahead.parts == [UserPromptPart(content='Context', timestamp=IsDatetime())]
    assert '__pydantic_ai__' in (resumed.metadata or {})
    assert result.new_messages() == result.all_messages()[2:]


@pytest.mark.parametrize('replacement', ['request', 'response'])
async def test_resumed_tool_loop_boundary_after_a_prepare_hook_replaces_the_resumed_request(
    replacement: Literal['request', 'response'],
):
    """
    On the first step, a `prepare_model_request` hook replaces the resumed request in history through `ctx.messages`.
    A request in its place stands for the resumed request, as the pinned position does, so it stays out of
    `new_messages()` when the next step inserts a message after it. A response in its place is not taken for the
    resumed request, and the pinned position keeps the boundary right after it.

    Not a VCR test: `new_messages()` depends only on how the run changes the history between model requests, which
    no provider response affects.
    """

    call_count = 0

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id='tool_call_1')])
        return ModelResponse(parts=[TextPart(content='done')])

    async def replace_resumed(ctx: RunContext, request_context: ModelRequestContext) -> ModelRequestContext:
        # Only on the first step, while the resumed request is the whole history.
        if len(ctx.messages) == 1:
            ctx.messages[0] = (
                ModelRequest(parts=[UserPromptPart(content='Other')])
                if replacement == 'request'
                else ModelResponse(parts=[TextPart(content='Other')])
            )
        return request_context

    def insert_after(messages: list[ModelMessage]) -> list[ModelMessage]:
        # Once the tool result is back, the history is the replacement, the tool-call response and the tool result.
        if replacement == 'response' or len(messages) != 3:
            return messages
        return [messages[0], ModelRequest(parts=[UserPromptPart(content='Note')]), *messages[1:]]

    agent = Agent(
        FunctionModel(model_function, model_name='test'),
        capabilities=[ProcessHistory(insert_after), Hooks(prepare_model_request=replace_resumed)],
    )

    @agent.tool
    async def my_tool(_ctx: RunContext) -> str:
        return 'tool result'

    result = await agent.run(message_history=[ModelRequest(parts=[UserPromptPart(content='Original prompt')])])

    assert isinstance(result.all_messages()[0], ModelRequest if replacement == 'request' else ModelResponse)
    assert result.new_messages() == result.all_messages()[1:]


async def test_resumed_tool_loop_counts_an_inserted_copy_of_the_resumed_request_with_empty_metadata_as_new():
    """
    On the step after a tool call, a history processor restores the resumed request as a deep copy, and inserts after
    it a copy that differs only in having empty `metadata` where the resumed request has none. Value matching has to
    keep telling them apart: the restored copy is the resumed request, and the inserted one is new.

    Not a VCR test: `new_messages()` depends only on how the run changes the history between model requests, which
    no provider response affects.
    """

    call_count = 0

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id='tool_call_1')])
        return ModelResponse(parts=[TextPart(content='done')])

    def restore_and_insert_copy(messages: list[ModelMessage]) -> list[ModelMessage]:
        # Once the tool result is back, the history is the resumed request, the tool-call response and the tool result.
        if len(messages) != 3:
            return messages
        restored = deepcopy(messages[0])
        return [restored, replace(restored, metadata={}), *messages[1:]]

    agent = Agent(
        FunctionModel(model_function, model_name='test'), capabilities=[ProcessHistory(restore_and_insert_copy)]
    )

    @agent.tool
    async def my_tool(_ctx: RunContext) -> str:
        return 'tool result'

    result = await agent.run(message_history=[ModelRequest(parts=[UserPromptPart(content='Original prompt')])])

    resumed, inserted = result.all_messages()[:2]
    assert resumed.metadata is None
    assert inserted.metadata == {}
    assert result.new_messages() == result.all_messages()[1:]


@pytest.mark.parametrize('prompt_changes', [False, True])
async def test_reinject_system_prompt_replace_keeps_an_unchanged_prompt_in_place(prompt_changes: bool):
    """
    With `replace_existing=True`, the system prompt the capability put at the head on the first step stays as it is
    on later steps while it renders the same, so the persisted first request is the same object, with the same
    timestamp, on every step. A prompt that renders differently is replaced.

    Not a VCR test: which object the history holds depends only on how the run changes it between model requests,
    which no provider response affects.
    """

    call_count = 0

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id='tool_call_1')])
        return ModelResponse(parts=[TextPart(content='done')])

    first_requests: list[ModelMessage] = []

    async def record_first_request(ctx: RunContext, request_context: ModelRequestContext) -> ModelRequestContext:
        first_requests.append(ctx.messages[0])
        return request_context

    agent = Agent(
        FunctionModel(model_function, model_name='test'),
        capabilities=[ReinjectSystemPrompt(replace_existing=True), Hooks(before_model_request=record_first_request)],
    )
    renders = 0

    @agent.system_prompt(dynamic=True)
    def server_prompt() -> str:
        nonlocal renders
        renders += 1
        return f'Server prompt {renders}' if prompt_changes else 'Server prompt'

    @agent.tool_plain
    def my_tool() -> str:
        return 'tool result'

    history: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart(content='Client prompt'), UserPromptPart(content='Hi')]),
        ModelResponse(parts=[TextPart(content='Hello')]),
    ]
    result = await agent.run('Go', message_history=history)

    first, second = first_requests
    assert isinstance(first, ModelRequest) and isinstance(second, ModelRequest)
    assert result.all_messages()[0] is second
    if prompt_changes:
        assert second is not first
        assert [first.parts[0], second.parts[0]] == snapshot(
            [
                SystemPromptPart(
                    content='Server prompt 1', timestamp=IsDatetime(), dynamic_ref=server_prompt.__qualname__
                ),
                SystemPromptPart(
                    content='Server prompt 2', timestamp=IsDatetime(), dynamic_ref=server_prompt.__qualname__
                ),
            ]
        )
    else:
        assert second is first
        # The client's own system prompt isn't the agent's, so it is removed.
        assert second.parts == snapshot(
            [
                SystemPromptPart(
                    content='Server prompt', timestamp=IsDatetime(), dynamic_ref=server_prompt.__qualname__
                ),
                UserPromptPart(content='Hi', timestamp=IsDatetime()),
            ]
        )


async def test_resumed_run_tagging_the_resumed_request_ignores_an_earlier_look_alike(monkeypatch: pytest.MonkeyPatch):
    """
    On the step that resumes from history, a history processor rebuilds the resumed request with a new `metadata`.
    The history also holds an earlier run's request that differs from the resumed one only in its system prompt, at
    the same timestamp (here a frozen clock). The boundary follows the rebuilt request, not the look-alike.

    Not a VCR test: `new_messages()` depends only on how the run changes the history between model requests, which
    no provider response affects.
    """
    inject_clock(monkeypatch)
    model = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart(content='done')]))

    def tag_resumed_request(ctx: RunContext, messages: list[ModelMessage]) -> list[ModelMessage]:
        return [*messages[:-1], replace(messages[-1], metadata={'tag': 'x'})] if ctx.run_step == 1 else messages

    first = await Agent(model, system_prompt='Server prompt').run('Q')
    agent = Agent(model, system_prompt='Server prompt', capabilities=[ProcessHistory(tag_resumed_request)])
    result = await agent.run(message_history=[*first.all_messages(), ModelRequest(parts=[UserPromptPart(content='Q')])])

    assert result.new_messages() == result.all_messages()[3:]


async def test_resumed_tool_loop_tagging_the_resumed_request_ignores_an_earlier_look_alike():
    """
    On the step after a tool call, a history processor rebuilds the resumed request with a new `metadata`. The
    history comes from a store that truncates timestamps and keeps no run IDs, and holds an earlier request that
    differs from the resumed one only in its system prompt. The boundary follows the rebuilt request, not the
    look-alike.

    Not a VCR test: `new_messages()` depends only on how the run changes the history between model requests, which
    no provider response affects.
    """
    call_count = 0

    def model_function(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='lookup', args={}, tool_call_id='tool_call_1')])
        return ModelResponse(parts=[TextPart(content='done')])

    def tag_resumed_request(ctx: RunContext, messages: list[ModelMessage]) -> list[ModelMessage]:
        if ctx.run_step != 2:
            return messages
        return [*messages[:2], replace(messages[2], metadata={'tag': 'x'}), *messages[3:]]

    agent = Agent(FunctionModel(model_function), capabilities=[ProcessHistory(tag_resumed_request)])

    @agent.tool_plain
    def lookup() -> str:
        return 'value'

    truncated = datetime(2026, 1, 1, tzinfo=UTC)
    history: list[ModelMessage] = [
        ModelRequest(
            parts=[SystemPromptPart(content='Old'), UserPromptPart(content='Q', timestamp=truncated)],
            timestamp=truncated,
        ),
        ModelResponse(parts=[TextPart(content='answer')]),
        ModelRequest(parts=[UserPromptPart(content='Q', timestamp=truncated)], timestamp=truncated),
        ModelResponse(parts=[TextPart(content='partial')], state='suspended'),
    ]
    result = await agent.run(message_history=history)

    assert result.new_messages() == result.all_messages()[3:]


async def test_reinject_system_prompt_replace_resumed_run_keeps_a_follow_up_repeating_the_prompt(
    monkeypatch: pytest.MonkeyPatch,
):
    """
    With `ReinjectSystemPrompt(replace_existing=True)`, a `'when_idle'` follow-up repeats the resumed request's
    prompt at the same timestamp (here a frozen clock). The follow-up is new, and the resumed request isn't.

    Not a VCR test: `new_messages()` depends only on how the run changes the history between model requests, which
    no provider response affects.
    """
    inject_clock(monkeypatch)
    agent = Agent(
        FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart(content='answer')])),
        system_prompt='Server prompt',
        capabilities=[ReinjectSystemPrompt(replace_existing=True)],
    )

    async with agent.iter(message_history=[ModelRequest(parts=[UserPromptPart(content='Q')])]) as run:
        run.enqueue('Q', priority='when_idle')
        async for _ in run:
            pass
    assert run.result is not None

    assert run.result.new_messages() == run.result.all_messages()[1:]
    assert len(run.result.new_messages()) == 3


@pytest.mark.parametrize('history_end', ['empty', 'response'])
async def test_resumed_run_whose_hook_takes_the_resumed_request_out_of_history(history_end: str):
    """
    A `before_model_request` hook can take the resumed request out of the persistent history while the request
    is still sent: here it leaves the history empty, or ending with the response ahead of the request. The
    boundary then can't be located at a request, and every message the run adds is new.

    Not a VCR test: `new_messages()` depends only on how the run changes the history between model requests, which
    no provider response affects.
    """

    async def drop_from_history(ctx: RunContext, request_context: ModelRequestContext) -> ModelRequestContext:
        request_context.messages = list(request_context.messages)
        ctx.messages[:] = [] if history_end == 'empty' else ctx.messages[:-1]
        return request_context

    agent = Agent(
        FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart(content='done')])),
        capabilities=[Hooks(before_model_request=drop_from_history)],
    )
    message_history: list[ModelMessage] = [
        ModelResponse(parts=[TextPart(content='Hello!')]),
        ModelRequest(parts=[UserPromptPart(content='Original prompt')]),
    ]
    result = await agent.run(message_history=message_history)

    assert not _user_request_present(result.all_messages())
    assert result.new_messages() == result.all_messages()[-1:]


async def test_history_processor_insert_and_replace_resumed_request_excludes_resumed_request(
    function_model: FunctionModel, received_messages: list[ModelMessage]
):
    """
    A processor can both insert a message ahead of the resumed request AND rebuild the
    resumed request itself in the same pass. The boundary is pinned by position *after*
    processing runs (when the resumed request is the trailing message), so neither the
    inserted message nor the rebuilt resumed request leaks into new_messages() — only the
    model response is new. Covers the combined insert+replace case raised in review of the
    position-based fix for https://github.com/pydantic/pydantic-ai/issues/6025.
    """

    def insert_and_replace(messages: list[ModelMessage]) -> list[ModelMessage]:
        # Rebuild every request (changed `metadata` defeats value re-matching) and prepend a
        # fresh request at the front, shifting the resumed request off its original position.
        rebuilt: list[ModelMessage] = [
            replace(message, metadata={'touched': True}) if isinstance(message, ModelRequest) else message
            for message in messages
        ]
        rebuilt.insert(0, ModelRequest(parts=[SystemPromptPart(content='Injected context')]))
        return rebuilt

    agent = Agent(function_model, capabilities=[ProcessHistory(insert_and_replace)])

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Earlier question')]),
        ModelResponse(parts=[TextPart(content='Earlier answer')]),
        ModelRequest(parts=[UserPromptPart(content='Original prompt')]),
    ]

    with capture_run_messages() as captured_messages:
        result = await agent.run(message_history=message_history)

    assert captured_messages == result.all_messages()
    # Both the inserted request and the rebuilt resumed request are prior context; only the
    # model response is new, and no user request leaks in.
    assert result.new_messages() == result.all_messages()[-1:]
    assert not _user_request_present(result.new_messages())


@pytest.mark.parametrize('is_async', [False, True])
async def test_history_processor_without_annotations(function_model: FunctionModel, is_async: bool):
    """A processor with no annotations at all keeps being called with just the messages.

    This is the documented no-context form, so an unannotated first parameter must not be mistaken
    for one that takes a `RunContext`.
    """
    received: list[Any] = []

    def sync_processor(messages):  # pyright: ignore[reportUnknownParameterType,reportMissingParameterType]
        received.append(messages)
        return messages  # pyright: ignore[reportUnknownVariableType]

    async def async_processor(messages):  # pyright: ignore[reportUnknownParameterType,reportMissingParameterType]
        received.append(messages)
        return messages  # pyright: ignore[reportUnknownVariableType]

    processor: Any = async_processor if is_async else sync_processor  # pyright: ignore[reportUnknownVariableType]
    agent = Agent(function_model, capabilities=[ProcessHistory(processor)])

    result = await agent.run('Hello')
    assert result.output == 'Provider response'
    # The message list, not a `RunContext`, is what the processor got.
    assert received == [[IsInstance(ModelRequest)]]


async def test_history_processor_unresolvable_annotations(
    function_model: FunctionModel, create_module: Callable[[str], Any]
):
    """A processor whose annotations can't be resolved raises instead of being silently mis-bound.

    `RunContext` imported under `if TYPE_CHECKING:` in a module using `from __future__ import
    annotations` used to make the processor look like it takes no context, so it was called as
    `processor(messages)` and the message list ended up bound to `ctx`.
    """
    mod = create_module("""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pydantic_ai import ModelMessage, RunContext


def drop_first(ctx: RunContext[None], messages: list[ModelMessage]) -> list[ModelMessage]:
    return messages[1:]
""")
    agent = Agent(function_model, capabilities=[ProcessHistory(mod.drop_first)])

    with pytest.raises(
        UserError,
        match=r"Unable to resolve the type annotations of 'drop_first': name 'RunContext' is not defined\.",
    ):
        await agent.run('Hello')


@pytest.mark.skipif(sys.version_info < (3, 12), reason='PEP 695 type alias syntax requires Python 3.12+')
@pytest.mark.parametrize(
    'alias_definition',
    [
        # Reading the alias value raises NameError: `ModelMessage` exists only under TYPE_CHECKING.
        'type History = list[ModelMessage]',
        # Reading it raises AttributeError: `myapp.history` exists only under TYPE_CHECKING.
        'type History = list[myapp.history.Message]',
        # Reading it raises TypeError: a string cannot be unioned with None.
        "type History = 'list[ModelMessage]' | None",
    ],
    ids=['name-error', 'attribute-error', 'type-error'],
)
async def test_history_processor_with_unresolvable_type_alias(
    function_model: FunctionModel, create_module: Callable[[str], Any], alias_definition: str
):
    """A processor whose message type is an alias with an unresolvable value still runs.

    The alias is not a `RunContext`, and its value cannot be resolved, so the processor keeps
    being called with just the messages, as it was before aliases were unwrapped when checking
    for `RunContext`.
    """
    mod = create_module(f"""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pydantic_ai import ModelMessage

import types

myapp = types.SimpleNamespace()

{alias_definition}

seen: list[int] = []


def keep_recent(messages: History) -> History:
    seen.append(len(messages))
    return messages[-5:]
""")
    agent = Agent(function_model, capabilities=[ProcessHistory(mod.keep_recent)])

    result = await agent.run('Hello')

    assert mod.seen == [1]
    assert result.output == 'Provider response'
