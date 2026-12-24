"""`RunContext.conversation_step`: the conversation's model request count, which a restart from its history reproduces.

`FunctionModel` tests rather than recorded ones: the count is derived from the history the framework builds, which no
provider sees, and the restart checks need scripted responses that answer the same way at every cut.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.capabilities import AbstractCapability, CompactionRequest, CompactionResult
from pydantic_ai.conversation import Conversation
from pydantic_ai.conversation_store import InMemoryConversationStore
from pydantic_ai.durable_exec import DurableRunContext
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.output import OutputSpec
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults
from pydantic_ai.usage import RunUsage

from ._inline_snapshot import snapshot
from .function_model_prefix import COMPACTION_REWRITES_HISTORY, INSTRUCTIONS_CHANGE_MID_RUN

pytestmark = pytest.mark.moves_cache_prefix(reason=INSTRUCTIONS_CHANGE_MID_RUN)


def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Look the city up once per prompt, then answer; ask for approval to book when asked to."""
    request = messages[-1]
    assert isinstance(request, ModelRequest)
    prompt = next((part.content for part in request.parts if isinstance(part, UserPromptPart)), None)
    if prompt == 'Book it.':
        return ModelResponse(parts=[ToolCallPart('book', {}, tool_call_id='book')])
    if isinstance(prompt, str):
        return ModelResponse(parts=[ToolCallPart('lookup', {'city': prompt}, tool_call_id=f'lookup-{prompt}')])
    return ModelResponse(parts=[TextPart('Sunny.')])


def make_agent(steps: list[tuple[str, int, int]]) -> Agent[object, str | DeferredToolRequests]:
    """An agent whose instructions and tools record `(where, run_step, conversation_step)`."""
    output_type: OutputSpec[str | DeferredToolRequests] = [str, DeferredToolRequests]
    agent = Agent(FunctionModel(respond), output_type=output_type)

    @agent.instructions
    def step(ctx: RunContext[object]) -> str:
        steps.append(('instructions', ctx.run_step, ctx.conversation_step))
        return f'This is step {ctx.conversation_step}.'

    @agent.tool
    def lookup(ctx: RunContext[object], city: str) -> str:
        steps.append((city, ctx.run_step, ctx.conversation_step))
        return 'sunny'

    @agent.tool(requires_approval=True)
    def book(ctx: RunContext[object]) -> str:
        steps.append(('book', ctx.run_step, ctx.conversation_step))
        return 'booked'

    return agent


async def run_conversation() -> tuple[list[ModelMessage], list[tuple[str, int, int]]]:
    """Two prompts, a third whose tool call needs approval, and the run that resumes it with the approval."""
    steps: list[tuple[str, int, int]] = []
    agent = make_agent(steps)
    history: list[ModelMessage] = []
    for prompt in ('Paris', 'Rome', 'Book it.'):
        history = (await agent.run(prompt, message_history=history)).all_messages()
    result = await agent.run(
        message_history=history, deferred_tool_results=DeferredToolResults(approvals={'book': True})
    )
    return result.all_messages(), steps


async def test_conversation_step_counts_the_requests_of_every_run():
    """`run_step` starts again in every run, `conversation_step` carries on, and a tool sees its request's step.

    The approval resumes in a run of its own, whose tool still sees the step of the request that called it.
    """
    history, steps = await run_conversation()

    assert steps == snapshot(
        [
            ('instructions', 1, 1),
            ('Paris', 1, 1),
            ('instructions', 2, 2),
            ('instructions', 1, 3),
            ('Rome', 1, 3),
            ('instructions', 2, 4),
            ('instructions', 1, 5),
            ('book', 0, 5),
            ('instructions', 1, 6),
        ]
    )
    assert [message.instructions for message in history if isinstance(message, ModelRequest)] == snapshot(
        [
            'This is step 1.',
            'This is step 2.',
            'This is step 3.',
            'This is step 4.',
            'This is step 5.',
            'This is step 6.',
        ]
    )


async def test_a_restart_from_any_request_reproduces_its_step():
    """A fresh agent resuming from the history up to any request sends that request with the original instructions.

    That's every point the conversation can be restarted or forked from: after a prompt, a tool result, or an approval.
    """
    history, _ = await run_conversation()

    cuts = [index for index, message in enumerate(history) if isinstance(message, ModelRequest)]
    restarted: list[str | None] = []
    for cut in cuts:
        sent: list[str | None] = []

        def record(messages: list[ModelMessage], info: AgentInfo, sent: list[str | None] = sent) -> ModelResponse:
            sent.append(info.instructions)
            return ModelResponse(parts=[TextPart('Done.')])

        agent = make_agent([])
        with agent.override(model=FunctionModel(record)):
            await agent.run(message_history=history[: cut + 1])
        restarted.append(sent[0])

    original = [message.instructions for message in history if isinstance(message, ModelRequest)]
    assert restarted == original


async def test_a_resumed_approval_sees_the_step_of_the_request_that_called_it():
    """Resuming the pending call from the history that ends with it gives its tool the step the call was made in."""
    history, steps = await run_conversation()
    calls = [
        index
        for index, message in enumerate(history)
        if isinstance(message, ModelResponse) and any(call.tool_call_id == 'book' for call in message.tool_calls)
    ]
    paused = history[: calls[0] + 1]

    resumed: list[tuple[str, int, int]] = []
    await make_agent(resumed).run(
        message_history=paused, deferred_tool_results=DeferredToolResults(approvals={'book': True})
    )

    assert resumed[0] == next(step for step in steps if step[0] == 'book')


@dataclass
class KeepLatestTurn(AbstractCapability[object]):
    """Compacts the history into a summary and the latest request when the third request is made."""

    compactions: int = 0

    async def before_model_request(
        self, ctx: RunContext[object], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if ctx.conversation_step == 3:
            ctx.request_compaction(reason='threshold')
        return request_context

    async def compact_history(self, ctx: RunContext[object], request: CompactionRequest) -> CompactionResult | None:
        self.compactions += 1
        part = CompactionPart(content='The user asked about Paris.')
        return CompactionResult(messages=[ModelRequest(parts=[part]), request.messages[-1]], part=part, handler='keep')


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_conversation_step_carries_on_past_a_compaction():
    """The compacted history shows fewer responses, but records the requests it replaced, so the count goes on.

    A restart from the compacted history gets the same count as the run that compacted it.
    """
    steps: list[tuple[str, int, int]] = []
    agent = make_agent(steps)
    compaction = KeepLatestTurn()
    first = await agent.run('Paris', capabilities=[compaction])
    second = await agent.run('Rome', message_history=first.all_messages(), capabilities=[compaction])
    assert compaction.compactions == 1

    compacted = second.all_messages()
    assert [type(message).__name__ for message in compacted] == snapshot(
        ['ModelRequest', 'ModelRequest', 'ModelResponse', 'ModelRequest', 'ModelResponse']
    )
    assert [message.instructions for message in compacted if isinstance(message, ModelRequest)][1:] == snapshot(
        ['This is step 3.', 'This is step 4.']
    )

    restarted: list[tuple[str, int, int]] = []
    await make_agent(restarted).run('Lyon', message_history=compacted)
    assert restarted[0] == ('instructions', 1, 5)


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_conversation_step_through_a_store_matches_the_compacted_history():
    """A stored conversation keeps the messages a compaction replaced, next to the compacted ones.

    The run continued from what the store loads counts the steps the run continued from the compacted history does.
    """
    plain: list[tuple[str, int, int]] = []
    agent = make_agent(plain)
    compaction = KeepLatestTurn()
    first = await agent.run('Paris', capabilities=[compaction])
    second = await agent.run('Rome', message_history=first.all_messages(), capabilities=[compaction])
    plain.clear()
    await agent.run('Lyon', message_history=second.all_messages())

    store = InMemoryConversationStore()
    stored: list[tuple[str, int, int]] = []
    agent = make_agent(stored)
    compaction = KeepLatestTurn()
    await store.save(
        await agent.run('Paris', conversation=Conversation(conversation_id='c'), capabilities=[compaction])
    )
    await store.save(await agent.run('Rome', conversation=await store.load('c'), capabilities=[compaction]))
    assert compaction.compactions == 1
    stored.clear()
    await agent.run('Lyon', conversation=await store.load('c'))

    assert stored == plain == snapshot([('instructions', 1, 5), ('Lyon', 1, 5), ('instructions', 2, 6)])


@dataclass
class RecordSteps(AbstractCapability[object]):
    steps: list[tuple[int, int]] = field(default_factory=list[tuple[int, int]])

    async def before_run(self, ctx: RunContext[object]) -> None:
        self.steps.append((ctx.run_step, ctx.conversation_step))

    async def before_model_request(
        self, ctx: RunContext[object], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.steps.append((ctx.run_step, ctx.conversation_step))
        return request_context


async def test_conversation_step_before_the_first_request_and_on_resume():
    """Before a run's first request, it's the requests the history shows, and a resumed paused turn keeps its step.

    An empty response answered a request, so it counts; a response holding only a compaction stands in for the
    history it replaced, so it doesn't.
    """
    recorder = RecordSteps()
    agent = Agent(
        FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart(' warm.')])), capabilities=[recorder]
    )
    await agent.run(
        message_history=[
            ModelResponse(parts=[CompactionPart(encrypted_content='abc', provider_name='openai')]),
            ModelRequest(parts=[UserPromptPart('Paris')]),
            ModelResponse(parts=[]),
            ModelRequest(parts=[UserPromptPart('Rome')]),
            ModelResponse(parts=[TextPart('Sunny')], state='suspended'),
        ]
    )

    assert recorder.steps == snapshot([(0, 2), (1, 2)])


async def test_system_prompt_parts_resolve_the_next_step():
    """`system_prompt_parts` resolves the system prompts as the next request of a run with that history would."""
    agent = Agent(FunctionModel(respond))

    @agent.system_prompt(dynamic=True)
    def step(ctx: RunContext[object]) -> str:
        return f'Run step {ctx.run_step}, conversation step {ctx.conversation_step}.'

    parts = await agent.system_prompt_parts(
        message_history=[ModelRequest(parts=[UserPromptPart('Paris')]), ModelResponse(parts=[TextPart('Sunny.')])]
    )

    assert [part.content for part in parts] == snapshot(['Run step 1, conversation step 2.'])


async def test_an_output_retry_counts_as_a_step():
    """A retry of the model's output is a request of its own, so it counts."""
    steps: list[tuple[str, int, int]] = []
    agent = make_agent(steps)

    @agent.output_validator
    def once_more(ctx: RunContext[object], output: str | DeferredToolRequests) -> str | DeferredToolRequests:
        if ctx.retry == 0:
            raise ModelRetry('Say more.')
        return output

    with agent.override(model=FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('Sunny.')]))):
        result = await agent.run('Paris')

    assert result.output == 'Sunny.'
    assert steps == snapshot([('instructions', 1, 1), ('instructions', 2, 2)])


async def test_merged_requests_leave_the_step_alone():
    """Two requests in a row, with no response between them, are one model request, so they count once."""
    steps: list[tuple[str, int, int]] = []
    agent = make_agent(steps)
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Hello.')]),
        ModelResponse(parts=[TextPart('Hi.')]),
        ModelRequest(parts=[UserPromptPart('Wait.')]),
    ]

    with agent.override(model=FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('Sunny.')]))):
        await agent.run('Paris', message_history=history)

    assert steps == snapshot([('instructions', 1, 2)])


def test_conversation_step_crosses_into_a_durable_unit():
    """A durable unit that runs outside the run's process has no history to derive it from, so it's carried.

    A unit test, as the engines' workflow tests only show the payload through what their tools read.
    """
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), run_step=1, conversation_step=7)
    payload = DurableRunContext.serialize_run_context(ctx)

    assert DurableRunContext.deserialize_run_context(payload, deps=None).conversation_step == 7
