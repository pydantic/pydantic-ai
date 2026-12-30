"""The `process_history` capability hook: where it runs in a request step, and what it writes back to history.

Not VCR tests: what's under test is core's request step, with `FunctionModel`s standing in for a provider, and no
provider sees anything a recording would pin.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import pytest

from pydantic_ai import (
    Agent,
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RunContext,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.capabilities import (
    AbstractCapability,
    CombinedCapability,
    CompactionRequest,
    CompactionResult,
    Hooks,
    ModelFallback,
    ProcessHistory,
    ReinjectSystemPrompt,
    WrapModelRequestHandler,
    WrapperCapability,
)
from pydantic_ai.exceptions import ModelAPIError, RetryModelRequest
from pydantic_ai.models import AbstractModel, ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.realtime import RealtimeModelSettings
from pydantic_ai.settings import ModelSettings
from pydantic_ai.toolsets._deferred_capability_loader import LOAD_CAPABILITY_TOOL_NAME

from ._inline_snapshot import snapshot


def texts(messages: list[ModelMessage]) -> list[str]:
    """The text of each user prompt and text part, in order."""
    return [
        part.content
        for message in messages
        for part in message.parts
        if isinstance(part, UserPromptPart | TextPart) and isinstance(part.content, str)
    ]


def recording(seen: list[list[ModelMessage]], reply: str = 'done') -> FunctionModel:
    """A model that records the messages each request sends, and answers with text."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(messages)
        return ModelResponse(parts=[TextPart(reply)])

    return FunctionModel(respond)


def shouted(message: ModelMessage) -> ModelMessage:
    """A copy of a message with its text parts in capitals, with parts of its own."""
    if isinstance(message, ModelRequest):
        return replace(
            message,
            parts=[
                replace(part, content=part.content.upper())
                if isinstance(part, UserPromptPart) and isinstance(part.content, str)
                else part
                for part in message.parts
            ],
        )
    return replace(
        message,
        parts=[
            replace(part, content=part.content.upper()) if isinstance(part, TextPart) else part
            for part in message.parts
        ],
    )


HISTORY: list[ModelMessage] = [
    ModelRequest(parts=[UserPromptPart('first')]),
    ModelResponse(parts=[TextPart('a')]),
]


@dataclass
class Logged(AbstractCapability[Any]):
    """Logs its `process_history` and `before_model_request` calls, with the messages each one got."""

    name: str
    log: list[str]

    async def process_history(self, ctx: RunContext[Any], messages: list[ModelMessage]) -> list[ModelMessage]:
        self.log.append(f'{self.name}.process_history {texts(messages)}')
        *earlier, last = messages
        assert isinstance(last, ModelRequest)
        return [*earlier, replace(last, parts=[*last.parts, UserPromptPart(self.name)])]

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.log.append(f'{self.name}.before_model_request {texts(request_context.messages)}')
        return request_context


@dataclass
class OnlyBefore(AbstractCapability[Any]):
    """Logs `before_model_request`, and adds a note to what this request alone sends."""

    name: str
    log: list[str]

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.log.append(f'{self.name}.before_model_request {texts(request_context.messages)}')
        request_context.messages = [*request_context.messages, ModelRequest(parts=[UserPromptPart('note')])]
        return request_context


@dataclass
class LoggingWrapper(WrapperCapability[Any]):
    """A wrapper with a `before_model_request` of its own, around its wrapped capabilities' hooks."""

    log: list[str] = field(kw_only=True)

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.log.append('container.before_model_request')
        return await super().before_model_request(ctx, request_context)


def _prompt_contents(message: ModelMessage) -> list[str]:
    """The text of each part of `message`, a request holding only system and user prompts."""
    assert isinstance(message, ModelRequest)
    contents: list[str] = []
    for part in message.parts:
        assert isinstance(part, SystemPromptPart | UserPromptPart) and isinstance(part.content, str)
        contents.append(part.content)
    return contents


def _plain(a: AbstractCapability[Any], b: AbstractCapability[Any]) -> list[AbstractCapability[Any]]:
    return [a, b]


def _each_wrapped(a: AbstractCapability[Any], b: AbstractCapability[Any]) -> list[AbstractCapability[Any]]:
    return [WrapperCapability(a), WrapperCapability(b)]


def _both_wrapped(a: AbstractCapability[Any], b: AbstractCapability[Any]) -> list[AbstractCapability[Any]]:
    return [WrapperCapability(CombinedCapability([a, b]))]


@pytest.mark.parametrize('arrange', [_plain, _each_wrapped, _both_wrapped])
async def test_every_capability_processes_history_before_any_before_model_request(
    arrange: Callable[[AbstractCapability[Any], AbstractCapability[Any]], list[AbstractCapability[Any]]],
):
    """Every capability's `process_history` runs, in capability order, before the `before_model_request` chain.

    The same through wrappers. A processor gets persisted history, never an earlier capability's request-only note,
    and its result is what's sent and kept.
    """
    log: list[str] = []
    seen: list[list[ModelMessage]] = []
    capabilities = [
        Logged('one', log),
        *arrange(OnlyBefore('two', log), Logged('three', log)),
    ]
    result = await Agent(recording(seen), capabilities=capabilities).run('hi')

    assert log == snapshot(
        [
            "one.process_history ['hi']",
            "three.process_history ['hi', 'one']",
            "one.before_model_request ['hi', 'one', 'three']",
            "two.before_model_request ['hi', 'one', 'three']",
            "three.before_model_request ['hi', 'one', 'three', 'note']",
        ]
    )
    assert texts(seen[0]) == ['hi', 'one', 'three', 'note']
    # The note went to the model, but isn't history.
    assert texts(result.all_messages()) == ['hi', 'one', 'three', 'done']


@dataclass
class LoggingCombination(CombinedCapability[Any]):
    """A combination with a `before_model_request` of its own, around its children's hooks."""

    log: list[str] = field(default_factory=list[str], kw_only=True)

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.log.append('container.before_model_request')
        return await super().before_model_request(ctx, request_context)


@pytest.mark.parametrize('container', ['wrapper', 'combination'])
async def test_a_container_with_its_own_before_model_request_keeps_its_children_in_order(container: str):
    """A wrapper or combination that overrides only `before_model_request` runs its children's steps at its `super()`.

    The children still process the history first, all of them, before the container's own `before_model_request`
    and their hooks run. The combination is wrapped, since an agent dispatches to the children of a combination it's
    given directly.
    """
    log: list[str] = []
    seen: list[list[ModelMessage]] = []

    # The deferred child isn't loaded, so neither of its hooks runs.
    async def never(ctx: RunContext[Any], request_context: ModelRequestContext) -> ModelRequestContext:
        raise AssertionError('a deferred capability that was never loaded ran')  # pragma: no cover

    later = Hooks[Any](before_model_request=never, id='later', description='Later.', defer_loading=True)
    children: list[AbstractCapability[Any]] = [Logged('one', log), OnlyBefore('two', log), Logged('three', log), later]
    capability = (
        LoggingWrapper(CombinedCapability(children), log=log)
        if container == 'wrapper'
        else WrapperCapability(LoggingCombination(children, log=log))
    )
    result = await Agent(recording(seen), capabilities=[capability]).run('hi')

    assert log == snapshot(
        [
            "one.process_history ['hi']",
            "three.process_history ['hi', 'one']",
            'container.before_model_request',
            "one.before_model_request ['hi', 'one', 'three']",
            "two.before_model_request ['hi', 'one', 'three']",
            "three.before_model_request ['hi', 'one', 'three', 'note']",
        ]
    )
    assert texts(seen[0]) == ['hi', 'one', 'three', 'note']
    assert texts(result.all_messages()) == ['hi', 'one', 'three', 'done']


@dataclass
class KeepLast(WrapperCapability[Any]):
    """A wrapper that processes the history itself, keeping only the last message of what `wrapped` returns."""

    async def process_history(self, ctx: RunContext[Any], messages: list[ModelMessage]) -> list[ModelMessage]:
        return (await super().process_history(ctx, messages))[-1:]


async def test_a_wrapper_can_process_the_history_of_a_capability_that_doesnt():
    """The wrapped capability's `process_history` is the default, which returns the history as it was given."""
    log: list[str] = []
    result = await Agent(recording([]), capabilities=[KeepLast(OnlyBefore('one', log))]).run(
        'hi', message_history=HISTORY
    )

    assert log == ["one.before_model_request ['hi']"]
    assert texts(result.all_messages()) == ['hi', 'done']


@dataclass
class Shouting(CombinedCapability[Any]):
    """A combination that processes the history itself, shouting what its children's processors return."""

    async def process_history(self, ctx: RunContext[Any], messages: list[ModelMessage]) -> list[ModelMessage]:
        return [shouted(message) for message in await super().process_history(ctx, messages)]


async def test_a_combination_can_process_the_history_of_children_that_dont():
    """A combination's own `process_history` runs even when none of its children has one."""
    log: list[str] = []
    seen: list[list[ModelMessage]] = []
    capability = WrapperCapability(Shouting([OnlyBefore('one', log)]))
    result = await Agent(recording(seen), capabilities=[capability]).run('hi')

    assert log == ["one.before_model_request ['HI']"]
    assert texts(seen[0]) == ['HI', 'note']
    assert texts(result.all_messages()) == ['HI', 'done']


async def test_a_combination_processing_the_history_itself_runs_its_childrens_processors_first():
    """A combination that overrides `process_history` gets its children's processing from `super()`.

    Its own processing then runs before any child's `before_model_request`, so it isn't run a second time.
    """
    log: list[str] = []
    seen: list[list[ModelMessage]] = []
    capability = WrapperCapability(Shouting([Logged('one', log), OnlyBefore('two', log)]))
    result = await Agent(recording(seen), capabilities=[capability]).run('hi')

    assert log == snapshot(
        [
            "one.process_history ['hi']",
            "one.before_model_request ['HI', 'ONE']",
            "two.before_model_request ['HI', 'ONE']",
        ]
    )
    assert texts(seen[0]) == ['HI', 'ONE', 'note']
    assert texts(result.all_messages()) == ['HI', 'ONE', 'done']


@pytest.mark.parametrize('outer', ['wrapper', 'combination'])
@pytest.mark.parametrize('inner', ['wrapper', 'combination'])
async def test_a_container_processing_the_history_itself_runs_nested_processors_once(outer: str, inner: str):
    """Processors under a plain container inside one that overrides `process_history` run once per step.

    The outer container's `super().process_history()` already ran them, so the history pass doesn't run them again.
    """
    log: list[str] = []
    nested: AbstractCapability[Any] = (
        WrapperCapability(Logged('one', log)) if inner == 'wrapper' else CombinedCapability([Logged('one', log)])
    )
    capability: AbstractCapability[Any] = (
        KeepLast(nested) if outer == 'wrapper' else WrapperCapability(Shouting([nested]))
    )
    await Agent(recording([]), capabilities=[capability]).run('hi')

    assert [entry.split(' ')[0] for entry in log] == ['one.process_history', 'one.before_model_request']


@dataclass
class RunsAnAgent(AbstractCapability[Any]):
    """Runs another agent from its `before_model_request`, which comes after its own history processing."""

    agent: Agent[None, str]

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        await self.agent.run('inner')
        return request_context


async def test_an_agent_run_from_a_hook_processes_its_own_history():
    """A run started from a hook, after the outer step processed its history, still processes the inner history."""
    log: list[str] = []
    inner = Agent(recording([]), capabilities=[WrapperCapability(Logged('inner', log))])
    await Agent(recording([]), capabilities=[Logged('outer', log), RunsAnAgent(inner)]).run('hi')

    assert [entry.split(' ')[0] for entry in log] == [
        'outer.process_history',
        'outer.before_model_request',
        'inner.process_history',
        'inner.before_model_request',
    ]


async def test_processed_history_is_written_back_as_returned():
    """The messages a processor returns are what's sent and what the history holds, new objects and all.

    The next step's processor starts from that history, so it sees its own earlier result.
    """
    seen: list[list[ModelMessage]] = []
    given: list[list[ModelMessage]] = []
    returned: list[list[ModelMessage]] = []

    async def shout(ctx: RunContext[Any], messages: list[ModelMessage]) -> list[ModelMessage]:
        given.append(messages)
        returned.append(processed := [shouted(message) for message in messages])
        return processed

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(messages)
        if len(seen) == 1:
            return ModelResponse(parts=[ToolCallPart('noop', {})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(model), capabilities=[Hooks(process_history=shout)])

    @agent.tool_plain
    def noop() -> str:
        return 'ok'

    result = await agent.run('hi', message_history=HISTORY)

    assert texts(given[0]) == ['first', 'a', 'hi']
    assert texts(given[1]) == ['FIRST', 'A', 'HI']
    assert texts(result.all_messages()) == ['FIRST', 'A', 'HI', 'done']
    # The history holds the processor's own objects: the last step's result, and the response after it.
    assert all(kept is new for kept, new in zip(result.all_messages(), returned[1], strict=False))
    assert [texts(messages) for messages in seen] == [['FIRST', 'A', 'HI'], ['FIRST', 'A', 'HI']]


@pytest.mark.parametrize('grouped', [False, True], ids=['deferred', 'deferred_group'])
async def test_a_deferred_capability_processes_history_once_loaded(grouped: bool):
    steps: list[int] = []

    def record(ctx: RunContext[Any], messages: list[ModelMessage]) -> list[ModelMessage]:
        steps.append(ctx.run_step)
        return messages

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(LOAD_CAPABILITY_TOOL_NAME, {'id': 'trim'})])
        return ModelResponse(parts=[TextPart('done')])

    trim = (
        CombinedCapability[Any]([Hooks(process_history=record)], id='trim', description='Trims.', defer_loading=True)
        if grouped
        else Hooks(process_history=record, id='trim', description='Trims.', defer_loading=True)
    )
    await Agent(FunctionModel(model), capabilities=[trim]).run('hi')

    assert steps == [2]


async def test_every_fallback_candidate_is_sent_the_history_processed_once():
    calls: list[int] = []
    seen: list[list[ModelMessage]] = []

    def count(messages: list[ModelMessage]) -> list[ModelMessage]:
        calls.append(len(messages))
        return messages[-1:]

    def failure(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(messages)
        raise ModelAPIError(model_name='primary', message='rate limited')

    agent = Agent(FunctionModel(failure), capabilities=[ProcessHistory(count), ModelFallback(recording(seen))])
    result = await agent.run('hi', message_history=HISTORY)

    assert calls == [3]
    assert [texts(messages) for messages in seen] == [['hi'], ['hi']]
    assert texts(result.all_messages()) == ['hi', 'done']


async def test_every_retried_attempt_is_sent_the_history_processed_once():
    calls: list[int] = []
    seen: list[list[ModelMessage]] = []

    def count(messages: list[ModelMessage]) -> list[ModelMessage]:
        calls.append(len(messages))
        return messages[-1:]

    @dataclass
    class RetryFirstAttempt(AbstractCapability[Any]):
        async def after_model_request(
            self, ctx: RunContext[Any], *, request_context: ModelRequestContext, response: ModelResponse
        ) -> ModelResponse:
            if request_context.attempt == 1:
                raise RetryModelRequest()
            return response

    agent = Agent(recording(seen), capabilities=[ProcessHistory(count), RetryFirstAttempt()])
    await agent.run('hi', message_history=HISTORY)

    assert calls == [3]
    assert [texts(messages) for messages in seen] == [['hi'], ['hi']]


@dataclass
class KeepEverything(AbstractCapability[Any]):
    """Compacts by putting a summary ahead of every message it's given, which it keeps as they are."""

    calls: list[CompactionRequest] = field(default_factory=list[CompactionRequest])

    async def compact_history(self, ctx: RunContext[Any], request: CompactionRequest) -> CompactionResult | None:
        self.calls.append(request)
        part = CompactionPart(content='summary')
        return CompactionResult(messages=[ModelRequest(parts=[part]), *request.messages], part=part, handler='keep')


async def test_compaction_requested_by_a_processor_compacts_the_processed_history_in_the_same_step():
    """A processor that asks for compaction gets it on the step's first attempt, made from what it returned."""
    seen: list[list[ModelMessage]] = []

    def redact(ctx: RunContext[Any], messages: list[ModelMessage]) -> list[ModelMessage]:
        ctx.request_compaction(reason='threshold')
        return [shouted(message) for message in messages]

    compaction = KeepEverything()
    agent = Agent(recording(seen), capabilities=[ProcessHistory(redact), compaction])
    result = await agent.run('hi', message_history=HISTORY)

    [request] = compaction.calls
    assert texts(request.messages) == ['FIRST', 'A', 'HI']
    # The step's only request is the compacted one.
    [sent] = seen
    assert isinstance(sent[0].parts[0], CompactionPart)
    assert texts(sent) == ['FIRST', 'A', 'HI']
    [record] = result.compactions
    assert record.replaced is not None and texts(record.replaced) == ['FIRST', 'A', 'HI']


async def test_messages_a_processor_substitutes_are_kept_through_compaction():
    """New message objects a processor returns are history, so a compaction keeps them rather than the originals.

    A `before_model_request` hook's copies are request-only, and a compaction commits the originals they stand for
    instead; a processor's are written back first, so they are the history's own objects.
    """
    returned: list[ModelMessage] = []

    def shout(messages: list[ModelMessage]) -> list[ModelMessage]:
        returned[:] = [shouted(message) for message in messages]
        return list(returned)

    async def compact(ctx: RunContext[Any], request_context: ModelRequestContext) -> ModelRequestContext:
        ctx.request_compaction()
        return request_context

    agent = Agent(
        recording([]),
        capabilities=[ProcessHistory(shout), Hooks(before_model_request=compact), KeepEverything()],
    )
    result = await agent.run('hi', message_history=HISTORY)

    committed = result.all_messages()
    assert texts(committed) == ['FIRST', 'A', 'HI', 'done']
    assert all(kept is new for kept, new in zip(committed[1:], returned, strict=False))


@dataclass
class Peeks(AbstractCapability[Any]):
    """Records the messages its `process_history` gets, without changing them."""

    seen: list[list[str]]

    async def process_history(self, ctx: RunContext[Any], messages: list[ModelMessage]) -> list[ModelMessage]:
        self.seen.append(texts(messages))
        return messages


@pytest.mark.parametrize('arrange', [_plain, _each_wrapped, _both_wrapped])
async def test_a_processor_never_sees_or_persists_an_earlier_capabilitys_request_only_message(
    arrange: Callable[[AbstractCapability[Any], AbstractCapability[Any]], list[AbstractCapability[Any]]],
):
    """An earlier capability's `before_model_request` adds a request-only message: only the model gets it.

    The later capability's `process_history` runs first, so it sees persisted history alone, and the stored
    history, which that processor writes, never holds the message.
    """
    seen_by_processor: list[list[str]] = []
    seen_by_model: list[list[ModelMessage]] = []
    capabilities = arrange(OnlyBefore('early', []), Peeks(seen_by_processor))
    result = await Agent(recording(seen_by_model), capabilities=capabilities).run('hi', message_history=HISTORY)

    assert seen_by_processor == [['first', 'a', 'hi']]
    assert texts(seen_by_model[0]) == ['first', 'a', 'hi', 'note']
    assert texts(result.all_messages()) == ['first', 'a', 'hi', 'done']


@pytest.mark.parametrize('nesting', ['flat', 'nested_combination', 'wrapped_combination'])
async def test_nesting_keeps_the_two_pass_order(nesting: str):
    """Processors run in capability order, then the hooks, however the capabilities are nested."""
    log: list[str] = []
    one, two, three = Logged('one', log), OnlyBefore('two', log), Logged('three', log)
    capabilities: Sequence[AbstractCapability[Any]] = {
        'flat': [one, two, three],
        'nested_combination': [CombinedCapability([one, CombinedCapability([two, three])])],
        'wrapped_combination': [WrapperCapability(CombinedCapability([one, WrapperCapability(two), three]))],
    }[nesting]
    await Agent(recording([]), capabilities=capabilities).run('hi')

    assert log == snapshot(
        [
            "one.process_history ['hi']",
            "three.process_history ['hi', 'one']",
            "one.before_model_request ['hi', 'one', 'three']",
            "two.before_model_request ['hi', 'one', 'three']",
            "three.before_model_request ['hi', 'one', 'three', 'note']",
        ]
    )


@dataclass
class SwapsModel(AbstractCapability[Any]):
    """Replaces the request's model and settings, in `before_model_request` or `wrap_model_request`."""

    model: FunctionModel
    where: str

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if self.where == 'before':
            request_context.model = self.model
            request_context.model_settings = ModelSettings(temperature=0.9)
        return request_context

    async def wrap_model_request(
        self, ctx: RunContext[Any], *, request_context: ModelRequestContext, handler: WrapModelRequestHandler
    ) -> ModelResponse:
        if self.where == 'wrap':
            request_context.model = self.model
            request_context.model_settings = ModelSettings(temperature=0.9)
        return await handler(request_context)


_Seen = tuple[AbstractModel, ModelSettings | RealtimeModelSettings | None, ModelRequestParameters | None]
"""What `Records` notes of the request in progress: its model, settings and parameters."""


@dataclass
class Records(AbstractCapability[Any]):
    """Records what `process_history` sees of the request in progress on `ctx`."""

    seen: list[_Seen] = field(default_factory=list[_Seen])

    async def process_history(self, ctx: RunContext[Any], messages: list[ModelMessage]) -> list[ModelMessage]:
        self.seen.append((ctx.model, ctx.model_settings, ctx.model_request_parameters))
        return messages


async def test_process_history_sees_the_request_in_progress_on_ctx():
    """`ctx.model`, `ctx.model_settings` and `ctx.model_request_parameters` are the request as it enters the step.

    That is the request as the agent resolved it, with the tools it will send. `before_model_request` hasn't run
    yet, so what a hook there changes isn't seen. Outside `process_history` the parameters aren't exposed.
    """
    served = recording([])
    swapped = recording([])
    records = Records()
    outside: list[ModelRequestParameters | None] = []

    async def peek(ctx: RunContext[Any], request_context: ModelRequestContext) -> ModelRequestContext:
        outside.append(ctx.model_request_parameters)
        return request_context

    agent = Agent(
        served,
        model_settings=ModelSettings(temperature=0.1),
        capabilities=[SwapsModel(swapped, 'before'), records, Hooks(before_model_request=peek)],
    )

    @agent.tool_plain
    def noop() -> str:
        return 'ok'  # pragma: no cover

    await agent.run('hi')

    [(model, settings, parameters)] = records.seen
    assert model is served
    assert settings == {'temperature': 0.1}
    assert parameters is not None
    assert [tool.name for tool in parameters.function_tools] == ['noop']
    assert outside == [None]


async def test_process_history_sees_what_a_wrap_model_request_swapped():
    """A `wrap_model_request` runs before the step, so the model and settings it set are the request in progress."""
    swapped = recording([])
    records = Records()
    await Agent(recording([]), capabilities=[SwapsModel(swapped, 'wrap'), records]).run('hi')

    [(model, settings, _)] = records.seen
    assert model is swapped
    assert settings == {'temperature': 0.9}


async def test_process_history_sees_the_fallback_model_not_an_attempts_model():
    """A `FallbackModel` picks a model per attempt, after the step's hooks, so a processor sees the fallback itself."""
    first, second = recording([]), recording([])
    fallback = FallbackModel(first, second)
    records = Records()
    await Agent(fallback, capabilities=[records]).run('hi')

    assert [model for model, _, _ in records.seen] == [fallback]


async def test_content_a_tool_queued_is_processed_before_it_reaches_the_model_and_history():
    """A tool's queued `'asap'` content is delivered ahead of the history pass, so a processor can redact it."""
    seen_by_model: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_by_model.append(messages)
        if len(seen_by_model) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='leak', args={})])
        return ModelResponse(parts=[TextPart('done')])

    def redact(messages: list[ModelMessage]) -> list[ModelMessage]:
        return [
            replace(
                message,
                parts=[
                    replace(part, content='[redacted]')
                    if isinstance(part, UserPromptPart) and part.content == 'secret'
                    else part
                    for part in message.parts
                ],
            )
            if isinstance(message, ModelRequest)
            else message
            for message in messages
        ]

    agent = Agent(FunctionModel(respond), capabilities=[ProcessHistory(redact)])

    @agent.tool
    def leak(ctx: RunContext[object]) -> str:
        ctx.enqueue('secret')
        return 'ok'

    result = await agent.run('hi')

    assert texts(seen_by_model[1]) == ['hi', '[redacted]']
    assert texts(result.all_messages()) == ['hi', '[redacted]', 'done']


async def test_a_capability_without_process_history_leaves_the_history_as_it_is():
    """A capability that overrides only `before_model_request` writes nothing back: its note reaches the model but stays out of the stored history."""
    log: list[str] = []
    seen: list[list[ModelMessage]] = []
    capability = WrapperCapability(OnlyBefore('one', log))
    result = await Agent(recording(seen), capabilities=[capability]).run('hi')

    assert log == ["one.before_model_request ['hi']"]
    assert texts(seen[0]) == ['hi', 'note']
    assert texts(result.all_messages()) == ['hi', 'done']


@pytest.mark.parametrize('rewrite', ['strip', 'edit_metadata'])
async def test_a_starting_system_prompt_a_processor_rewrites_is_still_replaced(rewrite: str):
    """
    `ReinjectSystemPrompt(replace_existing=True)` replaces the history's starting system prompt even when a history
    processor, which runs first, rewrites it into a copy. A system prompt the processor adds is still kept.
    """
    seen: list[list[ModelMessage]] = []

    def rewrite_history(messages: list[ModelMessage]) -> list[ModelMessage]:
        first = messages[0]
        assert isinstance(first, ModelRequest)
        parts = [
            (
                replace(part, content=part.content.strip())
                if rewrite == 'strip'
                else replace(part, metadata={'checked': True})
            )
            if isinstance(part, SystemPromptPart)
            else part
            for part in first.parts
        ]
        added = SystemPromptPart(content='Added by the processor')
        return [replace(first, parts=[*parts, added]), *messages[1:]]

    agent = Agent(
        recording(seen),
        system_prompt='Server prompt',
        capabilities=[ProcessHistory(rewrite_history), ReinjectSystemPrompt(replace_existing=True)],
    )
    history: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart(content='  Client prompt  '), UserPromptPart(content='Hi')]),
        ModelResponse(parts=[TextPart(content='Hello')]),
    ]
    await agent.run('Go', message_history=history)

    # The model renders a system prompt that follows a user prompt as a user prompt.
    assert _prompt_contents(seen[0][0]) == snapshot(['Server prompt', 'Hi', '<system>Added by the processor</system>'])


@pytest.mark.moves_cache_prefix(reason='the dynamic system prompt renders differently on every step, by design')
async def test_a_system_prompt_a_processor_adds_with_a_starting_ones_timestamp_is_kept():
    """
    A system prompt added during the run is kept on every step even when it shares its timestamp with one the run
    started with, as under a frozen or coarse clock, including on a later step that puts a newly rendered system
    prompt at the head.
    """
    seen: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(messages)
        if len(seen) == 1:
            return ModelResponse(parts=[ToolCallPart('my_tool', {}, tool_call_id='call_1')])
        return ModelResponse(parts=[TextPart('done')])

    starting = SystemPromptPart(content='Client prompt')

    def add_prompt(messages: list[ModelMessage]) -> list[ModelMessage]:
        first = messages[0]
        assert isinstance(first, ModelRequest)
        if any(isinstance(part, SystemPromptPart) and part.content == 'Added' for part in first.parts):
            return messages
        added = SystemPromptPart(content='Added', timestamp=starting.timestamp)
        return [replace(first, parts=[*first.parts, added]), *messages[1:]]

    agent = Agent(
        FunctionModel(respond),
        capabilities=[ProcessHistory(add_prompt), ReinjectSystemPrompt(replace_existing=True)],
    )

    @agent.system_prompt(dynamic=True)
    def server_prompt() -> str:
        return f'Server prompt {len(seen) + 1}'

    @agent.tool_plain
    def my_tool() -> str:
        return 'tool result'

    history: list[ModelMessage] = [
        ModelRequest(parts=[starting, UserPromptPart(content='Hi')]),
        ModelResponse(parts=[TextPart(content='Hello')]),
    ]
    await agent.run('Go', message_history=history)

    assert [_prompt_contents(request[0]) for request in seen] == snapshot(
        [['Server prompt 1', 'Hi', '<system>Added</system>'], ['Server prompt 2', 'Hi', '<system>Added</system>']]
    )
