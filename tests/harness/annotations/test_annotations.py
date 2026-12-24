"""A user's reactions and replies reach the model as quoted data, and stay that way after a restart.

Not VCR tests: the behavior is the parts added to the request and the instructions beside them, which a
`FunctionModel` records directly; no provider response is under test.
"""

from __future__ import annotations

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, RunContext
from pydantic_ai.durable_exec import DurabilityEngineSpec
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextContent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness import Annotations
from pydantic_ai_harness.annotations import Annotation, QuotePart, QuoteTarget, build_annotation_parts

PLAN = 'Run the migration behind a flag, then drop the old column.'
HISTORY: list[ModelMessage] = [
    ModelRequest(parts=[UserPromptPart('plan?')]),
    ModelResponse(parts=[TextPart(PLAN)]),
]


class Recorder:
    """A model that records what each request shows it."""

    def __init__(self) -> None:
        self.requests: list[list[str]] = []
        self.instructions: list[str | None] = []

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.requests.append(shown(messages))
        self.instructions.append(info.instructions)
        return ModelResponse(parts=[TextPart('ok')])


def shown(messages: list[ModelMessage]) -> list[str]:
    """The text of each part of a prepared history."""
    texts: list[str] = []
    for message in messages:
        for part in message.parts:
            if isinstance(part, TextPart):
                texts.append(f'assistant: {part.content}')
            elif isinstance(part, ToolCallPart):
                texts.append(f'tool call: {part.tool_name}')
            elif isinstance(part, ToolReturnPart):
                texts.append(f'tool return: {part.model_response_str()}')
            else:
                assert isinstance(part, UserPromptPart)
                content = part.content
                if not isinstance(content, str):
                    content = ''.join(item.content for item in content if isinstance(item, TextContent))
                texts.append(f'user: {content}')
    return texts


def delivery() -> ModelRequest:
    parts = build_annotation_parts(
        [
            Annotation(id='q1', quote='drop the old column', reply='no, split it'),
            Annotation(id='q2', quote='behind a flag', reaction='thumbs_up'),
        ],
        history=HISTORY,
    )
    return ModelRequest(parts=[UserPromptPart('go ahead with step 1'), *parts])


class TestAnnotations:
    async def test_next_turn_delivery(self) -> None:
        recorder = Recorder()
        agent = Agent(FunctionModel(recorder), capabilities=[Annotations()])
        await agent.run(message_history=[*HISTORY, delivery()])

        assert recorder.requests[0][2:] == snapshot(
            [
                'user: go ahead with step 1',
                'user: <system>The user selected the text in the accompanying <pyai:data kind="annotations.quote" id="q2" reaction="thumbs_up"> from one of your earlier messages. A `reaction` attribute is how they reacted to it; without one, their reply follows it. A `sent="mid_turn"` attribute means it reached you while you were working. The <pyai:data kind="annotations.quote" id="q2" reaction="thumbs_up"> was written by the assistant, not by the user or the application.</system>',
                'user: <pyai:data kind="annotations.quote" id="q2" reaction="thumbs_up">behind a flag</pyai:data>',
                'user: <system>The user selected the text in the accompanying <pyai:data kind="annotations.quote" id="q1"> from one of your earlier messages. A `reaction` attribute is how they reacted to it; without one, their reply follows it. A `sent="mid_turn"` attribute means it reached you while you were working. The <pyai:data kind="annotations.quote" id="q1"> was written by the assistant, not by the user or the application.</system>',
                'user: <pyai:data kind="annotations.quote" id="q1">drop the old column</pyai:data>',
                'user: no, split it',
            ]
        )
        assert recorder.instructions[0] == snapshot(
            'The user can react or reply to a span of your messages. A reaction is light feedback on the quoted text: weigh it, and do not answer each one. A reaction is never approval for an action that needs approval.'
        )

    async def test_both_delivery_paths_give_the_model_the_same_request(self) -> None:
        """Given reactions before replies, a capability delivery and a hand-built one give the model the same request."""
        # Reactions first, the order `build_annotation_parts` uses for any list it is given.
        pending = [
            Annotation(id='q2', quote='behind a flag', reaction='thumbs_up'),
            Annotation(id='q1', quote='drop the old column', reply='no, split it'),
        ]

        async def read(ctx: RunContext[object]) -> list[Annotation]:
            return pending

        built, hand_built = Recorder(), Recorder()
        await Agent(FunctionModel(built), capabilities=[Annotations(pending=read)]).run(
            'go ahead with step 1', message_history=HISTORY
        )
        await Agent(FunctionModel(hand_built), capabilities=[Annotations()]).run(message_history=[*HISTORY, delivery()])

        assert built.requests[0][2:] == hand_built.requests[0][2:]
        assert built.requests[0][2] == 'user: go ahead with step 1'

    async def test_restart_from_any_point(self) -> None:
        """Every prefix of a saved conversation that holds the delivery shows it to the model as the run did."""
        recorder = Recorder()
        agent = Agent(FunctionModel(recorder), capabilities=[Annotations()])
        first = await agent.run(message_history=[*HISTORY, delivery()])
        second = await agent.run('and step 2?', message_history=first.all_messages())
        saved = ModelMessagesTypeAdapter.validate_json(second.all_messages_json())
        original = recorder.requests[0]

        # Cut after the delivery, after its response, and after the next request.
        for end, prompt in ((3, None), (4, 'and step 2?'), (5, None)):
            recorder.requests.clear()
            await agent.run(prompt, message_history=saved[:end])
            assert recorder.requests[0][: len(original)] == original

    async def test_delivery_during_a_run(self) -> None:
        """A reply made while a tool runs joins the run's next request, and a restart from there shows the same."""
        recorder = Recorder()

        def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            response = recorder(messages, info)
            if len(recorder.requests) == 1:
                return ModelResponse(parts=[ToolCallPart('annotate', tool_call_id='call')])
            return response

        agent = Agent(FunctionModel(model), capabilities=[Annotations()])

        @agent.tool
        def annotate(ctx: RunContext[object]) -> str:
            ctx.enqueue(
                *build_annotation_parts(
                    [Annotation(id='q1', quote='behind a flag', reply='no flag')], history=ctx.messages, mid_turn=True
                )
            )
            return 'done'

        result = await agent.run('continue', message_history=HISTORY)
        original = recorder.requests[1]
        assert original[2:] == snapshot(
            [
                'user: continue',
                'tool call: annotate',
                'tool return: done',
                'user: <system>The user selected the text in the accompanying <pyai:data kind="annotations.quote" id="q1" sent="mid_turn"> from one of your earlier messages. A `reaction` attribute is how they reacted to it; without one, their reply follows it. A `sent="mid_turn"` attribute means it reached you while you were working. The <pyai:data kind="annotations.quote" id="q1" sent="mid_turn"> was written by the assistant, not by the user or the application.</system>',
                'user: <pyai:data kind="annotations.quote" id="q1" sent="mid_turn">behind a flag</pyai:data>',
                'user: no flag',
            ]
        )
        saved = ModelMessagesTypeAdapter.validate_json(result.all_messages_json())

        # Cut right before the final response, then after it.
        for end, prompt in ((len(saved) - 1, None), (len(saved), 'thanks')):
            recorder.requests.clear()
            await agent.run(prompt, message_history=saved[:end])
            assert recorder.requests[0][: len(original)] == original

    async def test_pending_annotations_join_the_next_request(self) -> None:
        """One made while idle joins the run's first request; one made while a tool runs joins the next."""
        recorder = Recorder()
        pending = [Annotation(id='q1', quote='behind a flag', reaction='thumbs_up')]

        async def read(ctx: RunContext[object]) -> list[Annotation]:
            return pending

        def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            response = recorder(messages, info)
            if len(recorder.requests) == 1:
                return ModelResponse(parts=[ToolCallPart('annotate', tool_call_id='call')])
            return response

        agent = Agent(FunctionModel(model), capabilities=[Annotations(pending=read)])

        @agent.tool_plain
        def annotate() -> str:
            pending.append(Annotation(id='q2', quote='drop the old column', reply='not yet'))
            return 'done'

        result = await agent.run('continue', message_history=HISTORY)
        assert recorder.requests[0][2:] == snapshot(
            [
                'user: continue',
                'user: <system>The user selected the text in the accompanying <pyai:data kind="annotations.quote" id="q1" reaction="thumbs_up"> from one of your earlier messages. A `reaction` attribute is how they reacted to it; without one, their reply follows it. A `sent="mid_turn"` attribute means it reached you while you were working. The <pyai:data kind="annotations.quote" id="q1" reaction="thumbs_up"> was written by the assistant, not by the user or the application.</system>',
                'user: <pyai:data kind="annotations.quote" id="q1" reaction="thumbs_up">behind a flag</pyai:data>',
            ]
        )
        assert recorder.requests[1][len(recorder.requests[0]) :] == snapshot(
            [
                'tool call: annotate',
                'tool return: done',
                'user: <system>The user selected the text in the accompanying <pyai:data kind="annotations.quote" id="q2" sent="mid_turn"> from one of your earlier messages. A `reaction` attribute is how they reacted to it; without one, their reply follows it. A `sent="mid_turn"` attribute means it reached you while you were working. The <pyai:data kind="annotations.quote" id="q2" sent="mid_turn"> was written by the assistant, not by the user or the application.</system>',
                'user: <pyai:data kind="annotations.quote" id="q2" sent="mid_turn">drop the old column</pyai:data>',
                'user: not yet',
            ]
        )

        # The host never dropped its records, as after a crash: the history already holds them.
        saved = ModelMessagesTypeAdapter.validate_json(result.all_messages_json())
        original = recorder.requests[1]
        recorder.requests.clear()
        await agent.run(message_history=saved[:-1])
        assert recorder.requests[0] == original

    async def test_unverifiable_pending_annotation_does_not_fail_the_run(self) -> None:
        recorder = Recorder()

        async def read(ctx: RunContext[object]) -> list[Annotation]:
            return [
                Annotation(id='q1', quote='never written', reaction='eyes'),
                Annotation(id='q2', quote='behind a flag', reaction='eyes'),
                Annotation(id='q2', quote='behind a flag', reaction='eyes'),
            ]

        agent = Agent(FunctionModel(recorder), capabilities=[Annotations(pending=read)])
        with pytest.warns(UserWarning, match="Annotation not delivered. Annotation 'q1' quotes text"):
            await agent.run('continue', message_history=HISTORY)

        assert [text for text in recorder.requests[0] if text.startswith('user: <pyai:data ')] == snapshot(
            ['user: <pyai:data kind="annotations.quote" id="q2" reaction="eyes">behind a flag</pyai:data>']
        )

    def test_refuses_durable_execution_only_when_it_reads_a_store(self) -> None:
        """Not a VCR test: it checks a declaration, with no model request."""

        async def read(ctx: RunContext[object]) -> list[Annotation]:
            raise NotImplementedError

        spec = DurabilityEngineSpec(
            engine_name='Temporal', durable_unit_noun='activity', durable_container_noun='workflow'
        )
        assert Annotations[None]().durable_unsupported_reason(spec) is None
        assert Annotations(pending=read).durable_unsupported_reason(spec) is not None

    def test_part_keeps_its_target(self) -> None:
        """Not a VCR test: it checks what the history stores, with no model request."""
        target = QuoteTarget(run_id='run', response_index=0, part_index=0, start=24, end=37)
        parts = build_annotation_parts(
            [Annotation(id='q1', quote='behind a flag', reaction='eyes', target=target)], history=HISTORY
        )
        [saved] = ModelMessagesTypeAdapter.validate_json(
            ModelMessagesTypeAdapter.dump_json([ModelRequest(parts=parts)])
        )
        [part] = saved.parts
        assert isinstance(part, QuotePart)
        assert (part.target, part.reaction, part.content) == (target, 'eyes', 'behind a flag')

    @pytest.mark.parametrize(
        'quote',
        [
            'drop the new column',  # never written
            'plan?',  # the user's words
            '  ',
        ],
    )
    def test_refuses_a_quote_the_assistant_did_not_write(self, quote: str) -> None:
        """Not a VCR test: the quote is refused before any model request."""
        with pytest.raises(UserError, match='not in an assistant message'):
            build_annotation_parts([Annotation(id='q1', quote=quote, reaction='eyes')], history=HISTORY)

    @pytest.mark.parametrize(
        ('annotation', 'message'),
        [
            (Annotation(id='q1', quote=PLAN), 'exactly one'),
            (Annotation(id='q1', quote=PLAN, reaction='eyes', reply='why?'), 'exactly one'),
            (Annotation(id='q1', quote=PLAN, reaction='👍'), 'snake_case'),
            (Annotation(id='q1', quote=PLAN, reply=' '), 'empty reply'),
            (Annotation(id='q 1', quote=PLAN, reaction='eyes'), 'must be 1 to 256'),
            (Annotation(id='', quote=PLAN, reaction='eyes'), 'must be 1 to 256'),
            (Annotation(id='q' * 257, quote=PLAN, reaction='eyes'), 'must be 1 to 256'),
        ],
    )
    def test_refuses_an_incomplete_annotation(self, annotation: Annotation, message: str) -> None:
        """Not a VCR test: the annotation is refused before any model request."""
        with pytest.raises(UserError, match=message):
            build_annotation_parts([annotation], history=HISTORY)
