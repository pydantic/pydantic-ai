"""`InstrumentationSettings(include_binary_content=False)` must not leak base64 into any span.

Media in tool results is recorded as the GenAI message parts a user prompt records, with or without the flag.

These run against `FunctionModel` rather than a cassette: the leak is in our own OTel serialization
of `BinaryContent`, which is provider-independent, so a recording would only add a base64 image
payload to the repo without exercising anything the fake model doesn't.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, fields, replace
from typing import Any

import pytest
from pydantic import BaseModel

from pydantic_ai import (
    Agent,
    BinaryImage,
    CallDeferred,
    DeferredToolRequests,
    FilePart,
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NativeToolReturnPart,
    TextPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
    UploadedFile,
    UserPromptPart,
)
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities.instrumentation import Instrumentation
from pydantic_ai.messages import ModelMessagesTypeAdapter, TextContent, ToolResultAttachment
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.tools import RunContext, ToolDefinition

from ._inline_snapshot import snapshot
from .conftest import IsStr, try_import

with try_import() as imports_successful:
    from logfire.testing import CaptureLogfire

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='logfire not installed'),
]

IMAGE = BinaryImage(data=b'\x89PNG' + b'kiwi' * 32, media_type='image/png')

REDACTED_IMAGE: dict[str, Any] = {
    'media_type': 'image/png',
    'vendor_metadata': None,
    'kind': 'binary',
    # Pinned rather than matched: `identifier` defaults to a hash of the data, so it survives as a
    # fingerprint of the very bytes the flag excludes. `docs/logfire.md` says so; a matcher here
    # would hide it from anyone reading the cases.
    'identifier': '734658',
}
"""The shape a `BinaryImage` is recorded as once its data is excluded: everything but `data`."""

REDACTED_IMAGE_PART: dict[str, Any] = {'type': 'blob', 'mime_type': 'image/png', 'modality': 'image'}
"""The GenAI message part an image in a tool result is recorded as once its data is excluded: no `content`."""


class IsSingleEntryDict:
    """Matches a one-entry dict whose only value equals `value`, without pinning its key.

    `dirty_equals` matchers like `IsStr()` are unhashable, so they can't stand in for a dict key
    that's a randomly generated `tool_call_id` (e.g. `DeferredToolRequests.metadata`).
    """

    def __init__(self, value: Any) -> None:
        self.value = value

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, dict):
            return False  # pragma: no cover
        entries: dict[str, Any] = other  # pyright: ignore[reportUnknownVariableType]
        return len(entries) == 1 and next(iter(entries.values())) == self.value

    def __repr__(self) -> str:
        return f'IsSingleEntryDict({self.value!r})'  # pragma: no cover


def image_returning_tool_agent(settings: InstrumentationSettings) -> Agent[None, str]:
    """An agent whose tool returns an image, and which then answers with text."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('gen_image', {})])
        return ModelResponse(parts=[TextPart('a kiwi')])

    agent = Agent(FunctionModel(respond), capabilities=[Instrumentation(settings=settings)], name='agent')

    @agent.tool_plain
    def gen_image() -> BinaryImage:
        return IMAGE

    return agent


def tool_return_agent(settings: InstrumentationSettings) -> Agent[None, str]:
    """An agent whose tool wraps the image in a `ToolReturn`, in each of its value fields, a nested call's content included."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('gen_image', {})])
        return ModelResponse(parts=[TextPart('a kiwi')])

    agent = Agent(FunctionModel(respond), capabilities=[Instrumentation(settings=settings)], name='agent')

    # `vendor_metadata` is typed `dict[str, Any]`, so it can hold binary content of its own.
    thumbnailed = BinaryImage(data=IMAGE.data, media_type='image/png', vendor_metadata={'thumbnail': IMAGE})

    @agent.tool_plain
    def gen_image() -> ToolReturn:
        nested = ToolResultAttachment(content=IMAGE, tool_call_id='nested', tool_name='render')
        # A text attachment's `metadata` is typed `Any`, so it can hold binary content too.
        captioned = ToolResultAttachment(
            content=TextContent('a caption', metadata={'image': IMAGE}), tool_call_id='captioned', tool_name='caption'
        )
        return ToolReturn(
            return_value=thumbnailed,
            content=['here it is', IMAGE],
            attachments=[nested, captioned],
            metadata={'img': IMAGE},
        )

    return agent


def tool_return_part_agent(settings: InstrumentationSettings) -> Agent[None, str]:
    """An agent whose tool keeps a nested tool's return part in its `ToolReturn.metadata`, as `CodeMode` does."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('gen_image', {})])
        return ModelResponse(parts=[TextPart('a kiwi')])

    agent = Agent(FunctionModel(respond), capabilities=[Instrumentation(settings=settings)], name='agent')

    @agent.tool_plain
    def gen_image() -> ToolReturn:
        part = ToolReturnPart('draw', IMAGE, tool_call_id='nested', metadata={'thumbnail': IMAGE})
        return ToolReturn(return_value='stored', metadata={'tool_returns': {'nested': part}})

    return agent


def tool_return_part_attachment_agent(settings: InstrumentationSettings) -> Agent[None, str]:
    """An agent whose tool keeps a nested tool's return part, with an image attached to its result, in its metadata."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('gen_image', {})])
        return ModelResponse(parts=[TextPart('a kiwi')])

    agent = Agent(FunctionModel(respond), capabilities=[Instrumentation(settings=settings)], name='agent')

    @agent.tool_plain
    def gen_image() -> ToolReturn:
        attachment = ToolResultAttachment(content=IMAGE, tool_call_id='nested', tool_name='draw')
        part = ToolReturnPart('draw', 'drawn', tool_call_id='nested', attachments=[attachment])
        return ToolReturn(return_value='stored', metadata={'tool_returns': {'nested': part}})

    return agent


def image_output_agent(settings: InstrumentationSettings) -> Agent[None, BinaryImage]:
    """An agent whose own output is an image."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[FilePart(content=IMAGE)])

    return Agent(
        FunctionModel(respond, profile=ModelProfile(supports_image_output=True)),
        capabilities=[Instrumentation(settings=settings)],
        output_type=BinaryImage,
        name='agent',
    )


def image_argument_output_function_agent(settings: InstrumentationSettings) -> Agent[None, str]:
    """An agent whose output function receives an image as its argument."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[ToolCallPart('final_result', {'image': {'data': IMAGE.base64, 'media_type': IMAGE.media_type}})]
        )

    def describe(image: BinaryImage) -> str:
        return image.media_type

    return Agent(
        FunctionModel(respond), capabilities=[Instrumentation(settings=settings)], output_type=describe, name='agent'
    )


def image_returning_output_function_agent(settings: InstrumentationSettings) -> Agent[None, BinaryImage]:
    """An agent whose output function *returns* an image, recorded on its own tool span."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('final_result', {'media_type': 'image/png'})])

    def render(media_type: str) -> BinaryImage:
        return IMAGE

    return Agent(
        FunctionModel(respond), capabilities=[Instrumentation(settings=settings)], output_type=render, name='agent'
    )


def text_agent(settings: InstrumentationSettings) -> Agent[None, str]:
    """An agent that just answers, for cases where the image enters through message history."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('a kiwi')])

    return Agent(FunctionModel(respond), capabilities=[Instrumentation(settings=settings)], name='agent')


def deferring_tool_agent(settings: InstrumentationSettings) -> Agent[None, Any]:
    """An agent whose tool defers with an image attached, the way an approval UI would want it."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('defer_image', {})])

    agent = Agent(
        FunctionModel(respond),
        capabilities=[Instrumentation(settings=settings)],
        output_type=[str, DeferredToolRequests],
        name='agent',
    )

    @agent.tool_plain
    def defer_image() -> str:
        raise CallDeferred(metadata={'img': IMAGE})

    return agent


class AttachImage(AbstractCapability[Any]):
    """A validation hook that adds an image to a tool's arguments, so a deferred call's `validated_args` holds it."""

    async def after_tool_validate(
        self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
    ) -> dict[str, Any]:
        return {**args, 'image': IMAGE}


def approval_with_validated_image_agent(settings: InstrumentationSettings) -> Agent[None, Any]:
    """An agent whose approval-gated tool gets an image from a validation hook, and which ends on the request."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('send_image', {'to': 'a'})])

    agent = Agent(
        FunctionModel(respond),
        capabilities=[Instrumentation(settings=settings), AttachImage()],
        output_type=[str, DeferredToolRequests],
        name='agent',
    )

    @agent.tool_plain(requires_approval=True)
    def send_image(to: str) -> str:  # pragma: no cover
        # Never approved: the case reads the run's `DeferredToolRequests` output.
        return to

    return agent


@dataclass(frozen=True)
class Case:
    """One span attribute that serializes arbitrary values and so could carry binary content."""

    id: str
    build: Callable[[InstrumentationSettings], Agent[None, Any]]
    span_name: str
    attribute: str
    redacted: Any
    """The attribute's value once `include_binary_content=False` excludes the image data."""
    history: list[ModelMessage] = field(default_factory=list[ModelMessage])
    metadata: dict[str, Any] | None = None
    """Passed to `Agent.run`, for the attribute that records the run's own metadata."""


CASES = [
    Case(
        id='tool_result',
        build=image_returning_tool_agent,
        span_name='execute_tool gen_image',
        attribute='gen_ai.tool.call.result',
        redacted=REDACTED_IMAGE_PART,
    ),
    Case(
        id='tool_return_message',
        build=image_returning_tool_agent,
        span_name='invoke_agent agent',
        attribute='pydantic_ai.all_messages',
        redacted=snapshot(
            [
                {'role': 'user', 'parts': [{'type': 'text', 'content': 'make an image'}]},
                {
                    'role': 'assistant',
                    'parts': [{'type': 'tool_call', 'id': IsStr(), 'name': 'gen_image', 'arguments': {}}],
                },
                {
                    'role': 'user',
                    'parts': [
                        {
                            'type': 'tool_call_response',
                            'id': IsStr(),
                            'name': 'gen_image',
                            'result': REDACTED_IMAGE_PART,
                        }
                    ],
                },
                {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'a kiwi'}]},
            ]
        ),
    ),
    Case(
        # `ToolReturn` is the framework's own wrapper, so it's walked into: a user's own model
        # holding a `BinaryImage` is not, and would still carry the image here.
        id='tool_return_result',
        build=tool_return_agent,
        span_name='execute_tool gen_image',
        attribute='gen_ai.tool.call.result',
        redacted=snapshot(
            {
                'return_value': REDACTED_IMAGE_PART,
                'content': ['here it is', REDACTED_IMAGE_PART],
                'attachments': [
                    {
                        'content': REDACTED_IMAGE_PART,
                        'tool_call_id': 'nested',
                        'tool_name': 'render',
                        'capability_id': None,
                    },
                    {
                        'content': {
                            'content': 'a caption',
                            'metadata': {'image': {'type': 'blob', 'mime_type': 'image/png', 'modality': 'image'}},
                            'kind': 'text-content',
                        },
                        'tool_call_id': 'captioned',
                        'tool_name': 'caption',
                        'capability_id': None,
                    },
                ],
                'metadata': {'img': REDACTED_IMAGE_PART},
                'tools': None,
                'kind': 'tool-return',
            }
        ),
    ),
    Case(
        id='tool_return_part_in_tool_return_metadata',
        build=tool_return_part_agent,
        span_name='execute_tool gen_image',
        attribute='gen_ai.tool.call.result',
        redacted=snapshot(
            {
                'return_value': 'stored',
                'content': None,
                'metadata': {
                    'tool_returns': {
                        'nested': {
                            'tool_name': 'draw',
                            'content': REDACTED_IMAGE,
                            'tool_call_id': 'nested',
                            'tool_kind': None,
                            'ui_visibility': None,
                            'metadata': {'thumbnail': REDACTED_IMAGE},
                            'timestamp': IsStr(),
                            'outcome': 'success',
                            'retry': None,
                            'answered_by': None,
                            'part_kind': 'tool-return',
                            'content_file_digests': [],
                            'file_positions': [],
                        }
                    }
                },
                'tools': None,
                'kind': 'tool-return',
            }
        ),
    ),
    Case(
        id='tool_return_part_attachment_in_tool_return_metadata',
        build=tool_return_part_attachment_agent,
        span_name='execute_tool gen_image',
        attribute='gen_ai.tool.call.result',
        redacted=snapshot(
            {
                'return_value': 'stored',
                'content': None,
                'metadata': {
                    'tool_returns': {
                        'nested': {
                            'tool_name': 'draw',
                            'content': 'drawn',
                            'tool_call_id': 'nested',
                            'tool_kind': None,
                            'ui_visibility': None,
                            'metadata': None,
                            'timestamp': IsStr(),
                            'outcome': 'success',
                            'retry': None,
                            'answered_by': None,
                            'part_kind': 'tool-return',
                            'file_positions': [],
                            'attachments': [
                                {
                                    'content': REDACTED_IMAGE,
                                    'tool_call_id': 'nested',
                                    'tool_name': 'draw',
                                    'capability_id': None,
                                }
                            ],
                        }
                    }
                },
                'tools': None,
                'kind': 'tool-return',
            }
        ),
    ),
    Case(
        id='final_result',
        build=image_output_agent,
        span_name='invoke_agent agent',
        attribute='final_result',
        redacted=REDACTED_IMAGE,
    ),
    Case(
        id='output_function_arguments',
        build=image_argument_output_function_agent,
        span_name='execute_tool final_result',
        attribute='gen_ai.tool.call.arguments',
        redacted=REDACTED_IMAGE,
    ),
    Case(
        # The other attribute on the output function's own span: what it returned, as opposed to
        # the arguments case above, which reads `gen_ai.tool.call.arguments` on the same span.
        id='output_function_result',
        build=image_returning_output_function_agent,
        span_name='execute_tool final_result',
        attribute='gen_ai.tool.call.result',
        redacted=REDACTED_IMAGE_PART,
    ),
    Case(
        # Reachable from the UI adapters, which rehydrate a native tool's prior result back into
        # `BinaryContent` when a client re-sends message history.
        id='native_tool_return_message',
        build=text_agent,
        span_name='invoke_agent agent',
        attribute='pydantic_ai.all_messages',
        redacted=snapshot(
            [
                {'role': 'user', 'parts': [{'type': 'text', 'content': 'draw a kiwi'}]},
                {
                    'role': 'assistant',
                    'parts': [
                        {
                            'type': 'tool_call_response',
                            'id': 'call-1',
                            'name': 'image_generation',
                            'builtin': True,
                            'result': REDACTED_IMAGE_PART,
                        }
                    ],
                },
                {'role': 'user', 'parts': [{'type': 'text', 'content': 'make an image'}]},
                {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'a kiwi'}]},
            ]
        ),
        history=[
            ModelRequest(parts=[UserPromptPart(content='draw a kiwi')]),
            ModelResponse(
                parts=[
                    NativeToolReturnPart(
                        tool_name='image_generation',
                        tool_call_id='call-1',
                        content=IMAGE,
                        provider_name='openai',
                    )
                ]
            ),
        ],
    ),
    Case(
        # The OTel-spec attribute the message sinks feed, which travels a different route than
        # `pydantic_ai.all_messages`: through the per-run message JSON cache rather than one dump.
        id='input_messages',
        build=image_returning_tool_agent,
        span_name='chat function:respond:',
        attribute='gen_ai.input.messages',
        redacted=snapshot(
            [
                {'role': 'user', 'parts': [{'type': 'text', 'content': 'make an image'}]},
                {
                    'role': 'assistant',
                    'parts': [{'type': 'tool_call', 'id': IsStr(), 'name': 'gen_image', 'arguments': {}}],
                },
                {
                    'role': 'user',
                    'parts': [
                        {
                            'type': 'tool_call_response',
                            'id': IsStr(),
                            'name': 'gen_image',
                            'result': REDACTED_IMAGE_PART,
                        }
                    ],
                },
            ]
        ),
    ),
    Case(
        id='run_metadata',
        build=text_agent,
        span_name='invoke_agent agent',
        attribute='metadata',
        redacted=snapshot({'img': REDACTED_IMAGE}),
        metadata={'img': IMAGE},
    ),
    Case(
        id='deferral_metadata',
        build=deferring_tool_agent,
        span_name='execute_tool defer_image',
        attribute='pydantic_ai.tool.deferral.metadata',
        redacted=snapshot({'img': REDACTED_IMAGE}),
    ),
    Case(
        # The same metadata the deferral span above records, reaching the run's own output through
        # `DeferredToolRequests`: redacting one span and not its peer would defeat the flag.
        id='deferred_requests_output',
        build=deferring_tool_agent,
        span_name='invoke_agent agent',
        attribute='final_result',
        redacted=snapshot(
            {
                'calls': [
                    {
                        'tool_name': 'defer_image',
                        'args': {},
                        'tool_call_id': IsStr(),
                        'tool_kind': None,
                        'ui_visibility': None,
                        'id': None,
                        'provider_name': None,
                        'provider_details': None,
                        'part_kind': 'tool-call',
                    }
                ],
                'approvals': [],
                'metadata': IsSingleEntryDict({'img': REDACTED_IMAGE}),
            }
        ),
    ),
    # Omitted rather than redacted: the redacted shape leaves `validated_args` out, so nothing of the image
    # it holds is recorded, not even its media type.
    Case(
        id='deferred_requests_validated_args',
        build=approval_with_validated_image_agent,
        span_name='invoke_agent agent',
        attribute='final_result',
        redacted=snapshot(
            {
                'calls': [],
                'approvals': [
                    {
                        'tool_name': 'send_image',
                        'args': {'to': 'a'},
                        'tool_call_id': IsStr(),
                        'tool_kind': None,
                        'ui_visibility': None,
                        'id': None,
                        'provider_name': None,
                        'provider_details': None,
                        'part_kind': 'tool-call',
                    }
                ],
                'metadata': {},
            }
        ),
    ),
]


async def run_and_read_attribute(case: Case, capfire: CaptureLogfire, *, include_binary_content: bool) -> Any:
    capfire.exporter.clear()
    agent = case.build(InstrumentationSettings(include_binary_content=include_binary_content))
    await agent.run('make an image', message_history=case.history, metadata=case.metadata)
    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    # The last matching span: the run's final model request is the one that has seen the image.
    attributes = [span['attributes'] for span in spans if span['name'] == case.span_name][-1]
    return attributes[case.attribute]


@pytest.mark.parametrize('case', [pytest.param(case, id=case.id) for case in CASES])
async def test_binary_content_omitted_from_span_attribute(case: Case, capfire: CaptureLogfire) -> None:
    """Each attribute carries the image by default, and only its media type once binary is excluded.

    Asserting the default first keeps the case honest: if the attribute stopped carrying binary
    content altogether, the redaction assertion below would pass without proving anything.
    """
    included = await run_and_read_attribute(case, capfire, include_binary_content=True)
    assert IMAGE.base64 in json.dumps(included)

    assert await run_and_read_attribute(case, capfire, include_binary_content=False) == case.redacted


def output_agent(output: Callable[[], Any]) -> Agent[None, Any]:
    """An agent whose output function returns a value the redaction walk has to survive."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('final_result', {})])

    return Agent(
        FunctionModel(respond),
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_binary_content=False))],
        output_type=output,
        name='agent',
    )


async def test_self_referential_output_is_recorded_without_its_binary(capfire: CaptureLogfire) -> None:
    """A value that contains itself must neither crash the run nor smuggle the image out.

    The walk marks a repeat visit instead of recursing, so the attribute is still redacted. Handing
    the value back at that point would have defeated the flag: the caller falls back to `str`, whose
    `BinaryContent` repr prints the data.
    """

    def cycle() -> dict[str, Any]:
        output: dict[str, Any] = {'img': IMAGE}
        output['self'] = output
        return output

    result = await output_agent(cycle).run('make an image')
    assert result.output['self'] is result.output

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    assert [span['attributes']['final_result'] for span in spans if span['name'] == 'invoke_agent agent'] == snapshot(
        [{'img': REDACTED_IMAGE, 'self': '<circular reference>'}]
    )


async def test_image_that_contains_itself_is_recorded_without_its_binary(capfire: CaptureLogfire) -> None:
    """A cycle through an image's own `vendor_metadata` is marked the same way as one through a container."""

    def cycle() -> dict[str, Any]:
        image = BinaryImage(data=IMAGE.data, media_type='image/png', vendor_metadata={})
        assert image.vendor_metadata is not None
        image.vendor_metadata['self'] = image
        return {'img': image}

    await output_agent(cycle).run('make an image')

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    assert [span['attributes']['final_result'] for span in spans if span['name'] == 'invoke_agent agent'] == snapshot(
        [
            {
                'img': {
                    'media_type': 'image/png',
                    'vendor_metadata': {'self': '<circular reference>'},
                    'kind': 'binary',
                    'identifier': '734658',
                }
            }
        ]
    )


class _MappingImage(BinaryImage, Mapping[str, Any]):
    """An image that is also a mapping, exposing its data."""

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(['data'])

    def __len__(self) -> int:
        return 1


async def test_image_that_is_a_mapping_is_redacted(capfire: CaptureLogfire) -> None:
    """An image is redacted even when it is also a mapping, which the walk would otherwise recurse into."""
    image = _MappingImage(data=IMAGE.data, media_type='image/png')
    assert len(image) == 1
    assert dict(image) == {'data': IMAGE.data}
    await output_agent(lambda: [image]).run('make an image')

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    assert [span['attributes']['final_result'] for span in spans if span['name'] == 'invoke_agent agent'] == [
        [REDACTED_IMAGE]
    ]


async def test_output_the_walk_cannot_traverse_does_not_crash_the_run(capfire: CaptureLogfire) -> None:
    """Instrumentation must not fail a run over a container that objects to being walked.

    Without the flag such a value reaches `serialize_any`, which falls back rather than raising, so
    turning binary exclusion on must not make the same value fatal.
    """

    class Detached(Mapping[str, Any]):
        def __iter__(self) -> Iterator[str]:
            raise RuntimeError('cannot iterate detached rows')

        def __getitem__(self, key: str) -> Any:
            raise KeyError(key)  # pragma: no cover

        def __len__(self) -> int:
            return 0  # pragma: no cover

    def detached() -> dict[str, Any]:
        return {'rows': Detached()}

    await output_agent(detached).run('make an image')

    spans = capfire.exporter.exported_spans_as_dict()
    assert [span['attributes']['final_result'] for span in spans if span['name'] == 'invoke_agent agent'] == snapshot(
        ['"Unable to redact binary content: RuntimeError"']
    )


async def test_deeply_nested_tool_result_does_not_fail_a_run_whose_tool_succeeded(capfire: CaptureLogfire) -> None:
    """Masking MCP capability IDs walks a tool's result recursively, so a result nested past the recursion limit is
    recorded as a placeholder rather than raising `RecursionError` and failing a run whose tool succeeded."""
    nested: list[object] = []
    for _ in range(2000):
        nested = [nested]

    class Shallow(AbstractCapability[None]):
        """Drops the deep metadata before each model request, so only the tool span's own walk sees it."""

        async def process_history(self, ctx: RunContext[None], messages: list[ModelMessage]) -> list[ModelMessage]:
            return [
                replace(
                    message,
                    parts=[
                        replace(part, metadata=None) if isinstance(part, ToolReturnPart) else part
                        for part in message.parts
                    ],
                )
                if isinstance(message, ModelRequest)
                else message
                for message in messages
            ]

    def deep() -> ToolReturn:
        return ToolReturn(return_value='ok', metadata=nested)

    capabilities: list[AbstractCapability[None]] = [Instrumentation(), Shallow()]
    agent = Agent(TestModel(call_tools=['deep']), deps_type=type(None), capabilities=capabilities, tools=[deep])
    result = await agent.run('go')
    assert result.output == snapshot('{"deep":"ok"}')

    spans = capfire.exporter.exported_spans_as_dict()
    assert [
        span['attributes']['gen_ai.tool.call.result'] for span in spans if span['name'] == 'execute_tool deep'
    ] == snapshot(['"Unable to mask MCP capability IDs: RecursionError"'])


async def test_tool_result_the_walk_cannot_traverse_is_recorded_as_before_with_binary_content(
    capfire: CaptureLogfire,
) -> None:
    """With binary content included, nothing is redacted, so a value the walk can't traverse is serialized as usual.

    Converting the media in a tool result walks it whatever the flag, but only an excluding walk has data to protect
    by recording its failure in place of the value.
    """

    class Detached(Mapping[str, Any]):
        def __iter__(self) -> Iterator[str]:
            raise RuntimeError('cannot iterate detached rows')

        def __getitem__(self, key: str) -> Any:
            raise KeyError(key)  # pragma: no cover

        def __len__(self) -> int:
            return 0  # pragma: no cover

        def __repr__(self) -> str:
            return 'Detached()'

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('final_result', {})])

    def detached() -> dict[str, Any]:
        return {'rows': Detached()}

    agent = Agent(
        FunctionModel(respond),
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_binary_content=True))],
        output_type=detached,
        name='agent',
    )
    await agent.run('make an image')

    spans = capfire.exporter.exported_spans_as_dict()
    assert [
        span['attributes']['gen_ai.tool.call.result'] for span in spans if span['name'] == 'execute_tool final_result'
    ] == snapshot(['"{\'rows\': Detached()}"'])


async def test_the_walks_own_failure_does_not_report_a_binary_carrying_message(capfire: CaptureLogfire) -> None:
    """The fallback names the exception's type, never its message.

    An exception raised out of a user's container carries a user-controlled message, which can embed
    a `BinaryContent` whose repr prints the data. Interpolating it would have leaked through the very
    branch that exists to keep the flag honored when the walk can't finish.
    """

    class Guarded(Mapping[str, Any]):
        def __iter__(self) -> Iterator[str]:
            raise RuntimeError(IMAGE)

        def __getitem__(self, key: str) -> Any:
            raise KeyError(key)  # pragma: no cover

        def __len__(self) -> int:
            return 0  # pragma: no cover

    def guarded() -> dict[str, Any]:
        return {'rows': Guarded()}

    await output_agent(guarded).run('make an image')

    spans = capfire.exporter.exported_spans_as_dict()
    attribute = next(span['attributes']['final_result'] for span in spans if span['name'] == 'invoke_agent agent')
    assert attribute == snapshot('"Unable to redact binary content: RuntimeError"')
    assert 'kiwi' not in attribute


def test_binary_nested_in_a_user_type_is_not_redacted(capfire: CaptureLogfire) -> None:
    """The documented boundary: the walk doesn't rebuild types it doesn't own.

    Redacting a field of a user's model would mean reconstructing it, changing how everything else
    in the attribute serializes. `docs/logfire.md` says so; this pins that the docs stay true.
    """

    class Wrapper(BaseModel):
        image: BinaryImage

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[ToolCallPart('final_result', {'image': {'data': IMAGE.base64, 'media_type': 'image/png'}})]
        )

    agent = Agent(
        FunctionModel(respond),
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_binary_content=False))],
        output_type=Wrapper,
        name='agent',
    )

    agent.run_sync('make an image')

    spans = capfire.exporter.exported_spans_as_dict()
    final_result = [span['attributes']['final_result'] for span in spans if span['name'] == 'invoke_agent agent']
    assert IMAGE.base64 in json.dumps(final_result)


def test_redacted_tool_return_keeps_the_tools_it_made_available(capfire: CaptureLogfire) -> None:
    """Redacting a `ToolReturn` must not drop the deferred tools it revealed.

    `ToolReturn.tools` names the tools the call made available, and telemetry is where that
    reveal is observable — dropping it would hide why a later tool call became legal.
    """

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('gen_image', {})])
        return ModelResponse(parts=[TextPart('a kiwi')])

    agent = Agent(
        FunctionModel(respond),
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_binary_content=False))],
        name='agent',
    )

    @agent.tool_plain
    def gen_image() -> ToolReturn:
        return ToolReturn(return_value='done', metadata={'img': IMAGE}, tools=['lookup_refund_policy'])

    agent.run_sync('make an image')

    spans = capfire.exporter.exported_spans_as_dict()
    tool_spans = json.dumps([span['attributes'] for span in spans if span['name'] == 'execute_tool gen_image'])
    assert 'lookup_refund_policy' in tool_spans
    # The binary the same `ToolReturn` carried is still redacted.
    assert IMAGE.base64 not in tool_spans


def test_redacted_shapes_keep_every_field_but_the_data() -> None:
    """A field added to a redacted type has to be added to its redacted shape too, or be dropped on purpose.

    The redaction spells each type's fields out rather than dumping and dropping `data`, so a new
    field would otherwise silently stop reaching telemetry. This pins the field sets it mirrors.
    """
    dumped = ModelMessagesTypeAdapter.dump_python([ModelRequest(parts=[UserPromptPart(content=[IMAGE])])], mode='json')
    assert set(dumped[0]['parts'][0]['content'][0]) == set(REDACTED_IMAGE) | {'data'}

    assert {f.name for f in fields(ToolReturn)} == {
        'return_value',
        'content',
        'attachments',
        'metadata',
        'tools',
        'kind',
    }
    assert {f.name for f in fields(ToolResultAttachment)} == {'content', 'tool_call_id', 'tool_name', 'capability_id'}
    # `validated_args` is dropped on purpose: the redacted shape leaves it out, as the
    # `deferred_requests_validated_args` case pins.
    assert {f.name for f in fields(DeferredToolRequests)} == {
        'calls',
        'approvals',
        'metadata',
        'validated_args',
        '_kinds',
    }


def test_message_history_round_trip_preserves_binary_content() -> None:
    """Binary data must survive a message history dump: the redaction is instrumentation's alone.

    `BinaryContent` serializes the same way it always did — telemetry redacts the values it's about
    to record rather than changing how the type dumps — so message history is untouched.
    """
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=['look at this', IMAGE])]),
        ModelResponse(parts=[FilePart(content=IMAGE)]),
        ModelRequest(parts=[ToolReturnPart(tool_name='gen_image', content=IMAGE, tool_call_id='1')]),
    ]

    dumped = ModelMessagesTypeAdapter.dump_json(messages)
    assert IMAGE.base64 in dumped.decode()
    assert ModelMessagesTypeAdapter.validate_json(dumped) == messages


@pytest.mark.parametrize('include_binary_content', [True, False])
async def test_tool_result_media_recorded_as_message_parts(
    capfire: CaptureLogfire, include_binary_content: bool
) -> None:
    """Media in a tool result is the same message part a user prompt records.

    The tool span's result, and the tool response in the chat and agent run spans, carry the same parts, wherever
    the tool put the media in the containers it returned; everything else is recorded as before. Without binary
    content, a `blob` part keeps only its media type and modality.
    """
    url = ImageUrl('https://example.com/kiwi.png')
    uploaded = UploadedFile(file_id='file_1', provider_name='anthropic', media_type='application/pdf')

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('gen_images', {})])
        return ModelResponse(parts=[TextPart('a kiwi')])

    agent = Agent(
        FunctionModel(respond),
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_binary_content=include_binary_content))],
        name='agent',
    )

    @agent.tool_plain
    def gen_images() -> dict[str, Any]:
        return {'image': IMAGE, 'images': [url, IMAGE], 'file': uploaded, 'caption': 'a kiwi'}

    await agent.run('make images')

    spans = {
        span['name']: span['attributes'] for span in capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    }
    tool_result = spans['execute_tool gen_images']['gen_ai.tool.call.result']
    [chat_response] = spans['chat function:respond:']['gen_ai.input.messages'][-1]['parts']
    [run_response] = spans['invoke_agent agent']['pydantic_ai.all_messages'][2]['parts']

    image_part = {**REDACTED_IMAGE_PART, 'content': IMAGE.base64} if include_binary_content else REDACTED_IMAGE_PART
    assert tool_result == snapshot(
        {
            'image': image_part,
            'images': [
                {'type': 'uri', 'modality': 'image', 'mime_type': 'image/png', 'uri': 'https://example.com/kiwi.png'},
                image_part,
            ],
            'file': {'type': 'file', 'modality': 'document', 'mime_type': 'application/pdf', 'file_id': 'file_1'},
            'caption': 'a kiwi',
        }
    )
    assert chat_response['result'] == tool_result
    assert run_response['result'] == tool_result


async def test_tool_result_media_recorded_as_pre_spec_parts_on_deprecated_versions(capfire: CaptureLogfire) -> None:
    """On a deprecated instrumentation version, media in a tool result is the pre-spec part a user prompt records."""
    url = ImageUrl('https://example.com/kiwi.png')

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('gen_images', {})])
        return ModelResponse(parts=[TextPart('a kiwi')])

    with pytest.warns(PydanticAIDeprecationWarning, match='Instrumentation format versions 2, 3, and 4 are deprecated'):
        settings = InstrumentationSettings(version=3)
    agent = Agent(FunctionModel(respond), capabilities=[Instrumentation(settings=settings)], name='agent')

    @agent.tool_plain
    def gen_images() -> dict[str, Any]:
        return {'image': IMAGE, 'url': url}

    await agent.run('make images')

    spans = {
        span['name']: span['attributes'] for span in capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    }
    tool_result = spans['execute_tool gen_images']['gen_ai.tool.call.result']
    [chat_response] = spans['chat function:respond:']['gen_ai.input.messages'][-1]['parts']
    [run_response] = spans['invoke_agent agent']['pydantic_ai.all_messages'][2]['parts']

    assert tool_result == snapshot(
        {
            'image': {'type': 'binary', 'media_type': 'image/png', 'content': IMAGE.base64},
            'url': {'type': 'image-url', 'url': 'https://example.com/kiwi.png'},
        }
    )
    assert chat_response['result'] == tool_result
    assert run_response['result'] == tool_result
